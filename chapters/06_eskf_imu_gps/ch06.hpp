// SPDX-License-Identifier: MIT
// Chapter 6 - Error-state Kalman filter (ESKF): 3D IMU dead reckoning (accelerometer
// + gyroscope, both with random-walk biases) corrected by GPS position and velocity.
//
// Frames: navigation frame n = ENU (z up), gravity g_n = [0, 0, -9.81].
// Nominal state (16): p, v (in n), q (body -> n), b_a, b_g.
// Error state   (15): dp, dv, dtheta (local, q_true = q (x) Exp(dtheta)), db_a, db_g.
#pragma once

#include <cmath>
#include <vector>

#include "kf/quaternion.hpp"
#include "kf/rng.hpp"
#include "kf/stats.hpp"
#include "kf/update.hpp"

namespace ch06 {

using kf::Mat3;
using kf::Quat;
using kf::Vec3;
using Vec15 = Eigen::Matrix<double, 15, 1>;
using Mat15 = Eigen::Matrix<double, 15, 15>;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Mat6 = Eigen::Matrix<double, 6, 6>;
using Mat6x15 = Eigen::Matrix<double, 6, 15>;

// Error-state block offsets.
enum : int { kP = 0, kV = 3, kTh = 6, kBa = 9, kBg = 12 };

inline const Vec3 kGravity(0.0, 0.0, -9.81);

/// IMU noise model (continuous-time densities, as in a datasheet / Allan plot).
struct ImuNoise {
    double sigma_a = 0.02;     ///< accel white noise      [m/s^2/sqrt(Hz)]  (velocity random walk)
    double sigma_g = 1.0e-3;   ///< gyro white noise       [rad/s/sqrt(Hz)]  (angle random walk)
    double sigma_ba = 5.0e-4;  ///< accel bias random walk [m/s^3/sqrt(Hz)]
    double sigma_bg = 2.0e-5;  ///< gyro bias random walk  [rad/s^2/sqrt(Hz)]
};

struct Config {
    double dt = 0.005;             ///< IMU period, 200 Hz
    double duration = 120.0;       ///< s (three figure-8 laps)
    int gps_every = 40;            ///< GPS period in IMU samples (5 Hz)
    double outage_start = 70.0;    ///< GPS outage window [s] (set start >= end to disable)
    double outage_end = 80.0;
    ImuNoise imu;
    Vec3 gps_sigma_p{0.5, 0.5, 1.0};   ///< m
    Vec3 gps_sigma_v{0.1, 0.1, 0.2};   ///< m/s
    // Initial uncertainty (1 sigma); the truth is drawn from this prior.
    double p0 = 1.0, v0 = 0.3;
    Vec3 att0{2.0 * kf::kPi / 180.0, 2.0 * kf::kPi / 180.0, 5.0 * kf::kPi / 180.0};
    double ba0 = 0.1;      ///< m/s^2
    double bg0 = 0.01;     ///< rad/s (0.57 deg/s)
    int steps() const { return static_cast<int>(std::lround(duration / dt)); }
    bool gps_available(double t) const { return !(t >= outage_start && t < outage_end); }
};

// Truth: an analytic figure-8 with heading following the velocity and small
// roll / pitch oscillations. p, v, a, q and omega are all in closed form, so the
// simulated IMU is exactly consistent with the true trajectory.
struct Kinematics {
    Vec3 p, v, a;   ///< in n
    Quat q;         ///< body -> n
    Vec3 w_b;       ///< body angular rate
};

inline Kinematics figure8(double t) {
    constexpr double A = 20.0, B = 10.0, H = 10.0, C = 2.0;
    const double w = 2.0 * kf::kPi / 40.0;
    const double s1 = std::sin(w * t), c1 = std::cos(w * t), s2 = std::sin(2 * w * t), c2 = std::cos(2 * w * t);
    Kinematics k;
    k.p = Vec3(A * s1, B * s2, H + C * s1);
    k.v = Vec3(A * w * c1, 2 * B * w * c2, C * w * c1);
    k.a = Vec3(-A * w * w * s1, -4 * B * w * w * s2, -C * w * w * s1);
    // Yaw follows the horizontal velocity; yaw rate = d/dt atan2(vy, vx).
    const double vh2 = k.v.x() * k.v.x() + k.v.y() * k.v.y();
    const double yaw = std::atan2(k.v.y(), k.v.x());
    const double yaw_rate = (k.v.x() * k.a.y() - k.v.y() * k.a.x()) / vh2;
    const double roll = 0.10 * std::sin(0.7 * t), roll_rate = 0.07 * std::cos(0.7 * t);
    const double pitch = 0.08 * std::sin(0.45 * t + 1.0), pitch_rate = 0.036 * std::cos(0.45 * t + 1.0);
    k.q = kf::quat_from_euler(roll, pitch, yaw);
    // ZYX Euler rates -> body rates.
    const double sr = std::sin(roll), cr = std::cos(roll), sp = std::sin(pitch), cp = std::cos(pitch);
    k.w_b = Vec3(roll_rate - yaw_rate * sp, pitch_rate * cr + yaw_rate * sr * cp, -pitch_rate * sr + yaw_rate * cr * cp);
    return k;
}

// The filter pieces are free functions so the tests can check each one separately.
struct Nominal {
    Vec3 p = Vec3::Zero(), v = Vec3::Zero();
    Quat q = Quat::Identity();
    Vec3 ba = Vec3::Zero(), bg = Vec3::Zero();
};

/// Nominal (strapdown) propagation over one IMU period, IMU sampled at the start.
inline Nominal propagate_nominal(const Nominal& x, const Vec3& a_m, const Vec3& w_m, double dt) {
    Nominal y = x;
    const Vec3 a_n = x.q * (a_m - x.ba) + kGravity;
    y.p = x.p + x.v * dt + 0.5 * a_n * dt * dt;
    y.v = x.v + a_n * dt;
    y.q = kf::quat_boxplus(x.q, (w_m - x.bg) * dt);
    return y;
}

/// Error-state transition matrix F = d(dx_{k+1}) / d(dx_k), exact to first order in dx.
inline Mat15 error_transition(const Nominal& x, const Vec3& a_m, const Vec3& w_m, double dt) {
    const Mat3 R = x.q.toRotationMatrix();
    const Vec3 a_b = a_m - x.ba;
    const Vec3 phi = (w_m - x.bg) * dt;
    const Mat3 I = Mat3::Identity();
    Mat15 F = Mat15::Identity();
    F.block<3, 3>(kP, kV) = I * dt;
    F.block<3, 3>(kP, kTh) = -0.5 * R * kf::skew(a_b) * dt * dt;
    F.block<3, 3>(kP, kBa) = -0.5 * R * dt * dt;
    F.block<3, 3>(kV, kTh) = -R * kf::skew(a_b) * dt;
    F.block<3, 3>(kV, kBa) = -R * dt;
    F.block<3, 3>(kTh, kTh) = kf::so3_exp(phi).transpose();
    F.block<3, 3>(kTh, kBg) = -kf::so3_right_jacobian(phi) * dt;
    return F;
}

/// Discrete process noise. Per-sample IMU noise variance is sigma^2 / dt; it enters
/// dv through dt and dp through dt^2/2, the biases random-walk with sigma^2 dt.
inline Mat15 process_noise(const ImuNoise& n, double dt) {
    const double va = n.sigma_a * n.sigma_a, vg = n.sigma_g * n.sigma_g;
    const Mat3 I = Mat3::Identity();
    Mat15 Q = Mat15::Zero();
    Q.block<3, 3>(kP, kP) = va * dt * dt * dt / 4.0 * I;
    Q.block<3, 3>(kP, kV) = va * dt * dt / 2.0 * I;
    Q.block<3, 3>(kV, kP) = va * dt * dt / 2.0 * I;
    Q.block<3, 3>(kV, kV) = va * dt * I;
    Q.block<3, 3>(kTh, kTh) = vg * dt * I;
    Q.block<3, 3>(kBa, kBa) = n.sigma_ba * n.sigma_ba * dt * I;
    Q.block<3, 3>(kBg, kBg) = n.sigma_bg * n.sigma_bg * dt * I;
    return Q;
}

/// x (+) dx : inject an error-state correction into the nominal state.
inline Nominal inject(const Nominal& x, const Vec15& dx) {
    Nominal y;
    y.p = x.p + dx.segment<3>(kP);
    y.v = x.v + dx.segment<3>(kV);
    y.q = kf::quat_boxplus(x.q, dx.segment<3>(kTh));
    y.ba = x.ba + dx.segment<3>(kBa);
    y.bg = x.bg + dx.segment<3>(kBg);
    return y;
}

/// a (-) b : the error state that takes b to a (used for NEES and for tests).
inline Vec15 difference(const Nominal& a, const Nominal& b) {
    Vec15 d;
    d.segment<3>(kP) = a.p - b.p;
    d.segment<3>(kV) = a.v - b.v;
    d.segment<3>(kTh) = kf::quat_boxminus(a.q, b.q);
    d.segment<3>(kBa) = a.ba - b.ba;
    d.segment<3>(kBg) = a.bg - b.bg;
    return d;
}

/// Reset Jacobian: after injecting dtheta the error is re-expressed around the new
/// nominal attitude, dtheta+ = dtheta - dtheta_hat - 1/2 [dtheta_hat]x dtheta (1st order).
inline Mat15 reset_jacobian(const Vec15& dx) {
    Mat15 G = Mat15::Identity();
    G.block<3, 3>(kTh, kTh) = Mat3::Identity() - kf::skew(0.5 * dx.segment<3>(kTh));
    return G;
}

/// GPS measures position and velocity: H selects dp and dv.
inline Mat6x15 gps_jacobian() {
    Mat6x15 H = Mat6x15::Zero();
    H.block<3, 3>(0, kP).setIdentity();
    H.block<3, 3>(3, kV).setIdentity();
    return H;
}

class Eskf {
public:
    Eskf(const Nominal& x0, const Mat15& P0, const ImuNoise& n, double dt)
        : x_(x0), P_(P0), Q_(process_noise(n, dt)), dt_(dt) {}

    void predict(const Vec3& a_m, const Vec3& w_m) {
        const Mat15 F = error_transition(x_, a_m, w_m, dt_);  // linearise about x_k
        x_ = propagate_nominal(x_, a_m, w_m, dt_);
        P_ = F * P_ * F.transpose() + Q_;
        kf::symmetrize(P_);
    }

    kf::UpdateResult<6> update_gps(const Vec3& p_meas, const Vec3& v_meas, const Mat6& R) {
        Vec6 y;
        y << p_meas - x_.p, v_meas - x_.v;
        Vec15 dx;
        const auto r = kf::kalman_update_error<15, 6>(dx, P_, y, gps_jacobian(), R);
        x_ = inject(x_, dx);                    // 1) inject the mean of the error
        const Mat15 G = reset_jacobian(dx);     // 2) reset error mean to zero
        P_ = G * P_ * G.transpose();
        kf::symmetrize(P_);
        return r;
    }

    const Nominal& x() const { return x_; }
    const Mat15& P() const { return P_; }

private:
    Nominal x_;
    Mat15 P_;
    Mat15 Q_;
    double dt_;
};

inline Mat15 initial_P(const Config& c) {
    Vec15 s;
    s << Vec3::Constant(c.p0), Vec3::Constant(c.v0), c.att0, Vec3::Constant(c.ba0), Vec3::Constant(c.bg0);
    return s.cwiseAbs2().asDiagonal();
}

inline Mat6 gps_R(const Config& c) {
    Vec6 s;
    s << c.gps_sigma_p, c.gps_sigma_v;
    return s.cwiseAbs2().asDiagonal();
}

/// Output of one run, logged every `log_every` IMU samples.
struct RunLog {
    std::vector<double> t;
    std::vector<Nominal> truth, est;
    std::vector<Mat15> P;
    std::vector<double> nis;  ///< NaN if no GPS update at that log instant
    std::vector<Vec3> gps_p;  ///< NaN if none
};

inline RunLog run(const Config& c, kf::Rng& rng, int log_every = 20) {
    const int N = c.steps();
    const double dt = c.dt;
    // True initial state, true biases drawn from their prior.
    Nominal truth;
    {
        const Kinematics k0 = figure8(0.0);
        truth.p = k0.p, truth.v = k0.v, truth.q = k0.q;
        truth.ba = c.ba0 * rng.standard_normal<3>();
        truth.bg = c.bg0 * rng.standard_normal<3>();
    }
    // Initial estimate = truth (-) error drawn from P0, i.e. truth ~ N(estimate, P0).
    const Mat15 P0 = initial_P(c);
    const Nominal est0 = inject(truth, -rng.mvn<15>(P0));
    // (inject(truth, -e) has error difference(truth, est0) ~= e to first order.)
    Eskf eskf(est0, P0, c.imu, dt);
    const Mat6 R = gps_R(c);

    const double sa = c.imu.sigma_a / std::sqrt(dt), sg = c.imu.sigma_g / std::sqrt(dt);
    const double sba = c.imu.sigma_ba * std::sqrt(dt), sbg = c.imu.sigma_bg * std::sqrt(dt);

    RunLog log;
    auto record = [&](double t, double nis, const Vec3& gp) {
        log.t.push_back(t);
        log.truth.push_back(truth);
        log.est.push_back(eskf.x());
        log.P.push_back(eskf.P());
        log.nis.push_back(nis);
        log.gps_p.push_back(gp);
    };
    const Vec3 nan3 = Vec3::Constant(NAN);
    record(0.0, NAN, nan3);
    double last_nis = NAN;
    Vec3 last_gps = nan3;
    for (int k = 0; k < N; ++k) {
        const double t = k * dt;
        // IMU sample at t_k: specific force and angular rate in body axes + bias + noise.
        const Kinematics kin = figure8(t);
        const Vec3 f_b = kin.q.conjugate() * (kin.a - kGravity);
        const Vec3 a_m = f_b + truth.ba + sa * rng.standard_normal<3>();
        const Vec3 w_m = kin.w_b + truth.bg + sg * rng.standard_normal<3>();
        eskf.predict(a_m, w_m);

        const double t1 = (k + 1) * dt;
        const Kinematics k1 = figure8(t1);
        truth.p = k1.p, truth.v = k1.v, truth.q = k1.q;
        truth.ba += sba * rng.standard_normal<3>();
        truth.bg += sbg * rng.standard_normal<3>();

        if ((k + 1) % c.gps_every == 0 && c.gps_available(t1)) {
            const Vec3 zp = truth.p + c.gps_sigma_p.cwiseProduct(rng.standard_normal<3>());
            const Vec3 zv = truth.v + c.gps_sigma_v.cwiseProduct(rng.standard_normal<3>());
            last_nis = eskf.update_gps(zp, zv, R).nis;
            last_gps = zp;
        }
        if ((k + 1) % log_every == 0) {
            record(t1, last_nis, last_gps);
            last_nis = NAN;
            last_gps = nan3;
        }
    }
    return log;
}

struct McResult {
    double rmse_pos = 0, rmse_vel = 0, rmse_att_deg = 0, rmse_yaw_deg = 0;
    double rmse_ba = 0, rmse_bg_dps = 0;  ///< final-third bias errors (after convergence)
    double rmse_pos_outage = 0;           ///< position RMSE during the GPS outage
    kf::SeriesAccumulator nees, nees_pos, nees_att, nis;
    kf::ConsistencySummary nees_sum, nees_pos_sum, nees_att_sum, nis_sum;
};

inline McResult monte_carlo(const Config& c, int runs, std::uint64_t seed, int log_every = 20) {
    McResult r;
    const int n_log = c.steps() / log_every + 1;
    r.nees.resize(n_log);
    r.nees_pos.resize(n_log);
    r.nees_att.resize(n_log);
    r.nis.resize(n_log);
    kf::Rms rp, rv, ra, ry, rba, rbg, rpo;
    for (int i = 0; i < runs; ++i) {
        kf::Rng rng(seed + i);
        const RunLog L = run(c, rng, log_every);
        for (int k = 1; k < static_cast<int>(L.t.size()); ++k) {
            const Vec15 e = difference(L.truth[k], L.est[k]);
            const Mat15& P = L.P[k];
            rp.add_vec(e.segment<3>(kP));
            rv.add_vec(e.segment<3>(kV));
            ra.add_vec(e.segment<3>(kTh) * 180.0 / kf::kPi);
            // yaw error in the navigation frame: z-component of R * dtheta
            ry.add((L.est[k].q * Vec3(e.segment<3>(kTh)))(2) * 180.0 / kf::kPi);
            if (L.t[k] > c.duration * 2.0 / 3.0) {
                rba.add_vec(e.segment<3>(kBa));
                rbg.add_vec(e.segment<3>(kBg) * 180.0 / kf::kPi);
            }
            if (!c.gps_available(L.t[k])) rpo.add_vec(e.segment<3>(kP));
            r.nees.add(k, kf::nees<15>(e, P));
            r.nees_pos.add(k, kf::nees<3>(Vec3(e.segment<3>(kP)), Mat3(P.block<3, 3>(kP, kP))));
            r.nees_att.add(k, kf::nees<3>(Vec3(e.segment<3>(kTh)), Mat3(P.block<3, 3>(kTh, kTh))));
            if (!std::isnan(L.nis[k])) r.nis.add(k, L.nis[k]);
        }
    }
    r.rmse_pos = rp.value(), r.rmse_vel = rv.value(), r.rmse_att_deg = ra.value(), r.rmse_yaw_deg = ry.value();
    r.rmse_ba = rba.value(), r.rmse_bg_dps = rbg.value(), r.rmse_pos_outage = rpo.value();
    r.nees_sum = kf::summarize(r.nees, 15, 0.95, 1);
    r.nees_pos_sum = kf::summarize(r.nees_pos, 3, 0.95, 1);
    r.nees_att_sum = kf::summarize(r.nees_att, 3, 0.95, 1);
    r.nis_sum = kf::summarize(r.nis, 6, 0.95, 1);
    return r;
}

}  // namespace ch06
