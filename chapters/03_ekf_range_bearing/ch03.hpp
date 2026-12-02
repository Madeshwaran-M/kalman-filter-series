// SPDX-License-Identifier: MIT
// Chapter 3 - EKF: localising a unicycle robot from range-bearing measurements
// to known landmarks (nonlinear motion *and* nonlinear measurement model).
#pragma once

#include <cmath>
#include <vector>

#include "kf/ekf.hpp"
#include "kf/rng.hpp"
#include "kf/stats.hpp"

namespace ch03 {

// State x = [px, py, theta], control u = [v, omega], measurement z = [range, bearing].
using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
using Vec2 = Eigen::Vector2d;
using Mat2 = Eigen::Matrix2d;
using Mat23 = Eigen::Matrix<double, 2, 3>;
using Mat32 = Eigen::Matrix<double, 3, 2>;

struct Config {
    double dt = 0.1;               // s
    int steps = 1200;              // 120 s, almost two laps
    double v = 1.0;                // commanded speed [m/s]
    double omega = 0.1;            // commanded turn rate [rad/s] -> 10 m radius circle
    double sigma_v = 0.10;         // speed noise [m/s]
    double sigma_omega = 0.05;     // turn-rate noise [rad/s]
    double sigma_r = 0.3;          // range noise [m]
    double sigma_b = 2.0 * kf::kPi / 180.0;  // bearing noise [rad]
    double max_range = 9.0;        // sensor range [m]
    int meas_every = 5;            // measurement period in steps (2 Hz)
    Vec3 x0_mean{0.0, -10.0, 0.0};
    Vec3 x0_sigma{0.5, 0.5, 5.0 * kf::kPi / 180.0};
    std::vector<Vec2> landmarks{{-12.0, -3.0}, {-4.0, 7.0}, {6.0, 12.0}, {13.0, 2.0},
                                {5.0, -14.0}, {-8.0, -14.0}, {0.0, 0.0}, {16.0, -10.0}};
};

/// Motion model  x+ = f(x, u)  (Euler step of the unicycle).
inline Vec3 motion(const Vec3& x, const Vec2& u, double dt) {
    return Vec3(x(0) + u(0) * dt * std::cos(x(2)), x(1) + u(0) * dt * std::sin(x(2)),
                kf::wrap_angle(x(2) + u(1) * dt));
}

/// F = df/dx.
inline Mat3 motion_jacobian_x(const Vec3& x, const Vec2& u, double dt) {
    Mat3 F = Mat3::Identity();
    F(0, 2) = -u(0) * dt * std::sin(x(2));
    F(1, 2) = u(0) * dt * std::cos(x(2));
    return F;
}

/// G = df/du: maps control noise into state space, Q = G M G^T.
inline Mat32 motion_jacobian_u(const Vec3& x, double dt) {
    Mat32 G = Mat32::Zero();
    G(0, 0) = dt * std::cos(x(2));
    G(1, 0) = dt * std::sin(x(2));
    G(2, 1) = dt;
    return G;
}

/// Measurement model  z = h(x; landmark) = [range, bearing].
inline Vec2 measure(const Vec3& x, const Vec2& lm) {
    const double dx = lm(0) - x(0), dy = lm(1) - x(1);
    return Vec2(std::hypot(dx, dy), kf::wrap_angle(std::atan2(dy, dx) - x(2)));
}

/// H = dh/dx.
inline Mat23 measure_jacobian(const Vec3& x, const Vec2& lm) {
    const double dx = lm(0) - x(0), dy = lm(1) - x(1);
    const double q = dx * dx + dy * dy, r = std::sqrt(q);
    Mat23 H;
    H << -dx / r, -dy / r, 0.0,
          dy / q, -dx / q, -1.0;
    return H;
}

struct Observation {
    int landmark;
    Vec2 z;
};

struct Scenario {
    std::vector<Vec3> x;
    std::vector<Vec2> u;  // commanded (what the filter knows)
    std::vector<std::vector<Observation>> obs;
};

inline Scenario simulate(const Config& c, kf::Rng& rng) {
    Scenario s;
    Vec3 x = c.x0_mean + c.x0_sigma.cwiseProduct(rng.standard_normal<3>());
    s.x.push_back(x);
    s.u.push_back(Vec2::Zero());
    s.obs.emplace_back();
    const Vec2 u_cmd(c.v, c.omega);
    for (int k = 1; k <= c.steps; ++k) {
        // The robot actually executes a noisy version of the command.
        const Vec2 u_true = u_cmd + Vec2(c.sigma_v * rng.normal(), c.sigma_omega * rng.normal());
        x = motion(x, u_true, c.dt);
        s.x.push_back(x);
        s.u.push_back(u_cmd);
        std::vector<Observation> o;
        if (k % c.meas_every == 0) {
            for (int j = 0; j < static_cast<int>(c.landmarks.size()); ++j) {
                Vec2 z = measure(x, c.landmarks[j]);
                if (z(0) > c.max_range) continue;
                z(0) += c.sigma_r * rng.normal();
                z(1) = kf::wrap_angle(z(1) + c.sigma_b * rng.normal());
                o.push_back({j, z});
            }
        }
        s.obs.push_back(std::move(o));
    }
    return s;
}

struct Track {
    std::vector<Vec3> x;
    std::vector<Mat3> P;
    std::vector<std::vector<double>> nis;  // one NIS per landmark update
};

/// Run the EKF. With use_measurements = false it is pure dead reckoning.
inline Track run_ekf(const Config& c, const Scenario& s, bool use_measurements = true) {
    const Mat2 M = Vec2(c.sigma_v * c.sigma_v, c.sigma_omega * c.sigma_omega).asDiagonal();
    const Mat2 R = Vec2(c.sigma_r * c.sigma_r, c.sigma_b * c.sigma_b).asDiagonal();
    kf::EKF<3> ekf(c.x0_mean, c.x0_sigma.cwiseAbs2().asDiagonal().toDenseMatrix());
    Track tr;
    tr.x.push_back(ekf.x());
    tr.P.push_back(ekf.P());
    tr.nis.emplace_back();
    for (std::size_t k = 1; k < s.x.size(); ++k) {
        const Vec3 x = ekf.x();
        const Mat32 G = motion_jacobian_u(x, c.dt);
        ekf.predict(motion(x, s.u[k], c.dt), motion_jacobian_x(x, s.u[k], c.dt), G * M * G.transpose());
        std::vector<double> nis;
        if (use_measurements) {
            // Sequential updates: valid because the landmark measurements are independent.
            for (const auto& ob : s.obs[k]) {
                const Vec2& lm = c.landmarks[ob.landmark];
                Vec2 y = ob.z - measure(ekf.x(), lm);
                y(1) = kf::wrap_angle(y(1));
                const auto r = ekf.update<2>(y, measure_jacobian(ekf.x(), lm), R);
                ekf.x()(2) = kf::wrap_angle(ekf.x()(2));
                nis.push_back(r.nis);
            }
        }
        tr.x.push_back(ekf.x());
        tr.P.push_back(ekf.P());
        tr.nis.push_back(std::move(nis));
    }
    return tr;
}

inline Vec3 state_error(const Vec3& truth, const Vec3& est) {
    Vec3 e = truth - est;
    e(2) = kf::wrap_angle(e(2));
    return e;
}

struct McResult {
    double rmse_pos = 0, rmse_heading_deg = 0, rmse_pos_dr = 0;
    kf::SeriesAccumulator nees, nis;
    kf::ConsistencySummary nees_sum, nis_sum;
};

inline McResult monte_carlo(const Config& c, int runs, std::uint64_t seed) {
    McResult r;
    r.nees.resize(c.steps + 1);
    r.nis.resize(c.steps + 1);
    kf::Rms rp, rh, rdr;
    for (int i = 0; i < runs; ++i) {
        kf::Rng rng(seed + i);
        const Scenario s = simulate(c, rng);
        const Track tr = run_ekf(c, s);
        const Track dr = run_ekf(c, s, false);
        for (int k = 1; k <= c.steps; ++k) {
            const Vec3 e = state_error(s.x[k], tr.x[k]);
            rp.add_vec(e.head<2>());
            rh.add(e(2) * 180.0 / kf::kPi);
            rdr.add_vec(state_error(s.x[k], dr.x[k]).head<2>());
            r.nees.add(k, kf::nees<3>(e, tr.P[k]));
            for (double v : tr.nis[k]) r.nis.add(k, v);
        }
    }
    r.rmse_pos = rp.value();
    r.rmse_heading_deg = rh.value();
    r.rmse_pos_dr = rdr.value();
    r.nees_sum = kf::summarize(r.nees, 3, 0.95, 1);
    r.nis_sum = kf::summarize(r.nis, 2, 0.95, 1);
    return r;
}

}  // namespace ch03
