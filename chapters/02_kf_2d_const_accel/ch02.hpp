// SPDX-License-Identifier: MIT
// Chapter 2 - linear KF: 2D constant-acceleration target tracking, and the
// steady-state (Riccati) gain versus the time-varying Kalman gain.
#pragma once

#include <vector>

#include "kf/linear_kf.hpp"
#include "kf/motion_models.hpp"
#include "kf/rng.hpp"
#include "kf/stats.hpp"

namespace ch02 {

// State x = [px, vx, ax, py, vy, ay], measurement z = [px, py].
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Mat6 = Eigen::Matrix<double, 6, 6>;
using Vec2 = Eigen::Vector2d;
using Mat2 = Eigen::Matrix2d;
using Mat26 = Eigen::Matrix<double, 2, 6>;
using Mat62 = Eigen::Matrix<double, 6, 2>;

struct Config {
    double dt = 0.1;     // s
    int steps = 600;     // 60 s
    double q = 0.05;     // jerk PSD [m^2/s^5]
    double sigma_z = 3.0;  // position noise per axis [m]
    Vec6 x0_mean = (Vec6() << 0.0, 15.0, 0.0, 0.0, 5.0, 0.0).finished();
    Vec6 x0_sigma = (Vec6() << 10.0, 3.0, 1.0, 10.0, 3.0, 1.0).finished();
};

inline Mat6 model_F(double dt) {
    Mat6 F = Mat6::Zero();
    F.block<3, 3>(0, 0) = kf::ca_F(dt);
    F.block<3, 3>(3, 3) = kf::ca_F(dt);
    return F;
}
inline Mat6 model_Q(double dt, double q) {
    Mat6 Q = Mat6::Zero();
    Q.block<3, 3>(0, 0) = kf::ca_Q(dt, q);
    Q.block<3, 3>(3, 3) = kf::ca_Q(dt, q);
    return Q;
}
inline Mat26 model_H() {
    Mat26 H = Mat26::Zero();
    H(0, 0) = 1.0;
    H(1, 3) = 1.0;
    return H;
}
inline Mat2 model_R(const Config& c) { return Mat2::Identity() * c.sigma_z * c.sigma_z; }
inline Mat6 prior_P(const Config& c) { return c.x0_sigma.cwiseAbs2().asDiagonal(); }

/// Steady-state solution of the discrete algebraic Riccati equation (DARE)
///   P = F (P - P H^T (H P H^T + R)^-1 H P) F^T + Q
/// found by iterating the Riccati recursion to convergence.
struct SteadyState {
    Mat6 P_pred;   // a-priori covariance P^-_inf
    Mat6 P_upd;    // a-posteriori covariance P^+_inf
    Mat62 K;       // steady-state gain K_inf
    int iterations = 0;
    double spectral_radius = 0.0;  // of the closed loop (I - K H) F, must be < 1
};

inline SteadyState solve_dare(const Mat6& F, const Mat6& Q, const Mat26& H, const Mat2& R,
                              double tol = 1e-12, int max_iter = 100000) {
    SteadyState ss;
    Mat6 P = Q;
    for (int i = 0; i < max_iter; ++i) {
        const Mat2 S = H * P * H.transpose() + R;
        const Mat62 K = P * H.transpose() * S.inverse();
        const Mat6 Pu = (Mat6::Identity() - K * H) * P;
        Mat6 Pn = F * Pu * F.transpose() + Q;
        Pn = 0.5 * (Pn + Pn.transpose());
        ss.iterations = i + 1;
        const double change = (Pn - P).cwiseAbs().maxCoeff();
        P = Pn;
        if (change < tol * std::max(1.0, P.cwiseAbs().maxCoeff())) break;
    }
    const Mat2 S = H * P * H.transpose() + R;
    ss.P_pred = P;
    ss.K = P * H.transpose() * S.inverse();
    ss.P_upd = (Mat6::Identity() - ss.K * H) * P;
    const Mat6 A = (Mat6::Identity() - ss.K * H) * F;
    ss.spectral_radius = A.eigenvalues().cwiseAbs().maxCoeff();
    return ss;
}

struct Scenario {
    std::vector<Vec6> x;
    std::vector<Vec2> z;
};

inline Scenario simulate(const Config& c, kf::Rng& rng) {
    const Mat6 F = model_F(c.dt), Q = model_Q(c.dt, c.q);
    Scenario s;
    Vec6 x = c.x0_mean + c.x0_sigma.cwiseProduct(rng.standard_normal<6>());
    s.x.push_back(x);
    s.z.push_back(Vec2::Zero());
    for (int k = 1; k <= c.steps; ++k) {
        x = F * x + rng.mvn<6>(Q);
        s.x.push_back(x);
        s.z.push_back(model_H() * x + c.sigma_z * rng.standard_normal<2>());
    }
    return s;
}

struct Track {
    std::vector<Vec6> x;
    std::vector<Mat6> P;
    std::vector<Mat62> K;
    std::vector<double> nis;
};

/// Full time-varying Kalman filter.
inline Track run_kf(const Config& c, const Scenario& s) {
    const Mat6 F = model_F(c.dt), Q = model_Q(c.dt, c.q);
    const Mat26 H = model_H();
    const Mat2 R = model_R(c);
    kf::LinearKF<6> filt(c.x0_mean, prior_P(c));
    Track tr;
    tr.x.push_back(filt.x());
    tr.P.push_back(filt.P());
    tr.K.push_back(Mat62::Zero());
    tr.nis.push_back(0.0);
    for (std::size_t k = 1; k < s.z.size(); ++k) {
        filt.predict(F, Q);
        // Gain used in this update, logged for the plot.
        const Mat2 S = H * filt.P() * H.transpose() + R;
        tr.K.push_back(filt.P() * H.transpose() * S.inverse());
        const auto r = filt.update<2>(s.z[k], H, R);
        tr.x.push_back(filt.x());
        tr.P.push_back(filt.P());
        tr.nis.push_back(r.nis);
    }
    return tr;
}

/// Steady-state (alpha-beta-gamma) filter: constant gain K_inf and no covariance
/// propagation.
inline std::vector<Vec6> run_steady_state(const Config& c, const Scenario& s, const SteadyState& ss) {
    const Mat6 F = model_F(c.dt);
    const Mat26 H = model_H();
    std::vector<Vec6> xs{c.x0_mean};
    Vec6 x = c.x0_mean;
    for (std::size_t k = 1; k < s.z.size(); ++k) {
        x = F * x;
        x += ss.K * (s.z[k] - H * x);
        xs.push_back(x);
    }
    return xs;
}

struct McResult {
    double rmse_pos_kf = 0, rmse_vel_kf = 0, rmse_pos_ss = 0, rmse_vel_ss = 0;
    double rmse_pos_kf_late = 0, rmse_pos_ss_late = 0;  // after the transient (t > 10 s)
    std::vector<double> rmse_pos_t_kf, rmse_pos_t_ss;   // per-step position RMSE over runs
    kf::SeriesAccumulator nees, nis;
    kf::ConsistencySummary nees_sum, nis_sum;
};

inline McResult monte_carlo(const Config& c, int runs, std::uint64_t seed) {
    const SteadyState ss = solve_dare(model_F(c.dt), model_Q(c.dt, c.q), model_H(), model_R(c));
    McResult r;
    r.nees.resize(c.steps + 1);
    r.nis.resize(c.steps + 1);
    std::vector<double> se_kf(c.steps + 1, 0.0), se_ss(c.steps + 1, 0.0);
    kf::Rms pk, vk, ps, vs, pkl, psl;
    const int late = static_cast<int>(10.0 / c.dt);
    for (int i = 0; i < runs; ++i) {
        kf::Rng rng(seed + i);
        const Scenario s = simulate(c, rng);
        const Track tr = run_kf(c, s);
        const auto xss = run_steady_state(c, s, ss);
        for (int k = 1; k <= c.steps; ++k) {
            const Vec6 e = s.x[k] - tr.x[k];
            const Vec6 es = s.x[k] - xss[k];
            const Vec2 ep(e(0), e(3)), ev(e(1), e(4)), esp(es(0), es(3)), esv(es(1), es(4));
            pk.add_vec(ep), vk.add_vec(ev), ps.add_vec(esp), vs.add_vec(esv);
            if (k > late) pkl.add_vec(ep), psl.add_vec(esp);
            se_kf[k] += ep.squaredNorm();
            se_ss[k] += esp.squaredNorm();
            r.nees.add(k, kf::nees<6>(e, tr.P[k]));
            r.nis.add(k, tr.nis[k]);
        }
    }
    r.rmse_pos_kf = pk.value(), r.rmse_vel_kf = vk.value();
    r.rmse_pos_ss = ps.value(), r.rmse_vel_ss = vs.value();
    r.rmse_pos_kf_late = pkl.value(), r.rmse_pos_ss_late = psl.value();
    for (int k = 0; k <= c.steps; ++k) {
        r.rmse_pos_t_kf.push_back(std::sqrt(se_kf[k] / runs));
        r.rmse_pos_t_ss.push_back(std::sqrt(se_ss[k] / runs));
    }
    r.nees_sum = kf::summarize(r.nees, 6, 0.95, 1);
    r.nis_sum = kf::summarize(r.nis, 2, 0.95, 1);
    return r;
}

}  // namespace ch02
