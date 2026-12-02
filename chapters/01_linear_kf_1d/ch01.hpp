// SPDX-License-Identifier: MIT
// Chapter 1 - linear Kalman filter: 1D constant-velocity tracking from noisy
// position measurements, and the effect of mis-tuning Q relative to R.
#pragma once

#include <vector>

#include "kf/linear_kf.hpp"
#include "kf/motion_models.hpp"
#include "kf/rng.hpp"
#include "kf/stats.hpp"

namespace ch01 {

using Vec2 = Eigen::Vector2d;
using Mat2 = Eigen::Matrix2d;
using Vec1 = Eigen::Matrix<double, 1, 1>;
using Mat1 = Eigen::Matrix<double, 1, 1>;
using Mat12 = Eigen::Matrix<double, 1, 2>;

struct Config {
    double dt = 0.1;          // s
    int steps = 300;          // 30 s
    double q = 0.5;           // true acceleration PSD  [m^2/s^3]
    double sigma_z = 1.0;     // position noise std     [m]
    Vec2 x0_mean{0.0, 1.0};   // prior mean  [p, v]
    Vec2 x0_sigma{2.0, 1.0};  // prior std
};

/// One simulated scenario: truth and measurements.
struct Scenario {
    std::vector<double> t;
    std::vector<Vec2> x;   // true state after step k (k = 0 is the initial state)
    std::vector<double> z; // measurement at step k (z[0] unused)
};

inline Scenario simulate(const Config& c, kf::Rng& rng) {
    Scenario s;
    const Mat2 F = kf::cv_F(c.dt);
    const Mat2 Q = kf::cv_Q(c.dt, c.q);
    Vec2 x = c.x0_mean + c.x0_sigma.cwiseProduct(rng.standard_normal<2>());
    s.t.push_back(0.0);
    s.x.push_back(x);
    s.z.push_back(0.0);
    for (int k = 1; k <= c.steps; ++k) {
        x = F * x + rng.mvn<2>(Q);
        s.t.push_back(k * c.dt);
        s.x.push_back(x);
        s.z.push_back(x(0) + c.sigma_z * rng.normal());
    }
    return s;
}

/// Filter output for one run.
struct Track {
    std::vector<Vec2> x;
    std::vector<Mat2> P;
    std::vector<double> nis;  // nis[0] unused
};

/// Run the KF with a process-noise PSD of `q_scale * c.q` (q_scale = 1 is the true value).
inline Track run_filter(const Config& c, const Scenario& s, double q_scale) {
    const Mat2 F = kf::cv_F(c.dt);
    const Mat2 Q = kf::cv_Q(c.dt, q_scale * c.q);
    const Mat12 H(1.0, 0.0);
    const Mat1 R = Mat1::Constant(c.sigma_z * c.sigma_z);
    kf::LinearKF<2> filt(c.x0_mean, c.x0_sigma.cwiseAbs2().asDiagonal().toDenseMatrix());

    Track tr;
    tr.x.push_back(filt.x());
    tr.P.push_back(filt.P());
    tr.nis.push_back(0.0);
    for (std::size_t k = 1; k < s.t.size(); ++k) {
        filt.predict(F, Q);
        const auto r = filt.update<1>(Vec1(s.z[k]), H, R);
        tr.x.push_back(filt.x());
        tr.P.push_back(filt.P());
        tr.nis.push_back(r.nis);
    }
    return tr;
}

struct McResult {
    double q_scale = 1.0;
    double rmse_p = 0.0, rmse_v = 0.0;
    kf::SeriesAccumulator nees, nis;
    kf::ConsistencySummary nees_sum, nis_sum;
};

/// Monte Carlo over `runs` independent scenarios. Run i always uses seed + i, so
/// different tunings are compared on *identical* truth and measurements.
inline McResult monte_carlo(const Config& c, double q_scale, int runs, std::uint64_t seed) {
    McResult r;
    r.q_scale = q_scale;
    r.nees.resize(c.steps + 1);
    r.nis.resize(c.steps + 1);
    kf::Rms rp, rv;
    for (int i = 0; i < runs; ++i) {
        kf::Rng rng(seed + i);
        const Scenario s = simulate(c, rng);
        const Track tr = run_filter(c, s, q_scale);
        for (int k = 1; k <= c.steps; ++k) {
            const Vec2 e = s.x[k] - tr.x[k];
            rp.add(e(0));
            rv.add(e(1));
            r.nees.add(k, kf::nees<2>(e, tr.P[k]));
            r.nis.add(k, tr.nis[k]);
        }
    }
    r.rmse_p = rp.value();
    r.rmse_v = rv.value();
    r.nees_sum = kf::summarize(r.nees, 2, 0.95, 1);
    r.nis_sum = kf::summarize(r.nis, 1, 0.95, 1);
    return r;
}

}  // namespace ch01
