// SPDX-License-Identifier: MIT
// Chapter 4 - EKF with nonlinear *dynamics*: a damped pendulum observed through
// the horizontal position of its bob, z = L sin(theta) + v.
//
// The discrete model is one RK4 step of the continuous dynamics. Its Jacobian
// (the state-transition matrix) is obtained by integrating the variational
// equation  dPhi/dt = A(x(t)) Phi  alongside the state with the same RK4 stages.
#pragma once

#include <cmath>
#include <vector>

#include "kf/ekf.hpp"
#include "kf/rng.hpp"
#include "kf/stats.hpp"

namespace ch04 {

// State x = [theta, omega].
using Vec2 = Eigen::Vector2d;
using Mat2 = Eigen::Matrix2d;
using Vec1 = Eigen::Matrix<double, 1, 1>;
using Mat1 = Eigen::Matrix<double, 1, 1>;
using Mat12 = Eigen::Matrix<double, 1, 2>;

struct Params {
    double g = 9.81;     // m/s^2
    double L = 1.0;      // m
    double b = 0.05;     // viscous damping [1/s]
};

struct Config {
    Params p;
    double dt = 0.01;          // integration / prediction step [s]
    int steps = 2000;          // 20 s
    int meas_every = 10;       // 10 Hz measurements
    double q = 0.002;          // angular-acceleration noise PSD [rad^2/s^3]
    double sigma_z = 0.05;     // bob x-position noise [m]
    Vec2 x0_mean{1.0, 0.0};    // released from ~57 deg
    Vec2 x0_sigma{0.1, 0.1};
};

/// Harsh scenario for chapter 5: large initial uncertainty and sparse, noisier
/// measurements, so linearisation errors start to matter.
inline Config harsh_config() {
    Config c;
    c.x0_sigma = Vec2(0.35, 0.5);
    c.meas_every = 50;  // 2 Hz
    c.sigma_z = 0.1;
    return c;
}

/// Continuous dynamics  x_dot = f_c(x).
inline Vec2 f_cont(const Vec2& x, const Params& p) {
    return Vec2(x(1), -(p.g / p.L) * std::sin(x(0)) - p.b * x(1));
}

/// A(x) = d f_c / dx.
inline Mat2 A_cont(const Vec2& x, const Params& p) {
    Mat2 A;
    A << 0.0, 1.0, -(p.g / p.L) * std::cos(x(0)), -p.b;
    return A;
}

/// One RK4 step  x_{k+1} = f(x_k).
inline Vec2 step(const Vec2& x, double dt, const Params& p) {
    const Vec2 k1 = f_cont(x, p);
    const Vec2 k2 = f_cont(x + 0.5 * dt * k1, p);
    const Vec2 k3 = f_cont(x + 0.5 * dt * k2, p);
    const Vec2 k4 = f_cont(x + dt * k3, p);
    return x + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
}

/// Exact Jacobian of the RK4 step: differentiate every stage with the chain rule,
///   K1 = A(x)               K2 = A(x + dt/2 k1) (I + dt/2 K1)
///   K3 = A(x + dt/2 k2) (I + dt/2 K2)   K4 = A(x + dt k3) (I + dt K3)
///   F  = I + dt/6 (K1 + 2 K2 + 2 K3 + K4)
/// which is exactly RK4 applied to the variational equation dPhi/dt = A Phi.
inline Mat2 step_jacobian(const Vec2& x, double dt, const Params& p) {
    const Mat2 I = Mat2::Identity();
    const Vec2 k1 = f_cont(x, p);
    const Vec2 k2 = f_cont(x + 0.5 * dt * k1, p);
    const Vec2 k3 = f_cont(x + 0.5 * dt * k2, p);
    const Mat2 K1 = A_cont(x, p);
    const Mat2 K2 = A_cont(x + 0.5 * dt * k1, p) * (I + 0.5 * dt * K1);
    const Mat2 K3 = A_cont(x + 0.5 * dt * k2, p) * (I + 0.5 * dt * K2);
    const Mat2 K4 = A_cont(x + dt * k3, p) * (I + dt * K3);
    return I + dt / 6.0 * (K1 + 2.0 * K2 + 2.0 * K3 + K4);
}

/// Discrete process noise of white angular acceleration with PSD q.
inline Mat2 process_noise(double dt, double q) {
    Mat2 Q;
    Q << dt * dt * dt / 3.0, dt * dt / 2.0, dt * dt / 2.0, dt;
    return q * Q;
}

inline Vec1 measure(const Vec2& x, const Params& p) { return Vec1(p.L * std::sin(x(0))); }
inline Mat12 measure_jacobian(const Vec2& x, const Params& p) { return Mat12(p.L * std::cos(x(0)), 0.0); }

struct Scenario {
    std::vector<Vec2> x;
    std::vector<double> z;     // NaN when there is no measurement
};

inline Scenario simulate(const Config& c, kf::Rng& rng) {
    const Mat2 Q = process_noise(c.dt, c.q);
    Scenario s;
    Vec2 x = c.x0_mean + c.x0_sigma.cwiseProduct(rng.standard_normal<2>());
    s.x.push_back(x);
    s.z.push_back(NAN);
    for (int k = 1; k <= c.steps; ++k) {
        x = step(x, c.dt, c.p) + rng.mvn<2>(Q);
        s.x.push_back(x);
        s.z.push_back(k % c.meas_every == 0 ? measure(x, c.p)(0) + c.sigma_z * rng.normal() : NAN);
    }
    return s;
}

struct Track {
    std::vector<Vec2> x;
    std::vector<Mat2> P;
    std::vector<double> nis;  // NaN when there is no measurement
};

inline Track run_ekf(const Config& c, const Scenario& s) {
    const Mat2 Q = process_noise(c.dt, c.q);
    const Mat1 R = Mat1::Constant(c.sigma_z * c.sigma_z);
    kf::EKF<2> ekf(c.x0_mean, c.x0_sigma.cwiseAbs2().asDiagonal().toDenseMatrix());
    Track tr{{ekf.x()}, {ekf.P()}, {NAN}};
    for (std::size_t k = 1; k < s.x.size(); ++k) {
        const Vec2 x = ekf.x();
        ekf.predict(step(x, c.dt, c.p), step_jacobian(x, c.dt, c.p), Q);
        double nis = NAN;
        if (!std::isnan(s.z[k])) {
            const Vec1 y = Vec1(s.z[k]) - measure(ekf.x(), c.p);
            nis = ekf.update<1>(y, measure_jacobian(ekf.x(), c.p), R).nis;
        }
        tr.x.push_back(ekf.x());
        tr.P.push_back(ekf.P());
        tr.nis.push_back(nis);
    }
    return tr;
}

/// Monte Carlo statistics shared by chapters 4 and 5.
struct McResult {
    double rmse_theta = 0, rmse_omega = 0;
    kf::SeriesAccumulator nees, nis;
    kf::ConsistencySummary nees_sum, nis_sum;
    int diverged = 0;  ///< runs whose final |theta error| > 0.5 rad
};

template <class RunFilter>
McResult monte_carlo_with(const Config& c, int runs, std::uint64_t seed, RunFilter&& run) {
    McResult r;
    r.nees.resize(c.steps + 1);
    r.nis.resize(c.steps + 1);
    kf::Rms rt, rw;
    for (int i = 0; i < runs; ++i) {
        kf::Rng rng(seed + i);
        const Scenario s = simulate(c, rng);
        const Track tr = run(c, s);
        for (int k = 1; k <= c.steps; ++k) {
            const Vec2 e = s.x[k] - tr.x[k];
            rt.add(e(0));
            rw.add(e(1));
            r.nees.add(k, kf::nees<2>(e, tr.P[k]));
            if (!std::isnan(tr.nis[k])) r.nis.add(k, tr.nis[k]);
        }
        if (std::abs(s.x.back()(0) - tr.x.back()(0)) > 0.5) ++r.diverged;
    }
    r.rmse_theta = rt.value();
    r.rmse_omega = rw.value();
    r.nees_sum = kf::summarize(r.nees, 2, 0.95, 1);
    r.nis_sum = kf::summarize(r.nis, 1, 0.95, 1);
    return r;
}

inline McResult monte_carlo(const Config& c, int runs, std::uint64_t seed) {
    return monte_carlo_with(c, runs, seed, [](const Config& cc, const Scenario& s) { return run_ekf(cc, s); });
}

}  // namespace ch04
