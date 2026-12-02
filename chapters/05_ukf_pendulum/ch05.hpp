// SPDX-License-Identifier: MIT
// Chapter 5 - UKF on the chapter-4 pendulum, compared head-to-head with the EKF
// on identical truth and measurements.
#pragma once

#include "04_ekf_pendulum/ch04.hpp"
#include "kf/ukf.hpp"

namespace ch05 {

using ch04::Config;
using ch04::Mat1;
using ch04::Mat2;
using ch04::Scenario;
using ch04::Track;
using ch04::Vec1;
using ch04::Vec2;

/// alpha = 1, beta = 2, kappa = 3 - n puts the sigma points at +/- sqrt(3) sigma,
/// which matches the 4th moment (kurtosis) of a Gaussian.
inline kf::UkfParams default_params() { return {1.0, 2.0, 1.0}; }

inline Track run_ukf(const Config& c, const Scenario& s, kf::UkfParams prm = default_params()) {
    const Mat2 Q = ch04::process_noise(c.dt, c.q);
    const Mat1 R = Mat1::Constant(c.sigma_z * c.sigma_z);
    kf::UKF<2> ukf(c.x0_mean, c.x0_sigma.cwiseAbs2().asDiagonal().toDenseMatrix(), prm);
    Track tr{{ukf.x()}, {ukf.P()}, {NAN}};
    const auto f = [&](const Vec2& x) { return ch04::step(x, c.dt, c.p); };
    const auto h = [&](const Vec2& x) { return ch04::measure(x, c.p); };
    for (std::size_t k = 1; k < s.x.size(); ++k) {
        ukf.predict(f, Q);
        double nis = NAN;
        if (!std::isnan(s.z[k])) nis = ukf.update<1>(Vec1(s.z[k]), h, R).nis;
        tr.x.push_back(ukf.x());
        tr.P.push_back(ukf.P());
        tr.nis.push_back(nis);
    }
    return tr;
}

inline ch04::McResult monte_carlo_ukf(const Config& c, int runs, std::uint64_t seed) {
    return ch04::monte_carlo_with(c, runs, seed, [](const Config& cc, const Scenario& s) { return run_ukf(cc, s); });
}

/// Push theta ~ N(mu, sigma^2) through y = L sin(theta) and compare the mean and
/// std from linearisation and from the UT with the exact moments
/// (E[sin theta] = sin(mu) exp(-sigma^2/2)).
struct UtDemoRow {
    double sigma, mean_true, std_true, mean_lin, std_lin, mean_ut, std_ut;
};

inline UtDemoRow ut_demo(double mu, double sigma, double L = 1.0) {
    using V1 = Eigen::Matrix<double, 1, 1>;
    UtDemoRow r{};
    r.sigma = sigma;
    const double s2 = sigma * sigma;
    // Closed-form moments of sin(theta) for Gaussian theta.
    const double m = std::sin(mu) * std::exp(-0.5 * s2);
    const double e2 = 0.5 * (1.0 - std::cos(2.0 * mu) * std::exp(-2.0 * s2));
    r.mean_true = L * m;
    r.std_true = L * std::sqrt(std::max(0.0, e2 - m * m));
    r.mean_lin = L * std::sin(mu);
    r.std_lin = L * std::abs(std::cos(mu)) * sigma;
    if (sigma > 0.0) {
        // n = 1, so kappa = 3 - n = 2
        const auto [um, uc] = kf::unscented_transform<1, 1>(V1(mu), V1(s2), [&](const V1& x) { return V1(L * std::sin(x(0))); },
                                                            kf::UkfParams{1.0, 2.0, 2.0});
        r.mean_ut = um(0);
        r.std_ut = std::sqrt(std::max(0.0, uc(0, 0)));
    } else {
        r.mean_ut = r.mean_lin;
        r.std_ut = 0.0;
    }
    return r;
}

}  // namespace ch05
