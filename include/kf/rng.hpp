// SPDX-License-Identifier: MIT
// Reproducible random numbers.
//
// std::normal_distribution is implementation-defined, so the same seed can give
// different numbers on libstdc++, libc++ and MSVC. mt19937_64 itself *is* fully
// specified by the standard, so we draw raw 64-bit words from it and build the
// uniform / Gaussian samples ourselves. Same seed -> same results everywhere.
#pragma once

#include <Eigen/Dense>
#include <cmath>
#include <cstdint>
#include <random>

namespace kf {

class Rng {
public:
    explicit Rng(std::uint64_t seed) : eng_(seed) {}

    /// Uniform in [0, 1) with 53 random bits.
    double uniform() { return static_cast<double>(eng_() >> 11) * 0x1.0p-53; }

    /// Standard normal via the Marsaglia polar method.
    double normal() {
        if (has_spare_) {
            has_spare_ = false;
            return spare_;
        }
        double u, v, s;
        do {
            u = 2.0 * uniform() - 1.0;
            v = 2.0 * uniform() - 1.0;
            s = u * u + v * v;
        } while (s >= 1.0 || s == 0.0);
        const double m = std::sqrt(-2.0 * std::log(s) / s);
        spare_ = v * m;
        has_spare_ = true;
        return u * m;
    }

    double normal(double mean, double sigma) { return mean + sigma * normal(); }

    template <int N>
    Eigen::Matrix<double, N, 1> standard_normal() {
        Eigen::Matrix<double, N, 1> v;
        for (int i = 0; i < N; ++i) v(i) = normal();
        return v;
    }

    /// Zero-mean multivariate normal sample with covariance `cov`.
    /// Uses an eigen-decomposition so that rank-deficient (PSD) covariances work,
    /// e.g. a process noise Q = G M G^T that only excites some directions.
    template <int N>
    Eigen::Matrix<double, N, 1> mvn(const Eigen::Matrix<double, N, N>& cov) {
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, N, N>> es(cov);
        Eigen::Matrix<double, N, 1> d = es.eigenvalues().cwiseMax(0.0).cwiseSqrt();
        return es.eigenvectors() * d.cwiseProduct(standard_normal<N>());
    }

private:
    std::mt19937_64 eng_;
    bool has_spare_ = false;
    double spare_ = 0.0;
};

}  // namespace kf
