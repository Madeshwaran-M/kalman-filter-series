// SPDX-License-Identifier: MIT
// Chi-square distribution and filter-consistency statistics (NEES / NIS).
//
// A filter is consistent when its covariance P matches the spread of its actual
// error e = x_true - x_hat. Then the normalised estimation error squared
//     NEES = e^T P^-1 e  ~  chi^2(n)
// and the normalised innovation squared
//     NIS  = y^T S^-1 y  ~  chi^2(m).
// Averaging over N independent Monte Carlo runs, N * ANEES ~ chi^2(N n), which
// gives a two-sided acceptance interval [r1, r2] for the average.
#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace kf {

inline constexpr double kPi = 3.14159265358979323846;

/// Regularised lower incomplete gamma function P(a, x) (Numerical-Recipes style).
inline double gamma_p(double a, double x) {
    if (x <= 0.0) return 0.0;
    const double gln = std::lgamma(a);
    if (x < a + 1.0) {  // series expansion
        double ap = a, sum = 1.0 / a, del = sum;
        for (int n = 0; n < 10000; ++n) {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if (std::abs(del) < std::abs(sum) * 1e-15) break;
        }
        return sum * std::exp(-x + a * std::log(x) - gln);
    }
    // continued fraction (modified Lentz)
    const double tiny = 1e-300;
    double b = x + 1.0 - a, c = 1.0 / tiny, d = 1.0 / b, h = d;
    for (int i = 1; i < 10000; ++i) {
        const double an = -i * (i - a);
        b += 2.0;
        d = an * d + b;
        if (std::abs(d) < tiny) d = tiny;
        c = b + an / c;
        if (std::abs(c) < tiny) c = tiny;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::abs(del - 1.0) < 1e-15) break;
    }
    return 1.0 - std::exp(-x + a * std::log(x) - gln) * h;
}

inline double chi2_cdf(double x, double dof) { return gamma_p(0.5 * dof, 0.5 * x); }

/// Inverse CDF of chi^2(dof) by bisection. Slow but always converges, since the CDF is monotone.
inline double chi2_inv(double p, double dof) {
    if (p <= 0.0) return 0.0;
    if (p >= 1.0) throw std::domain_error("chi2_inv: p must be < 1");
    double lo = 0.0, hi = dof + 20.0 * std::sqrt(2.0 * dof) + 50.0;
    while (chi2_cdf(hi, dof) < p) hi *= 2.0;
    for (int i = 0; i < 200; ++i) {
        const double mid = 0.5 * (lo + hi);
        (chi2_cdf(mid, dof) < p ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
}

/// Two-sided `confidence` interval for the average of `runs` chi^2(dof) samples.
struct ChiBounds {
    double lo = 0.0, hi = 0.0;
};
inline ChiBounds average_chi2_bounds(int dof, int runs, double confidence = 0.95) {
    const double a = 0.5 * (1.0 - confidence);
    const double k = static_cast<double>(dof) * runs;
    return {chi2_inv(a, k) / runs, chi2_inv(1.0 - a, k) / runs};
}

/// NEES = e^T P^-1 e (solved with LDLT, never an explicit inverse).
template <int N>
inline double nees(const Eigen::Matrix<double, N, 1>& e, const Eigen::Matrix<double, N, N>& P) {
    return e.dot(P.ldlt().solve(e));
}

/// Wrap an angle to (-pi, pi].
inline double wrap_angle(double a) {
    a = std::fmod(a + kPi, 2.0 * kPi);
    if (a < 0.0) a += 2.0 * kPi;
    return a - kPi;
}

/// Per-time-step accumulator over Monte Carlo runs (sum and number of samples).
/// `dof` per sample is fixed; the number of samples per step may vary (e.g. NIS
/// when a variable number of landmarks is visible).
class SeriesAccumulator {
public:
    explicit SeriesAccumulator(std::size_t steps = 0) : sum_(steps, 0.0), count_(steps, 0) {}
    void resize(std::size_t steps) {
        sum_.assign(steps, 0.0);
        count_.assign(steps, 0);
    }
    void add(std::size_t k, double v) {
        sum_[k] += v;
        count_[k] += 1;
    }
    std::size_t size() const { return sum_.size(); }
    int count(std::size_t k) const { return count_[k]; }
    double mean(std::size_t k) const { return count_[k] ? sum_[k] / count_[k] : std::nan(""); }
    std::vector<double> means() const {
        std::vector<double> m(size());
        for (std::size_t k = 0; k < size(); ++k) m[k] = mean(k);
        return m;
    }

private:
    std::vector<double> sum_;
    std::vector<int> count_;
};

/// Summary of a consistency test over time.
struct ConsistencySummary {
    int dof = 0;                 ///< degrees of freedom of one sample
    double mean = 0.0;           ///< time-average of the per-step Monte Carlo average
    double lo = 0.0, hi = 0.0;   ///< 95 % bounds for one per-step average (typical count)
    double frac_inside = 0.0;    ///< fraction of steps whose average lies inside its bounds
    int steps_used = 0;
    bool mean_inside() const { return mean >= lo && mean <= hi; }
};

/// Summarise an accumulated NEES/NIS series. Steps with no samples are skipped,
/// and the first `skip` steps can be excluded.
inline ConsistencySummary summarize(const SeriesAccumulator& acc, int dof, double confidence = 0.95,
                                    std::size_t skip = 0) {
    ConsistencySummary s;
    s.dof = dof;
    double total = 0.0;
    int inside = 0, used = 0;
    long count_total = 0;
    for (std::size_t k = skip; k < acc.size(); ++k) {
        const int c = acc.count(k);
        if (c == 0) continue;
        const ChiBounds b = average_chi2_bounds(dof, c, confidence);
        const double m = acc.mean(k);
        total += m;
        inside += (m >= b.lo && m <= b.hi) ? 1 : 0;
        count_total += c;
        ++used;
    }
    if (used == 0) return s;
    s.mean = total / used;
    s.frac_inside = static_cast<double>(inside) / used;
    s.steps_used = used;
    const int typical = static_cast<int>(std::lround(static_cast<double>(count_total) / used));
    const ChiBounds b = average_chi2_bounds(dof, std::max(1, typical), confidence);
    s.lo = b.lo;
    s.hi = b.hi;
    return s;
}

/// Root-mean-square accumulator.
class Rms {
public:
    void add(double e) {
        sum_sq_ += e * e;
        ++n_;
    }
    template <class V>
    void add_vec(const V& e) {
        sum_sq_ += e.squaredNorm();
        ++n_;
    }
    double value() const { return n_ ? std::sqrt(sum_sq_ / n_) : 0.0; }
    long count() const { return n_; }

private:
    double sum_sq_ = 0.0;
    long n_ = 0;
};

/// Is the symmetric matrix positive semi-definite (smallest eigenvalue >= -tol)?
template <class M>
inline bool is_symmetric_psd(const M& P, double tol = 1e-9) {
    if ((P - P.transpose()).cwiseAbs().maxCoeff() > tol * std::max(1.0, P.cwiseAbs().maxCoeff())) return false;
    Eigen::SelfAdjointEigenSolver<M> es(P);
    return es.eigenvalues().minCoeff() >= -tol;
}

}  // namespace kf
