// SPDX-License-Identifier: MIT
// Finite-difference Jacobians, used by the tests to check the analytic ones.
// A wrong Jacobian is the most common EKF bug and it fails quietly: the filter
// still runs, it just becomes overconfident and slowly diverges.
#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>

namespace kf {

/// Central-difference Jacobian of y = f(x) with y in R^NY, x in R^NX.
///   J(:, j) = (f(x + h e_j) - f(x - h e_j)) / (2 h)      error O(h^2)
template <int NY, int NX, class F>
Eigen::Matrix<double, NY, NX> numerical_jacobian(F&& f, const Eigen::Matrix<double, NX, 1>& x,
                                                 double h = 1e-6) {
    Eigen::Matrix<double, NY, NX> J;
    for (int j = 0; j < NX; ++j) {
        Eigen::Matrix<double, NX, 1> xp = x, xm = x;
        const double step = h * std::max(1.0, std::abs(x(j)));
        xp(j) += step;
        xm(j) -= step;
        const Eigen::Matrix<double, NY, 1> fp = f(xp);
        const Eigen::Matrix<double, NY, 1> fm = f(xm);
        J.col(j) = (fp - fm) / (2.0 * step);
    }
    return J;
}

struct JacobianCheck {
    double max_abs_error = 0.0;
    double max_rel_error = 0.0;  ///< |J_a - J_n| / max(1, |J_n|) per element
    bool ok(double tol) const { return max_rel_error < tol; }
};

/// Compare an analytic Jacobian against the finite-difference one.
template <int NY, int NX, class F>
JacobianCheck check_jacobian(F&& f, const Eigen::Matrix<double, NX, 1>& x,
                             const Eigen::Matrix<double, NY, NX>& J_analytic, double h = 1e-6) {
    const Eigen::Matrix<double, NY, NX> J_num = numerical_jacobian<NY, NX>(f, x, h);
    JacobianCheck r;
    for (int i = 0; i < NY; ++i) {
        for (int j = 0; j < NX; ++j) {
            const double e = std::abs(J_analytic(i, j) - J_num(i, j));
            r.max_abs_error = std::max(r.max_abs_error, e);
            r.max_rel_error = std::max(r.max_rel_error, e / std::max(1.0, std::abs(J_num(i, j))));
        }
    }
    return r;
}

}  // namespace kf
