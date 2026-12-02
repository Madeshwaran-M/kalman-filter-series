// SPDX-License-Identifier: MIT
// Extended Kalman filter for  x_{k+1} = f(x_k, u_k) + w_k,   z_k = h(x_k) + v_k.
//
// The caller evaluates the model and its Jacobians and passes the numbers in.
// That keeps the class generic, and each chapter keeps its own Jacobian
// derivation where it can be tested against finite differences.
#pragma once

#include <Eigen/Dense>

#include "kf/update.hpp"

namespace kf {

template <int NX>
class EKF {
public:
    using Vx = Eigen::Matrix<double, NX, 1>;
    using Mx = Eigen::Matrix<double, NX, NX>;

    EKF() = default;
    EKF(const Vx& x0, const Mx& P0) : x_(x0), P_(P0) {}

    /// Time update with an already propagated mean x+ = f(x) and Jacobian F = df/dx.
    void predict(const Vx& x_pred, const Mx& F, const Mx& Q) {
        x_ = x_pred;
        P_ = F * P_ * F.transpose() + Q;
        symmetrize(P_);
    }

    /// Same, but with callables: `f(x)` returns the propagated state, `jac(x)` returns F.
    template <class Model, class Jac>
    void predict_fn(Model&& f, Jac&& jac, const Mx& Q) {
        const Mx F = jac(x_);
        predict(f(x_), F, Q);
    }

    /// Measurement update with innovation y = z - h(x) supplied by the caller
    /// (angles must be wrapped before calling) and H = dh/dx evaluated at x^-.
    template <int NZ>
    UpdateResult<NZ> update(const Eigen::Matrix<double, NZ, 1>& y,
                            const Eigen::Matrix<double, NZ, NX>& H,
                            const Eigen::Matrix<double, NZ, NZ>& R) {
        return kalman_update<NX, NZ>(x_, P_, y, H, R);
    }

    const Vx& x() const { return x_; }
    const Mx& P() const { return P_; }
    Vx& x() { return x_; }
    Mx& P() { return P_; }

private:
    Vx x_ = Vx::Zero();
    Mx P_ = Mx::Identity();
};

}  // namespace kf
