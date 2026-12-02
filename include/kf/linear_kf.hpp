// SPDX-License-Identifier: MIT
// Linear Kalman filter for  x_{k+1} = F x_k + B u_k + w_k,   z_k = H x_k + v_k.
#pragma once

#include <Eigen/Dense>

#include "kf/update.hpp"

namespace kf {

template <int NX>
class LinearKF {
public:
    using Vx = Eigen::Matrix<double, NX, 1>;
    using Mx = Eigen::Matrix<double, NX, NX>;

    LinearKF() = default;
    LinearKF(const Vx& x0, const Mx& P0) : x_(x0), P_(P0) {}

    /// Time update:  x <- F x,  P <- F P F^T + Q
    void predict(const Mx& F, const Mx& Q) {
        x_ = F * x_;
        P_ = F * P_ * F.transpose() + Q;
        symmetrize(P_);
    }

    /// Time update with a known control input u.
    template <int NU>
    void predict(const Mx& F, const Eigen::Matrix<double, NX, NU>& B,
                 const Eigen::Matrix<double, NU, 1>& u, const Mx& Q) {
        x_ = F * x_ + B * u;
        P_ = F * P_ * F.transpose() + Q;
        symmetrize(P_);
    }

    /// Measurement update with  z = H x + v,  v ~ N(0, R).
    template <int NZ>
    UpdateResult<NZ> update(const Eigen::Matrix<double, NZ, 1>& z,
                            const Eigen::Matrix<double, NZ, NX>& H,
                            const Eigen::Matrix<double, NZ, NZ>& R) {
        const Eigen::Matrix<double, NZ, 1> y = z - H * x_;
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
