// SPDX-License-Identifier: MIT
// Discrete-time kinematic models obtained by exactly discretising
//   x_dot = A x + G w(t),   E[w(t) w(s)] = q delta(t - s)
// over a sample time dt:  F = exp(A dt),  Q = int_0^dt F(s) G q G^T F(s)^T ds.
#pragma once

#include <Eigen/Dense>

namespace kf {

/// Constant velocity, state [p, v], driven by white-noise acceleration of PSD q.
inline Eigen::Matrix2d cv_F(double dt) {
    Eigen::Matrix2d F;
    F << 1.0, dt, 0.0, 1.0;
    return F;
}
inline Eigen::Matrix2d cv_Q(double dt, double q) {
    Eigen::Matrix2d Q;
    const double dt2 = dt * dt, dt3 = dt2 * dt;
    Q << dt3 / 3.0, dt2 / 2.0, dt2 / 2.0, dt;
    return q * Q;
}

/// Constant acceleration, state [p, v, a], driven by white-noise jerk of PSD q
/// (the "Wiener-process acceleration" model).
inline Eigen::Matrix3d ca_F(double dt) {
    Eigen::Matrix3d F;
    F << 1.0, dt, 0.5 * dt * dt, 0.0, 1.0, dt, 0.0, 0.0, 1.0;
    return F;
}
inline Eigen::Matrix3d ca_Q(double dt, double q) {
    const double dt2 = dt * dt, dt3 = dt2 * dt, dt4 = dt3 * dt, dt5 = dt4 * dt;
    Eigen::Matrix3d Q;
    Q << dt5 / 20.0, dt4 / 8.0, dt3 / 6.0,
         dt4 / 8.0,  dt3 / 3.0, dt2 / 2.0,
         dt3 / 6.0,  dt2 / 2.0, dt;
    return q * Q;
}

}  // namespace kf
