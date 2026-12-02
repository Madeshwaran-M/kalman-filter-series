// SPDX-License-Identifier: MIT
// Rotation utilities for the error-state filter.
//
// Conventions (Hamilton quaternions, as in Eigen):
//   * q maps body-frame vectors into the navigation frame:  v_n = q * v_b = R(q) v_b
//   * perturbations are *local* (right-multiplied):  q_true = q_hat (x) Exp(dtheta)
//   * Exp: rotation vector (axis * angle) -> unit quaternion, Log is its inverse.
#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>

namespace kf {

using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
using Quat = Eigen::Quaterniond;

/// Skew-symmetric (cross-product) matrix: skew(a) * b == a.cross(b).
inline Mat3 skew(const Vec3& v) {
    Mat3 S;
    S << 0.0, -v.z(), v.y(),
         v.z(), 0.0, -v.x(),
        -v.y(), v.x(), 0.0;
    return S;
}

/// Inverse of skew().
inline Vec3 vee(const Mat3& S) { return Vec3(S(2, 1), S(0, 2), S(1, 0)); }

/// Quaternion exponential map  Exp(phi) = [cos(|phi|/2), sin(|phi|/2) phi/|phi|].
inline Quat quat_exp(const Vec3& phi) {
    const double angle = phi.norm();
    if (angle < 1e-10) {
        // Second-order Taylor expansion keeps the map smooth near zero.
        Quat q(1.0 - angle * angle / 8.0, 0.5 * phi.x(), 0.5 * phi.y(), 0.5 * phi.z());
        q.normalize();
        return q;
    }
    const Vec3 axis = phi / angle;
    const double s = std::sin(0.5 * angle);
    return Quat(std::cos(0.5 * angle), s * axis.x(), s * axis.y(), s * axis.z());
}

/// Quaternion logarithm map (rotation vector of q), with angle in [0, pi].
inline Vec3 quat_log(Quat q) {
    if (q.w() < 0.0) q.coeffs() *= -1.0;  // q and -q are the same rotation
    const Vec3 v = q.vec();
    const double n = v.norm();
    if (n < 1e-10) return 2.0 * v / q.w();
    return 2.0 * std::atan2(n, q.w()) * v / n;
}

/// Rotation matrix exponential  Exp(phi) = I + sin(a)/a [phi]x + (1-cos(a))/a^2 [phi]x^2.
inline Mat3 so3_exp(const Vec3& phi) {
    const double a = phi.norm();
    const Mat3 K = skew(phi);
    if (a < 1e-8) return Mat3::Identity() + K + 0.5 * K * K;
    return Mat3::Identity() + std::sin(a) / a * K + (1.0 - std::cos(a)) / (a * a) * K * K;
}

/// Right Jacobian of SO(3):  Exp(phi + dphi) ~= Exp(phi) Exp(Jr(phi) dphi).
inline Mat3 so3_right_jacobian(const Vec3& phi) {
    const double a = phi.norm();
    const Mat3 K = skew(phi);
    if (a < 1e-6) return Mat3::Identity() - 0.5 * K + K * K / 6.0;
    return Mat3::Identity() - (1.0 - std::cos(a)) / (a * a) * K + (a - std::sin(a)) / (a * a * a) * K * K;
}

/// q (x) Exp(phi), renormalised.
inline Quat quat_boxplus(const Quat& q, const Vec3& phi) { return (q * quat_exp(phi)).normalized(); }

/// Log(q_a^-1 (x) q_b): the local rotation vector taking a to b.
inline Vec3 quat_boxminus(const Quat& q_b, const Quat& q_a) { return quat_log(q_a.conjugate() * q_b); }

/// Quaternion from ZYX (yaw-pitch-roll) Euler angles.
inline Quat quat_from_euler(double roll, double pitch, double yaw) {
    return Quat(Eigen::AngleAxisd(yaw, Vec3::UnitZ()) * Eigen::AngleAxisd(pitch, Vec3::UnitY()) *
                Eigen::AngleAxisd(roll, Vec3::UnitX()));
}

/// ZYX Euler angles [roll, pitch, yaw] of q.
inline Vec3 euler_from_quat(const Quat& q) {
    const Mat3 R = q.toRotationMatrix();
    const double pitch = std::asin(std::clamp(-R(2, 0), -1.0, 1.0));
    const double roll = std::atan2(R(2, 1), R(2, 2));
    const double yaw = std::atan2(R(1, 0), R(0, 0));
    return Vec3(roll, pitch, yaw);
}

}  // namespace kf
