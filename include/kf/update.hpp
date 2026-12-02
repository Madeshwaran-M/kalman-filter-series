// SPDX-License-Identifier: MIT
// The Kalman measurement update, shared by the linear KF, the EKF and the ESKF.
#pragma once

#include <Eigen/Dense>

namespace kf {

template <int NZ>
struct UpdateResult {
    Eigen::Matrix<double, NZ, 1> innovation;   ///< y = z - h(x^-)
    Eigen::Matrix<double, NZ, NZ> S;           ///< innovation covariance H P H^T + R
    double nis = 0.0;                          ///< y^T S^-1 y  ~ chi^2(NZ) if consistent
};

/// Round-off slowly breaks the symmetry of P, and an asymmetric P can end up
/// with negative eigenvalues and a diverging filter.
template <class M>
inline void symmetrize(M& P) {
    P = 0.5 * (P + P.transpose()).eval();
}

/// Kalman update given a pre-computed innovation `y` (so callers can wrap angles).
///
///   S = H P H^T + R
///   K = P H^T S^-1
///   x <- x + K y
///   P <- (I - K H) P (I - K H)^T + K R K^T      (Joseph form)
///
/// The Joseph form costs a few more flops than P - K S K^T but stays symmetric
/// positive semi-definite even with a sub-optimal gain or round-off.
template <int NX, int NZ>
inline UpdateResult<NZ> kalman_update(Eigen::Matrix<double, NX, 1>& x,
                                      Eigen::Matrix<double, NX, NX>& P,
                                      const Eigen::Matrix<double, NZ, 1>& y,
                                      const Eigen::Matrix<double, NZ, NX>& H,
                                      const Eigen::Matrix<double, NZ, NZ>& R) {
    using Mx = Eigen::Matrix<double, NX, NX>;
    UpdateResult<NZ> out;
    out.innovation = y;
    out.S = H * P * H.transpose() + R;
    symmetrize(out.S);
    const Eigen::LDLT<Eigen::Matrix<double, NZ, NZ>> S_ldlt(out.S);
    // K = P H^T S^-1  computed as (S^-1 H P)^T since S and P are symmetric.
    const Eigen::Matrix<double, NX, NZ> K = S_ldlt.solve(H * P).transpose();
    x += K * y;
    const Mx IKH = Mx::Identity() - K * H;
    P = IKH * P * IKH.transpose() + K * R * K.transpose();
    symmetrize(P);
    out.nis = y.dot(S_ldlt.solve(y));
    return out;
}

/// Same update but returns the error-state correction instead of adding it to x.
/// Used by the error-state filter, whose error mean is reset to zero after injection.
template <int NX, int NZ>
inline UpdateResult<NZ> kalman_update_error(Eigen::Matrix<double, NX, 1>& dx,
                                            Eigen::Matrix<double, NX, NX>& P,
                                            const Eigen::Matrix<double, NZ, 1>& y,
                                            const Eigen::Matrix<double, NZ, NX>& H,
                                            const Eigen::Matrix<double, NZ, NZ>& R) {
    dx.setZero();
    return kalman_update<NX, NZ>(dx, P, y, H, R);
}

}  // namespace kf
