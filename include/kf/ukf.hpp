// SPDX-License-Identifier: MIT
// Unscented Kalman filter (additive noise, scaled sigma points of van der Merwe).
//
// Instead of linearising f and h, the UKF pushes 2n+1 deterministically chosen
// sigma points through the nonlinear functions and fits a Gaussian to the
// results. Mean and covariance come out correct to second order (third order
// for Gaussian inputs), with no Jacobians.
#pragma once

#include <Eigen/Dense>
#include <array>
#include <functional>
#include <stdexcept>

#include "kf/update.hpp"

namespace kf {

struct UkfParams {
    double alpha = 1.0;  ///< spread of the sigma points around the mean (0 < alpha <= 1)
    double beta = 2.0;   ///< prior knowledge of the distribution (2 is optimal for Gaussians)
    double kappa = 0.0;  ///< secondary scaling; kappa = 3 - n is a classic choice
};

template <int NX>
class UKF {
public:
    static constexpr int kNumSigma = 2 * NX + 1;
    using Vx = Eigen::Matrix<double, NX, 1>;
    using Mx = Eigen::Matrix<double, NX, NX>;
    using Sigma = Eigen::Matrix<double, NX, kNumSigma>;

    explicit UKF(UkfParams p = {}) { set_params(p); }
    UKF(const Vx& x0, const Mx& P0, UkfParams p = {}) : x_(x0), P_(P0) { set_params(p); }

    void set_params(UkfParams p) {
        params_ = p;
        const double n = NX;
        lambda_ = p.alpha * p.alpha * (n + p.kappa) - n;
        Wm_.setConstant(0.5 / (n + lambda_));
        Wc_ = Wm_;
        Wm_(0) = lambda_ / (n + lambda_);
        Wc_(0) = Wm_(0) + (1.0 - p.alpha * p.alpha + p.beta);
    }

    /// Sigma points  X_0 = x,  X_i = x +/- (sqrt((n+lambda) P))_i.
    Sigma sigma_points() const { return sigma_points(x_, P_); }

    Sigma sigma_points(const Vx& x, const Mx& P) const {
        Eigen::LLT<Mx> llt((NX + lambda_) * P);
        if (llt.info() != Eigen::Success) throw std::runtime_error("UKF: covariance not positive definite");
        const Mx L = llt.matrixL();
        Sigma X;
        X.col(0) = x;
        for (int i = 0; i < NX; ++i) {
            X.col(1 + i) = x + L.col(i);
            X.col(1 + NX + i) = x - L.col(i);
        }
        return X;
    }

    /// Time update: propagate every sigma point through f and re-fit (x, P).
    template <class Model>
    void predict(Model&& f, const Mx& Q) {
        const Sigma X = sigma_points();
        Sigma Y;
        for (int i = 0; i < kNumSigma; ++i) Y.col(i) = f(Vx(X.col(i)));
        x_ = Y * Wm_;
        P_ = Q;
        for (int i = 0; i < kNumSigma; ++i) {
            const Vx d = Y.col(i) - x_;
            P_ += Wc_(i) * d * d.transpose();
        }
        symmetrize(P_);
    }

    /// Measurement update with z = h(x) + v. `residual(a, b)` computes a - b in
    /// measurement space (override it for angles).
    template <int NZ, class Meas>
    UpdateResult<NZ> update(const Eigen::Matrix<double, NZ, 1>& z, Meas&& h,
                            const Eigen::Matrix<double, NZ, NZ>& R) {
        return update<NZ>(z, h, R, [](const Eigen::Matrix<double, NZ, 1>& a,
                                      const Eigen::Matrix<double, NZ, 1>& b) { return Eigen::Matrix<double, NZ, 1>(a - b); });
    }

    template <int NZ, class Meas, class Residual>
    UpdateResult<NZ> update(const Eigen::Matrix<double, NZ, 1>& z, Meas&& h,
                            const Eigen::Matrix<double, NZ, NZ>& R, Residual&& residual) {
        using Vz = Eigen::Matrix<double, NZ, 1>;
        using Mz = Eigen::Matrix<double, NZ, NZ>;
        const Sigma X = sigma_points();
        Eigen::Matrix<double, NZ, kNumSigma> Z;
        for (int i = 0; i < kNumSigma; ++i) Z.col(i) = h(Vx(X.col(i)));
        const Vz z_hat = Z * Wm_;

        Mz S = R;
        Eigen::Matrix<double, NX, NZ> Pxz = Eigen::Matrix<double, NX, NZ>::Zero();
        for (int i = 0; i < kNumSigma; ++i) {
            const Vz dz = residual(Vz(Z.col(i)), z_hat);
            const Vx dx = X.col(i) - x_;
            S += Wc_(i) * dz * dz.transpose();
            Pxz += Wc_(i) * dx * dz.transpose();
        }
        symmetrize(S);
        const Eigen::LDLT<Mz> S_ldlt(S);
        const Eigen::Matrix<double, NX, NZ> K = S_ldlt.solve(Pxz.transpose()).transpose();
        const Vz y = residual(z, z_hat);
        x_ += K * y;
        P_ -= K * S * K.transpose();
        symmetrize(P_);

        UpdateResult<NZ> out;
        out.innovation = y;
        out.S = S;
        out.nis = y.dot(S_ldlt.solve(y));
        return out;
    }

    const Vx& x() const { return x_; }
    const Mx& P() const { return P_; }
    Vx& x() { return x_; }
    Mx& P() { return P_; }
    const Eigen::Matrix<double, kNumSigma, 1>& Wm() const { return Wm_; }
    const Eigen::Matrix<double, kNumSigma, 1>& Wc() const { return Wc_; }
    double lambda() const { return lambda_; }

private:
    Vx x_ = Vx::Zero();
    Mx P_ = Mx::Identity();
    UkfParams params_;
    double lambda_ = 0.0;
    Eigen::Matrix<double, kNumSigma, 1> Wm_, Wc_;
};

/// Stand-alone unscented transform of N(mean, cov) through g: returns (mean, cov).
template <int NX, int NY, class G>
std::pair<Eigen::Matrix<double, NY, 1>, Eigen::Matrix<double, NY, NY>> unscented_transform(
    const Eigen::Matrix<double, NX, 1>& mean, const Eigen::Matrix<double, NX, NX>& cov, G&& g,
    UkfParams p = {}) {
    UKF<NX> ukf(mean, cov, p);
    const auto X = ukf.sigma_points();
    Eigen::Matrix<double, NY, 1> m = Eigen::Matrix<double, NY, 1>::Zero();
    Eigen::Matrix<double, NY, 2 * NX + 1> Y;
    for (int i = 0; i < 2 * NX + 1; ++i) Y.col(i) = g(Eigen::Matrix<double, NX, 1>(X.col(i)));
    m = Y * ukf.Wm();
    Eigen::Matrix<double, NY, NY> C = Eigen::Matrix<double, NY, NY>::Zero();
    for (int i = 0; i < 2 * NX + 1; ++i) {
        const Eigen::Matrix<double, NY, 1> d = Y.col(i) - m;
        C += ukf.Wc()(i) * d * d.transpose();
    }
    return {m, C};
}

}  // namespace kf
