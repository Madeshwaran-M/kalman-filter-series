// Structural properties of the filters, independent of any particular chapter.
#include "02_kf_2d_const_accel/ch02.hpp"
#include "03_ekf_range_bearing/ch03.hpp"
#include "05_ukf_pendulum/ch05.hpp"
#include "06_eskf_imu_gps/ch06.hpp"
#include "check.hpp"
#include "kf/ekf.hpp"
#include "kf/linear_kf.hpp"
#include "kf/ukf.hpp"

TEST_CASE("KF on a static state equals weighted least squares") {
    // x constant, z_k = H_k x + v_k. The KF posterior must equal the batch WLS
    // solution (P0^-1 + sum H^T R^-1 H)^-1 (P0^-1 x0 + sum H^T R^-1 z).
    kf::Rng rng(21);
    const Eigen::Vector2d x_true(1.5, -0.7), x0(0, 0);
    const Eigen::Matrix2d P0 = 10.0 * Eigen::Matrix2d::Identity();
    kf::LinearKF<2> kf(x0, P0);
    Eigen::Matrix2d info = P0.inverse();
    Eigen::Vector2d rhs = P0.inverse() * x0;
    const Eigen::Matrix<double, 1, 1> R = Eigen::Matrix<double, 1, 1>::Constant(0.25);
    for (int k = 0; k < 40; ++k) {
        const Eigen::Matrix<double, 1, 2> H(std::cos(0.3 * k), std::sin(0.3 * k));
        const Eigen::Matrix<double, 1, 1> z = H * x_true + Eigen::Matrix<double, 1, 1>(0.5 * rng.normal());
        kf.predict(Eigen::Matrix2d::Identity(), Eigen::Matrix2d::Zero());
        kf.update<1>(z, H, R);
        info += H.transpose() * R.inverse() * H;
        rhs += H.transpose() * R.inverse() * z;
    }
    const Eigen::Vector2d x_wls = info.ldlt().solve(rhs);
    CHECK((kf.x() - x_wls).norm() < 1e-10);
    CHECK((kf.P() - info.inverse()).norm() < 1e-12);
}

TEST_CASE("KF covariance stays symmetric PSD and converges to the DARE solution") {
    const ch02::Config c;
    kf::Rng rng(22);
    const auto s = ch02::simulate(c, rng);
    const auto tr = ch02::run_kf(c, s);
    bool all_psd = true;
    for (const auto& P : tr.P) all_psd = all_psd && kf::is_symmetric_psd(P);
    CHECK(all_psd);
    const auto ss = ch02::solve_dare(ch02::model_F(c.dt), ch02::model_Q(c.dt, c.q), ch02::model_H(), ch02::model_R(c));
    CHECK((tr.P.back() - ss.P_upd).cwiseAbs().maxCoeff() < 1e-6 * ss.P_upd.cwiseAbs().maxCoeff());
    CHECK((tr.K.back() - ss.K).cwiseAbs().maxCoeff() < 1e-8);
}

TEST_CASE("EKF and UKF reduce to the KF on a linear model") {
    const ch02::Config c;
    const auto F = ch02::model_F(c.dt);
    const auto Q = ch02::model_Q(c.dt, c.q);
    const auto H = ch02::model_H();
    const auto R = ch02::model_R(c);
    kf::Rng rng(23);
    const auto s = ch02::simulate(c, rng);
    kf::LinearKF<6> lkf(c.x0_mean, ch02::prior_P(c));
    kf::EKF<6> ekf(c.x0_mean, ch02::prior_P(c));
    kf::UKF<6> ukf(c.x0_mean, ch02::prior_P(c), kf::UkfParams{1.0, 2.0, 0.0});
    for (int k = 1; k <= 100; ++k) {
        lkf.predict(F, Q);
        ekf.predict_fn([&](const ch02::Vec6& x) { return ch02::Vec6(F * x); }, [&](const ch02::Vec6&) { return F; }, Q);
        ukf.predict([&](const ch02::Vec6& x) { return ch02::Vec6(F * x); }, Q);
        lkf.update<2>(s.z[k], H, R);
        ekf.update<2>(ch02::Vec2(s.z[k] - H * ekf.x()), H, R);
        ukf.update<2>(s.z[k], [&](const ch02::Vec6& x) { return ch02::Vec2(H * x); }, R);
    }
    CHECK((lkf.x() - ekf.x()).norm() < 1e-9);
    CHECK((lkf.P() - ekf.P()).norm() < 1e-9);
    CHECK((lkf.x() - ukf.x()).norm() < 1e-6);
    CHECK((lkf.P() - ukf.P()).norm() < 1e-6 * lkf.P().norm());
}

TEST_CASE("UKF weights sum to one; unscented transform exact for a linear map") {
    kf::UKF<3> u(kf::UkfParams{0.5, 2.0, 0.0});
    CHECK(std::abs(u.Wm().sum() - 1.0) < 1e-12);
    const Eigen::Vector3d m(1, 2, 3);
    Eigen::Matrix3d C;
    C << 2, 0.3, 0.1, 0.3, 1, -0.2, 0.1, -0.2, 0.5;
    Eigen::Matrix<double, 2, 3> A;
    A << 1, -1, 2, 0.5, 0, 3;
    const auto [ym, yc] = kf::unscented_transform<3, 2>(m, C, [&](const Eigen::Vector3d& x) { return Eigen::Vector2d(A * x); },
                                                        kf::UkfParams{0.5, 2.0, 0.0});
    CHECK((ym - A * m).norm() < 1e-12);
    CHECK((yc - A * C * A.transpose()).norm() < 1e-10);
}

TEST_CASE("UT captures the mean shift of sin(theta) that linearisation misses") {
    const auto r = ch05::ut_demo(1.2, 0.5);
    CHECK(std::abs(r.mean_ut - r.mean_true) < 0.25 * std::abs(r.mean_lin - r.mean_true));
}

TEST_CASE("EKF covariance stays symmetric PSD (range-bearing)") {
    const ch03::Config c;
    kf::Rng rng(24);
    const auto s = ch03::simulate(c, rng);
    const auto tr = ch03::run_ekf(c, s);
    bool ok = true;
    for (const auto& P : tr.P) ok = ok && kf::is_symmetric_psd(P);
    CHECK(ok);
}

TEST_CASE("UKF covariance stays symmetric PSD (pendulum, harsh)") {
    const auto c = ch04::harsh_config();
    kf::Rng rng(25);
    const auto s = ch04::simulate(c, rng);
    const auto tr = ch05::run_ukf(c, s);
    bool ok = true;
    for (const auto& P : tr.P) ok = ok && kf::is_symmetric_psd(P);
    CHECK(ok);
}

TEST_CASE("ESKF covariance stays symmetric PSD and quaternion stays unit") {
    ch06::Config c;
    c.duration = 30.0;
    kf::Rng rng(26);
    const auto L = ch06::run(c, rng, 20);
    bool psd = true, unit = true;
    for (std::size_t k = 0; k < L.P.size(); ++k) {
        psd = psd && kf::is_symmetric_psd(L.P[k], 1e-12);
        unit = unit && std::abs(L.est[k].q.norm() - 1.0) < 1e-12;
    }
    CHECK(psd);
    CHECK(unit);
}

TEST_CASE("Joseph-form update keeps PSD even with a near-singular S") {
    Eigen::Vector2d x(0, 0);
    Eigen::Matrix2d P;
    P << 1e6, 0, 0, 1e-6;
    const Eigen::Matrix<double, 1, 2> H(1.0, 0.0);
    const Eigen::Matrix<double, 1, 1> R = Eigen::Matrix<double, 1, 1>::Constant(1e-9);
    for (int i = 0; i < 100; ++i) kf::kalman_update<2, 1>(x, P, Eigen::Matrix<double, 1, 1>(0.1), H, R);
    CHECK(kf::is_symmetric_psd(P, 1e-15));
}

CHECK_MAIN
