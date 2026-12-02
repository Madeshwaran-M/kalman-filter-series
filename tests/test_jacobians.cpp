// Every analytic Jacobian in the series against central finite differences.
#include "02_kf_2d_const_accel/ch02.hpp"
#include "03_ekf_range_bearing/ch03.hpp"
#include "04_ekf_pendulum/ch04.hpp"
#include "06_eskf_imu_gps/ch06.hpp"
#include "check.hpp"
#include "kf/jacobian.hpp"

TEST_CASE("jacobian checker detects a wrong Jacobian") {
    const auto f = [](const Eigen::Vector2d& x) { return Eigen::Vector2d(std::sin(x(0)) * x(1), x(0) * x(0)); };
    const Eigen::Vector2d x(0.7, -1.3);
    Eigen::Matrix2d J;
    J << std::cos(x(0)) * x(1), std::sin(x(0)), 2 * x(0), 0.0;
    CHECK(kf::check_jacobian<2, 2>(f, x, J).ok(1e-8));
    J(1, 0) += 1e-3;
    CHECK(!kf::check_jacobian<2, 2>(f, x, J).ok(1e-6));
}

TEST_CASE("ch02 constant-acceleration model is linear: F is its own Jacobian") {
    const auto F = ch02::model_F(0.1);
    const auto f = [&](const ch02::Vec6& x) { return ch02::Vec6(F * x); };
    const ch02::Vec6 x = (ch02::Vec6() << 1, 2, 3, 4, 5, 6).finished();
    CHECK(kf::check_jacobian<6, 6>(f, x, F).ok(1e-9));
}

TEST_CASE("ch03 unicycle motion Jacobians F = df/dx and G = df/du") {
    kf::Rng rng(11);
    for (int i = 0; i < 50; ++i) {
        const ch03::Vec3 x(rng.normal(0, 10), rng.normal(0, 10), rng.normal(0, 1.5));
        const ch03::Vec2 u(rng.normal(1, 0.5), rng.normal(0, 0.3));
        const double dt = 0.1;
        const auto fx = [&](const ch03::Vec3& xx) { return ch03::motion(xx, u, dt); };
        const auto fu = [&](const ch03::Vec2& uu) { return ch03::motion(x, uu, dt); };
        CHECK(kf::check_jacobian<3, 3>(fx, x, ch03::motion_jacobian_x(x, u, dt)).ok(1e-7));
        CHECK(kf::check_jacobian<3, 2>(fu, u, ch03::motion_jacobian_u(x, dt)).ok(1e-7));
    }
}

TEST_CASE("ch03 range-bearing measurement Jacobian H = dh/dx") {
    kf::Rng rng(12);
    for (int i = 0; i < 100; ++i) {
        const ch03::Vec3 x(rng.normal(0, 10), rng.normal(0, 10), rng.normal(0, 1.5));
        const ch03::Vec2 lm(rng.normal(0, 10), rng.normal(0, 10));
        if ((lm - x.head<2>()).norm() < 0.5) continue;
        // keep the bearing away from the +/-pi wrap so finite differences are smooth
        if (std::abs(ch03::measure(x, lm)(1)) > 3.0) continue;
        const auto h = [&](const ch03::Vec3& xx) { return ch03::measure(xx, lm); };
        const auto c = kf::check_jacobian<2, 3>(h, x, ch03::measure_jacobian(x, lm));
        CHECK_MSG(c.ok(1e-6), std::to_string(c.max_rel_error));
    }
}

TEST_CASE("ch04 RK4 state-transition matrix (variational equations)") {
    const ch04::Params p;
    for (double th : {-2.5, -1.0, 0.0, 0.4, 1.2, 3.0})
        for (double om : {-3.0, 0.0, 2.0})
            for (double dt : {0.01, 0.1}) {
                const ch04::Vec2 x(th, om);
                const auto f = [&](const ch04::Vec2& xx) { return ch04::step(xx, dt, p); };
                const auto c = kf::check_jacobian<2, 2>(f, x, ch04::step_jacobian(x, dt, p));
                CHECK_MSG(c.ok(1e-8), std::to_string(c.max_rel_error));
            }
}

TEST_CASE("ch04 measurement Jacobian") {
    const ch04::Params p;
    for (double th : {-1.5, 0.0, 0.7, 2.0}) {
        const ch04::Vec2 x(th, 0.3);
        const auto h = [&](const ch04::Vec2& xx) { return ch04::measure(xx, p); };
        CHECK(kf::check_jacobian<1, 2>(h, x, ch04::measure_jacobian(x, p)).ok(1e-9));
    }
}

TEST_CASE("ch06 ESKF error-state transition F matches the true error propagation") {
    using namespace ch06;
    kf::Rng rng(13);
    for (int i = 0; i < 20; ++i) {
        Nominal x;
        x.p = 10.0 * rng.standard_normal<3>();
        x.v = 3.0 * rng.standard_normal<3>();
        x.q = kf::quat_exp(2.0 * rng.standard_normal<3>());
        x.ba = 0.1 * rng.standard_normal<3>();
        x.bg = 0.01 * rng.standard_normal<3>();
        const Vec3 a_m = Vec3(0, 0, 9.81) + 2.0 * rng.standard_normal<3>();
        const Vec3 w_m = 0.5 * rng.standard_normal<3>();
        for (double dt : {0.005, 0.1}) {
            const Nominal x1 = propagate_nominal(x, a_m, w_m, dt);
            // Error after one step as a function of the error before it.
            const auto g = [&](const Vec15& dx) {
                return Vec15(difference(propagate_nominal(inject(x, dx), a_m, w_m, dt), x1));
            };
            const auto c = kf::check_jacobian<15, 15>(g, Vec15::Zero().eval(), error_transition(x, a_m, w_m, dt), 1e-6);
            CHECK_MSG(c.ok(1e-6), "dt=" + std::to_string(dt) + " err=" + std::to_string(c.max_rel_error));
        }
    }
}

TEST_CASE("ch06 reset Jacobian G matches the true error re-parameterisation to 1st order") {
    using namespace ch06;
    kf::Rng rng(14);
    for (int i = 0; i < 20; ++i) {
        Nominal x;
        x.q = kf::quat_exp(rng.standard_normal<3>());
        Vec15 dx_hat = Vec15::Zero();
        dx_hat.segment<3>(kTh) = 0.01 * rng.standard_normal<3>();  // small correction
        const Nominal xn = inject(x, dx_hat);
        // error w.r.t. the new nominal as a function of the error w.r.t. the old one
        const auto g = [&](const Vec15& dx) { return Vec15(difference(inject(x, dx), xn)); };
        const Mat15 J = kf::numerical_jacobian<15, 15>(g, dx_hat);
        // G is the first-order approximation of J; the residual is O(|dtheta_hat|^2).
        const double th2 = dx_hat.segment<3>(kTh).squaredNorm();
        CHECK((J - reset_jacobian(dx_hat)).cwiseAbs().maxCoeff() < 0.5 * th2 + 1e-8);
        // and much closer than ignoring the reset (G = I)
        CHECK((J - reset_jacobian(dx_hat)).norm() < 0.1 * (J - Mat15::Identity()).norm());
    }
}

TEST_CASE("ch02 DARE solution satisfies the Riccati equation") {
    const ch02::Config c;
    const auto F = ch02::model_F(c.dt);
    const auto Q = ch02::model_Q(c.dt, c.q);
    const auto H = ch02::model_H();
    const auto R = ch02::model_R(c);
    const auto ss = ch02::solve_dare(F, Q, H, R);
    const ch02::Mat6 P = ss.P_pred;
    const ch02::Mat6 rhs = F * (P - P * H.transpose() * (H * P * H.transpose() + R).inverse() * H * P) * F.transpose() + Q;
    CHECK((rhs - P).cwiseAbs().maxCoeff() < 1e-8 * P.cwiseAbs().maxCoeff());
    CHECK(ss.spectral_radius < 1.0);
}

CHECK_MAIN
