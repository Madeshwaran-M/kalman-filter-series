// Quaternion / SO(3) utilities.
#include "06_eskf_imu_gps/ch06.hpp"
#include "check.hpp"
#include "kf/jacobian.hpp"
#include "kf/quaternion.hpp"

using kf::Mat3;
using kf::Quat;
using kf::Vec3;

TEST_CASE("skew and vee") {
    const Vec3 a(1, -2, 3), b(0.5, 4, -1);
    CHECK(((kf::skew(a) * b) - a.cross(b)).norm() < 1e-14);
    CHECK((kf::vee(kf::skew(a)) - a).norm() < 1e-15);
    CHECK((kf::skew(a) + kf::skew(a).transpose()).norm() < 1e-15);
}

TEST_CASE("Exp/Log round trip, including small and near-pi angles") {
    kf::Rng rng(1);
    for (int i = 0; i < 1000; ++i) {
        Vec3 phi = rng.standard_normal<3>();
        const double scale = (i % 3 == 0) ? 1e-9 : (i % 3 == 1 ? 1.0 : 3.1 / std::max(1e-9, phi.norm()));
        phi *= scale;
        if (phi.norm() >= kf::kPi) phi *= 3.1 / phi.norm();
        const Vec3 back = kf::quat_log(kf::quat_exp(phi));
        CHECK((back - phi).norm() < 1e-9 * std::max(1.0, phi.norm()));
    }
}

TEST_CASE("quaternion Exp agrees with Rodrigues and with Eigen AngleAxis") {
    kf::Rng rng(2);
    for (int i = 0; i < 200; ++i) {
        const Vec3 phi = rng.standard_normal<3>();
        const Mat3 Rq = kf::quat_exp(phi).toRotationMatrix();
        CHECK((Rq - kf::so3_exp(phi)).norm() < 1e-12);
        const Mat3 Ra = Eigen::AngleAxisd(phi.norm(), phi.normalized()).toRotationMatrix();
        CHECK((Rq - Ra).norm() < 1e-12);
        CHECK(std::abs(kf::quat_exp(phi).norm() - 1.0) < 1e-14);
    }
}

TEST_CASE("right Jacobian: Exp(phi + d) ~= Exp(phi) Exp(Jr d)") {
    kf::Rng rng(3);
    for (int i = 0; i < 50; ++i) {
        const Vec3 phi = 1.5 * rng.standard_normal<3>();
        // Jr is the Jacobian of  d -> Log(Exp(phi)^-1 Exp(phi + d))  at d = 0.
        const auto f = [&](const Vec3& d) { return Vec3(kf::quat_boxminus(kf::quat_exp(phi + d), kf::quat_exp(phi))); };
        const auto chk = kf::check_jacobian<3, 3>(f, Vec3::Zero().eval(), kf::so3_right_jacobian(phi));
        CHECK_MSG(chk.ok(1e-7), std::to_string(chk.max_rel_error));
    }
}

TEST_CASE("boxplus / boxminus are inverse") {
    kf::Rng rng(4);
    for (int i = 0; i < 100; ++i) {
        const Quat q = kf::quat_exp(2.0 * rng.standard_normal<3>());
        const Vec3 d = 0.5 * rng.standard_normal<3>();
        CHECK((kf::quat_boxminus(kf::quat_boxplus(q, d), q) - d).norm() < 1e-12);
    }
}

TEST_CASE("Euler angle round trip") {
    for (double r : {-0.5, 0.0, 0.3})
        for (double p : {-1.2, 0.1, 0.9})
            for (double y : {-3.0, 0.0, 2.5}) {
                const Vec3 e = kf::euler_from_quat(kf::quat_from_euler(r, p, y));
                CHECK((e - Vec3(r, p, y)).norm() < 1e-12);
            }
}

TEST_CASE("figure-8 truth: body rate equals derivative of attitude") {
    // omega_b = Log(q(t)^-1 q(t+h)) / h; central version for O(h^2) accuracy.
    for (double t : {0.0, 3.7, 10.0, 21.3, 37.9, 55.5}) {
        const double h = 1e-5;
        const Vec3 w_fd = kf::quat_boxminus(ch06::figure8(t + h).q, ch06::figure8(t - h).q) / (2 * h);
        CHECK_MSG((w_fd - ch06::figure8(t).w_b).norm() < 1e-7, "t=" + std::to_string(t));
        const Vec3 v_fd = (ch06::figure8(t + h).p - ch06::figure8(t - h).p) / (2 * h);
        const Vec3 a_fd = (ch06::figure8(t + h).v - ch06::figure8(t - h).v) / (2 * h);
        CHECK((v_fd - ch06::figure8(t).v).norm() < 1e-7);
        CHECK((a_fd - ch06::figure8(t).a).norm() < 1e-7);
    }
}

CHECK_MAIN
