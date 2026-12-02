// Chi-square machinery and NEES helpers.
#include "check.hpp"
#include "kf/rng.hpp"
#include "kf/stats.hpp"

TEST_CASE("chi2 quantiles match tables") {
    // Reference values from standard chi-square tables.
    CHECK_NEAR(kf::chi2_inv(0.95, 1), 3.841459, 1e-5);
    CHECK_NEAR(kf::chi2_inv(0.95, 2), 5.991465, 1e-5);
    CHECK_NEAR(kf::chi2_inv(0.975, 3), 9.348404, 1e-5);
    CHECK_NEAR(kf::chi2_inv(0.025, 3), 0.215795, 1e-5);
    CHECK_NEAR(kf::chi2_inv(0.975, 100), 129.5612, 1e-3);
    CHECK_NEAR(kf::chi2_inv(0.025, 100), 74.2219, 1e-3);
}

TEST_CASE("chi2 cdf and inverse are consistent") {
    for (double dof : {1.0, 2.0, 6.0, 15.0, 750.0})
        for (double p : {0.01, 0.025, 0.5, 0.975, 0.99}) CHECK_NEAR(kf::chi2_cdf(kf::chi2_inv(p, dof), dof), p, 1e-9);
}

TEST_CASE("average chi2 bounds for 50 runs of dof 2") {
    const auto b = kf::average_chi2_bounds(2, 50);
    CHECK_NEAR(b.lo, 74.2219 / 50, 1e-4);
    CHECK_NEAR(b.hi, 129.5612 / 50, 1e-4);
}

TEST_CASE("NEES of correctly distributed errors is chi2") {
    kf::Rng rng(7);
    Eigen::Matrix3d P;
    P << 4.0, 1.0, 0.5, 1.0, 2.0, 0.3, 0.5, 0.3, 1.0;
    double sum = 0.0;
    const int n = 20000;
    for (int i = 0; i < n; ++i) sum += kf::nees<3>(rng.mvn<3>(P), P);
    CHECK_NEAR(sum / n, 3.0, 0.06);
}

TEST_CASE("rng is reproducible and roughly standard normal") {
    kf::Rng a(42), b(42);
    double s = 0, s2 = 0;
    bool same = true;
    const int n = 100000;
    for (int i = 0; i < n; ++i) {
        const double x = a.normal();
        same = same && (x == b.normal());
        s += x, s2 += x * x;
    }
    CHECK(same);
    CHECK_NEAR(s / n, 0.0, 0.01);
    CHECK_NEAR(s2 / n, 1.0, 0.015);
}

TEST_CASE("wrap_angle") {
    CHECK_NEAR(kf::wrap_angle(3 * kf::kPi / 2), -kf::kPi / 2, 1e-12);
    CHECK_NEAR(kf::wrap_angle(-3 * kf::kPi / 2), kf::kPi / 2, 1e-12);
    CHECK_NEAR(kf::wrap_angle(0.3), 0.3, 1e-15);
    CHECK_NEAR(kf::wrap_angle(0.3 + 8 * kf::kPi), 0.3, 1e-12);
}

CHECK_MAIN
