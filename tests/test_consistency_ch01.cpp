// Chapter 1: the correctly tuned KF is consistent; a badly under-tuned one is not.
#include "01_linear_kf_1d/ch01.hpp"
#include "consistency_common.hpp"

TEST_CASE("ch01 matched KF is consistent and accurate (30 MC runs)") {
    const ch01::Config c;
    const auto r = ch01::monte_carlo(c, 1.0, 30, 91001);
    check_consistent("NEES", r.nees_sum);
    check_consistent("NIS", r.nis_sum);
    check_below("RMSE position [m]", r.rmse_p, 0.5);
    check_below("RMSE velocity [m/s]", r.rmse_v, 0.8);
    // Filtering beats the raw sensor (sigma_z = 1 m) by a wide margin.
    check_below("RMSE position / sigma_z", r.rmse_p / c.sigma_z, 0.6);
}

TEST_CASE("ch01 Q 100x too small is detected as inconsistent") {
    const auto r = ch01::monte_carlo(ch01::Config{}, 0.01, 30, 91001);
    std::printf("    ANEES = %.2f (upper bound %.2f)\n", r.nees_sum.mean, r.nees_sum.hi);
    CHECK(r.nees_sum.mean > r.nees_sum.hi);
}

TEST_CASE("ch01 Q matched gives the lowest position RMSE in the sweep") {
    const auto ok = ch01::monte_carlo(ch01::Config{}, 1.0, 30, 91001);
    for (double s : {0.01, 0.1, 10.0, 100.0}) CHECK(ch01::monte_carlo(ch01::Config{}, s, 30, 91001).rmse_p > ok.rmse_p);
}

CHECK_MAIN
