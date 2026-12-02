// Chapter 2: 2D constant-acceleration KF and its steady-state counterpart.
#include "02_kf_2d_const_accel/ch02.hpp"
#include "consistency_common.hpp"

TEST_CASE("ch02 KF is consistent and accurate (30 MC runs)") {
    const auto r = ch02::monte_carlo(ch02::Config{}, 30, 92002);
    check_consistent("NEES", r.nees_sum);
    check_consistent("NIS", r.nis_sum);
    check_below("RMSE position [m]", r.rmse_pos_kf, 1.8);
    check_below("RMSE velocity [m/s]", r.rmse_vel_kf, 1.6);
}

TEST_CASE("ch02 steady-state gain: worse transient, same steady-state accuracy") {
    const auto r = ch02::monte_carlo(ch02::Config{}, 30, 92002);
    CHECK(r.rmse_pos_ss > r.rmse_pos_kf);                                   // transient penalty
    check_below("|late RMSE ss - kf| / kf", std::abs(r.rmse_pos_ss_late - r.rmse_pos_kf_late) / r.rmse_pos_kf_late, 0.03);
}

CHECK_MAIN
