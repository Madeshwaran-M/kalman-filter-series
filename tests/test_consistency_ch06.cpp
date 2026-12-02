// Chapter 6: ESKF IMU + GPS.
#include "06_eskf_imu_gps/ch06.hpp"
#include "consistency_common.hpp"

TEST_CASE("ch06 ESKF is consistent and accurate (20 MC runs, 120 s each)") {
    const auto r = ch06::monte_carlo(ch06::Config{}, 20, 96006, 20);
    // 15-dof NEES: per-step averages are strongly correlated in time (slow bias
    // states), so the per-step inside-fraction is noisier than for small filters.
    check_consistent("NEES (15)", r.nees_sum, 0.70);
    check_consistent("NEES position", r.nees_pos_sum, 0.75);
    check_consistent("NEES attitude", r.nees_att_sum, 0.75);
    check_consistent("NIS (6)", r.nis_sum);
    check_below("RMSE position [m]", r.rmse_pos, 0.7);
    check_below("RMSE velocity [m/s]", r.rmse_vel, 0.2);
    check_below("RMSE attitude [deg]", r.rmse_att_deg, 4.0);
    check_below("RMSE position in GPS outage [m]", r.rmse_pos_outage, 2.5);
    check_below("RMSE accel bias, last third [m/s^2]", r.rmse_ba, 0.02);
    check_below("RMSE gyro bias, last third [deg/s]", r.rmse_bg_dps, 0.05);
}

CHECK_MAIN
