// Chapter 3: range-bearing EKF localisation.
#include "03_ekf_range_bearing/ch03.hpp"
#include "consistency_common.hpp"

TEST_CASE("ch03 EKF is consistent and accurate (30 MC runs)") {
    const auto r = ch03::monte_carlo(ch03::Config{}, 30, 93003);
    check_consistent("NEES", r.nees_sum);
    check_consistent("NIS", r.nis_sum);
    check_below("RMSE position [m]", r.rmse_pos, 0.2);
    check_below("RMSE heading [deg]", r.rmse_heading_deg, 2.0);
    // landmarks must help a lot compared with dead reckoning
    check_below("RMSE EKF / dead reckoning", r.rmse_pos / r.rmse_pos_dr, 0.2);
}

CHECK_MAIN
