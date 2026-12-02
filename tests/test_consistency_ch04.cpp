// Chapter 4: EKF on the nonlinear pendulum.
#include "04_ekf_pendulum/ch04.hpp"
#include "consistency_common.hpp"

TEST_CASE("ch04 EKF is consistent and accurate (30 MC runs)") {
    const auto r = ch04::monte_carlo(ch04::Config{}, 30, 94004);
    check_consistent("NEES", r.nees_sum);
    check_consistent("NIS", r.nis_sum);
    check_below("RMSE theta [rad]", r.rmse_theta, 0.03);
    check_below("RMSE omega [rad/s]", r.rmse_omega, 0.08);
    CHECK(r.diverged == 0);
}

CHECK_MAIN
