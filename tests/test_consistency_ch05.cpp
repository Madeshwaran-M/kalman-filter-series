// Chapter 5: UKF vs EKF on the pendulum.
#include "05_ukf_pendulum/ch05.hpp"
#include "consistency_common.hpp"

TEST_CASE("ch05 UKF is consistent in the nominal scenario (30 MC runs)") {
    const auto r = ch05::monte_carlo_ukf(ch04::Config{}, 30, 95005);
    check_consistent("NEES", r.nees_sum);
    check_consistent("NIS", r.nis_sum);
    check_below("RMSE theta [rad]", r.rmse_theta, 0.03);
}

TEST_CASE("ch05 UKF stays consistent in the harsh scenario where the EKF does not (50 MC runs)") {
    const auto c = ch04::harsh_config();
    const auto u = ch05::monte_carlo_ukf(c, 50, 95005);
    const auto e = ch04::monte_carlo(c, 50, 95005);
    // The harsh posterior is visibly non-Gaussian (sin(theta) folds the wide prior),
    // so even the UKF is only approximately consistent: we require its time-averaged
    // ANEES inside the 95 % band but accept a looser per-step fraction.
    check_consistent("UKF NEES (harsh)", u.nees_sum, 0.70);
    check_consistent("UKF NIS (harsh)", u.nis_sum, 0.70);
    // ...while the EKF's time-averaged ANEES is well above the band.
    CHECK(e.nees_sum.mean > e.nees_sum.hi);
    std::printf("    EKF ANEES (harsh) = %.2f, UKF = %.2f\n", e.nees_sum.mean, u.nees_sum.mean);
    CHECK(e.nees_sum.mean > u.nees_sum.mean);
    CHECK(u.rmse_theta < e.rmse_theta);
    check_below("UKF RMSE theta [rad]", u.rmse_theta, 0.1);
}

CHECK_MAIN
