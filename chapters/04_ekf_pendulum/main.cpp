// SPDX-License-Identifier: MIT
// Chapter 4 executable: writes CSVs into <out_dir>/ch04 (default: results/ch04).
#include <cstdio>
#include <string>

#include "04_ekf_pendulum/ch04.hpp"
#include "kf/csv.hpp"

int main(int argc, char** argv) {
    const std::string out = std::string(argc > 1 ? argv[1] : "results") + "/ch04/";
    const ch04::Config cfg;
    constexpr int kRuns = 50;
    constexpr std::uint64_t kSeed = 4004;

    kf::Rng rng(kSeed);
    const auto sc = ch04::simulate(cfg, rng);
    const auto tr = ch04::run_ekf(cfg, sc);
    kf::CsvWriter run(out + "run.csv", {"t", "th", "om", "z", "eth", "eom", "sth", "som"});
    for (int k = 1; k <= cfg.steps; ++k)
        run.row({k * cfg.dt, sc.x[k](0), sc.x[k](1), sc.z[k], tr.x[k](0), tr.x[k](1), std::sqrt(tr.P[k](0, 0)),
                 std::sqrt(tr.P[k](1, 1))});

    const auto mc = ch04::monte_carlo(cfg, kRuns, kSeed);
    const auto bn = kf::average_chi2_bounds(2, kRuns), bz = kf::average_chi2_bounds(1, kRuns);
    kf::CsvWriter cons(out + "consistency.csv", {"t", "anees", "nees_lo", "nees_hi", "anis", "nis_lo", "nis_hi"});
    for (int k = 1; k <= cfg.steps; ++k)
        cons.row({k * cfg.dt, mc.nees.mean(k), bn.lo, bn.hi, mc.nis.count(k) ? mc.nis.mean(k) : NAN, bz.lo, bz.hi});

    std::printf("Chapter 4 - EKF pendulum (%d MC runs)\n", kRuns);
    std::printf("  RMSE theta %.4f rad (%.2f deg), omega %.4f rad/s\n", mc.rmse_theta,
                mc.rmse_theta * 180.0 / kf::kPi, mc.rmse_omega);
    std::printf("  ANEES %.2f in [%.2f, %.2f] (%.0f%% of steps inside), ANIS %.2f in [%.2f, %.2f] (%.0f%%)\n",
                mc.nees_sum.mean, bn.lo, bn.hi, 100 * mc.nees_sum.frac_inside, mc.nis_sum.mean, bz.lo, bz.hi,
                100 * mc.nis_sum.frac_inside);
    return 0;
}
