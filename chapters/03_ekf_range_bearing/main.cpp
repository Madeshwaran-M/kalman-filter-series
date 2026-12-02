// SPDX-License-Identifier: MIT
// Chapter 3 executable: writes CSVs into <out_dir>/ch03 (default: results/ch03).
#include <cstdio>
#include <string>

#include "03_ekf_range_bearing/ch03.hpp"
#include "kf/csv.hpp"

int main(int argc, char** argv) {
    const std::string out = std::string(argc > 1 ? argv[1] : "results") + "/ch03/";
    const ch03::Config cfg;
    constexpr int kRuns = 50;
    constexpr std::uint64_t kSeed = 3003;

    {
        kf::CsvWriter lm(out + "landmarks.csv", {"x", "y"});
        for (const auto& l : cfg.landmarks) lm.row({l(0), l(1)});
    }

    kf::Rng rng(kSeed);
    const auto sc = ch03::simulate(cfg, rng);
    const auto tr = ch03::run_ekf(cfg, sc);
    const auto dr = ch03::run_ekf(cfg, sc, false);
    kf::CsvWriter run(out + "run.csv", {"t", "x", "y", "th", "ex", "ey", "eth", "Pxx", "Pxy", "Pyy", "Ptt",
                                        "drx", "dry", "n_obs"});
    for (int k = 1; k <= cfg.steps; ++k) {
        const auto& P = tr.P[k];
        run.row({k * cfg.dt, sc.x[k](0), sc.x[k](1), sc.x[k](2), tr.x[k](0), tr.x[k](1), tr.x[k](2), P(0, 0),
                 P(0, 1), P(1, 1), P(2, 2), dr.x[k](0), dr.x[k](1), static_cast<double>(sc.obs[k].size())});
    }

    const auto mc = ch03::monte_carlo(cfg, kRuns, kSeed);
    const auto bn = kf::average_chi2_bounds(3, kRuns);
    kf::CsvWriter cons(out + "consistency.csv", {"t", "anees", "nees_lo", "nees_hi", "anis", "nis_lo", "nis_hi"});
    for (int k = 1; k <= cfg.steps; ++k) {
        const int c = mc.nis.count(k);
        const auto bz = c ? kf::average_chi2_bounds(2, c) : kf::ChiBounds{NAN, NAN};
        cons.row({k * cfg.dt, mc.nees.mean(k), bn.lo, bn.hi, mc.nis.mean(k), bz.lo, bz.hi});
    }

    std::printf("Chapter 3 - EKF range-bearing localisation (%d MC runs)\n", kRuns);
    std::printf("  RMSE position %.3f m (dead reckoning %.3f m), heading %.3f deg\n", mc.rmse_pos, mc.rmse_pos_dr,
                mc.rmse_heading_deg);
    std::printf("  ANEES %.2f in [%.2f, %.2f] (%.0f%% of steps inside), ANIS %.2f in [%.2f, %.2f] (%.0f%%)\n",
                mc.nees_sum.mean, mc.nees_sum.lo, mc.nees_sum.hi, 100 * mc.nees_sum.frac_inside, mc.nis_sum.mean,
                mc.nis_sum.lo, mc.nis_sum.hi, 100 * mc.nis_sum.frac_inside);
    return 0;
}
