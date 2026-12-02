// SPDX-License-Identifier: MIT
// Chapter 1 executable: writes CSVs into <out_dir>/ch01 (default: results/ch01).
#include <cstdio>
#include <string>

#include "01_linear_kf_1d/ch01.hpp"
#include "kf/csv.hpp"

int main(int argc, char** argv) {
    const std::string out = std::string(argc > 1 ? argv[1] : "results") + "/ch01/";
    const ch01::Config cfg;
    constexpr int kRuns = 50;
    constexpr std::uint64_t kSeed = 1001;

    // 1) One representative run, filtered with three different Q tunings.
    const double show[3] = {0.01, 1.0, 100.0};
    kf::Rng rng(kSeed);
    const auto sc = ch01::simulate(cfg, rng);
    ch01::Track tr[3];
    for (int j = 0; j < 3; ++j) tr[j] = ch01::run_filter(cfg, sc, show[j]);
    kf::CsvWriter run(out + "run.csv", {"t", "p_true", "v_true", "z",
                                        "p_lo", "v_lo", "sp_lo", "p_ok", "v_ok", "sp_ok",
                                        "p_hi", "v_hi", "sp_hi"});
    for (std::size_t k = 1; k < sc.t.size(); ++k) {
        std::vector<double> row{sc.t[k], sc.x[k](0), sc.x[k](1), sc.z[k]};
        for (auto& t : tr) {
            row.push_back(t.x[k](0));
            row.push_back(t.x[k](1));
            row.push_back(std::sqrt(t.P[k](0, 0)));
        }
        run.row(row);
    }

    // 2) Monte Carlo consistency of the correctly tuned filter.
    const auto mc = ch01::monte_carlo(cfg, 1.0, kRuns, kSeed);
    const auto bn = kf::average_chi2_bounds(2, kRuns), bz = kf::average_chi2_bounds(1, kRuns);
    kf::CsvWriter cons(out + "consistency.csv",
                       {"t", "anees", "nees_lo", "nees_hi", "anis", "nis_lo", "nis_hi"});
    for (int k = 1; k <= cfg.steps; ++k)
        cons.row({k * cfg.dt, mc.nees.mean(k), bn.lo, bn.hi, mc.nis.mean(k), bz.lo, bz.hi});

    // 3) Tuning sweep: Q scaled from 1e-3 to 1e3 of the true value.
    kf::CsvWriter tune(out + "tuning.csv", {"q_scale", "rmse_p", "rmse_v", "anees", "anis",
                                            "nees_lo", "nees_hi", "nis_lo", "nis_hi"});
    std::printf("Chapter 1 - linear KF, 1D constant velocity (%d MC runs)\n", kRuns);
    std::printf("  %-8s %8s %8s %8s %8s\n", "Q scale", "RMSE p", "RMSE v", "ANEES", "ANIS");
    for (double s : {1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3}) {
        const auto r = (s == 1.0) ? mc : ch01::monte_carlo(cfg, s, kRuns, kSeed);
        tune.row({s, r.rmse_p, r.rmse_v, r.nees_sum.mean, r.nis_sum.mean, bn.lo, bn.hi, bz.lo, bz.hi});
        std::printf("  %-8g %8.3f %8.3f %8.2f %8.2f\n", s, r.rmse_p, r.rmse_v, r.nees_sum.mean, r.nis_sum.mean);
    }
    std::printf("  95%% bounds: ANEES [%.2f, %.2f], ANIS [%.2f, %.2f]\n", bn.lo, bn.hi, bz.lo, bz.hi);
    std::printf("  tuned filter: %.0f%% of steps with ANEES inside bounds, %.0f%% for ANIS\n",
                100 * mc.nees_sum.frac_inside, 100 * mc.nis_sum.frac_inside);
    return 0;
}
