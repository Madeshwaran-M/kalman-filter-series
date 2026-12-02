// SPDX-License-Identifier: MIT
// Chapter 5 executable: writes CSVs into <out_dir>/ch05 (default: results/ch05).
#include <cstdio>
#include <string>

#include "05_ukf_pendulum/ch05.hpp"
#include "kf/csv.hpp"

int main(int argc, char** argv) {
    const std::string out = std::string(argc > 1 ? argv[1] : "results") + "/ch05/";
    constexpr int kRuns = 50;
    constexpr std::uint64_t kSeed = 5005;

    // Unscented transform vs linearisation for y = sin(theta), theta ~ N(1.2, sigma^2).
    {
        kf::CsvWriter ut(out + "ut_demo.csv",
                         {"sigma", "mean_true", "std_true", "mean_lin", "std_lin", "mean_ut", "std_ut"});
        for (int i = 0; i <= 50; ++i) {
            const auto r = ch05::ut_demo(1.2, 0.02 * i);
            ut.row({r.sigma, r.mean_true, r.std_true, r.mean_lin, r.std_lin, r.mean_ut, r.std_ut});
        }
    }

    kf::CsvWriter cmp(out + "compare.csv", {"scenario", "filter", "rmse_theta", "rmse_omega", "anees", "nees_lo",
                                            "nees_hi", "frac_inside", "anis", "diverged"});
    std::printf("Chapter 5 - UKF vs EKF, pendulum (%d MC runs)\n", kRuns);
    std::printf("  %-8s %-4s %10s %10s %8s %8s %6s\n", "scenario", "filt", "RMSE th", "RMSE om", "ANEES", "inside",
                "div");
    for (int sc = 0; sc < 2; ++sc) {
        const ch05::Config cfg = sc == 0 ? ch05::Config{} : ch04::harsh_config();
        const char* name = sc == 0 ? "nominal" : "harsh";
        const auto e = ch04::monte_carlo(cfg, kRuns, kSeed);
        const auto u = ch05::monte_carlo_ukf(cfg, kRuns, kSeed);
        const auto bn = kf::average_chi2_bounds(2, kRuns);
        for (int f = 0; f < 2; ++f) {
            const auto& r = f == 0 ? e : u;
            const char* fname = f == 0 ? "EKF" : "UKF";
            cmp.row({name, fname},
                    {r.rmse_theta, r.rmse_omega, r.nees_sum.mean, bn.lo, bn.hi, r.nees_sum.frac_inside,
                     r.nis_sum.mean, static_cast<double>(r.diverged)});
            std::printf("  %-8s %-4s %10.4f %10.4f %8.2f %7.0f%% %6d\n", name, fname, r.rmse_theta, r.rmse_omega,
                        r.nees_sum.mean, 100 * r.nees_sum.frac_inside, r.diverged);
        }
        kf::CsvWriter cons(out + "consistency_" + name + ".csv",
                           {"t", "anees_ekf", "anees_ukf", "nees_lo", "nees_hi"});
        for (int k = 1; k <= cfg.steps; ++k) cons.row({k * cfg.dt, e.nees.mean(k), u.nees.mean(k), bn.lo, bn.hi});

        // One representative run of each scenario.
        kf::Rng rng(kSeed);
        const auto s = ch04::simulate(cfg, rng);
        const auto te = ch04::run_ekf(cfg, s);
        const auto tu = ch05::run_ukf(cfg, s);
        kf::CsvWriter run(out + "run_" + name + ".csv",
                          {"t", "th", "ekf_th", "ukf_th", "ekf_sth", "ukf_sth", "z"});
        for (int k = 1; k <= cfg.steps; ++k)
            run.row({k * cfg.dt, s.x[k](0), te.x[k](0), tu.x[k](0), std::sqrt(te.P[k](0, 0)),
                     std::sqrt(tu.P[k](0, 0)), s.z[k]});
    }
    std::printf("  ANEES 95%% bounds for %d runs: [%.2f, %.2f]\n", kRuns, kf::average_chi2_bounds(2, kRuns).lo,
                kf::average_chi2_bounds(2, kRuns).hi);
    return 0;
}
