// SPDX-License-Identifier: MIT
// Chapter 2 executable: writes CSVs into <out_dir>/ch02 (default: results/ch02).
#include <cstdio>
#include <string>

#include "02_kf_2d_const_accel/ch02.hpp"
#include "kf/csv.hpp"

int main(int argc, char** argv) {
    const std::string out = std::string(argc > 1 ? argv[1] : "results") + "/ch02/";
    const ch02::Config cfg;
    constexpr int kRuns = 50;
    constexpr std::uint64_t kSeed = 2002;

    const auto ss = ch02::solve_dare(ch02::model_F(cfg.dt), ch02::model_Q(cfg.dt, cfg.q),
                                     ch02::model_H(), ch02::model_R(cfg));

    // Representative run: trajectory and gain history.
    kf::Rng rng(kSeed);
    const auto sc = ch02::simulate(cfg, rng);
    const auto tr = ch02::run_kf(cfg, sc);
    const auto xss = ch02::run_steady_state(cfg, sc, ss);
    kf::CsvWriter run(out + "run.csv", {"t", "px", "py", "zx", "zy", "kf_px", "kf_py", "ss_px", "ss_py",
                                        "K_p", "K_v", "K_a", "Kss_p", "Kss_v", "Kss_a", "sig_px"});
    for (int k = 1; k <= cfg.steps; ++k) {
        run.row({k * cfg.dt, sc.x[k](0), sc.x[k](3), sc.z[k](0), sc.z[k](1), tr.x[k](0), tr.x[k](3),
                 xss[k](0), xss[k](3), tr.K[k](0, 0), tr.K[k](1, 0), tr.K[k](2, 0), ss.K(0, 0), ss.K(1, 0),
                 ss.K(2, 0), std::sqrt(tr.P[k](0, 0))});
    }

    const auto mc = ch02::monte_carlo(cfg, kRuns, kSeed);
    const auto bn = kf::average_chi2_bounds(6, kRuns), bz = kf::average_chi2_bounds(2, kRuns);
    kf::CsvWriter cons(out + "consistency.csv", {"t", "anees", "nees_lo", "nees_hi", "anis", "nis_lo",
                                                 "nis_hi", "rmse_pos_kf", "rmse_pos_ss"});
    for (int k = 1; k <= cfg.steps; ++k)
        cons.row({k * cfg.dt, mc.nees.mean(k), bn.lo, bn.hi, mc.nis.mean(k), bz.lo, bz.hi,
                  mc.rmse_pos_t_kf[k], mc.rmse_pos_t_ss[k]});

    std::printf("Chapter 2 - KF, 2D constant acceleration (%d MC runs)\n", kRuns);
    std::printf("  DARE converged in %d iterations, closed-loop spectral radius %.4f\n", ss.iterations,
                ss.spectral_radius);
    std::printf("  K_inf (x-axis) = [%.4f, %.4f, %.4f]\n", ss.K(0, 0), ss.K(1, 0), ss.K(2, 0));
    std::printf("  RMSE pos  KF %.3f m  steady-state %.3f m  (t>10 s: %.3f vs %.3f)\n", mc.rmse_pos_kf,
                mc.rmse_pos_ss, mc.rmse_pos_kf_late, mc.rmse_pos_ss_late);
    std::printf("  RMSE vel  KF %.3f m/s steady-state %.3f m/s\n", mc.rmse_vel_kf, mc.rmse_vel_ss);
    std::printf("  ANEES %.2f in [%.2f, %.2f] (%.0f%% of steps inside), ANIS %.2f in [%.2f, %.2f] (%.0f%%)\n",
                mc.nees_sum.mean, bn.lo, bn.hi, 100 * mc.nees_sum.frac_inside, mc.nis_sum.mean, bz.lo, bz.hi,
                100 * mc.nis_sum.frac_inside);
    return 0;
}
