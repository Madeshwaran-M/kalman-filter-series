// SPDX-License-Identifier: MIT
// Chapter 6 executable: writes CSVs into <out_dir>/ch06 (default: results/ch06).
#include <cstdio>
#include <string>

#include "06_eskf_imu_gps/ch06.hpp"
#include "kf/csv.hpp"

int main(int argc, char** argv) {
    using namespace ch06;
    const std::string out = std::string(argc > 1 ? argv[1] : "results") + "/ch06/";
    const Config cfg;
    constexpr int kRuns = 50;
    constexpr std::uint64_t kSeed = 6006;
    constexpr double r2d = 180.0 / kf::kPi;

    // Representative run (10 Hz log).
    kf::Rng rng(kSeed);
    const RunLog L = run(cfg, rng, 20);
    std::vector<std::string> hdr{"t"};
    for (const char* blk : {"p", "ep", "sp", "v", "ev", "sv", "rpy", "erpy", "dth", "sth", "ba", "eba", "sba",
                            "bg", "ebg", "sbg", "gps"})
        for (const char* ax : {"x", "y", "z"}) hdr.push_back(std::string(blk) + "_" + ax);
    hdr.push_back("nis");
    kf::CsvWriter run_csv(out + "run.csv", hdr);
    for (std::size_t k = 0; k < L.t.size(); ++k) {
        const Nominal& tr = L.truth[k];
        const Nominal& es = L.est[k];
        const Mat15& P = L.P[k];
        const Vec15 e = difference(tr, es);
        const Vec15 sd = P.diagonal().cwiseSqrt();
        std::vector<double> row{L.t[k]};
        auto put = [&](const Vec3& v, double s = 1.0) {
            for (int i = 0; i < 3; ++i) row.push_back(v(i) * s);
        };
        put(tr.p), put(es.p), put(sd.segment<3>(kP));
        put(tr.v), put(es.v), put(sd.segment<3>(kV));
        put(kf::euler_from_quat(tr.q), r2d), put(kf::euler_from_quat(es.q), r2d);
        put(e.segment<3>(kTh), r2d), put(sd.segment<3>(kTh), r2d);
        put(tr.ba), put(es.ba), put(sd.segment<3>(kBa));
        put(tr.bg, r2d), put(es.bg, r2d), put(sd.segment<3>(kBg), r2d);
        put(L.gps_p[k]);
        row.push_back(L.nis[k]);
        run_csv.row(row);
    }

    const McResult mc = monte_carlo(cfg, kRuns, kSeed, 20);
    const auto b15 = kf::average_chi2_bounds(15, kRuns), b3 = kf::average_chi2_bounds(3, kRuns),
               b6 = kf::average_chi2_bounds(6, kRuns);
    kf::CsvWriter cons(out + "consistency.csv", {"t", "anees", "nees_lo", "nees_hi", "anees_pos", "anees_att",
                                                 "nees3_lo", "nees3_hi", "anis", "nis_lo", "nis_hi"});
    for (std::size_t k = 1; k < mc.nees.size(); ++k)
        cons.row({L.t[k], mc.nees.mean(k), b15.lo, b15.hi, mc.nees_pos.mean(k), mc.nees_att.mean(k), b3.lo, b3.hi,
                  mc.nis.count(k) ? mc.nis.mean(k) : NAN, b6.lo, b6.hi});

    std::printf("Chapter 6 - ESKF IMU + GPS (%d MC runs, %.0f s at %.0f Hz, GPS outage %.0f-%.0f s)\n", kRuns,
                cfg.duration, 1.0 / cfg.dt, cfg.outage_start, cfg.outage_end);
    std::printf("  RMSE (3D) position %.3f m, velocity %.3f m/s, attitude %.3f deg (yaw %.3f deg)\n", mc.rmse_pos,
                mc.rmse_vel, mc.rmse_att_deg, mc.rmse_yaw_deg);
    std::printf("  position RMSE during the GPS outage %.3f m\n", mc.rmse_pos_outage);
    std::printf("  bias RMSE (last third): accel %.4f m/s^2, gyro %.4f deg/s\n", mc.rmse_ba, mc.rmse_bg_dps);
    std::printf("  ANEES(15) %.2f in [%.2f, %.2f] (%.0f%% inside)\n", mc.nees_sum.mean, b15.lo, b15.hi,
                100 * mc.nees_sum.frac_inside);
    std::printf("  ANEES pos %.2f, att %.2f in [%.2f, %.2f] (%.0f%% / %.0f%% inside)\n", mc.nees_pos_sum.mean,
                mc.nees_att_sum.mean, b3.lo, b3.hi, 100 * mc.nees_pos_sum.frac_inside,
                100 * mc.nees_att_sum.frac_inside);
    std::printf("  ANIS(6) %.2f in [%.2f, %.2f] (%.0f%% inside)\n", mc.nis_sum.mean, b6.lo, b6.hi,
                100 * mc.nis_sum.frac_inside);
    return 0;
}
