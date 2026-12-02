// Shared assertions for the Monte Carlo consistency tests.
#pragma once

#include <string>

#include "check.hpp"
#include "kf/stats.hpp"

/// A consistent filter has its time-averaged ANEES/ANIS inside the 95 % bounds and
/// most individual per-step averages inside them as well (95 % expected; we allow
/// some slack because successive steps are correlated).
inline void check_consistent(const char* what, const kf::ConsistencySummary& s, double min_frac = 0.85) {
    const std::string info = std::string(what) + ": mean " + std::to_string(s.mean) + " bounds [" +
                             std::to_string(s.lo) + ", " + std::to_string(s.hi) + "], " +
                             std::to_string(100.0 * s.frac_inside) + "% of steps inside";
    std::printf("    %s\n", info.c_str());
    CHECK_MSG(s.mean_inside(), info);
    CHECK_MSG(s.frac_inside >= min_frac, info);
}

inline void check_below(const char* what, double value, double limit) {
    std::printf("    %s = %.4f (limit %.4f)\n", what, value, limit);
    CHECK_MSG(value < limit, std::string(what) + " = " + std::to_string(value));
}
