// SPDX-License-Identifier: MIT
// A deliberately tiny test harness (no external dependency):
//
//   TEST_CASE("name") { CHECK(a == b); CHECK_NEAR(x, y, tol); }
//
// Each test file is its own executable; main() runs every registered case and
// returns non-zero if any check failed, so CTest picks up the result.
#pragma once

#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace check {

struct Registry {
    struct Case {
        std::string name;
        std::function<void()> fn;
    };
    std::vector<Case> cases;
    int checks = 0, failures = 0;
    static Registry& get() {
        static Registry r;
        return r;
    }
};

struct Registrar {
    Registrar(const char* name, std::function<void()> fn) { Registry::get().cases.push_back({name, std::move(fn)}); }
};

inline void report(bool ok, const char* expr, const char* file, int line, const std::string& extra = {}) {
    auto& r = Registry::get();
    ++r.checks;
    if (!ok) {
        ++r.failures;
        std::printf("    FAILED %s:%d: %s %s\n", file, line, expr, extra.c_str());
    }
}

inline int run_all() {
    auto& r = Registry::get();
    int failed_cases = 0;
    for (const auto& c : r.cases) {
        const int before = r.failures;
        std::printf("[ RUN  ] %s\n", c.name.c_str());
        c.fn();
        const bool ok = r.failures == before;
        failed_cases += ok ? 0 : 1;
        std::printf("[ %s ] %s\n", ok ? " OK " : "FAIL", c.name.c_str());
    }
    std::printf("\n%zu test cases (%d failed), %d checks (%d failed)\n", r.cases.size(), failed_cases, r.checks,
                r.failures);
    return r.failures == 0 ? 0 : 1;
}

}  // namespace check

#define CHECK_CAT2(a, b) a##b
#define CHECK_CAT(a, b) CHECK_CAT2(a, b)
#define TEST_CASE(name)                                                                     \
    static void CHECK_CAT(test_fn_, __LINE__)();                                            \
    static const check::Registrar CHECK_CAT(test_reg_, __LINE__)(name, &CHECK_CAT(test_fn_, __LINE__)); \
    static void CHECK_CAT(test_fn_, __LINE__)()

// Variadic so that expressions containing template commas need no extra parentheses.
#define CHECK(...) check::report(static_cast<bool>(__VA_ARGS__), #__VA_ARGS__, __FILE__, __LINE__)
#define CHECK_NEAR(a, b, tol)                                                                          \
    do {                                                                                               \
        const double check_a_ = (a), check_b_ = (b);                                                   \
        check::report(std::abs(check_a_ - check_b_) <= (tol), #a " ~= " #b, __FILE__, __LINE__,       \
                      "(" + std::to_string(check_a_) + " vs " + std::to_string(check_b_) + ")");       \
    } while (0)
/// Check with a printed value, e.g. CHECK_MSG(nees < hi, "ANEES=" + std::to_string(nees)).
#define CHECK_MSG(expr, msg) check::report(static_cast<bool>(expr), #expr, __FILE__, __LINE__, (msg))

#define CHECK_MAIN \
    int main() { return check::run_all(); }
