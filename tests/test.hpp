// A minimal test harness: TEST(name) registers a function; CHECK / CHECK_NEAR record
// failures with file and line; main() runs everything and returns non-zero on failure.
// No external dependency, so the build needs no network access.
#pragma once

#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace qpltest {
struct Case {
    std::string name;
    std::function<void()> fn;
};
inline std::vector<Case>& registry() {
    static std::vector<Case> r;
    return r;
}
inline int& failures() {
    static int f = 0;
    return f;
}
struct Register {
    Register(const char* n, std::function<void()> f) { registry().push_back({n, std::move(f)}); }
};
}  // namespace qpltest

#define QPL_CAT2(a, b) a##b
#define QPL_CAT(a, b) QPL_CAT2(a, b)
#define TEST(name)                                                              \
    static void name();                                                         \
    static qpltest::Register QPL_CAT(reg_, name)(#name, name);                  \
    static void name()

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            ++qpltest::failures();                                                        \
            std::printf("    FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond);             \
        }                                                                                 \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                                               \
    do {                                                                                                    \
        const double va_ = (a), vb_ = (b);                                                                  \
        if (!(std::abs(va_ - vb_) <= (tol))) {                                                              \
            ++qpltest::failures();                                                                          \
            std::printf("    FAILED %s:%d: %s = %.10g vs %s = %.10g (tol %.3g)\n", __FILE__, __LINE__, #a,  \
                        va_, #b, vb_, static_cast<double>(tol));                                            \
        }                                                                                                   \
    } while (0)
