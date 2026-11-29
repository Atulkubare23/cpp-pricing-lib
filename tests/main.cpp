#include <chrono>

#include "test.hpp"

int main() {
    int failed_cases = 0;
    for (const auto& c : qpltest::registry()) {
        const int before = qpltest::failures();
        const auto t0 = std::chrono::steady_clock::now();
        c.fn();
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const bool ok = qpltest::failures() == before;
        failed_cases += !ok;
        std::printf("%s %-55s %6.2fs\n", ok ? "[ ok ]" : "[FAIL]", c.name.c_str(), s);
    }
    std::printf("\n%zu tests, %d failed\n", qpltest::registry().size(), failed_cases);
    return failed_cases ? 1 : 0;
}
