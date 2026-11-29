// Portable normal random numbers.
//
// std::normal_distribution is implemented differently by libstdc++ and libc++, so the
// same seed gives different paths on different compilers. Here uniforms come straight
// from mt19937_64 (whose output is fixed by the standard) and are mapped to normals by
// the inverse CDF, so results are reproducible everywhere.
#pragma once

#include <cstdint>
#include <random>

#include "qpl/math.hpp"

namespace qpl {

inline std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

class NormalRng {
public:
    // One independent stream per (seed, stream) pair: Monte Carlo chunks use their chunk
    // index as the stream, so the result does not depend on how chunks map to threads.
    NormalRng(std::uint64_t seed, std::uint64_t stream) : gen_(splitmix64(seed ^ splitmix64(stream + 1))) {}

    double uniform() {
        // 53 random bits, shifted to the open interval (0, 1)
        return ((gen_() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    }
    double normal() { return inv_norm_cdf(uniform()); }
    void fill(double* z, std::size_t n) {
        for (std::size_t i = 0; i < n; ++i) z[i] = normal();
    }

private:
    std::mt19937_64 gen_;
};

}  // namespace qpl
