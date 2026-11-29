// Monte Carlo engine.
//
// Paths are split into fixed-size chunks; chunk k always uses random stream k, and
// chunk results are combined in chunk order. So the answer is bit-for-bit the same
// whether it runs on 1 thread or 16.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "qpl/model.hpp"
#include "qpl/product.hpp"

namespace qpl {

struct MCConfig {
    std::size_t paths = 100000;   // independent normal vectors; antithetic pairs count as one
    std::uint64_t seed = 42;
    bool antithetic = true;
    unsigned threads = 0;         // 0 = all hardware threads
    std::size_t chunk = 4096;
};

struct MCResult {
    double price = 0.0, std_error = 0.0;
    std::size_t samples = 0;
    double seconds = 0.0;
    double beta = 0.0;            // control-variate coefficient, when one is used
};

struct GreeksResult {
    double price = 0.0, std_error = 0.0;
    std::vector<std::string> names;
    std::vector<double> values;   // d price / d parameter, in model parameter order
    double seconds = 0.0;
    std::size_t samples = 0;
};

MCResult mc_price(const Model& model, const Product& product, const MCConfig& cfg);

// Control variate: `control` is priced on the same paths and its known value used to
// correct the estimate, with the variance-minimising coefficient beta = cov / var.
MCResult mc_price_cv(const Model& model, const Product& product, const Product& control, double control_value,
                     const MCConfig& cfg);

// All first-order sensitivities to the model parameters in one backward sweep per path.
GreeksResult mc_greeks_aad(const Model& model, const Product& product, const MCConfig& cfg);

// The same by central bump-and-reprice with common random numbers: 2n + 1 valuations.
GreeksResult mc_greeks_bump(const Model& model, const Product& product, const MCConfig& cfg, double rel_bump = 1e-4);

// Likelihood-ratio delta under Black-Scholes for a product observed once: works for
// discontinuous payoffs (digitals), where pathwise and adjoint deltas are zero.
MCResult mc_delta_lr(const BlackScholes& model, const Product& product, const MCConfig& cfg);

}  // namespace qpl
