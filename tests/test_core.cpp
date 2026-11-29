// Math, random numbers, AAD, analytic formulas.
#include <cmath>

#include "qpl/aad.hpp"
#include "qpl/analytic.hpp"
#include "qpl/random.hpp"
#include "test.hpp"

using namespace qpl;

TEST(inverse_normal_round_trips) {
    for (double p : {1e-12, 1e-6, 0.01, 0.2, 0.5, 0.77, 0.999, 1 - 1e-9}) CHECK_NEAR(norm_cdf(inv_norm_cdf(p)), p, 1e-14 + 1e-12 * p);
}

TEST(rng_streams_are_reproducible_and_distinct) {
    NormalRng a(7, 3), b(7, 3), c(7, 4);
    double sa = 0, sc = 0;
    bool same = true;
    for (int i = 0; i < 1000; ++i) {
        const double x = a.normal(), y = b.normal(), z = c.normal();
        same = same && x == y;
        sa += x;
        sc += x * z;
    }
    CHECK(same);
    CHECK(std::abs(sc / 1000) < 0.1);   // stream 3 and stream 4 are not the same sequence
    double m = 0, v = 0;
    NormalRng d(1, 0);
    const int n = 200000;
    for (int i = 0; i < n; ++i) {
        const double x = d.normal();
        m += x;
        v += x * x;
    }
    CHECK_NEAR(m / n, 0.0, 0.01);
    CHECK_NEAR(v / n, 1.0, 0.01);
}

TEST(aad_matches_hand_derivatives) {
    using aad::Number;
    aad::tape().clear();
    Number x(0.7), y(1.3);
    aad::tape().set_mark();
    // f = exp(x y) + log(x) / y + sqrt(x) - y^3 + N(x) + max(x - 0.5, 0) * y
    Number f = exp(x * y) + log(x) / y + sqrt(x) - pow(y, 3.0) + norm_cdf(x) + max(x - 0.5, 0.0) * y;
    aad::tape().backward(f.index());
    const double xv = 0.7, yv = 1.3;
    const double dfdx = yv * std::exp(xv * yv) + 1 / (xv * yv) + 0.5 / std::sqrt(xv) + norm_pdf(xv) + yv;
    const double dfdy = xv * std::exp(xv * yv) - std::log(xv) / (yv * yv) - 3 * yv * yv + (xv - 0.5);
    CHECK_NEAR(x.adjoint(), dfdx, 1e-12);
    CHECK_NEAR(y.adjoint(), dfdy, 1e-12);
    // rewinding drops the recorded expression but keeps the inputs' accumulated adjoints
    const std::size_t before = aad::tape().size();
    aad::tape().rewind();
    CHECK(aad::tape().size() < before);
    CHECK_NEAR(x.adjoint(), dfdx, 1e-12);
    Number g = x * x;                       // second "path": adjoints accumulate
    aad::tape().backward(g.index());
    CHECK_NEAR(x.adjoint(), dfdx + 2 * xv, 1e-12);
}

TEST(black_scholes_greeks_match_finite_differences) {
    const double S = 100, K = 95, T = 0.75, r = 0.04, q = 0.015, v = 0.25, h = 1e-4;
    for (bool call : {true, false}) {
        const auto g = bs_greeks(S, K, T, r, q, v, call);
        auto P = [&](double s, double t, double rr, double vv) { return bs_price(s, K, t, rr, q, vv, call); };
        CHECK_NEAR(g.delta, (P(S + h, T, r, v) - P(S - h, T, r, v)) / (2 * h), 1e-7);
        CHECK_NEAR(g.gamma, (P(S + 0.01, T, r, v) - 2 * P(S, T, r, v) + P(S - 0.01, T, r, v)) / 1e-4, 1e-6);
        CHECK_NEAR(g.vega, (P(S, T, r, v + h) - P(S, T, r, v - h)) / (2 * h), 1e-6);
        CHECK_NEAR(g.theta, -(P(S, T + h, r, v) - P(S, T - h, r, v)) / (2 * h), 1e-6);
        CHECK_NEAR(g.rho, (P(S, T, r + h, v) - P(S, T, r - h, v)) / (2 * h), 1e-6);
    }
    CHECK_NEAR(bs_price(S, K, T, r, q, v, true) - bs_price(S, K, T, r, q, v, false),
               S * std::exp(-q * T) - K * std::exp(-r * T), 1e-12);
    CHECK_NEAR(bs_implied_vol(bs_price(S, K, T, r, q, 0.31, true), S, K, T, r, q, true), 0.31, 1e-10);
}

TEST(heston_reduces_to_black_scholes_without_vol_of_vol) {
    for (double K : {80.0, 100.0, 125.0})
        CHECK_NEAR(heston_price(100, K, 1.0, 0.05, 0.02, 0.04, 2.0, 0.04, 1e-4, 0.0, true),
                   bs_price(100, K, 1.0, 0.05, 0.02, 0.2, true), 1e-6);
    // put-call parity inside the Heston formula
    const double c = heston_price(100, 110, 2.0, 0.03, 0.01, 0.05, 1.5, 0.06, 0.7, -0.6, true);
    const double p = heston_price(100, 110, 2.0, 0.03, 0.01, 0.05, 1.5, 0.06, 0.7, -0.6, false);
    CHECK_NEAR(c - p, 100 * std::exp(-0.02) - 110 * std::exp(-0.06), 1e-10);
}

TEST(closed_forms_hit_their_limits) {
    // a barrier far below spot does not matter
    CHECK_NEAR(barrier_down_out_call(100, 100, 1e-3, 1.0, 0.05, 0.0, 0.2), bs_price(100, 100, 1.0, 0.05, 0.0, 0.2, true), 1e-10);
    // a single fixing makes the geometric Asian a European
    CHECK_NEAR(asian_geometric(100, 105, {0.5}, 0.05, 0.01, 0.3, true), bs_price(100, 105, 0.5, 0.05, 0.01, 0.3, true), 1e-12);
    // digital = minus the strike-derivative of the call
    const double h = 1e-4;
    CHECK_NEAR(bs_digital(100, 100, 1, 0.05, 0.01, 0.2, true),
               -(bs_price(100, 100 + h, 1, 0.05, 0.01, 0.2, true) - bs_price(100, 100 - h, 1, 0.05, 0.01, 0.2, true)) / (2 * h), 1e-7);
}
