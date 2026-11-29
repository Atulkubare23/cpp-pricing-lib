// Monte Carlo, AAD Greeks, finite differences, trees.
#include <cmath>

#include "qpl/analytic.hpp"
#include "qpl/mc.hpp"
#include "qpl/pde.hpp"
#include "test.hpp"

using namespace qpl;

namespace {
const double S = 100, K = 100, T = 1, R = 0.05, Q = 0.02, V = 0.2;
MCConfig cfg(std::size_t paths, unsigned threads = 0) {
    MCConfig c;
    c.paths = paths;
    c.threads = threads;
    return c;
}
}  // namespace

TEST(mc_european_matches_black_scholes) {
    BlackScholes m(S, R, Q, V);
    for (bool call : {true, false}) {
        const auto r = mc_price(m, European(K, T, call), cfg(200000));
        CHECK_NEAR(r.price, bs_price(S, K, T, R, Q, V, call), 4 * r.std_error);
    }
}

TEST(mc_is_identical_on_any_number_of_threads) {
    BlackScholes m(S, R, Q, V);
    AsianArithmetic a(K, T, 12, true);
    const double p1 = mc_price(m, a, cfg(50000, 1)).price;
    const double p3 = mc_price(m, a, cfg(50000, 3)).price;
    const double p8 = mc_price(m, a, cfg(50000, 8)).price;
    CHECK(p1 == p3 && p3 == p8);
}

TEST(antithetics_and_control_variate_cut_the_error) {
    BlackScholes m(S, R, Q, V);
    AsianArithmetic a(K, T, 52, true);
    AsianGeometric g(K, T, 52, true);
    MCConfig plain = cfg(100000);
    plain.antithetic = false;
    const auto r0 = mc_price(m, a, plain);
    const auto r1 = mc_price(m, a, cfg(100000));
    const auto r2 = mc_price_cv(m, a, g, asian_geometric(S, K, g.times(), R, Q, V, true), cfg(100000));
    CHECK(r1.std_error < 0.8 * r0.std_error);
    CHECK(r2.std_error < 0.1 * r1.std_error);
    CHECK_NEAR(r2.price, r1.price, 4 * r1.std_error);
    CHECK_NEAR(mc_price(m, g, cfg(200000)).price, asian_geometric(S, K, g.times(), R, Q, V, true), 0.02);
}

TEST(aad_greeks_match_bumping_and_closed_form) {
    BlackScholes m(S, R, Q, V);
    European e(K, T, true);
    const auto a = mc_greeks_aad(m, e, cfg(200000));
    const auto b = mc_greeks_bump(m, e, cfg(200000));
    const auto g = bs_greeks(S, K, T, R, Q, V, true);
    CHECK_NEAR(a.price, b.price, 1e-12);                      // same paths
    for (std::size_t i = 0; i < a.values.size(); ++i) CHECK_NEAR(a.values[i], b.values[i], 1e-3 * (1 + std::abs(b.values[i])));
    CHECK_NEAR(a.values[0], g.delta, 0.003);
    CHECK_NEAR(a.values[1], g.rho, 0.3);
    CHECK_NEAR(a.values[3], g.vega, 0.3);
    CHECK_NEAR(a.values[2], -S * T * std::exp(-Q * T) * norm_cdf((std::log(S / K) + (R - Q + 0.5 * V * V) * T) / V), 0.3);
}

TEST(heston_mc_matches_the_semi_closed_form) {
    Heston h(S, R, Q, 0.04, 2.0, 0.04, 0.5, -0.7, 252);
    for (double k : {90.0, 100.0, 110.0}) {
        const auto r = mc_price(h, European(k, T, true), cfg(100000));
        // Euler discretisation adds a small bias on top of the statistical error
        CHECK_NEAR(r.price, heston_price(S, k, T, R, Q, 0.04, 2.0, 0.04, 0.5, -0.7, true), 4 * r.std_error + 0.02);
    }
}

TEST(heston_aad_matches_bumping_for_all_eight_parameters) {
    // Feller condition holds (2 kappa theta / xi^2 = 2.56), so the variance stays away
    // from zero. When it does not, the truncation at v = 0 puts kinks in the simulated
    // path, and pathwise derivatives (AAD) and finite bumps legitimately differ a little.
    Heston h(S, R, Q, 0.04, 2.0, 0.04, 0.25, -0.7, 52);
    AsianArithmetic a(K, T, 12, true);
    const auto ga = mc_greeks_aad(h, a, cfg(20000));
    const auto gb = mc_greeks_bump(h, a, cfg(20000), 1e-5);
    CHECK(ga.values.size() == 8);
    for (std::size_t i = 0; i < 8; ++i) CHECK_NEAR(ga.values[i], gb.values[i], 2e-3 * (1 + std::abs(gb.values[i])));
}

TEST(term_vol_buckets_sum_to_the_flat_vega) {
    // with every bucket at the same vol, the bucketed vegas add up to the flat vega
    std::vector<double> ends, vols;
    for (int k = 1; k <= 8; ++k) {
        ends.push_back(k / 8.0);
        vols.push_back(V);
    }
    BlackScholesTermVol tv(S, R, Q, ends, vols);
    European e(K, T, true);
    const auto g = mc_greeks_aad(tv, e, cfg(100000));
    double sum = 0;
    for (std::size_t i = 3; i < g.values.size(); ++i) sum += g.values[i];
    const auto flat = mc_greeks_aad(BlackScholes(S, R, Q, V), e, cfg(100000));
    CHECK_NEAR(sum, flat.values[3], 0.5);
    CHECK_NEAR(g.price, bs_price(S, K, T, R, Q, V, true), 4 * g.std_error);
}

TEST(likelihood_ratio_gives_the_digital_delta) {
    BlackScholes m(S, R, Q, V);
    const auto lr = mc_delta_lr(m, Digital(K, T, true), cfg(400000));
    const double h = 1e-3;
    const double exact = (bs_digital(S + h, K, T, R, Q, V, true) - bs_digital(S - h, K, T, R, Q, V, true)) / (2 * h);
    CHECK_NEAR(lr.price, exact, 4 * lr.std_error);
    // pathwise AAD cannot see it: the digital's derivative is zero almost everywhere
    CHECK_NEAR(mc_greeks_aad(m, Digital(K, T, true), cfg(20000)).values[0], 0.0, 1e-12);
}

TEST(pde_european_converges_at_second_order) {
    const double exact = bs_price(S, K, T, R, Q, V, true);
    double prev = 0;
    for (int n : {100, 200, 400}) {
        const double err = std::abs(pde_vanilla(S, K, T, R, Q, V, true, false, PDEConfig{n, n, 5.0, 2}).price - exact);
        if (prev > 0) CHECK(prev / err > 3.5);      // halving the step cuts the error ~4x
        prev = err;
    }
    const auto p = pde_vanilla(S, K, T, R, Q, V, false, false, PDEConfig{800, 800, 5.0, 2});
    const auto g = bs_greeks(S, K, T, R, Q, V, false);
    CHECK_NEAR(p.price, g.price, 5e-5);
    CHECK_NEAR(p.delta, g.delta, 1e-5);
    CHECK_NEAR(p.gamma, g.gamma, 1e-6);
    CHECK_NEAR(p.theta, g.theta, 5e-3);
}

TEST(pde_american_put_matches_the_tree) {
    const double tree = tree_leisen_reimer(S, K, T, R, Q, V, false, true, 4001).price;
    const double pde = pde_vanilla(S, K, T, R, Q, V, false, true, PDEConfig{800, 2000, 5.0, 2}).price;
    CHECK_NEAR(pde, tree, 3e-4);
    CHECK(pde > bs_price(S, K, T, R, Q, V, false) + 0.1);      // early exercise is worth something
    // with no dividends an American call is never exercised early
    CHECK_NEAR(pde_vanilla(S, K, T, R, 0.0, V, true, true, PDEConfig{400, 400, 5.0, 2}).price,
               pde_vanilla(S, K, T, R, 0.0, V, true, false, PDEConfig{400, 400, 5.0, 2}).price, 1e-10);
}

TEST(leisen_reimer_tree_converges_fast) {
    const auto t = tree_leisen_reimer(S, K, T, R, Q, V, true, false, 501);
    const auto g = bs_greeks(S, K, T, R, Q, V, true);
    CHECK_NEAR(t.price, g.price, 2e-6);
    CHECK_NEAR(t.delta, g.delta, 1e-3);
}

TEST(pde_barrier_matches_closed_form) {
    for (double B : {80.0, 90.0, 98.0})
        for (double k : {85.0, 100.0})
            CHECK_NEAR(pde_knock_out(S, k, T, R, Q, V, B, false, true, PDEConfig{800, 800, 5.0, 2}).price,
                       barrier_down_out_call(S, k, B, T, R, Q, V), 2e-4);
}

TEST(discrete_barrier_mc_matches_continuity_corrected_pde) {
    // Broadie-Glasserman-Kou: monitoring m times is close to a continuous barrier moved
    // away from spot by exp(0.5826 vol sqrt(T/m)).
    const double B = 120.0;
    const int m = 52;
    const auto mc = mc_price(BlackScholes(S, R, Q, V), BarrierKnockOut(K, T, B, true, true, m), cfg(400000));
    const double shifted = B * std::exp(0.5826 * V * std::sqrt(T / m));
    const double pde = pde_knock_out(S, K, T, R, Q, V, shifted, true, true, PDEConfig{800, 800, 5.0, 2}).price;
    CHECK_NEAR(mc.price, pde, 0.02 * pde + 4 * mc.std_error);
}
