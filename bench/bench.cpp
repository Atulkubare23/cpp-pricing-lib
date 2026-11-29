// Benchmarks. Prints Markdown tables and writes the raw numbers as JSON
// (default bench/results.json) for scripts/make_charts.py.
//
//   ./build/qpl_bench [results.json]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "qpl/analytic.hpp"
#include "qpl/mc.hpp"
#include "qpl/pde.hpp"

using namespace qpl;

namespace {
const double S = 100, K = 100, T = 1, R = 0.05, Q = 0.02, V = 0.2;

template <class F>
double best_of(int n, F&& f) {
    double best = 1e300;
    for (int i = 0; i < n; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        f();
        best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    return best;
}

MCConfig cfg(std::size_t paths, unsigned threads, bool anti = true) {
    MCConfig c;
    c.paths = paths;
    c.threads = threads;
    c.antithetic = anti;
    return c;
}

std::ostringstream js;   // JSON assembled by hand: flat arrays of objects
bool first_section = true;
void section(const char* name) {
    js << (first_section ? "" : "],\n") << "\"" << name << "\": [";
    first_section = false;
}
bool first_row = true;
void row(const std::string& body) {
    js << (first_row ? "" : ",") << "\n  {" << body << "}";
    first_row = false;
}
void end_section() { first_row = true; }
}  // namespace

int main(int argc, char** argv) {
    const std::string out = argc > 1 ? argv[1] : "bench/results.json";
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    std::printf("# Benchmarks\n\n%u hardware threads, compiler %s\n\n", hw, __VERSION__);
    js << "{\"hardware_threads\": " << hw << ",\n";

    // 1. throughput
    std::printf("## Monte Carlo throughput\n\n| Product | Model | Steps | Paths | 1 thread | %u threads | Paths/s (all threads) |\n|---|---|---|---|---|---|---|\n", hw);
    section("throughput");
    struct Job {
        const char* label;
        const Model* model;
        const Product* product;
        std::size_t paths;
        int steps;
    };
    BlackScholes bs(S, R, Q, V);
    Heston hs(S, R, Q, 0.04, 2.0, 0.04, 0.5, -0.7, 252);
    European eu(K, T, true);
    AsianArithmetic as52(K, T, 52, true);
    std::vector<Job> jobs{{"European", &bs, &eu, 2000000, 1}, {"Asian (52 fixings)", &bs, &as52, 200000, 52},
                          {"European", &hs, &eu, 100000, 252}};
    for (const auto& j : jobs) {
        const double t1 = best_of(2, [&] { mc_price(*j.model, *j.product, cfg(j.paths, 1)); });
        const double tn = best_of(2, [&] { mc_price(*j.model, *j.product, cfg(j.paths, hw)); });
        std::printf("| %s | %s | %d | %zu | %.3fs | %.3fs | %.2fM |\n", j.label, j.model->name().c_str(), j.steps, j.paths, t1, tn,
                    2.0 * j.paths / tn / 1e6);
        std::ostringstream b;
        b << "\"product\": \"" << j.label << "\", \"model\": \"" << j.model->name() << "\", \"steps\": " << j.steps
          << ", \"paths\": " << j.paths << ", \"t1\": " << t1 << ", \"tn\": " << tn;
        row(b.str());
    }
    end_section();

    // 2. thread scaling
    std::printf("\n## Thread scaling (Heston, 252 steps, 100,000 paths)\n\n| Threads | Seconds | Speed-up | Same price |\n|---|---|---|---|\n");
    section("threads");
    double t_one = 0, p_one = 0;
    for (unsigned th = 1; th <= hw; ++th) {
        double p = 0;
        const double t = best_of(2, [&] { p = mc_price(hs, eu, cfg(100000, th)).price; });
        if (th == 1) {
            t_one = t;
            p_one = p;
        }
        std::printf("| %u | %.3f | %.2fx | %s |\n", th, t, t_one / t, p == p_one ? "yes" : "NO");
        std::ostringstream b;
        b << "\"threads\": " << th << ", \"seconds\": " << t << ", \"speedup\": " << t_one / t;
        row(b.str());
    }
    end_section();

    // 3. variance reduction
    std::printf("\n## Variance reduction (arithmetic Asian, 52 fixings, 100,000 paths)\n\n| Method | Price | Std error | Seconds | Efficiency vs plain |\n|---|---|---|---|---|\n");
    section("variance_reduction");
    AsianGeometric ag52(K, T, 52, true);
    const double geo = asian_geometric(S, K, ag52.times(), R, Q, V, true);
    MCResult plain, anti, cv;
    const double tp = best_of(2, [&] { plain = mc_price(bs, as52, cfg(100000, hw, false)); });
    const double ta = best_of(2, [&] { anti = mc_price(bs, as52, cfg(100000, hw, true)); });
    const double tc = best_of(2, [&] { cv = mc_price_cv(bs, as52, ag52, geo, cfg(100000, hw, true)); });
    const double base = plain.std_error * plain.std_error * tp;
    struct VR {
        const char* name;
        MCResult r;
        double t;
    };
    for (const auto& v : {VR{"Plain", plain, tp}, VR{"Antithetic", anti, ta}, VR{"Antithetic + geometric control variate", cv, tc}}) {
        const double eff = base / (v.r.std_error * v.r.std_error * v.t);
        std::printf("| %s | %.5f | %.5f | %.3f | %.0fx |\n", v.name, v.r.price, v.r.std_error, v.t, eff);
        std::ostringstream b;
        b << "\"method\": \"" << v.name << "\", \"price\": " << v.r.price << ", \"std_error\": " << v.r.std_error
          << ", \"seconds\": " << v.t << ", \"efficiency\": " << eff;
        row(b.str());
    }
    end_section();

    // 4. AAD vs bump
    std::printf("\n## Greeks: AAD vs bump-and-reprice (1 thread, cost in multiples of one pricing)\n\n| Case | Inputs | Price only | AAD | Bump (central) | AAD cost | Bump cost | Max rel. diff |\n|---|---|---|---|---|---|---|---|\n");
    section("aad");
    auto greeks_case = [&](const std::string& label, const Model& m, const Product& p, std::size_t paths) {
        const auto c = cfg(paths, 1);
        GreeksResult ga, gb;
        const double t0 = best_of(2, [&] { mc_price(m, p, c); });
        const double t_aad = best_of(2, [&] { ga = mc_greeks_aad(m, p, c); });
        const double t_bump = best_of(1, [&] { gb = mc_greeks_bump(m, p, c, 1e-5); });
        double diff = 0;
        for (std::size_t i = 0; i < ga.values.size(); ++i)
            diff = std::max(diff, std::abs(ga.values[i] - gb.values[i]) / (std::abs(gb.values[i]) + 1e-2));
        std::printf("| %s | %zu | %.3fs | %.3fs | %.3fs | %.1fx | %.1fx | %.1e |\n", label.c_str(), ga.values.size(), t0, t_aad,
                    t_bump, t_aad / t0, t_bump / t0, diff);
        std::ostringstream b;
        b << "\"case\": \"" << label << "\", \"inputs\": " << ga.values.size() << ", \"price\": " << t0 << ", \"aad\": " << t_aad
          << ", \"bump\": " << t_bump << ", \"max_rel_diff\": " << diff;
        row(b.str());
    };
    greeks_case("European, Black-Scholes", bs, eu, 200000);
    Heston hs_feller(S, R, Q, 0.04, 2.0, 0.04, 0.25, -0.7, 52);
    AsianArithmetic as12(K, T, 12, true);
    greeks_case("Asian (12), Heston", hs_feller, as12, 20000);
    for (int n : {1, 2, 4, 8, 13, 26, 52}) {
        std::vector<double> ends, vols;
        for (int k = 1; k <= n; ++k) {
            ends.push_back(T * k / n);
            vols.push_back(0.18 + 0.04 * k / n);
        }
        BlackScholesTermVol tv(S, R, Q, ends, vols);
        greeks_case("Asian (52), " + std::to_string(n) + " vol buckets", tv, as52, 20000);
    }
    end_section();

    // 5. PDE convergence
    std::printf("\n## Crank-Nicolson convergence (European call; space steps = time steps)\n\n| Steps | Price | Error | Ratio | Delta error | Gamma error | Seconds |\n|---|---|---|---|---|---|---|\n");
    section("pde");
    const auto ex = bs_greeks(S, K, T, R, Q, V, true);
    double prev = 0;
    for (int n : {50, 100, 200, 400, 800, 1600}) {
        PDEResult p{};
        const double t = best_of(3, [&] { p = pde_vanilla(S, K, T, R, Q, V, true, false, PDEConfig{n, n, 5.0, 2}); });
        const double err = std::abs(p.price - ex.price);
        std::printf("| %d | %.8f | %.2e | %s | %.1e | %.1e | %.4f |\n", n, p.price, err,
                    prev > 0 ? (std::to_string(prev / err).substr(0, 4)).c_str() : "", std::abs(p.delta - ex.delta),
                    std::abs(p.gamma - ex.gamma), t);
        std::ostringstream b;
        b << "\"n\": " << n << ", \"error\": " << err << ", \"gamma_error\": " << std::abs(p.gamma - ex.gamma)
          << ", \"seconds\": " << t;
        row(b.str());
        prev = err;
    }
    end_section();
    // no-Rannacher comparison: the kink makes plain Crank-Nicolson oscillate
    section("pde_no_rannacher");
    for (int n : {50, 100, 200, 400, 800, 1600}) {
        const auto p = pde_vanilla(S, K, T, R, Q, V, true, false, PDEConfig{n, n, 5.0, 0});
        std::ostringstream b;
        b << "\"n\": " << n << ", \"error\": " << std::abs(p.price - ex.price) << ", \"gamma_error\": " << std::abs(p.gamma - ex.gamma);
        row(b.str());
    }
    end_section();

    std::printf("\n## American put (S = K = 100, 1 year, r = 5%%, q = 2%%, vol 20%%)\n\n| Method | Price | Seconds |\n|---|---|---|\n");
    section("american");
    TreeResult tr{};
    PDEResult pa{};
    const double t_tree = best_of(2, [&] { tr = tree_leisen_reimer(S, K, T, R, Q, V, false, true, 4001); });
    const double t_pde = best_of(3, [&] { pa = pde_vanilla(S, K, T, R, Q, V, false, true, PDEConfig{800, 2000, 5.0, 2}); });
    std::printf("| Leisen-Reimer tree, 4,001 steps | %.6f | %.3f |\n| Crank-Nicolson + projection, 800 x 2,000 | %.6f | %.3f |\n| European (closed form) | %.6f | |\n",
                tr.price, t_tree, pa.price, t_pde, bs_price(S, K, T, R, Q, V, false));
    std::ostringstream b;
    b << "\"tree\": " << tr.price << ", \"tree_s\": " << t_tree << ", \"pde\": " << pa.price << ", \"pde_s\": " << t_pde;
    row(b.str());
    js << "]\n}\n";
    std::ofstream(out) << js.str();
    std::printf("\nwrote %s\n", out.c_str());
}
