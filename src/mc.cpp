#include "qpl/mc.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <thread>

#include "qpl/random.hpp"

namespace qpl {
namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

// Run f(chunk_id) for every chunk on a pool of threads pulling chunk ids from a counter.
template <class F>
void for_each_chunk(std::size_t n_chunks, unsigned threads, F&& f) {
    if (threads == 0) threads = std::max(1u, std::thread::hardware_concurrency());
    threads = static_cast<unsigned>(std::min<std::size_t>(threads, n_chunks));
    std::atomic<std::size_t> next{0};
    auto worker = [&]() {
        for (std::size_t c; (c = next.fetch_add(1)) < n_chunks;) f(c);
    };
    if (threads <= 1) {
        worker();
        return;
    }
    std::vector<std::thread> pool;
    for (unsigned i = 0; i < threads; ++i) pool.emplace_back(worker);
    for (auto& t : pool) t.join();
}

struct Moments {
    double n = 0, sx = 0, sxx = 0, sy = 0, syy = 0, sxy = 0;
    void add(double x, double y = 0.0) {
        n += 1;
        sx += x;
        sxx += x * x;
        sy += y;
        syy += y * y;
        sxy += x * y;
    }
    void merge(const Moments& o) {
        n += o.n;
        sx += o.sx;
        sxx += o.sxx;
        sy += o.sy;
        syy += o.syy;
        sxy += o.sxy;
    }
};

std::size_t chunks_for(const MCConfig& cfg) { return (cfg.paths + cfg.chunk - 1) / cfg.chunk; }
std::size_t paths_in(const MCConfig& cfg, std::size_t c) { return std::min(cfg.chunk, cfg.paths - c * cfg.chunk); }

// Discounted payoff for one normal vector (and its antithetic mirror), in double.
struct Pricer {
    const Model& model;
    const Product& product;
    Grid grid;
    std::size_t nz;
    double df;
    Pricer(const Model& m, const Product& p, const std::vector<double>& params)
        : model(m), product(p), grid(m.grid(p.times())), nz(m.normals(grid)),
          df(std::exp(-params[m.rate_index()] * p.maturity())) {}
};

Moments run_plain(const Model& model, const std::vector<double>& params, const Product& product,
                  const Product* control, const MCConfig& cfg) {
    const Pricer pr(model, product, params);
    const std::size_t nc = chunks_for(cfg);
    std::vector<Moments> parts(nc);
    for_each_chunk(nc, cfg.threads, [&](std::size_t c) {
        NormalRng rng(cfg.seed, c);
        std::vector<double> z(pr.nz), s(product.times().size());
        Moments m;
        for (std::size_t i = 0, n = paths_in(cfg, c); i < n; ++i) {
            rng.fill(z.data(), z.size());
            model.simulate(params, pr.grid, z.data(), s.data());
            double x = product.payoff(s.data()), y = control ? control->payoff(s.data()) : 0.0;
            if (cfg.antithetic) {
                for (auto& v : z) v = -v;
                model.simulate(params, pr.grid, z.data(), s.data());
                x = 0.5 * (x + product.payoff(s.data()));
                if (control) y = 0.5 * (y + control->payoff(s.data()));
            }
            m.add(pr.df * x, pr.df * y);
        }
        parts[c] = m;
    });
    Moments tot;
    for (const auto& p : parts) tot.merge(p);
    return tot;
}

}  // namespace

MCResult mc_price(const Model& model, const Product& product, const MCConfig& cfg) {
    const auto t0 = Clock::now();
    const Moments m = run_plain(model, model.params(), product, nullptr, cfg);
    MCResult r;
    r.samples = static_cast<std::size_t>(m.n);
    r.price = m.sx / m.n;
    r.std_error = std::sqrt(std::max(m.sxx / m.n - r.price * r.price, 0.0) / (m.n - 1));
    r.seconds = seconds_since(t0);
    return r;
}

MCResult mc_price_cv(const Model& model, const Product& product, const Product& control, double control_value,
                     const MCConfig& cfg) {
    if (control.times() != product.times()) throw std::invalid_argument("control must share the product's dates");
    const auto t0 = Clock::now();
    const Moments m = run_plain(model, model.params(), product, &control, cfg);
    const double mx = m.sx / m.n, my = m.sy / m.n;
    const double vx = m.sxx / m.n - mx * mx, vy = m.syy / m.n - my * my, cxy = m.sxy / m.n - mx * my;
    MCResult r;
    r.beta = vy > 0 ? cxy / vy : 0.0;
    r.samples = static_cast<std::size_t>(m.n);
    r.price = mx - r.beta * (my - control_value);
    r.std_error = std::sqrt(std::max(vx - r.beta * cxy, 0.0) / (m.n - 1));
    r.seconds = seconds_since(t0);
    return r;
}

GreeksResult mc_greeks_aad(const Model& model, const Product& product, const MCConfig& cfg) {
    using aad::Number;
    const auto t0 = Clock::now();
    const std::vector<double> p0 = model.params();
    const Grid grid = model.grid(product.times());
    const std::size_t nz = model.normals(grid), np = p0.size(), nc = chunks_for(cfg);
    const double T = product.maturity();
    struct Part {
        Moments m;
        std::vector<double> adj;
    };
    std::vector<Part> parts(nc);
    for_each_chunk(nc, cfg.threads, [&](std::size_t c) {
        aad::Tape& tape = aad::tape();
        tape.clear();
        std::vector<Number> p(p0.begin(), p0.end());          // the inputs: leaves on this thread's tape
        std::vector<Number> s(product.times().size());
        tape.set_mark();
        NormalRng rng(cfg.seed, c);
        std::vector<double> z(nz);
        Moments m;
        for (std::size_t i = 0, n = paths_in(cfg, c); i < n; ++i) {
            rng.fill(z.data(), nz);
            const Number df = exp(-p[model.rate_index()] * T);
            model.simulate(p, grid, z.data(), s.data());
            Number x = product.payoff(s.data());
            if (cfg.antithetic) {
                for (auto& v : z) v = -v;
                model.simulate(p, grid, z.data(), s.data());
                x = 0.5 * (x + product.payoff(s.data()));
            }
            const Number y = df * x;
            tape.backward(y.index());
            m.add(y.value());
            tape.rewind();
        }
        Part part{m, std::vector<double>(np)};
        for (std::size_t j = 0; j < np; ++j) part.adj[j] = p[j].adjoint();
        parts[c] = std::move(part);
        tape.clear();
    });
    GreeksResult r;
    Moments tot;
    r.values.assign(np, 0.0);
    for (const auto& part : parts) {
        tot.merge(part.m);
        for (std::size_t j = 0; j < np; ++j) r.values[j] += part.adj[j];
    }
    for (auto& v : r.values) v /= tot.n;
    r.samples = static_cast<std::size_t>(tot.n);
    r.price = tot.sx / tot.n;
    r.std_error = std::sqrt(std::max(tot.sxx / tot.n - r.price * r.price, 0.0) / (tot.n - 1));
    r.names = model.param_names();
    r.seconds = seconds_since(t0);
    return r;
}

GreeksResult mc_greeks_bump(const Model& model, const Product& product, const MCConfig& cfg, double rel_bump) {
    const auto t0 = Clock::now();
    const std::vector<double> p0 = model.params();
    const Moments base = run_plain(model, p0, product, nullptr, cfg);
    GreeksResult r;
    r.samples = static_cast<std::size_t>(base.n);
    r.price = base.sx / base.n;
    r.std_error = std::sqrt(std::max(base.sxx / base.n - r.price * r.price, 0.0) / (base.n - 1));
    for (std::size_t j = 0; j < p0.size(); ++j) {
        const double h = rel_bump * std::max(std::abs(p0[j]), 0.01);
        std::vector<double> up = p0, dn = p0;
        up[j] += h;
        dn[j] -= h;
        const double vu = run_plain(model, up, product, nullptr, cfg).sx / base.n;
        const double vd = run_plain(model, dn, product, nullptr, cfg).sx / base.n;
        r.values.push_back((vu - vd) / (2 * h));
    }
    r.names = model.param_names();
    r.seconds = seconds_since(t0);
    return r;
}

MCResult mc_delta_lr(const BlackScholes& model, const Product& product, const MCConfig& cfg) {
    if (product.times().size() != 1) throw std::invalid_argument("likelihood-ratio delta needs one observation");
    const auto t0 = Clock::now();
    const std::vector<double> p = model.params();
    const double S0 = p[0], vol = p[3], T = product.maturity();
    const Pricer pr(model, product, p);
    const std::size_t nc = chunks_for(cfg);
    std::vector<Moments> parts(nc);
    for_each_chunk(nc, cfg.threads, [&](std::size_t c) {
        NormalRng rng(cfg.seed, c);
        double z, s;
        Moments m;
        for (std::size_t i = 0, n = paths_in(cfg, c); i < n; ++i) {
            z = rng.normal();
            model.simulate(p, pr.grid, &z, &s);
            // d/dS0 of the lognormal density of S_T gives the score z / (S0 vol sqrt(T))
            double w = product.payoff(&s) * z;
            if (cfg.antithetic) {
                const double za = -z;
                model.simulate(p, pr.grid, &za, &s);
                w = 0.5 * (w + product.payoff(&s) * za);
            }
            m.add(pr.df * w / (S0 * vol * std::sqrt(T)));
        }
        parts[c] = m;
    });
    Moments tot;
    for (const auto& m : parts) tot.merge(m);
    MCResult r;
    r.samples = static_cast<std::size_t>(tot.n);
    r.price = tot.sx / tot.n;
    r.std_error = std::sqrt(std::max(tot.sxx / tot.n - r.price * r.price, 0.0) / (tot.n - 1));
    r.seconds = seconds_since(t0);
    return r;
}

}  // namespace qpl
