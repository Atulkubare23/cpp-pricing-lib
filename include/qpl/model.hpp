// Models: how the underlying moves. A model turns a block of standard normals into the
// spot at each observation time a product asks for.
//
// The simulation code is written once as a template on the number type, and each model
// exposes it twice through virtual functions: for double (pricing) and for aad::Number
// (adjoint Greeks). Parameters are passed in as a vector so that the AAD engine can hand
// in tape-recorded copies, and the bump engine slightly shifted ones.
#pragma once

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "qpl/aad.hpp"

namespace qpl {

// Simulation grid: all time points, and where in it each observation time sits.
struct Grid {
    std::vector<double> t;              // starts at 0
    std::vector<std::size_t> obs;       // index into t of each observation time
};

class Model {
public:
    virtual ~Model() = default;
    virtual std::string name() const = 0;
    virtual std::vector<std::string> param_names() const = 0;
    virtual std::vector<double> params() const = 0;
    virtual std::size_t rate_index() const = 0;                 // which parameter is r
    virtual Grid grid(const std::vector<double>& obs_times) const = 0;
    virtual std::size_t normals(const Grid& g) const = 0;       // normals needed per path
    virtual void simulate(const std::vector<double>& p, const Grid& g, const double* z, double* spots) const = 0;
    virtual void simulate(const std::vector<aad::Number>& p, const Grid& g, const double* z, aad::Number* spots) const = 0;
    virtual std::unique_ptr<Model> clone() const = 0;
};

// Black-Scholes: dS/S = (r - q) dt + sigma dW. Steps between observation dates are exact.
class BlackScholes final : public Model {
public:
    BlackScholes(double spot, double rate, double div, double vol) : p_{spot, rate, div, vol} {}
    std::string name() const override { return "BlackScholes"; }
    std::vector<std::string> param_names() const override { return {"spot", "rate", "div", "vol"}; }
    std::vector<double> params() const override { return p_; }
    std::size_t rate_index() const override { return 1; }
    Grid grid(const std::vector<double>& obs) const override {
        Grid g{{0.0}, {}};
        for (double t : obs) {
            if (t > g.t.back()) g.t.push_back(t);
            g.obs.push_back(g.t.size() - 1);
        }
        return g;
    }
    std::size_t normals(const Grid& g) const override { return g.t.size() - 1; }
    void simulate(const std::vector<double>& p, const Grid& g, const double* z, double* s) const override { run(p, g, z, s); }
    void simulate(const std::vector<aad::Number>& p, const Grid& g, const double* z, aad::Number* s) const override { run(p, g, z, s); }
    std::unique_ptr<Model> clone() const override { return std::make_unique<BlackScholes>(*this); }

private:
    template <class T>
    void run(const std::vector<T>& p, const Grid& g, const double* z, T* s) const {
        using std::exp;
        using std::sqrt;
        const T& vol = p[3];
        const T drift = p[1] - p[2] - 0.5 * vol * vol;
        T x = p[0];
        std::size_t k = 0;
        for (std::size_t i = 1; i < g.t.size(); ++i) {
            const double dt = g.t[i] - g.t[i - 1];
            x = x * exp(drift * dt + vol * std::sqrt(dt) * z[i - 1]);
            while (k < g.obs.size() && g.obs[k] == i) s[k++] = x;
        }
        while (k < g.obs.size()) s[k++] = p[0];      // observation at t = 0
    }
    std::vector<double> p_;
};

// Heston: dS/S = (r - q) dt + sqrt(v) dW1, dv = kappa (theta - v) dt + xi sqrt(v) dW2,
// corr(dW1, dW2) = rho. Log-Euler with full truncation (Lord, Koekkoek & van Dijk 2010),
// `steps_per_year` steps a year plus every observation date.
class Heston final : public Model {
public:
    Heston(double spot, double rate, double div, double v0, double kappa, double theta, double xi, double rho,
           int steps_per_year = 252)
        : p_{spot, rate, div, v0, kappa, theta, xi, rho}, spy_(steps_per_year) {}
    std::string name() const override { return "Heston"; }
    std::vector<std::string> param_names() const override {
        return {"spot", "rate", "div", "v0", "kappa", "theta", "xi", "rho"};
    }
    std::vector<double> params() const override { return p_; }
    std::size_t rate_index() const override { return 1; }
    Grid grid(const std::vector<double>& obs) const override {
        Grid g{{0.0}, {}};
        for (double t : obs) {
            const double t0 = g.t.back();
            if (t > t0) {
                const int n = std::max(1, static_cast<int>(std::ceil((t - t0) * spy_ - 1e-9)));
                for (int j = 1; j <= n; ++j) g.t.push_back(t0 + (t - t0) * j / n);
            }
            g.obs.push_back(g.t.size() - 1);
        }
        return g;
    }
    std::size_t normals(const Grid& g) const override { return 2 * (g.t.size() - 1); }
    void simulate(const std::vector<double>& p, const Grid& g, const double* z, double* s) const override { run(p, g, z, s); }
    void simulate(const std::vector<aad::Number>& p, const Grid& g, const double* z, aad::Number* s) const override { run(p, g, z, s); }
    std::unique_ptr<Model> clone() const override { return std::make_unique<Heston>(*this); }
    int steps_per_year() const { return spy_; }

private:
    template <class T>
    void run(const std::vector<T>& p, const Grid& g, const double* z, T* s) const {
        using std::exp;
        using std::log;
        using std::sqrt;
        const T &r = p[1], &q = p[2], &kappa = p[4], &theta = p[5], &xi = p[6], &rho = p[7];
        const T rho_c = sqrt(1.0 - rho * rho);
        T lnS = log(p[0]);
        T v = p[3];
        std::size_t k = 0;
        for (std::size_t i = 1; i < g.t.size(); ++i) {
            const double dt = g.t[i] - g.t[i - 1], sdt = std::sqrt(dt);
            const double z1 = z[2 * (i - 1)], z2 = z[2 * (i - 1) + 1];
            const T vp = max(v, 0.0);
            const T sv = sqrt(vp);
            lnS = lnS + (r - q - 0.5 * vp) * dt + sv * (sdt * z1);
            v = v + kappa * (theta - vp) * dt + xi * sv * sdt * (rho * z1 + rho_c * z2);
            while (k < g.obs.size() && g.obs[k] == i) s[k++] = exp(lnS);
        }
        while (k < g.obs.size()) s[k++] = p[0];
    }
    std::vector<double> p_;
    int spy_;
};

// Black-Scholes with a piecewise-constant vol term structure: vol_k applies on
// (t_{k-1}, t_k]. Each bucket is its own parameter, so a product's sensitivity to every
// bucket ("bucketed vega") comes out of one AAD sweep. Used to show how AAD's cost stays
// flat as the number of inputs grows while bump-and-reprice grows linearly.
class BlackScholesTermVol final : public Model {
public:
    BlackScholesTermVol(double spot, double rate, double div, std::vector<double> bucket_ends, std::vector<double> vols)
        : ends_(std::move(bucket_ends)), p_{spot, rate, div} {
        if (vols.size() != ends_.size()) throw std::invalid_argument("one vol per bucket");
        p_.insert(p_.end(), vols.begin(), vols.end());
    }
    std::string name() const override { return "BlackScholesTermVol"; }
    std::vector<std::string> param_names() const override {
        std::vector<std::string> n{"spot", "rate", "div"};
        for (std::size_t k = 0; k < ends_.size(); ++k) n.push_back("vol_" + std::to_string(k + 1));
        return n;
    }
    std::vector<double> params() const override { return p_; }
    std::size_t rate_index() const override { return 1; }
    Grid grid(const std::vector<double>& obs) const override {
        std::vector<double> t{0.0};
        t.insert(t.end(), obs.begin(), obs.end());
        for (double e : ends_)
            if (e < obs.back()) t.push_back(e);
        std::sort(t.begin(), t.end());
        t.erase(std::unique(t.begin(), t.end(), [](double a, double b) { return std::abs(a - b) < 1e-12; }), t.end());
        Grid g{t, {}};
        for (double o : obs)
            for (std::size_t i = 0; i < t.size(); ++i)
                if (std::abs(t[i] - o) < 1e-12) {
                    g.obs.push_back(i);
                    break;
                }
        return g;
    }
    std::size_t normals(const Grid& g) const override { return g.t.size() - 1; }
    void simulate(const std::vector<double>& p, const Grid& g, const double* z, double* s) const override { run(p, g, z, s); }
    void simulate(const std::vector<aad::Number>& p, const Grid& g, const double* z, aad::Number* s) const override { run(p, g, z, s); }
    std::unique_ptr<Model> clone() const override { return std::make_unique<BlackScholesTermVol>(*this); }

private:
    std::size_t bucket(double t_mid) const {
        for (std::size_t k = 0; k < ends_.size(); ++k)
            if (t_mid <= ends_[k]) return k;
        return ends_.size() - 1;
    }
    template <class T>
    void run(const std::vector<T>& p, const Grid& g, const double* z, T* s) const {
        using std::exp;
        T x = p[0];
        const T carry = p[1] - p[2];
        std::size_t k = 0;
        for (std::size_t i = 1; i < g.t.size(); ++i) {
            const double dt = g.t[i] - g.t[i - 1];
            const T& vol = p[3 + bucket(0.5 * (g.t[i] + g.t[i - 1]))];
            x = x * exp((carry - 0.5 * vol * vol) * dt + vol * (std::sqrt(dt) * z[i - 1]));
            while (k < g.obs.size() && g.obs[k] == i) s[k++] = x;
        }
        while (k < g.obs.size()) s[k++] = p[0];
    }
    std::vector<double> ends_;
    std::vector<double> p_;
};

}  // namespace qpl
