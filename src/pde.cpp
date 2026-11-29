#include "qpl/pde.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace qpl {
namespace {

// Solve a tridiagonal system in place (Thomas algorithm). lo[0] and up[n-1] are unused.
void thomas(std::vector<double> lo, std::vector<double> di, std::vector<double> up, std::vector<double>& rhs) {
    const std::size_t n = di.size();
    for (std::size_t i = 1; i < n; ++i) {
        const double w = lo[i] / di[i - 1];
        di[i] -= w * up[i - 1];
        rhs[i] -= w * rhs[i - 1];
    }
    rhs[n - 1] /= di[n - 1];
    for (std::size_t i = n - 1; i-- > 0;) rhs[i] = (rhs[i] - up[i] * rhs[i + 1]) / di[i];
}

// Payoff averaged over the cell [x - dx/2, x + dx/2] in log-space.
double cell_payoff(double x, double dx, double K, bool call) {
    const double lo = x - 0.5 * dx, hi = x + 0.5 * dx, lk = std::log(K);
    if (call) {
        const double a = std::max(lo, lk);
        return a >= hi ? 0.0 : (std::exp(hi) - std::exp(a) - K * (hi - a)) / dx;
    }
    const double b = std::min(hi, lk);
    return b <= lo ? 0.0 : (K * (b - lo) - (std::exp(b) - std::exp(lo))) / dx;
}

struct Spec {
    double K, T, r, q, vol;
    bool call, american;
    bool lo_barrier, hi_barrier;   // Dirichlet zero at that end (knocked out)
};

PDEResult solve(const Spec& sp, const std::vector<double>& x, std::size_t i0, const PDEConfig& cfg) {
    const std::size_t n = x.size();
    const double dx = x[1] - x[0];
    const double a = 0.5 * sp.vol * sp.vol, b = sp.r - sp.q - a, c = -sp.r;
    const double al = a / (dx * dx) - b / (2 * dx), be = -2 * a / (dx * dx) + c, ga = a / (dx * dx) + b / (2 * dx);
    std::vector<double> V(n), intrinsic(n);
    for (std::size_t i = 0; i < n; ++i) {
        V[i] = cell_payoff(x[i], dx, sp.K, sp.call);
        intrinsic[i] = std::max(sp.call ? std::exp(x[i]) - sp.K : sp.K - std::exp(x[i]), 0.0);
    }
    if (sp.lo_barrier) V.front() = 0.0;
    if (sp.hi_barrier) V.back() = 0.0;

    auto boundary = [&](double tau, bool top) {
        if ((top && sp.hi_barrier) || (!top && sp.lo_barrier)) return 0.0;
        const double S = std::exp(top ? x.back() : x.front());
        const double fwd = S * std::exp(-sp.q * tau) - sp.K * std::exp(-sp.r * tau);
        double v = sp.call ? (top ? fwd : 0.0) : (top ? 0.0 : -fwd);
        if (sp.american) v = std::max(v, sp.call ? (top ? S - sp.K : 0.0) : (top ? 0.0 : sp.K - S));
        return std::max(v, 0.0);
    };

    // one theta-scheme step of size dt from tau to tau + dt
    std::vector<double> lo(n), di(n), up(n), rhs(n);
    auto step = [&](double tau, double dt, double theta) {
        for (std::size_t i = 1; i + 1 < n; ++i) {
            const double LV = al * V[i - 1] + be * V[i] + ga * V[i + 1];
            rhs[i] = V[i] + (1 - theta) * dt * LV;
            lo[i] = -theta * dt * al;
            di[i] = 1 - theta * dt * be;
            up[i] = -theta * dt * ga;
        }
        lo[0] = up[0] = 0.0;
        di[0] = 1.0;
        rhs[0] = boundary(tau + dt, false);
        lo[n - 1] = up[n - 1] = 0.0;
        di[n - 1] = 1.0;
        rhs[n - 1] = boundary(tau + dt, true);
        thomas(lo, di, up, rhs);
        V.swap(rhs);
        if (sp.american)
            for (std::size_t i = 0; i < n; ++i) V[i] = std::max(V[i], intrinsic[i]);
    };

    const int nt = cfg.time_steps;
    const double dt = sp.T / nt;
    double tau = 0.0, v_prev = 0.0;
    for (int k = 0; k < nt; ++k) {
        if (k == nt - 1) v_prev = V[i0];
        if (k < cfg.rannacher) {
            step(tau, 0.5 * dt, 1.0);
            step(tau + 0.5 * dt, 0.5 * dt, 1.0);
        } else {
            step(tau, dt, 0.5);
        }
        tau += dt;
    }
    const double S = std::exp(x[i0]);
    const double vx = (V[i0 + 1] - V[i0 - 1]) / (2 * dx), vxx = (V[i0 + 1] - 2 * V[i0] + V[i0 - 1]) / (dx * dx);
    return PDEResult{V[i0], vx / S, (vxx - vx) / (S * S), -(V[i0] - v_prev) / dt};
}

}  // namespace

PDEResult pde_vanilla(double S, double K, double T, double r, double q, double vol, bool call, bool american,
                      const PDEConfig& cfg) {
    const int N = cfg.space_steps + (cfg.space_steps % 2);
    const double W = std::max(cfg.width * vol * std::sqrt(T), 0.5), dx = 2 * W / N, x0 = std::log(S);
    std::vector<double> x(N + 1);
    for (int i = 0; i <= N; ++i) x[i] = x0 + (i - N / 2) * dx;
    return solve(Spec{K, T, r, q, vol, call, american, false, false}, x, N / 2, cfg);
}

PDEResult pde_knock_out(double S, double K, double T, double r, double q, double vol, double barrier, bool up,
                        bool call, const PDEConfig& cfg) {
    if ((up && S >= barrier) || (!up && S <= barrier)) return PDEResult{0, 0, 0, 0};
    const double W = std::max(cfg.width * vol * std::sqrt(T), 0.5);
    const double target = 2 * W / cfg.space_steps, x0 = std::log(S), xb = std::log(barrier);
    const int m = std::max(2, static_cast<int>(std::round(std::abs(x0 - xb) / target)));
    const double dx = std::abs(x0 - xb) / m;
    const int far = std::max(2, static_cast<int>(std::ceil(W / dx)));
    std::vector<double> x;
    std::size_t i0;
    if (!up) {   // barrier at the bottom
        for (int i = 0; i <= m + far; ++i) x.push_back(xb + i * dx);
        i0 = m;
    } else {     // barrier at the top: x0 - far dx ... x0 ... x0 + m dx = barrier
        for (int i = 0; i <= far + m; ++i) x.push_back(x0 + (i - far) * dx);
        x.back() = xb;
        i0 = far;
    }
    return solve(Spec{K, T, r, q, vol, call, false, !up, up}, x, i0, cfg);
}

TreeResult tree_leisen_reimer(double S, double K, double T, double r, double q, double vol, bool call, bool american,
                              int steps) {
    const int n = steps % 2 ? steps : steps + 1;
    const double dt = T / n, sT = vol * std::sqrt(T);
    const double d1 = (std::log(S / K) + (r - q + 0.5 * vol * vol) * T) / sT, d2 = d1 - sT;
    auto h = [n](double z) {
        const double t = z / (n + 1.0 / 3.0 + 0.1 / (n + 1));
        return 0.5 + std::copysign(0.5, z) * std::sqrt(1.0 - std::exp(-t * t * (n + 1.0 / 6.0)));
    };
    const double pp = h(d1), p = h(d2), g = std::exp((r - q) * dt);
    const double u = g * pp / p, d = (g - p * u) / (1 - p), disc = std::exp(-r * dt);
    std::vector<double> V(n + 1);
    for (int j = 0; j <= n; ++j) {
        const double ST = S * std::pow(u, j) * std::pow(d, n - j);
        V[j] = std::max(call ? ST - K : K - ST, 0.0);
    }
    double vu = 0, vd = 0;
    for (int i = n - 1; i >= 0; --i) {
        for (int j = 0; j <= i; ++j) {
            V[j] = disc * (p * V[j + 1] + (1 - p) * V[j]);
            if (american) {
                const double Sij = S * std::pow(u, j) * std::pow(d, i - j);
                V[j] = std::max(V[j], call ? Sij - K : K - Sij);
            }
        }
        if (i == 1) {
            vd = V[0];
            vu = V[1];
        }
    }
    return TreeResult{V[0], (vu - vd) / (S * u - S * d)};
}

}  // namespace qpl
