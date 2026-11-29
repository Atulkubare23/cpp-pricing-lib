#include "qpl/analytic.hpp"

#include <cmath>
#include <complex>
#include <stdexcept>

#include "qpl/math.hpp"

namespace qpl {

BSGreeks bs_greeks(double S, double K, double T, double r, double q, double vol, bool call) {
    const double sT = vol * std::sqrt(T);
    const double d1 = (std::log(S / K) + (r - q + 0.5 * vol * vol) * T) / sT;
    const double d2 = d1 - sT;
    const double dq = std::exp(-q * T), dr = std::exp(-r * T);
    const double cp = call ? 1.0 : -1.0;
    BSGreeks g;
    g.price = cp * (S * dq * norm_cdf(cp * d1) - K * dr * norm_cdf(cp * d2));
    g.delta = cp * dq * norm_cdf(cp * d1);
    g.gamma = dq * norm_pdf(d1) / (S * sT);
    g.vega = S * dq * norm_pdf(d1) * std::sqrt(T);
    g.theta = -S * dq * norm_pdf(d1) * vol / (2.0 * std::sqrt(T)) - cp * r * K * dr * norm_cdf(cp * d2) +
              cp * q * S * dq * norm_cdf(cp * d1);
    g.rho = cp * K * T * dr * norm_cdf(cp * d2);
    return g;
}

double bs_price(double S, double K, double T, double r, double q, double vol, bool call) {
    return bs_greeks(S, K, T, r, q, vol, call).price;
}

double bs_digital(double S, double K, double T, double r, double q, double vol, bool call) {
    const double sT = vol * std::sqrt(T);
    const double d2 = (std::log(S / K) + (r - q - 0.5 * vol * vol) * T) / sT;
    return std::exp(-r * T) * norm_cdf(call ? d2 : -d2);
}

double bs_implied_vol(double price, double S, double K, double T, double r, double q, bool call) {
    double lo = 1e-6, hi = 5.0;
    for (int i = 0; i < 200; ++i) {
        const double mid = 0.5 * (lo + hi);
        (bs_price(S, K, T, r, q, mid, call) > price ? hi : lo) = mid;
    }
    return 0.5 * (lo + hi);
}

double barrier_down_out_call(double S, double K, double B, double T, double r, double q, double vol) {
    if (S <= B) return 0.0;
    const double sT = vol * std::sqrt(T);
    const double lam = (r - q + 0.5 * vol * vol) / (vol * vol);
    const double dq = std::exp(-q * T), dr = std::exp(-r * T);
    const double h = std::pow(B / S, 2.0 * lam), h2 = std::pow(B / S, 2.0 * lam - 2.0);
    if (B <= K) {
        const double y = std::log(B * B / (S * K)) / sT + lam * sT;
        const double cdi = S * dq * h * norm_cdf(y) - K * dr * h2 * norm_cdf(y - sT);
        return bs_price(S, K, T, r, q, vol, true) - cdi;
    }
    const double x1 = std::log(S / B) / sT + lam * sT;
    const double y1 = std::log(B / S) / sT + lam * sT;
    return S * dq * norm_cdf(x1) - K * dr * norm_cdf(x1 - sT) - S * dq * h * norm_cdf(y1) +
           K * dr * h2 * norm_cdf(y1 - sT);
}

double asian_geometric(double S, double K, const std::vector<double>& t, double r, double q, double vol, bool call) {
    const double n = static_cast<double>(t.size());
    double mean_t = 0.0, var = 0.0;
    for (double a : t) mean_t += a / n;
    for (double a : t)
        for (double b : t) var += std::min(a, b);
    var *= vol * vol / (n * n);
    const double mu = std::log(S) + (r - q - 0.5 * vol * vol) * mean_t;
    const double sd = std::sqrt(var), T = t.back(), dr = std::exp(-r * T);
    const double d2 = (mu - std::log(K)) / sd, d1 = d2 + sd;
    const double fwd = std::exp(mu + 0.5 * var);
    return call ? dr * (fwd * norm_cdf(d1) - K * norm_cdf(d2)) : dr * (K * norm_cdf(-d2) - fwd * norm_cdf(-d1));
}

namespace {
using cplx = std::complex<double>;

// E[exp(i u X)] for X = ln(F_T / F_0) under Heston (little-trap form).
cplx heston_cf(cplx u, double T, double v0, double kappa, double theta, double xi, double rho) {
    const cplx i(0.0, 1.0);
    const cplx b = kappa - i * rho * xi * u;
    const cplx d = std::sqrt(b * b + xi * xi * (i * u + u * u));
    const cplx g = (b - d) / (b + d);
    const cplx e = std::exp(-d * T);
    const cplx C = kappa * theta / (xi * xi) * ((b - d) * T - 2.0 * std::log((1.0 - g * e) / (1.0 - g)));
    const cplx D = (b - d) / (xi * xi) * (1.0 - e) / (1.0 - g * e);
    return std::exp(C + D * v0);
}

// 32-point Gauss-Legendre nodes and weights on [-1, 1], computed once by Newton's method.
struct GaussLegendre {
    static constexpr int n = 32;
    double x[n], w[n];
    GaussLegendre() {
        for (int k = 0; k < n; ++k) {
            double z = std::cos(kPi * (k + 0.75) / (n + 0.5)), dp = 0.0;
            for (int it = 0; it < 100; ++it) {
                double p0 = 1.0, p1 = z;
                for (int j = 2; j <= n; ++j) {
                    const double p2 = ((2.0 * j - 1.0) * z * p1 - (j - 1.0) * p0) / j;
                    p0 = p1;
                    p1 = p2;
                }
                dp = n * (z * p1 - p0) / (z * z - 1.0);
                const double dz = p1 / dp;
                z -= dz;
                if (std::abs(dz) < 1e-15) break;
            }
            x[k] = z;
            w[k] = 2.0 / ((1.0 - z * z) * dp * dp);
        }
    }
};
}  // namespace

double heston_price(double S, double K, double T, double r, double q, double v0, double kappa, double theta,
                    double xi, double rho, bool call) {
    static const GaussLegendre gl;
    const double F = S * std::exp((r - q) * T), dr = std::exp(-r * T);
    const double y = std::log(F / K);
    // Lewis: C = D (F - sqrt(F K)/pi * int_0^inf Re[e^{i u y} phi(u - i/2)] / (u^2 + 1/4) du)
    double integral = 0.0;
    const double panel = 2.0;
    for (int p = 0; p < 100; ++p) {
        const double a = p * panel, b = a + panel;
        double part = 0.0;
        for (int k = 0; k < GaussLegendre::n; ++k) {
            const double u = 0.5 * (b - a) * gl.x[k] + 0.5 * (a + b);
            const cplx val = std::exp(cplx(0.0, u * y)) * heston_cf(cplx(u, -0.5), T, v0, kappa, theta, xi, rho);
            part += gl.w[k] * val.real() / (u * u + 0.25);
        }
        integral += 0.5 * (b - a) * part;
        if (std::abs(part) < 1e-14 && p > 5) break;
    }
    const double c = dr * (F - std::sqrt(F * K) / kPi * integral);
    return call ? c : c - dr * (F - K);
}

}  // namespace qpl
