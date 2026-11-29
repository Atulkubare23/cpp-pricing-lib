// Closed-form prices used as references in the tests and benchmarks.
#pragma once

#include <vector>

namespace qpl {

struct BSGreeks {
    double price, delta, gamma, vega, theta, rho;
};

// Black-Scholes-Merton with continuous dividend yield q. Theta is per year of calendar
// time; vega and rho are per unit (multiply by 0.01 for one vol point or 1%).
BSGreeks bs_greeks(double S, double K, double T, double r, double q, double vol, bool call);
double bs_price(double S, double K, double T, double r, double q, double vol, bool call);
double bs_digital(double S, double K, double T, double r, double q, double vol, bool call);
double bs_implied_vol(double price, double S, double K, double T, double r, double q, bool call);

// Down-and-out call, barrier monitored continuously (Merton 1973; Reiner & Rubinstein 1991).
double barrier_down_out_call(double S, double K, double B, double T, double r, double q, double vol);

// Geometric-average Asian on the given fixing times: the geometric mean is lognormal.
double asian_geometric(double S, double K, const std::vector<double>& times, double r, double q, double vol, bool call);

// Heston European call or put by Lewis's single-integral formula with the "little trap"
// characteristic function, integrated with Gauss-Legendre panels.
double heston_price(double S, double K, double T, double r, double q, double v0, double kappa, double theta,
                    double xi, double rho, bool call);

}  // namespace qpl
