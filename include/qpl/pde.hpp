// Finite differences for one-factor Black-Scholes: Crank-Nicolson in x = ln S, with
// Rannacher start-up steps, cell-averaged payoffs (so the strike's kink does not cost an
// order of convergence), early exercise by projection, and knock-out barriers placed
// exactly on a grid boundary.
#pragma once

namespace qpl {

struct PDEConfig {
    int space_steps = 400;
    int time_steps = 400;
    double width = 5.0;     // grid half-width in standard deviations of ln S at maturity
    int rannacher = 2;      // first CN steps replaced by two implicit half-steps each
};

struct PDEResult {
    double price, delta, gamma, theta;
};

PDEResult pde_vanilla(double S, double K, double T, double r, double q, double vol, bool call, bool american,
                      const PDEConfig& cfg = {});

// Knock-out call or put with a continuously monitored barrier.
PDEResult pde_knock_out(double S, double K, double T, double r, double q, double vol, double barrier, bool up,
                        bool call, const PDEConfig& cfg = {});

struct TreeResult {
    double price, delta;
};

// Leisen-Reimer binomial tree (Peizer-Pratt inversion): smooth, second-order convergence
// for vanillas, and the usual reference for American options. `steps` is made odd.
TreeResult tree_leisen_reimer(double S, double K, double T, double r, double q, double vol, bool call, bool american,
                              int steps);

}  // namespace qpl
