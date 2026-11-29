# qpl: a C++ derivatives pricing library

Most desk-quant and strats roles ask for C++, and my other projects are all Python. I built
this library to show I can design one properly. It has:

- **A clean design:** models, products and pricing engines kept separate.
- **Several engines:** Monte Carlo, Crank-Nicolson finite differences, trees, and analytic
  formulas.
- **Greeks by adjoint differentiation (AAD):** every sensitivity from one backward pass.
- **Bit-for-bit reproducible multithreading.**
- **Tests and benchmarks:** C++ and Python tests, sanitizers, CI on two compilers, and
  measured performance.
- **Python bindings** via pybind11.

About 2,000 lines of C++17, with no dependencies beyond the standard library (and pybind11
for the bindings).

![AAD vs bump](docs/aad_vs_bump.png)

## Headline numbers

All measured on a 4-thread Linux container with g++ 13, `-O3`. The full tables are in
[bench/RESULTS.md](bench/RESULTS.md).

| | |
|---|---|
| Every Greek of a 52-fixing Asian with 55 inputs (spot, rate, dividend, 52 vol buckets) | **AAD 2.3×** the cost of one price, against **142×** for bump-and-reprice |
| Adjoint and bumped Greeks on the same paths | agree within 2e-4 relative in every case, 1e-5 or better in most |
| Arithmetic Asian, control variate on the geometric Asian | standard error 0.024 → 0.00047; **~1,700×** more efficient than plain Monte Carlo |
| Black-Scholes European, 2 million antithetic pairs | 0.044s on 4 threads (90 million simulated paths a second) |
| Heston, 252 steps, 100,000 paths | 3.85× faster on 4 threads, **bit-identical** price on any thread count |
| Crank-Nicolson European call | error ratio 3.99 per grid doubling (second order); 4.6e-6 at 1,600 steps in 0.04s |
| American put: PDE vs Leisen-Reimer tree (4,001 steps) | 6.66042 vs 6.66067, in 0.026s vs 0.21s |

---

## Using it

```cpp
#include "qpl/mc.hpp"
using namespace qpl;

Heston model(/*spot*/ 100, /*r*/ 0.05, /*q*/ 0.02, /*v0*/ 0.04, /*kappa*/ 2, /*theta*/ 0.04, /*xi*/ 0.25, /*rho*/ -0.7);
AsianArithmetic asian(/*K*/ 100, /*T*/ 1.0, /*fixings*/ 12, /*call*/ true);
MCConfig cfg;  cfg.paths = 100000;

GreeksResult g = mc_greeks_aad(model, asian, cfg);   // price + d/d(every model parameter)
// g.names = {spot, rate, div, v0, kappa, theta, xi, rho}
```

```python
import qpl

model = qpl.Heston(spot=100, rate=0.05, div=0.02, v0=0.04, kappa=2, theta=0.04, xi=0.25, rho=-0.7)
res = qpl.mc_greeks_aad(model, qpl.AsianArithmetic(100, 1.0, 12), qpl.MCConfig(paths=100_000))
res["price"], res["greeks"]["v0"]

qpl.pde_vanilla(100, 100, 1.0, 0.05, 0.02, 0.2, call=False, american=True)   # American put
qpl.bs_price(100, np.linspace(80, 120, 41), 1.0, 0.05, 0.02, 0.2)           # vectorised over numpy arrays
```

## Design

```mermaid
flowchart LR
    M["Model<br/>BlackScholes, Heston,<br/>BlackScholesTermVol"] --> E
    P["Product<br/>European, Digital, Asian<br/>(arith/geo), KnockOut"] --> E
    E["Monte Carlo engine<br/>price, control variate,<br/>AAD Greeks, bump Greeks,<br/>likelihood-ratio delta"]
    A["aad::Number<br/>tape-based reverse mode"] --> E
    F["Finite differences<br/>Crank-Nicolson +<br/>Rannacher"] --- T["Leisen-Reimer tree"]
    C["Closed forms<br/>BS, barrier, geometric Asian,<br/>Heston (Lewis)"] -.reference.- E
    C -.reference.- F
```

- **A model** turns a vector of standard normals into the spot at the dates a product asks
  for. Its parameters are passed in as a vector, so the AAD engine can hand it
  tape-recorded copies and the bump engine shifted ones.
- **A product** maps those spots to a payoff.
- **Engines** combine any model with any product.

The simulation and payoff code is written **once as a template** on the number type. Each
class exposes it through two virtual overloads, one for `double` (pricing) and one for
`aad::Number` (Greeks). So the code that prices is exactly the code that is differentiated.

| File | What's in it | Lines |
|---|---|---|
| `include/qpl/aad.hpp` | Tape, `Number` with its operators and functions, mark/rewind | 161 |
| `include/qpl/model.hpp` | Black-Scholes (exact steps), Heston (full-truncation log-Euler), term-structure vol | 203 |
| `include/qpl/product.hpp` | European, digital, arithmetic and geometric Asian, discrete knock-out barrier | 133 |
| `include/qpl/random.hpp`, `math.hpp` | Portable normal generator; normal CDF and its inverse | 88 |
| `src/mc.cpp` | Thread pool over chunks, antithetics, control variates, AAD and bump Greeks, likelihood ratio | 245 |
| `src/pde.cpp` | Crank-Nicolson with Rannacher, American projection, barriers, Leisen-Reimer tree | 167 |
| `src/analytic.cpp` | Black-Scholes and Greeks, digital, implied vol, barrier, geometric Asian, Heston | 142 |
| `python/bindings.cpp` | pybind11 module; heavy calls release the GIL | 166 |
| `tests/` | 19 C++ tests on a small harness of my own (no downloads at build time) | 332 |
| `bench/bench.cpp` | The benchmarks behind every number in this README | 211 |

## Adjoint Greeks (AAD)

Every operation on an `aad::Number` appends a node to a thread-local tape: up to two
argument indices and their local partial derivatives. A backward sweep from the result
pushes adjoints down the tape and gives ∂result/∂input for every input at once.

In Monte Carlo the tape would grow with every path, so the engine works path by path:

1. Put the model parameters on the tape and **set a mark**.
2. For each path, record the path and payoff, sweep backward to the mark, and **rewind**.
   The parameters' adjoints keep accumulating; everything else is discarded.

The tape never holds more than one path. Each thread has its own tape and its own copy of
the parameters, so threads never share state.

The result is the chart at the top. Bump-and-reprice costs 2n + 1 valuations for n
inputs, and AAD costs 2–4 valuations however many inputs there are. At 55 inputs that is
2.3× against 142×.

Two limits I ran into and documented:

- **Pathwise methods can't see a jump.** A digital pays 0 or 1, so its derivative along
  any path is zero, and AAD returns delta = 0, which a test checks on purpose.
  `mc_delta_lr` uses the likelihood-ratio method instead, weighting the payoff by the
  derivative of the log-density, z/(S₀σ√T). It matches the closed-form digital delta to
  within its standard error.
- **Kinks in the simulation scheme.** In Heston, AAD and bumping agree to five figures
  when the Feller condition holds (2κθ/ξ² = 2.56). When it fails (ξ = 0.5, ratio 0.64),
  the variance keeps hitting zero and full truncation puts a kink in the path. There the
  pathwise derivative and a finite bump differ by up to about 4%, for example
  ∂/∂ρ = 0.226 vs 0.217. That's not an AAD bug: the discretised path itself isn't
  differentiable at those points. The test suite uses Feller-satisfying parameters for the
  AAD-vs-bump check, and the comment there explains why.

## Monte Carlo

- **Reproducible on any thread count.** Paths are split into fixed chunks of 4,096.
  Chunk k always uses random stream k, and chunk results are combined in chunk order. One
  thread and eight threads give the same price to the last bit, and a test checks it.
- **Portable random numbers.** `std::normal_distribution` is implemented differently in
  libstdc++ and libc++, so the same seed gives different paths on different compilers.
  I take raw 64-bit output from `mt19937_64`, whose sequence is fixed by the standard, and
  map it through an inverse normal CDF polished to machine precision.
- **Variance reduction.**
  - Antithetic pairs make the Asian 3× more efficient.
  - Adding the geometric Asian as a control variate (closed form under Black-Scholes,
    with the coefficient β = cov/var estimated on the same paths) makes it ~1,700× more
    efficient. The two averages are almost perfectly correlated.

![Variance reduction](docs/variance_reduction.png)
![Thread scaling](docs/thread_scaling.png)

## Finite differences

Crank-Nicolson in x = ln S, with three refinements that each fix a specific problem:

- **Cell-averaged payoff.** Each node starts from the payoff averaged over its cell, so
  the strike's kink doesn't cost an order of convergence. The price error falls exactly
  4× per grid doubling.
- **Rannacher start-up.** The first two steps are replaced by implicit half-steps. With
  cell averaging the price barely changes, but gamma comes out about 20× more accurate
  at most grid sizes (between 4.5× and 500×), because plain Crank-Nicolson leaves
  high-frequency noise in the second derivative.
- **Barriers on the grid boundary.** For a knock-out, the grid ends exactly at the
  barrier with V = 0 there, and is spaced so the spot is a node. It matches the closed
  form within 2e-4.
- **Early exercise** is by projection onto the payoff after each step. It agrees with a
  4,001-step Leisen-Reimer tree to 3e-4 and runs 8× faster.

![PDE convergence](docs/pde_convergence.png)

The barrier test also checks the **Broadie-Glasserman-Kou correction**. Monte Carlo with a
weekly-monitored up-and-out barrier at 120 matches the continuous-barrier PDE once its
barrier is shifted to 120·e^{0.5826 σ √(T/52)}.

## Testing

| Suite | What it covers |
|---|---|
| **C++ (19 tests)** | Inverse normal; RNG streams; AAD against hand derivatives (including tape rewind); Black-Scholes Greeks against finite differences; Heston tending to Black-Scholes; closed-form limits; MC against closed forms; thread determinism; variance reduction; AAD against bumping and closed form; Heston MC against the semi-closed form; all 8 Heston Greeks by AAD against bumping; bucketed vegas summing to the flat vega; likelihood-ratio digital delta; PDE second-order convergence and Greeks; American put against the tree; barriers against the closed form; discrete barrier against the BGK-shifted PDE |
| **Python (6 tests)** | Vectorised pricing and parity; MC; AAD against bumping through the bindings; control variate and thread determinism; PDE, tree and barrier; two Python threads running Monte Carlo at once (the GIL is released) |
| **Sanitizers** | The C++ suite runs clean under AddressSanitizer and UndefinedBehaviorSanitizer |
| **Compilers** | g++ 13 and clang 18, warning-free with `-Wall -Wextra -Wpedantic -Wshadow` |
| **CI** | [GitHub Actions](.github/workflows/ci.yml) runs all of the above on both compilers, plus a `pip install .` job that tests the installed package |

## Building

```bash
pip install pybind11 numpy pytest
```

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
```

```bash
cmake --build build -j
```

```bash
ctest --test-dir build --output-on-failure
```

```bash
python -m pytest
```

```bash
./build/qpl_bench bench/results.json > bench/RESULTS.md && python scripts/make_charts.py
```

The CMake build puts the Python module in `python/qpl/`, and `pytest.ini` points Python
there. To install it as a package instead, run `pip install .`, which builds the module
through scikit-build-core. `-DQPL_PYTHON=OFF` builds only the C++ library, tests and
benchmarks.

## What I'd add next

- **Quasi-random numbers:** Sobol points with a Brownian-bridge path construction.
- **Least-squares Monte Carlo** for American and callable products, so the Monte Carlo
  engine can do early exercise too.
- **A local-vol model**, using the Dupire surface from my
  [vol-surface-lab](https://github.com/Atulkubare23/vol-surface-lab).
- **Faster AAD:** expression templates (fewer nodes per operation) and checkpointing for
  long Heston paths.
- **Worst-of autocallable:** the phoenix from my
  [autocall-pricer](https://github.com/Atulkubare23/autocall-pricer), with its 3-asset
  Greeks by AAD.

## References

- M. Joshi, *C++ Design Patterns and Derivatives Pricing*, Cambridge, 2008.
- A. Savine, *Modern Computational Finance: AAD and Parallel Simulations*, Wiley, 2018.
- M. Giles and P. Glasserman, "Smoking adjoints: fast Monte Carlo Greeks", *Risk*, 2006.
- P. Glasserman, *Monte Carlo Methods in Financial Engineering*, Springer, 2003.
- R. Lord, R. Koekkoek and D. van Dijk, "A comparison of biased simulation schemes for stochastic volatility models", *Quantitative Finance*, 2010.
- M. Broadie, P. Glasserman and S. Kou, "A continuity correction for discrete barrier options", *Mathematical Finance*, 1997.
- D. Leisen and M. Reimer, "Binomial models for option valuation: examining and improving convergence", *Applied Mathematical Finance*, 1996.
- M. Giles and R. Carter, "Convergence analysis of Crank-Nicolson and Rannacher time-marching", *Journal of Computational Finance*, 2006.
- A. Lewis, *Option Valuation under Stochastic Volatility*, Finance Press, 2000.

— Atul Kubare
