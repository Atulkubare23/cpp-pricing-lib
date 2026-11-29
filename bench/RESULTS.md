# Benchmarks

4 hardware threads, compiler 13.3.0

## Monte Carlo throughput

| Product | Model | Steps | Paths | 1 thread | 4 threads | Paths/s (all threads) |
|---|---|---|---|---|---|---|
| European | BlackScholes | 1 | 2000000 | 0.207s | 0.044s | 90.26M |
| Asian (52 fixings) | BlackScholes | 52 | 200000 | 0.551s | 0.148s | 2.71M |
| European | Heston | 252 | 100000 | 2.531s | 0.721s | 0.28M |

## Thread scaling (Heston, 252 steps, 100,000 paths)

| Threads | Seconds | Speed-up | Same price |
|---|---|---|---|
| 1 | 2.432 | 1.00x | yes |
| 2 | 1.293 | 1.88x | yes |
| 3 | 0.887 | 2.74x | yes |
| 4 | 0.631 | 3.85x | yes |

## Variance reduction (arithmetic Asian, 52 fixings, 100,000 paths)

| Method | Price | Std error | Seconds | Efficiency vs plain |
|---|---|---|---|---|
| Plain | 5.25108 | 0.02424 | 0.072 | 1x |
| Antithetic | 5.25319 | 0.01255 | 0.093 | 3x |
| Antithetic + geometric control variate | 5.25762 | 0.00047 | 0.111 | 1715x |

## Greeks: AAD vs bump-and-reprice (1 thread, cost in multiples of one pricing)

| Case | Inputs | Price only | AAD | Bump (central) | AAD cost | Bump cost | Max rel. diff |
|---|---|---|---|---|---|---|---|
| European, Black-Scholes | 4 | 0.015s | 0.060s | 0.188s | 3.9x | 12.1x | 4.1e-06 |
| Asian (12), Heston | 8 | 0.147s | 0.550s | 2.094s | 3.7x | 14.3x | 2.4e-04 |
| Asian (52), 1 vol buckets | 4 | 0.075s | 0.235s | 0.547s | 3.1x | 7.3x | 1.0e-05 |
| Asian (52), 2 vol buckets | 5 | 0.064s | 0.205s | 0.717s | 3.2x | 11.2x | 2.5e-07 |
| Asian (52), 4 vol buckets | 7 | 0.067s | 0.206s | 1.101s | 3.1x | 16.4x | 1.0e-05 |
| Asian (52), 8 vol buckets | 11 | 0.064s | 0.206s | 1.487s | 3.2x | 23.2x | 1.4e-05 |
| Asian (52), 13 vol buckets | 16 | 0.059s | 0.193s | 2.072s | 3.3x | 34.9x | 3.1e-05 |
| Asian (52), 26 vol buckets | 29 | 0.066s | 0.196s | 3.963s | 3.0x | 60.4x | 1.2e-06 |
| Asian (52), 52 vol buckets | 55 | 0.070s | 0.159s | 9.933s | 2.3x | 141.6x | 2.1e-04 |

## Crank-Nicolson convergence (European call; space steps = time steps)

| Steps | Price | Error | Ratio | Delta error | Gamma error | Seconds |
|---|---|---|---|---|---|---|
| 50 | 9.23157851 | 4.57e-03 |  | 5.2e-04 | 5.5e-07 | 0.0000 |
| 100 | 9.22816712 | 1.16e-03 | 3.93 | 1.3e-04 | 1.4e-09 | 0.0002 |
| 200 | 9.22729702 | 2.92e-04 | 3.98 | 3.2e-05 | 8.6e-09 | 0.0007 |
| 400 | 9.22707846 | 7.29e-05 | 3.99 | 8.1e-06 | 2.7e-09 | 0.0026 |
| 800 | 9.22702375 | 1.82e-05 | 3.99 | 2.0e-06 | 7.0e-10 | 0.0104 |
| 1600 | 9.22701007 | 4.56e-06 | 3.99 | 5.1e-07 | 1.8e-10 | 0.0426 |

## American put (S = K = 100, 1 year, r = 5%, q = 2%, vol 20%)

| Method | Price | Seconds |
|---|---|---|
| Leisen-Reimer tree, 4,001 steps | 6.660667 | 0.211 |
| Crank-Nicolson + projection, 800 x 2,000 | 6.660416 | 0.026 |
| European (closed form) | 6.330081 | |

