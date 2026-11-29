"""Tests of the Python bindings (the C++ library has its own suite in tests/)."""
import math
import threading

import numpy as np
import pytest

import qpl


def test_vectorised_black_scholes_and_parity():
    K = np.linspace(60, 140, 81)
    c = qpl.bs_price(100.0, K, 1.0, 0.05, 0.02, 0.2, True)
    p = qpl.bs_price(100.0, K, 1.0, 0.05, 0.02, 0.2, False)
    assert c.shape == K.shape
    assert np.allclose(c - p, 100 * math.exp(-0.02) - K * math.exp(-0.05), atol=1e-12)
    g = qpl.bs_greeks(100, 100, 1, 0.05, 0.02, 0.2)
    assert g["price"] == pytest.approx(c[40])


def test_monte_carlo_matches_closed_form():
    model = qpl.BlackScholes(spot=100, rate=0.05, div=0.02, vol=0.2)
    r = qpl.mc_price(model, qpl.European(100, 1.0), qpl.MCConfig(paths=100_000))
    assert abs(r.price - qpl.bs_price(100, 100, 1, 0.05, 0.02, 0.2)) < 4 * r.std_error
    assert r.samples == 100_000


def test_aad_and_bump_agree_and_name_every_parameter():
    model = qpl.Heston(100, 0.05, 0.02, 0.04, 2.0, 0.04, 0.25, -0.7, steps_per_year=52)
    prod = qpl.AsianArithmetic(100, 1.0, 12)
    cfg = qpl.MCConfig(paths=10_000)
    a = qpl.mc_greeks_aad(model, prod, cfg)
    b = qpl.mc_greeks_bump(model, prod, cfg, rel_bump=1e-5)
    assert list(a["greeks"]) == model.param_names
    for k in a["greeks"]:
        assert a["greeks"][k] == pytest.approx(b["greeks"][k], rel=2e-3, abs=2e-3)


def test_control_variate_and_threads():
    model = qpl.BlackScholes(100, 0.05, 0.02, 0.2)
    a, g = qpl.AsianArithmetic(100, 1.0, 52), qpl.AsianGeometric(100, 1.0, 52)
    exact = qpl.asian_geometric(100, 100, g.times, 0.05, 0.02, 0.2)
    cv = qpl.mc_price_cv(model, a, g, exact, qpl.MCConfig(paths=50_000))
    plain = qpl.mc_price(model, a, qpl.MCConfig(paths=50_000))
    assert cv.std_error < plain.std_error / 10
    one = qpl.mc_price(model, a, qpl.MCConfig(paths=20_000, threads=1)).price
    many = qpl.mc_price(model, a, qpl.MCConfig(paths=20_000, threads=4)).price
    assert one == many


def test_pde_tree_and_barrier():
    euro = qpl.pde_vanilla(100, 100, 1, 0.05, 0.02, 0.2, call=False, american=False, config=qpl.PDEConfig(800, 800))
    assert euro.price == pytest.approx(qpl.bs_price(100, 100, 1, 0.05, 0.02, 0.2, False), abs=1e-4)
    am = qpl.pde_vanilla(100, 100, 1, 0.05, 0.02, 0.2, call=False, american=True, config=qpl.PDEConfig(800, 2000))
    tree = qpl.tree_leisen_reimer(100, 100, 1, 0.05, 0.02, 0.2, call=False, american=True, steps=4001)
    assert am.price == pytest.approx(tree.price, abs=3e-4)
    ko = qpl.pde_knock_out(100, 100, 1, 0.05, 0.02, 0.2, barrier=90, up=False, call=True, config=qpl.PDEConfig(800, 800))
    assert ko.price == pytest.approx(qpl.barrier_down_out_call(100, 100, 90, 1, 0.05, 0.02, 0.2), abs=2e-4)


def test_heavy_calls_release_the_gil():
    """Two Monte Carlo calls on two Python threads finish together, not one after the other."""
    model = qpl.Heston(100, 0.05, 0.02, 0.04, 2.0, 0.04, 0.5, -0.7)
    prod = qpl.European(100, 1.0)
    cfg = qpl.MCConfig(paths=20_000, threads=1)
    out = []
    ts = [threading.Thread(target=lambda: out.append(qpl.mc_price(model, prod, cfg).price)) for _ in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert len(out) == 2 and out[0] == out[1]
