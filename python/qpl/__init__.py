"""qpl: a small C++ derivatives pricing library with Python bindings.

    import qpl
    model = qpl.Heston(spot=100, rate=0.05, div=0.01, v0=0.04, kappa=2, theta=0.04, xi=0.5, rho=-0.7)
    res = qpl.mc_greeks_aad(model, qpl.AsianArithmetic(100, 1.0, 12), qpl.MCConfig(paths=100_000))
    res["price"], res["greeks"]["v0"]
"""
from ._qpl import *  # noqa: F401,F403
from ._qpl import __doc__  # noqa: F401

__version__ = "1.0.0"
