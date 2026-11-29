// Python bindings. Heavy calls release the GIL, so Python threads can run alongside.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "qpl/analytic.hpp"
#include "qpl/mc.hpp"
#include "qpl/pde.hpp"

namespace py = pybind11;
using namespace qpl;

namespace {
py::dict greeks_dict(const GreeksResult& g) {
    py::dict d;
    for (std::size_t i = 0; i < g.names.size(); ++i) d[py::str(g.names[i])] = g.values[i];
    return d;
}
py::dict result_dict(const GreeksResult& g) {
    py::dict d;
    d["price"] = g.price;
    d["std_error"] = g.std_error;
    d["greeks"] = greeks_dict(g);
    d["seconds"] = g.seconds;
    d["samples"] = g.samples;
    return d;
}
}  // namespace

PYBIND11_MODULE(_qpl, m) {
    m.doc() = "qpl: a C++ derivatives pricing library (Monte Carlo with AAD, finite differences, trees)";

    // ---- analytic (vectorised over numpy arrays)
    m.def("bs_price", py::vectorize(bs_price), py::arg("spot"), py::arg("strike"), py::arg("maturity"),
          py::arg("rate"), py::arg("div"), py::arg("vol"), py::arg("call") = true,
          "Black-Scholes price; every argument may be a numpy array.");
    m.def("bs_digital", py::vectorize(bs_digital), py::arg("spot"), py::arg("strike"), py::arg("maturity"),
          py::arg("rate"), py::arg("div"), py::arg("vol"), py::arg("call") = true);
    m.def("bs_greeks", [](double S, double K, double T, double r, double q, double v, bool call) {
              auto g = bs_greeks(S, K, T, r, q, v, call);
              py::dict d;
              d["price"] = g.price;
              d["delta"] = g.delta;
              d["gamma"] = g.gamma;
              d["vega"] = g.vega;
              d["theta"] = g.theta;
              d["rho"] = g.rho;
              return d;
          },
          py::arg("spot"), py::arg("strike"), py::arg("maturity"), py::arg("rate"), py::arg("div"), py::arg("vol"),
          py::arg("call") = true);
    m.def("bs_implied_vol", &bs_implied_vol, py::arg("price"), py::arg("spot"), py::arg("strike"),
          py::arg("maturity"), py::arg("rate"), py::arg("div"), py::arg("call") = true);
    m.def("barrier_down_out_call", &barrier_down_out_call, py::arg("spot"), py::arg("strike"), py::arg("barrier"),
          py::arg("maturity"), py::arg("rate"), py::arg("div"), py::arg("vol"));
    m.def("asian_geometric", &asian_geometric, py::arg("spot"), py::arg("strike"), py::arg("times"), py::arg("rate"),
          py::arg("div"), py::arg("vol"), py::arg("call") = true);
    m.def("heston_price", &heston_price, py::arg("spot"), py::arg("strike"), py::arg("maturity"), py::arg("rate"),
          py::arg("div"), py::arg("v0"), py::arg("kappa"), py::arg("theta"), py::arg("xi"), py::arg("rho"),
          py::arg("call") = true);

    // ---- models
    py::class_<Model>(m, "Model")
        .def_property_readonly("name", &Model::name)
        .def_property_readonly("param_names", &Model::param_names)
        .def_property_readonly("params", &Model::params);
    py::class_<BlackScholes, Model>(m, "BlackScholes")
        .def(py::init<double, double, double, double>(), py::arg("spot"), py::arg("rate"), py::arg("div"), py::arg("vol"));
    py::class_<Heston, Model>(m, "Heston")
        .def(py::init<double, double, double, double, double, double, double, double, int>(), py::arg("spot"),
             py::arg("rate"), py::arg("div"), py::arg("v0"), py::arg("kappa"), py::arg("theta"), py::arg("xi"),
             py::arg("rho"), py::arg("steps_per_year") = 252);
    py::class_<BlackScholesTermVol, Model>(m, "BlackScholesTermVol")
        .def(py::init<double, double, double, std::vector<double>, std::vector<double>>(), py::arg("spot"),
             py::arg("rate"), py::arg("div"), py::arg("bucket_ends"), py::arg("vols"));

    // ---- products
    py::class_<Product>(m, "Product")
        .def_property_readonly("name", &Product::name)
        .def_property_readonly("times", &Product::times)
        .def_property_readonly("maturity", &Product::maturity);
    py::class_<European, Product>(m, "European")
        .def(py::init<double, double, bool>(), py::arg("strike"), py::arg("maturity"), py::arg("call") = true);
    py::class_<Digital, Product>(m, "Digital")
        .def(py::init<double, double, bool>(), py::arg("strike"), py::arg("maturity"), py::arg("call") = true);
    py::class_<AsianArithmetic, Product>(m, "AsianArithmetic")
        .def(py::init<double, double, int, bool>(), py::arg("strike"), py::arg("maturity"), py::arg("fixings"),
             py::arg("call") = true);
    py::class_<AsianGeometric, Product>(m, "AsianGeometric")
        .def(py::init<double, double, int, bool>(), py::arg("strike"), py::arg("maturity"), py::arg("fixings"),
             py::arg("call") = true);
    py::class_<BarrierKnockOut, Product>(m, "BarrierKnockOut")
        .def(py::init<double, double, double, bool, bool, int>(), py::arg("strike"), py::arg("maturity"),
             py::arg("barrier"), py::arg("up"), py::arg("call") = true, py::arg("monitoring") = 252);

    // ---- Monte Carlo
    py::class_<MCConfig>(m, "MCConfig")
        .def(py::init([](std::size_t paths, std::uint64_t seed, bool antithetic, unsigned threads, std::size_t chunk) {
                 return MCConfig{paths, seed, antithetic, threads, chunk};
             }),
             py::arg("paths") = 100000, py::arg("seed") = 42, py::arg("antithetic") = true, py::arg("threads") = 0,
             py::arg("chunk") = 4096)
        .def_readwrite("paths", &MCConfig::paths)
        .def_readwrite("seed", &MCConfig::seed)
        .def_readwrite("antithetic", &MCConfig::antithetic)
        .def_readwrite("threads", &MCConfig::threads);
    py::class_<MCResult>(m, "MCResult")
        .def_readonly("price", &MCResult::price)
        .def_readonly("std_error", &MCResult::std_error)
        .def_readonly("samples", &MCResult::samples)
        .def_readonly("seconds", &MCResult::seconds)
        .def_readonly("beta", &MCResult::beta)
        .def("__repr__", [](const MCResult& r) {
            return "MCResult(price=" + std::to_string(r.price) + ", std_error=" + std::to_string(r.std_error) + ")";
        });
    m.def("mc_price", &mc_price, py::arg("model"), py::arg("product"), py::arg("config") = MCConfig{},
          py::call_guard<py::gil_scoped_release>());
    m.def("mc_price_cv", &mc_price_cv, py::arg("model"), py::arg("product"), py::arg("control"),
          py::arg("control_value"), py::arg("config") = MCConfig{}, py::call_guard<py::gil_scoped_release>(),
          "Monte Carlo with a control variate whose exact value is known.");
    m.def("mc_greeks_aad", [](const Model& mo, const Product& p, const MCConfig& c) {
              GreeksResult g;
              {
                  py::gil_scoped_release release;
                  g = mc_greeks_aad(mo, p, c);
              }
              return result_dict(g);
          },
          py::arg("model"), py::arg("product"), py::arg("config") = MCConfig{},
          "Price and every model-parameter sensitivity from one adjoint sweep per path.");
    m.def("mc_greeks_bump", [](const Model& mo, const Product& p, const MCConfig& c, double h) {
              GreeksResult g;
              {
                  py::gil_scoped_release release;
                  g = mc_greeks_bump(mo, p, c, h);
              }
              return result_dict(g);
          },
          py::arg("model"), py::arg("product"), py::arg("config") = MCConfig{}, py::arg("rel_bump") = 1e-4);
    m.def("mc_delta_lr", &mc_delta_lr, py::arg("model"), py::arg("product"), py::arg("config") = MCConfig{},
          py::call_guard<py::gil_scoped_release>(),
          "Likelihood-ratio delta (works for digitals). The estimate is in MCResult.price.");

    // ---- finite differences and trees
    py::class_<PDEConfig>(m, "PDEConfig")
        .def(py::init([](int nx, int nt, double width, int rannacher) { return PDEConfig{nx, nt, width, rannacher}; }),
             py::arg("space_steps") = 400, py::arg("time_steps") = 400, py::arg("width") = 5.0,
             py::arg("rannacher") = 2);
    py::class_<PDEResult>(m, "PDEResult")
        .def_readonly("price", &PDEResult::price)
        .def_readonly("delta", &PDEResult::delta)
        .def_readonly("gamma", &PDEResult::gamma)
        .def_readonly("theta", &PDEResult::theta);
    m.def("pde_vanilla", &pde_vanilla, py::arg("spot"), py::arg("strike"), py::arg("maturity"), py::arg("rate"),
          py::arg("div"), py::arg("vol"), py::arg("call") = true, py::arg("american") = false,
          py::arg("config") = PDEConfig{});
    m.def("pde_knock_out", &pde_knock_out, py::arg("spot"), py::arg("strike"), py::arg("maturity"), py::arg("rate"),
          py::arg("div"), py::arg("vol"), py::arg("barrier"), py::arg("up"), py::arg("call") = true,
          py::arg("config") = PDEConfig{});
    py::class_<TreeResult>(m, "TreeResult")
        .def_readonly("price", &TreeResult::price)
        .def_readonly("delta", &TreeResult::delta);
    m.def("tree_leisen_reimer", &tree_leisen_reimer, py::arg("spot"), py::arg("strike"), py::arg("maturity"),
          py::arg("rate"), py::arg("div"), py::arg("vol"), py::arg("call") = true, py::arg("american") = false,
          py::arg("steps") = 501);
}
