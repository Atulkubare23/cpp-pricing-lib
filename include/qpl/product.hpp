// Products: what is paid, as a function of the spot at the product's observation times.
// Each product writes its payoff once as a template and exposes it for double and for
// aad::Number. Everything is paid at the last observation time.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "qpl/aad.hpp"

namespace qpl {

class Product {
public:
    virtual ~Product() = default;
    virtual std::string name() const = 0;
    virtual const std::vector<double>& times() const = 0;
    virtual double payoff(const double* s) const = 0;
    virtual aad::Number payoff(const aad::Number* s) const = 0;
    virtual std::unique_ptr<Product> clone() const = 0;
    double maturity() const { return times().back(); }
};

#define QPL_PRODUCT_BOILERPLATE(Cls)                                                         \
    const std::vector<double>& times() const override { return t_; }                         \
    double payoff(const double* s) const override { return eval(s); }                        \
    aad::Number payoff(const aad::Number* s) const override { return eval(s); }              \
    std::unique_ptr<Product> clone() const override { return std::make_unique<Cls>(*this); }

inline std::vector<double> even_times(double T, int n) {
    std::vector<double> t(n);
    for (int i = 0; i < n; ++i) t[i] = T * (i + 1) / n;
    return t;
}

class European final : public Product {
public:
    European(double strike, double maturity, bool call) : K_(strike), call_(call), t_{maturity} {}
    std::string name() const override { return call_ ? "EuropeanCall" : "EuropeanPut"; }
    QPL_PRODUCT_BOILERPLATE(European)
    template <class T>
    T eval(const T* s) const { return call_ ? max(s[0] - K_, 0.0) : max(K_ - s[0], 0.0); }

private:
    double K_;
    bool call_;
    std::vector<double> t_;
};

// Cash-or-nothing digital paying 1. Its pathwise derivative is zero almost everywhere,
// so AAD (a pathwise method) cannot give its delta; see mc_digital_delta_lr.
class Digital final : public Product {
public:
    Digital(double strike, double maturity, bool call) : K_(strike), call_(call), t_{maturity} {}
    std::string name() const override { return "Digital"; }
    QPL_PRODUCT_BOILERPLATE(Digital)
    template <class T>
    T eval(const T* s) const { return T((call_ ? s[0] > K_ : s[0] < K_) ? 1.0 : 0.0); }

private:
    double K_;
    bool call_;
    std::vector<double> t_;
};

// Arithmetic-average Asian on n equally spaced fixings.
class AsianArithmetic final : public Product {
public:
    AsianArithmetic(double strike, double maturity, int fixings, bool call)
        : K_(strike), call_(call), t_(even_times(maturity, fixings)) {}
    std::string name() const override { return "AsianArithmetic"; }
    QPL_PRODUCT_BOILERPLATE(AsianArithmetic)
    template <class T>
    T eval(const T* s) const {
        T a = s[0];
        for (std::size_t i = 1; i < t_.size(); ++i) a = a + s[i];
        a = a / static_cast<double>(t_.size());
        return call_ ? max(a - K_, 0.0) : max(K_ - a, 0.0);
    }

private:
    double K_;
    bool call_;
    std::vector<double> t_;
};

// Geometric-average Asian: has a closed form under Black-Scholes, which makes it the
// classic control variate for the arithmetic one.
class AsianGeometric final : public Product {
public:
    AsianGeometric(double strike, double maturity, int fixings, bool call)
        : K_(strike), call_(call), t_(even_times(maturity, fixings)) {}
    std::string name() const override { return "AsianGeometric"; }
    QPL_PRODUCT_BOILERPLATE(AsianGeometric)
    template <class T>
    T eval(const T* s) const {
        using std::exp;
        using std::log;
        T l = log(s[0]);
        for (std::size_t i = 1; i < t_.size(); ++i) l = l + log(s[i]);
        const T g = exp(l / static_cast<double>(t_.size()));
        return call_ ? max(g - K_, 0.0) : max(K_ - g, 0.0);
    }

private:
    double K_;
    bool call_;
    std::vector<double> t_;
};

// Knock-out barrier call or put, barrier monitored on n equally spaced dates.
class BarrierKnockOut final : public Product {
public:
    BarrierKnockOut(double strike, double maturity, double barrier, bool up, bool call, int monitoring)
        : K_(strike), B_(barrier), up_(up), call_(call), t_(even_times(maturity, monitoring)) {}
    std::string name() const override { return "BarrierKnockOut"; }
    QPL_PRODUCT_BOILERPLATE(BarrierKnockOut)
    template <class T>
    T eval(const T* s) const {
        for (std::size_t i = 0; i < t_.size(); ++i)
            if (up_ ? s[i] >= B_ : s[i] <= B_) return T(0.0);
        const T& sT = s[t_.size() - 1];
        return call_ ? max(sT - K_, 0.0) : max(K_ - sT, 0.0);
    }

private:
    double K_, B_;
    bool up_, call_;
    std::vector<double> t_;
};

}  // namespace qpl
