// Reverse-mode automatic differentiation (AAD) with a tape.
//
// Every arithmetic operation on a Number appends a node to a thread-local tape: the
// indices of its (at most two) arguments and the local partial derivatives. One backward
// sweep from a result then gives the derivative of that result with respect to every
// Number it depends on, at a cost of a small constant multiple of computing it, however
// many inputs there are. Bump-and-reprice needs one or two extra valuations per input.
//
// Monte Carlo use (see mc.cpp): put the model parameters on the tape, set a mark, and
// for each path record the path, back-propagate from the discounted payoff, and rewind
// the tape to the mark. The parameters' adjoints accumulate across paths; the tape never
// grows beyond one path.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "qpl/math.hpp"

namespace qpl::aad {

struct Node {
    std::size_t arg[2];
    double der[2];
    unsigned n;
};

class Tape {
public:
    std::size_t push(unsigned n, std::size_t a0 = 0, double d0 = 0.0, std::size_t a1 = 0, double d1 = 0.0) {
        nodes_.push_back(Node{{a0, a1}, {d0, d1}, n});
        return nodes_.size() - 1;
    }
    std::size_t size() const { return nodes_.size(); }
    void clear() {
        nodes_.clear();
        adjoints_.clear();
        mark_ = 0;
    }
    void set_mark() { mark_ = nodes_.size(); }
    std::size_t mark() const { return mark_; }
    // Drop everything recorded after the mark (and its adjoints); keep the adjoints of
    // the nodes before it, which is where results accumulate across paths.
    void rewind() {
        nodes_.resize(mark_);
        adjoints_.resize(std::min(adjoints_.size(), mark_));
    }
    double& adjoint(std::size_t i) {
        if (adjoints_.size() < nodes_.size()) adjoints_.resize(nodes_.size(), 0.0);
        return adjoints_[i];
    }
    // Seed d(result)/d(result) = weight and propagate back down to the mark (or to the
    // start of the tape if `to_start` is set).
    void backward(std::size_t result, double weight = 1.0, bool to_start = false) {
        adjoints_.resize(nodes_.size(), 0.0);
        adjoints_[result] += weight;
        const std::size_t stop = to_start ? 0 : mark_;
        for (std::size_t k = result + 1; k-- > stop;) {
            const double a = adjoints_[k];
            if (a == 0.0) continue;
            const Node& nd = nodes_[k];
            for (unsigned j = 0; j < nd.n; ++j) adjoints_[nd.arg[j]] += nd.der[j] * a;
        }
    }
    void zero_adjoints() { std::fill(adjoints_.begin(), adjoints_.end(), 0.0); }

private:
    std::vector<Node> nodes_;
    std::vector<double> adjoints_;
    std::size_t mark_ = 0;
};

inline Tape& tape() {
    thread_local Tape t;
    return t;
}

class Number {
public:
    Number() : v_(0.0), i_(tape().push(0)) {}
    Number(double v) : v_(v), i_(tape().push(0)) {}  // a leaf: an input or a constant
    double value() const { return v_; }
    std::size_t index() const { return i_; }
    double adjoint() const { return tape().adjoint(i_); }

    static Number unary(double v, const Number& a, double da) { return Number(v, tape().push(1, a.i_, da)); }
    static Number binary(double v, const Number& a, double da, const Number& b, double db) {
        return Number(v, tape().push(2, a.i_, da, b.i_, db));
    }

    Number& operator+=(const Number& b) { return *this = *this + b; }
    Number& operator-=(const Number& b) { return *this = *this - b; }
    Number& operator*=(const Number& b) { return *this = *this * b; }
    Number& operator/=(const Number& b) { return *this = *this / b; }
    Number& operator+=(double b) { return *this = *this + b; }
    Number& operator*=(double b) { return *this = *this * b; }

    friend Number operator+(const Number& a, const Number& b) { return binary(a.v_ + b.v_, a, 1.0, b, 1.0); }
    friend Number operator-(const Number& a, const Number& b) { return binary(a.v_ - b.v_, a, 1.0, b, -1.0); }
    friend Number operator*(const Number& a, const Number& b) { return binary(a.v_ * b.v_, a, b.v_, b, a.v_); }
    friend Number operator/(const Number& a, const Number& b) {
        const double inv = 1.0 / b.v_;
        return binary(a.v_ * inv, a, inv, b, -a.v_ * inv * inv);
    }
    friend Number operator+(const Number& a, double b) { return unary(a.v_ + b, a, 1.0); }
    friend Number operator+(double a, const Number& b) { return unary(a + b.v_, b, 1.0); }
    friend Number operator-(const Number& a, double b) { return unary(a.v_ - b, a, 1.0); }
    friend Number operator-(double a, const Number& b) { return unary(a - b.v_, b, -1.0); }
    friend Number operator*(const Number& a, double b) { return unary(a.v_ * b, a, b); }
    friend Number operator*(double a, const Number& b) { return unary(a * b.v_, b, a); }
    friend Number operator/(const Number& a, double b) { return unary(a.v_ / b, a, 1.0 / b); }
    friend Number operator/(double a, const Number& b) { return unary(a / b.v_, b, -a / (b.v_ * b.v_)); }
    friend Number operator-(const Number& a) { return unary(-a.v_, a, -1.0); }

    friend Number exp(const Number& a) {
        const double e = std::exp(a.v_);
        return unary(e, a, e);
    }
    friend Number log(const Number& a) { return unary(std::log(a.v_), a, 1.0 / a.v_); }
    friend Number sqrt(const Number& a) {
        const double s = std::sqrt(a.v_);
        return unary(s, a, s > 0.0 ? 0.5 / s : 0.0);
    }
    friend Number pow(const Number& a, double p) {
        const double v = std::pow(a.v_, p);
        return unary(v, a, a.v_ != 0.0 ? p * v / a.v_ : 0.0);
    }
    friend Number norm_cdf(const Number& a) { return unary(qpl::norm_cdf(a.v_), a, qpl::norm_pdf(a.v_)); }
    // max/min pass the derivative of the selected branch (pathwise convention)
    friend Number max(const Number& a, double b) { return a.v_ > b ? unary(a.v_, a, 1.0) : Number(b); }
    friend Number max(double b, const Number& a) { return max(a, b); }
    friend Number max(const Number& a, const Number& b) { return a.v_ >= b.v_ ? unary(a.v_, a, 1.0) : unary(b.v_, b, 1.0); }
    friend Number min(const Number& a, double b) { return a.v_ < b ? unary(a.v_, a, 1.0) : Number(b); }
    friend Number min(const Number& a, const Number& b) { return a.v_ <= b.v_ ? unary(a.v_, a, 1.0) : unary(b.v_, b, 1.0); }

    friend bool operator<(const Number& a, const Number& b) { return a.v_ < b.v_; }
    friend bool operator>(const Number& a, const Number& b) { return a.v_ > b.v_; }
    friend bool operator<(const Number& a, double b) { return a.v_ < b; }
    friend bool operator>(const Number& a, double b) { return a.v_ > b; }
    friend bool operator<=(const Number& a, double b) { return a.v_ <= b; }
    friend bool operator>=(const Number& a, double b) { return a.v_ >= b; }

private:
    Number(double v, std::size_t i) : v_(v), i_(i) {}
    double v_;
    std::size_t i_;
};

inline double value(double x) { return x; }
inline double value(const Number& x) { return x.value(); }

}  // namespace qpl::aad

namespace qpl {
// Overloads so templated pricing code can call max/min the same way for double and Number.
inline double max(double a, double b) { return a > b ? a : b; }
inline double min(double a, double b) { return a < b ? a : b; }
using aad::value;
}  // namespace qpl
