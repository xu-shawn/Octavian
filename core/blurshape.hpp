// core/blurshape.hpp: the two 1-D shapes of a Perlin lattice corner under a Gaussian blur (tables.hpp says how they are
// used); the CPU's tables and the card's take them from here.
#pragma once
#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

namespace octavian {
struct BlurShape {
    static constexpr int PER = 512; // entries a lattice cell; linear between them
    // in lattice cells; the corners -r + 1 .. r around a point count
    double sigma = 0;
    int r = 1;
    std::vector<float> p0, p1; // at u = -r + i / PER
    std::vector<float> d0, d1; // their slopes there
    std::vector<float> e0, e1; // and the slopes of those
    // fewer corners for the card: what they leave out has a standard deviation of .0025 at most where a value is wanted
    // exactly, .005 in a table that only names places (an octave's own is .07 to .3)
    static int reach(double s, bool table) {
        return table ? std::max(1, int(std::ceil(.7 + 1.72 * s))) : s <= .13 ? 1 : int(std::ceil(.85 + 1.86 * s));
    }
    // (what is cut off is under 1% of the shape)
    static int radius(double s) { return s > 0 ? int(std::ceil(.6 + 2.9 * s)) : 1; }
    explicit BlurShape(double s) : sigma(s), r(radius(s)), p0(size_t(2 * r) * PER + 1), p1(p0.size()) {
        auto w = [](double u) {
            u = std::fabs(u);
            return u < 1 ? 1 - u * u * u * (u * (u * 6 - 15) + 10) : 0.;
        };
        constexpr int Q = 256;
        for (size_t i = 0; i < p0.size(); i++) {
            const double u = -r + double(i) / PER;
            double a = 0, b = 0;
            if (s > 0)
                for (int q = 0; q < 2 * Q; q++) {
                    const double v = (q + .5) / Q - 1,
                                 g = std::exp(-.5 * (u - v) * (u - v) / (s * s)) / (s * 2.5066282746310002 * Q);
                    a += g * w(v);
                    b += g * v * w(v);
                }
            else {
                a = w(u);
                b = u * a;
            }
            p0[i] = float(a);
            p1[i] = float(b);
        }
        d0.assign(p0.size(), 0.f);
        d1 = d0;
        for (size_t i = 1; i + 1 < p0.size(); i++) {
            d0[i] = (p0[i + 1] - p0[i - 1]) * (.5f * PER);
            d1[i] = (p1[i + 1] - p1[i - 1]) * (.5f * PER);
        }
        e0.assign(p0.size(), 0.f);
        e1 = e0;
        for (size_t i = 1; i + 1 < p0.size(); i++) {
            e0[i] = (d0[i + 1] - d0[i - 1]) * (.5f * PER);
            e1[i] = (d1[i + 1] - d1[i - 1]) * (.5f * PER);
        }
    }
    const std::vector<float> &first(int order) const { return order == 0 ? p0 : order == 1 ? d0 : e0; }
    const std::vector<float> &second(int order) const { return order == 0 ? p1 : order == 1 ? d1 : e1; }
    void at(double u, double &a, double &b, int order = 0) const {
        const auto &x = first(order), &y = second(order);
        const double f = (u + r) * PER;
        const size_t i = std::min(size_t(std::max(0., f)), x.size() - 2);
        const double t = f - double(i);
        a = x[i] + t * (x[i + 1] - x[i]);
        b = y[i] + t * (y[i + 1] - y[i]);
    }
};
// a term's `slope`: 0 its value, 1 and 2 its slope along x and z, 3 that along both (d2 / dx dz), 4 and 5 the second
// slope along x and z: how often its shape is derived along an axis (0 x, 1 z)
inline int slope_order(int slope, int axis) {
    constexpr int O[6][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}, {2, 0}, {0, 2}};
    return O[slope][axis];
}
// the variance over the world of a Perlin octave of weight 1 under such a blur, in lattice cells; from above: y at the
// worst place
inline double blur_variance(const BlurShape &S, int slope) {
    auto sq = [](const std::vector<float> &v) {
        double t = 0;
        for (const float x : v) t += double(x) * x;
        return t / BlurShape::PER;
    };
    const int a = slope_order(slope, 0), b = slope_order(slope, 1);
    const double x0 = sq(S.first(a)), x1 = sq(S.second(a)), z0 = sq(S.first(b)), z1 = sq(S.second(b));
    return .625 * (x1 * z0 + x0 * z1) + .75 * .25 * x0 * z0;
}
// the shape of a blur, made once
inline const BlurShape &blur_shape(double sigma) {
    static std::mutex mu;
    static std::map<double, std::unique_ptr<BlurShape>> all;
    std::lock_guard<std::mutex> l(mu);
    auto &p = all[sigma];
    if (!p) p = std::make_unique<BlurShape>(sigma);
    return *p;
}
// the steps rf (in lattice cells) and blurs the exact blur takes, the card's kernel too
inline bool exact_blur_takes(double rf, double sigma) {
    return (rf == 8 || rf == 4 || rf == 2 || rf == 1 || rf == .5 || rf == .25 || rf == .125) &&
           2 * BlurShape::radius(sigma) * std::max(1., 1 / rf) <= 32;
}
}
