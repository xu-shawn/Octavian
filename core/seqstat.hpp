// core/seqstat.hpp: what an octave's gradient sequence alone says about its blurred table (tables.hpp): the variance of
// the table over the column shifts taken as random, times 1/2 (times tilt^2: the second-order ln mean exp(tilt v)).
#pragma once
#include "blurshape.hpp"
#include "noise.hpp"
#include <vector>
namespace octavian {
// the overlap integrals of p0, p1 at lag d (i01: p1(u) p0(u - d) )
struct SeqShape {
    int lags = 0;
    float i00[16], i11[16], i01[16];
};
// (two different blurs: the products of the one with the other, for the cross term of a sum of blurs. The blur is a
// product of two 1-D ones, so a sum of blurs is a sum of such forms over all pairs, not a form of a summed shape)
inline SeqShape seq_shape(double sa, double sb) {
    SeqShape s;
    const BlurShape &A = blur_shape(sa), &B = blur_shape(sb);
    const int R = std::max(A.r, B.r), Q = 32;
    auto at = [&](const BlurShape &S, double u, double &a, double &b) {
        if (u <= -S.r || u >= S.r) {
            a = b = 0;
            return;
        }
        S.at(u, a, b);
    };
    for (int d = 0; d < 16; d++) {
        double x = 0, y = 0, z = 0;
        for (int i = 0; i < 2 * R * Q; i++) {
            const double u = -R + (i + .5) / Q;
            double a0, a1, b0, b1, c0, c1, e0, e1;
            at(A, u, a0, a1);
            at(B, u, b0, b1);
            at(A, u - d, c0, c1);
            at(B, u - d, e0, e1);
            x += .5 * (a0 * e0 + b0 * c0);
            y += .5 * (a1 * e1 + b1 * c1);
            z += .5 * (a1 * e0 + b1 * c0);
        }
        s.i00[d] = float(x / Q);
        s.i11[d] = float(y / Q);
        s.i01[d] = float(z / Q);
    }
    s.lags = 1;
    for (int d = 1; d < 16; d++)
        if (std::fabs(s.i00[d]) > .02 * s.i00[0] || std::fabs(s.i11[d]) > .02 * s.i11[0]) s.lags = d + 1;
    return s;
}
inline SeqShape seq_shape(double sigma) { return seq_shape(sigma, sigma); }
// integer correlations by lag: Sum_i a_i b_(i + d)
inline double seq_half_variance(const Perlin &o, double k, const SeqShape &s) {
    static constexpr int gx[16] = {1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0, 1, 0, -1, 0},
                         gy[16] = {1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1},
                         gz[16] = {0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1, 0, 1, 0, -1};
    double a = 0, b = 0, c = 0, e = 0; // <GX^2>, <GZ^2>, <GY^2>, 2 <GZ GY>, times 256
    for (int d = 0; d < s.lags; d++) {
        int xx = 0, yy = 0, zz = 0, zy = 0, yz = 0;
        for (int i = 0; i < 256; i++) {
            const int g = o.permutation[i] & 15, h = o.permutation[(i + d) & 255] & 15;
            xx += gx[g] * gx[h];
            yy += gy[g] * gy[h];
            zz += gz[g] * gz[h];
            zy += gz[g] * gy[h];
            yz += gy[g] * gz[h];
        }
        const double m = d ? 2 : 1;
        a += m * s.i00[d] * xx;
        b += m * s.i11[d] * zz;
        c += m * s.i00[d] * yy;
        if (d) e += 2 * s.i01[d] * (yz - zy);
    }
    double q = 0;
    for (int l = 0; l < 2; l++) {
        const double w = l ? o.vy : 1 - o.vy, dy = o.fy - l;
        q += w * w * (s.i11[0] * a + s.i00[0] * (b + dy * dy * c + dy * e));
    }
    return k * k * q / 512;
}
}
