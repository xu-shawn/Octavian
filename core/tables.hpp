// core/tables.hpp: a linear score of octaves tabulated over one period of its noise stacks, for the anywhere search.
// Stack A of every octave repeats every 256 / frequency quarts (the permutation's period), so a score of octaves
// numbered o >= O repeats every P = 256 * 2^-O quarts. Stack B is sampled at x 337/331: in its own coordinate
// u = x 337/331 it repeats every P too. A table holds one stack's score over [0, P)^2 at a resolution; a world place
// (x, z) scores A(x mod P, z mod P) + B(x S mod P, z S mod P).
#pragma once
#include "blurshape.hpp"
#include "climate.hpp"
#include "profile.hpp"
#include <vector>

namespace octavian {

constexpr double STACK_B = 337.0 / 331.0;
inline int64_t floordiv(int64_t a, int64_t b) {
    int64_t q = a / b;
    if ((a % b) && ((a < 0) != (b < 0))) q--;
    return q;
}

using Terms = std::vector<Profile::Term>;
inline int64_t period_of(const Terms &terms) {
    int lo = 0;
    for (const auto &t : terms) lo = std::min(lo, t.octave);
    return int64_t(256) << (-lo);
}

struct ScoreOct {
    const Perlin *o;
    double k;
};
// the octaves of the terms in one stack, each with its weight in the score (COEF times the noise's factor and weight)
inline std::vector<ScoreOct> score_octaves(Sampler &s, const Terms &terms, int side) {
    std::vector<ScoreOct> out;
    for (const auto &t : terms) {
        const NormalNoise &N = s.get(t.channel);
        const OctavePlan plan(s.config(t.channel));
        const int j = plan.index_of(t.octave);
        if (j >= 0) out.push_back({&N.octave[side][j], t.coef * N.factor * N.octave[side][j].weight});
    }
    return out;
}
// the score at world quart (x, z), both stacks, exactly
inline double point_score(const std::vector<ScoreOct> &a, const std::vector<ScoreOct> &b, double x, double z) {
    double v = 0;
    for (const auto &o : a) v += o.k * o.o->sample(x * o.o->frequency, 0, z * o.o->frequency);
    for (const auto &o : b) v += o.k * o.o->sample(x * STACK_B * o.o->frequency, 0, z * STACK_B * o.o->frequency);
    return v;
}

// One octave (y = 0) on a regular grid, added times k into row: per lattice cell the y and z interpolation folds into
// a line in x per x corner (G dx + K), so a sample costs a fade and two lerps (the same values as Perlin::sample up to
// rounding).
inline void add_octave_row(const Perlin &o, double k, int64_t res, int n, int j, double *row) {
    static constexpr double gx[16] = {1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0, 1, 0, -1, 0};
    static constexpr double gy[16] = {1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1};
    static constexpr double gz[16] = {0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1, 0, 1, 0, -1};
    const double step = double(res) * o.frequency, dy = o.fy, ty = o.vy;
    const int jy = o.iy;
    const uint8_t *pm = o.permutation.data();
    const double z = j * step + o.oz, bz = std::floor(z), fz = z - bz, tz = fade(fz);
    const int iz = int(bz);
    // the middle level of the hash for every x lattice coordinate, at both y corners (jy is fixed): one lookup fewer a corner
    uint8_t mid[2][256];
    for (int x = 0; x < 256; x++)
        for (int ey = 0; ey < 2; ey++) mid[ey][x] = pm[(pm[x] + jy + ey) & 255];
    // one sample a lattice unit: every sample sits at the same fractions, so per corner and gradient
    // the contribution is a table; sample i's x+1 corners
    // are sample i+1's x corners
    if (step == 1.0) {
        const double fx = o.ox - std::floor(o.ox), tx = fade(fx);
        const int ix0 = int(std::floor(o.ox));
        double Tc[2][4][16]; // [ex][ey * 2 + ez][gradient]
        for (int ex = 0; ex < 2; ex++)
            for (int ey = 0; ey < 2; ey++)
                for (int ez = 0; ez < 2; ez++) {
                    const double wc = (ex ? tx : 1 - tx) * (ey ? ty : 1 - ty) * (ez ? tz : 1 - tz);
                    for (int h = 0; h < 16; h++)
                        Tc[ex][ey * 2 + ez][h] = k * wc * (gx[h] * (fx - ex) + gy[h] * (dy - ey) + gz[h] * (fz - ez));
                }
        auto column = [&](int x, uint8_t c[4]) {
            for (int ey = 0; ey < 2; ey++)
                for (int ez = 0; ez < 2; ez++) c[ey * 2 + ez] = pm[(mid[ey][x & 255] + iz + ez) & 255] & 15;
        };
        uint8_t lo[4], hi[4];
        column(ix0, lo);
        for (int i = 0; i < n; i++) {
            column(ix0 + i + 1, hi);
            double acc = 0;
            for (int q = 0; q < 4; q++) acc += Tc[0][q][lo[q]] + Tc[1][q][hi[q]];
            row[i] += acc;
            for (int q = 0; q < 4; q++) lo[q] = hi[q];
        }
        return;
    }
    const double w[2][2] = {{(1 - ty) * (1 - tz), (1 - ty) * tz}, {ty * (1 - tz), ty * tz}};
    int cell = INT32_MIN;
    double G[2] = {0, 0}, K[2] = {0, 0};
    for (int i = 0; i < n; i++) {
        const double x = i * step + o.ox, bx = std::floor(x), dx = x - bx;
        const int ix = int(bx);
        if (ix != cell) {
            cell = ix;
            for (int ex = 0; ex < 2; ex++) {
                G[ex] = K[ex] = 0;
                for (int ey = 0; ey < 2; ey++) {
                    const int b = mid[ey][(ix + ex) & 255];
                    for (int ez = 0; ez < 2; ez++) {
                        const int c = pm[(b + iz + ez) & 255] & 15;
                        G[ex] += w[ey][ez] * gx[c];
                        K[ex] += w[ey][ez] * (gy[c] * (dy - ey) + gz[c] * (fz - ez));
                    }
                }
            }
        }
        const double l0 = G[0] * dx + K[0], l1 = G[1] * (dx - 1) + K[1];
        row[i] += k * (l0 + fade(dx) * (l1 - l0));
    }
}
inline void blur_table(std::vector<float> &v, int n, double sigma);
// ---- the exact Gaussian blur of an octave. On y = 0 an octave is a sum over its lattice's corners (cx, cz), each with
// a gradient g mixed over the two y corners: g_x p1(x - cx) p0(z - cz) + g_z p0(x - cx) p1(z - cz) + c p0(x - cx) p0(z
// - cz), p0(u) = 1 - fade(|u|), p1(u) = u p0(u).
// A Gaussian blur turns p0 and p1 into their blurred selves and nothing else, so one pass along x and one along z over
// the 256 x 256 lattice give the blurred field itself at any spacing. (Samples blurred afterwards alias as soon as a
// lattice cell holds fewer than two.)
// k times the octave blurred by sigma (in its lattice cells), added to the n x n table at step rf cells (its period
// divides the table)
// slope: blurshape.hpp, in lattice cells
inline void add_blurred_octave(const Perlin &o, double k, double rf, double sigma, int n, std::vector<float> &v, int slope = 0) {
    const BlurShape &S = blur_shape(sigma);
    const int np = int(256 / rf), T = 2 * S.r;
    const uint8_t *p = o.permutation.data();
    // the taps, by tap then point: the corner a point starts at, its weights
    auto taps = [&](double off, std::vector<int> &base, std::vector<float> &a, std::vector<float> &b, int sl) {
        base.resize(np);
        a.resize(size_t(np) * T);
        b.resize(a.size());
        for (int i = 0; i < np; i++) {
            const double x = i * rf + off, f = std::floor(x);
            base[i] = (int(f) - S.r + 1) & 255;
            for (int m = 0; m < T; m++) {
                double u, w;
                S.at(x - f - (m - S.r + 1), u, w, sl);
                a[size_t(m) * np + i] = float(u);
                b[size_t(m) * np + i] = float(w);
            }
        }
    };
    std::vector<int> bx, bz;
    std::vector<float> x0, x1, z0, z1;
    taps(o.ox, bx, x0, x1, slope_order(slope, 0));
    taps(o.oz, bz, z0, z1, slope_order(slope, 1));
    std::vector<float> A(size_t(256) * np), B(A.size());
    float gx[512], gy[512], gz[512], G[2][16][3];
    for (int e = 0; e < 2; e++)
        for (int h = 0; h < 16; h++) {
            const double w = k * (e ? o.vy : 1 - o.vy);
            G[e][h][0] = float(w * gradient(h, 1, 0, 0));
            G[e][h][1] = float(w * (o.fy - e) * gradient(h, 0, 1, 0));
            G[e][h][2] = float(w * gradient(h, 0, 0, 1));
        }
    for (int z = 0; z < 256; z++) {
        for (int x = 0; x < 256; x++) {
            const int a = p[x] + o.iy;
            const float *g = G[0][p[(p[a & 255] + z) & 255] & 15], *h = G[1][p[(p[(a + 1) & 255] + z) & 255] & 15];
            gx[x] = gx[x + 256] = g[0] + h[0];
            gy[x] = gy[x + 256] = g[1] + h[1];
            gz[x] = gz[x + 256] = g[2] + h[2];
        }
        float *a = A.data() + size_t(z) * np, *b = B.data() + size_t(z) * np;
        for (int m = 0; m < T; m++) {
            const float *u = x0.data() + size_t(m) * np, *w = x1.data() + size_t(m) * np;
            for (int i = 0; i < np; i++) {
                const int c = bx[i] + m;
                a[i] += gx[c] * w[i] + gy[c] * u[i];
                b[i] += gz[c] * u[i];
            }
        }
    }
    std::vector<float> row(np);
    for (int j = 0; j < np; j++) {
        std::fill(row.begin(), row.end(), 0.f);
        for (int m = 0; m < T; m++) {
            const size_t c = size_t((bz[j] + m) & 255) * np;
            const float u = z0[size_t(m) * np + j], w = z1[size_t(m) * np + j], *a = A.data() + c, *b = B.data() + c;
            for (int i = 0; i < np; i++) row[i] += u * a[i] + w * b[i];
        }
        for (int y = j; y < n; y += np) {
            float *out = v.data() + size_t(y) * n;
            for (int x = 0; x < n; x += np)
                for (int i = 0; i < np; i++) out[x + i] += row[i];
        }
    }
}
// one stack's score over [0, P)^2 at res: v[j * n + i] at (i res, j res) in that stack's own coordinate. Terms with a
// blur are made apart, blurred and added; accumulate adds to v instead of replacing it.
inline void build_table(Sampler &s, const Terms &terms, int side, int64_t period, int64_t res, std::vector<float> &v,
                        bool accumulate = false) {
    const int n = int(period / res);
    if (!accumulate) v.assign(size_t(n) * n, 0.f);
    Terms plain;
    for (const auto &t : terms)
        if (t.blur <= 0) plain.push_back(t);
    const auto octs = score_octaves(s, plain, side);
    std::vector<double> row(n);
    if (!octs.empty())
        for (int j = 0; j < n; j++) {
            std::fill(row.begin(), row.end(), 0.0);
            for (const auto &o : octs) add_octave_row(*o.o, o.k, res, n, j, row.data());
            float *dst = v.data() + size_t(j) * n;
            for (int i = 0; i < n; i++) dst[i] += float(row[i]);
        }
    for (const auto &t : terms)
        if (t.blur > 0) {
            const double f = std::ldexp(1., t.octave);
            if (t.exact && exact_blur_takes(double(res) * f, t.blur * f)) {
                for (const auto &o : score_octaves(s, Terms{t}, side))
                    add_blurred_octave(*o.o, o.k * std::pow(f * 1000, slope_order(t.slope, 0) + slope_order(t.slope, 1)),
                                       double(res) * f, t.blur * f, n, v, t.slope);
                continue;
            }
            std::vector<float> one;
            build_table(s, Terms{Profile::Term{t.channel, t.octave, t.coef, 0}}, side, period, res, one);
            blur_table(one, n, t.blur / double(res));
            for (size_t i = 0; i < v.size(); i++) v[i] += one[i];
        }
}
// a periodic Gaussian blur of an n x n table (sigma in cells): rows through a padded copy, then columns as sums of whole
// rows (no index wrapping in the inner loops)
inline void blur_table(std::vector<float> &v, int n, double sigma) {
    if (sigma <= 0) return;
    const int r = std::min(n / 2, int(std::ceil(3 * sigma)));
    std::vector<float> w(2 * r + 1);
    double sum = 0;
    for (int i = -r; i <= r; i++) {
        w[i + r] = float(std::exp(-0.5 * i * i / (sigma * sigma)));
        sum += w[i + r];
    }
    for (auto &x : w) x = float(x / sum);
    std::vector<float> tmp(v.size()), pad(size_t(n) + 2 * r);
    for (int j = 0; j < n; j++) {
        const float *row = v.data() + size_t(j) * n;
        std::copy(row, row + n, pad.begin() + r);
        for (int k = 0; k < r; k++) {
            pad[k] = row[n - r + k];
            pad[size_t(r) + n + k] = row[k];
        }
        float *out = tmp.data() + size_t(j) * n;
        for (int i = 0; i < n; i++) {
            float acc = 0;
            for (int d = 0; d <= 2 * r; d++) acc += w[d] * pad[size_t(i) + d];
            out[i] = acc;
        }
    }
    for (int j = 0; j < n; j++) {
        float *out = v.data() + size_t(j) * n;
        std::fill(out, out + n, 0.f);
        for (int d = -r; d <= r; d++) {
            const float *src = tmp.data() + size_t(((j + d) % n + n) % n) * n;
            const float wd = w[d + r];
            for (int i = 0; i < n; i++) out[i] += wd * src[i];
        }
    }
}
// what a world's places are worth together (the profile's worth line): ln mean exp(tilt a) + ln mean exp(tilt b) over the two
// stacks' tables at `sub` times the scan's resolution
inline double world_worth(Sampler &s, const Terms &terms, int64_t period, int64_t ra, int64_t rb, double tilt, int sub,
                          std::vector<float> &t) {
    double out = 0;
    for (int side = 0; side < 2; side++) {
        build_table(s, terms, side, period, (side ? rb : ra) * sub, t);
        double a = 0;
        for (float v : t) a += std::exp(tilt * v);
        out += std::log(a / double(t.size()));
    }
    return out;
}
// the same by the profile: over its worth terms where it has them, both signs of its either-sign channel added up
inline double world_worth(Sampler &s, const Profile &P, int64_t period, std::vector<float> &t) {
    if (P.worth_terms.empty())
        return world_worth(s, P.coarse, period_of(P.coarse), P.screen(0), P.screen(1), P.worth_tilt, P.worth_sub, t);
    const int64_t own = period_of(P.worth_terms);
    const double a = world_worth(s, P.worth_scores(), own, P.screen(0), P.screen(1), P.worth_tilt, P.worth_sub, t);
    if (P.worth_either < 0) return a;
    const double b = world_worth(s, P.worth_scores(true), own, P.screen(0), P.screen(1), P.worth_tilt, P.worth_sub, t);
    return std::max(a, b) + std::log1p(std::exp(-std::fabs(a - b)));
}
// world copies along one axis: for table cell i, the world coordinates i res + k P within [-radius, radius], each
// with the stack-B table column nearest to it (x S / rb, rounded, mod nB)
inline std::vector<std::vector<std::pair<int, int>>> world_copies(int64_t period, int64_t res, int64_t rb, int64_t radius) {
    const int nA = int(period / res), nB = int(period / rb);
    std::vector<std::vector<std::pair<int, int>>> out(nA);
    for (int i = 0; i < nA; i++)
        for (int64_t k = floordiv(-radius - int64_t(i) * res, period); int64_t(i) * res + k * period <= radius; k++) {
            const int64_t x = int64_t(i) * res + k * period;
            if (x < -radius) continue;
            const int64_t bu = std::llround(double(x) * STACK_B / double(rb));
            out[i].push_back({int(x), int(((bu % nB) + nB) % nB)});
        }
    return out;
}
}
