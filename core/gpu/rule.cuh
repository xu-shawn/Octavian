// core/gpu/rule.cuh: a FloodRule (core/gpu/cudaflood.h) read on the card: a channel's value against its thresholds, the cave
// biomes' rule. Shared by the floods (cudaflood.cu) and the origin test (cudacuts.cu).
#pragma once
#include "cudaflood.h"
#include "../worldgen_data.hpp"

namespace octavian {
// in q units (1e-4). The float error's tail at 4.6e7 places: over 0.01 1 in 130, 0.015 1 in 3700, 0.02 1 in 1.1e5,
// 0.025 9 in all, 0.03 none a value against an axis: idx = how many thresholds are <= q, q = the value times 10000 cut
// toward 0 (so q >= t > 0 from t on, q >= t for t <= 0 just past t - 1); near: within AMBIGUOUS of one
constexpr float AMBIGUOUS = 0.05f;
__device__ __forceinline__ int classify_float(const RuleAxis &a, float v, bool &near) {
    const float r = 10000.f * v;
    auto edge = [&](int k) {
        const int t = a.t[k];
        return float(t > 0 ? t : t - 1);
    }; // (the thresholds ascend)
    int b = int((r + 12800.f) * 0x1p-8f);
    b = b < 0 ? 0 : b >= BUCKETS ? BUCKETS - 1 : b;
    int i = a.low[b];
    while (i < a.n && r >= edge(i)) i++;
    near = (i > 0 && r - edge(i - 1) < AMBIGUOUS) || (i < a.n && edge(i) - r < AMBIGUOUS);
    return i;
}
__device__ __forceinline__ int classify_exact(const RuleAxis &a, float v) {
    const int q = int((long long)(10000.f * v));
    int i = 0;
    for (int k = 0; k < a.n; k++) i += q >= a.t[k];
    return i;
}

// the terrain's spline (core/climate.hpp, spline): floats, as the game adds it up
__device__ __forceinline__ float mixl(float t, float a, float b) { return a + t * (b - a); }
// (the spline's 37 nodes with children, their entries end to end, in constant memory: from the card's main memory one
// offset took longer than the 52 octaves before it)
// (child: a node, or 255: the entry's value)
struct SplineCard {
    uint8_t axis[40], n[40], child[192];
    uint16_t at[40];
    float x[192], slope[192], value[192];
};
constexpr SplineCard spline_card() {
    SplineCard c{};
    constexpr int N = int(sizeof(splines) / sizeof(splines[0]));
    int inner = 0, e = 0;
    uint8_t name[N] = {};
    for (int i = 0; i < N; i++) name[i] = splines[i].n ? uint8_t(inner++) : uint8_t(255);
    for (int i = 0; i < N; i++)
        if (splines[i].n) {
            const int q = name[i];
            c.axis[q] = uint8_t(splines[i].axis);
            c.n[q] = uint8_t(splines[i].n);
            c.at[q] = uint16_t(e);
            for (int k = 0; k < splines[i].n; k++, e++) {
                const int ch = splines[i].child[k];
                c.x[e] = splines[i].x[k];
                c.slope[e] = splines[i].slope[k];
                c.child[e] = name[ch];
                c.value[e] = splines[ch].n ? 0.f : splines[ch].value;
            }
        }
    return c;
}
__constant__ SplineCard cSpline = spline_card();
template <int D> struct Spline {
    __device__ __forceinline__ static float child(int k, const float *v) {
        const int c = cSpline.child[k];
        return c == 255 ? cSpline.value[k] : Spline<D - 1>::at(c, v);
    }
    __device__ __noinline__ static float at(int node, const float *v) {
        const int n = cSpline.n[node], first = cSpline.at[node];
        const float x = v[cSpline.axis[node]];
        int hi = 0;
        while (hi < n && x >= cSpline.x[first + hi]) hi++;
        if (hi == 0 || hi == n) {
            const int k = first + (hi == 0 ? 0 : n - 1);
            return child(k, v) + cSpline.slope[k] * (x - cSpline.x[k]);
        }
        const int lo = first + hi - 1, up = lo + 1;
        const float width = cSpline.x[up] - cSpline.x[lo], t = (x - cSpline.x[lo]) / width;
        const float a = child(lo, v), b = child(up, v);
        return mixl(t, a, b) + t * (1.f - t) * mixl(t, cSpline.slope[lo] * width - (b - a), -cSpline.slope[up] * width + (b - a));
    }
};
template <> struct Spline<0> {
    __device__ static float at(int, const float *) { return 0.f; }
};                                                                             // (the tree has 4 levels)
__device__ inline void cave_q(const CaveRule &C, const float v[5], int q[6]) { // v: T, H, E, C, W
    const float w = v[4], in[4] = {v[3], v[2], (fabsf(fabsf(w) + -0.6666667f) + -0.33333334f) * -3.f, w};
    const int y = C.qy * 4;
    const float d = (1.5f + float((y < -64   ? -64
                                   : y > 320 ? 320
                                             : y) +
                                  64) *
                                -0.0078125f) +
                    (Spline<4>::at(0, in) + -0.50375f); // (terrain, depth_at)
    q[0] = int(10000.f * v[0]);
    q[1] = int(10000.f * v[1]);
    q[2] = int(10000.f * v[3]);
    q[3] = int(10000.f * v[2]);
    q[4] = int(10000.f * d);
    q[5] = int(10000.f * w);
}
// -1: not sure (with slack), or an exact tie with the surface
__device__ inline int cave_state(const CaveRule &C, const float v[5], bool slack) {
    int q[6];
    cave_q(C, v, q);
    return C.decide(q, slack);
}
// Such a tie: of the leaves at the least distance the first in the tree's order wins (no leaf is nearer than the
// target's: decide saw to that). Thread t of n: is there one before the target's? (one thread alone took 3 million
// cycles over the 3,420 leaves before lush caves'; 1 cell in 7,000 of their floods is such a tie)
static __device__ __noinline__ bool tied_before(const CaveRule &C, const uint8_t *table, const int q[6], int t, int n) {
    const RuleLeaf *L = reinterpret_cast<const RuleLeaf *>(table + C.leaves_at);
    int room;
    const long long own = CaveRule::far(C.leaf[0], q, room);
    for (int k = t; k < C.leaf[0].order; k += n) {
        long long s = 0;
        for (int i = 0; i < 6 && s <= own; i++) {
            const long long d = q[i] > L[k].hi[i] ? q[i] - L[k].hi[i] : q[i] < L[k].lo[i] ? L[k].lo[i] - q[i] : 0;
            s += d * d;
        }
        if (s <= own) return true;
    }
    return false;
}

}
