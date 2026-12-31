// core/gpu/cudacuts.cu: see cudacuts.h. The work of a seed is cut into stages of a few octaves each, one kernel launch
// a stage: every seed of a list gets the stage's octaves (one thread a seed; the permutation is made in shared memory),
// the stage's tests, and the seeds that pass go into the next stage's list. So the 32 threads of a warp always do the
// same thing, whatever share of the seeds a test turns down. (Before, a thread took its next seed as soon as it was
// done with one and each turn of its loop made one octave of whatever stage: a turn then paid for all that any stage
// does around a permutation, 1.8 to 5.6 ns an octave on a GTX 1080 Ti where the permutation takes 1.3.) What a seed
// needs again later (the sum so far, the looks' sums, the shift) waits in the card's memory.
// All in float: a sum is within 2e-6 of the CPU's double, so of the seeds that close to a cut's value some fall on the
// other side than the CPU's. The origin test passes a seed that near a bound (the floods' own rule decides), and Java's
// rejection in a shuffle (1 octave in 130,000) is not looked for.
#include "cudacuts.h"
#include "cardbusy.h"
#include <cuda_runtime.h>
#include "fastperm.cuh"
#include "rule.cuh"
#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>

namespace octavian {
enum StageKind {
    FIRST_STACK,
    SECOND_STACK,
    LOOK_ONLY,
    SHIFT_SUM,
    CHANNEL,
    PHASES,
    DISC_FIRST,
    DISC_SECOND,
    AREA_PHASES,
    AREA,
    GAUSS_FIRST,
    GAUSS_SECOND,
    RING
}; // (GAUSS: a disc line's R:g)
constexpr int MOST_OCTAVES = 8, MOST_STAGES = 64;
// fs: frequency times each stack's scale; side: the stack (but for the two halves of a cut); looks: those that want it,
// a bit each
struct StageOctave {
    uint64_t s0, s1;
    float w, fs[2];
    int side;
    uint32_t looks;
    float rho;
    int reach;
    float is2, tau, norm, va, vb;
};
struct StageLook {
    int stat, le;
    float value, factor, x[8], z[8];
};
struct StageTest {
    float value, skip;
    int le;
};
// np: the points sampled (a leading point repeated `lead` times, at most 3, is sampled once and counted that often: the
// same float sum)   // (var > 0: its points are kept as looks are, 8 a slot, and var times their mean square distance
// from their mean is a cost too)
struct StageDisc {
    int n, abs;
    float centre, scale, spread, var, x[32], z[32];
    int np, lead;
};
//   // cost: scale (v - centre)^2; spread: how many standard deviations the second stack may still move v
struct StagePhase {
    uint64_t na, nb, s0, s1;
    uint32_t centre;
    float weight;
};
// the soft area's stages (core/profile.hpp): one from the phases alone, then one a permutation: an octave of one stack,
// at every point of the grid a channel: w2 = its width squared; its area octaves
struct AreaNoise {
    uint64_t na, nb;
    int abs, noct;
    float centre, w2, base;
    uint64_t s0[4], s1[4];
    float amp2[4], va[4], vb[4];
};
struct AreaStart {
    int nphase, nch;
    float limit;
    StagePhase phase[16];
    AreaNoise ch[5];
};
struct AreaStage {
    // second: the octave's other stack; had: the channel has a sum already; other: the channels begun before; the
    // arrays by channel
    uint64_t na, nb, s0, s1;
    int second, had, last, cur, nother, other[4], abs[5];
    float fs[2], amp, limit, va, vb, centre[5], w2[5];
    // the channel's octaves still to come, both stacks
    int nrest;
    uint64_t r0[4], r1[4];
    float ramp2[4], rva[4], rvb[4];
    // areablur: grid x grid points `cells` lattice cells apart, the corners lo .. hi around the origin's cell, 1 / s^2,
    // AREA_TAU2 / s^2, 1 / (2 pi s^2)
    int grid, lo, hi;
    float cells, is2, tau, norm, base;
    // tail: no area stage after it; carry: the channels whose sums a later stage wants
    int tail;
    uint32_t carry;
    int n, np;
    signed char x[MOST_AREA_POINTS], z[MOST_AREA_POINTS]; // np: n rounded up to 4
};
// a cut with a ring (core/profile.hpp), one stage a stack: the octave at the origin and at up to 16 points around it, weighed
struct RingStage {
    uint64_t na, nb, s0, s1;
    int second, last, le, n;
    float w, fs[2], level, va, vb, x[16], z[16], wt[16];
};
struct Stage {
    // AREA, RING: its place in CudaCutsState::areas, ::rings
    int area;
    // ruled: the origin test ends here: the target's rule; more: the channel's sum so far is taken up from the stage
    // before; whole: this stage ends the channel; axis: its place in the rule's order; last: the seeds that pass are
    // the result
    int kind, noct, ntest, axis, last, more, whole, ruled;
    // looks whose sums are taken up, are kept, are complete after this stage
    uint32_t looks_in, looks_out, judge;
    // left: the most the channel's octaves after this stage can add; lo, hi: its bounds (x 10000)
    uint64_t na, nb;
    float factor, left, lo, hi;
    int ncond, cond_le[4];
    float cond_v[4];
    // the running cost: taken up from the stages before; the most it may be after this one
    int scored;
    float limit;
    StageOctave o[MOST_OCTAVES];
    StageTest t[8];
    StageLook look[6];
    StageDisc disc;
    int nphase;
    StagePhase phase[16];
};
// what waits between the stages: per seed (its place in the first stage's list of passing seeds) its index and FIELDS +
// 8 looks floats (soft area: FIELDS + c the variance channel c still lacks, then a sum a point for each channel)
enum { SUM, SIDE, SHIFT_BY, VALUES, COST = 8, FIELDS };
// af: the soft area's values, by the seed's place in the list (field k of place i at k room + i; two buffers in turn,
// as the lists): per point the begun channels' terms, then each channel's sum
struct Buffers {
    const uint64_t *idx;
    uint64_t *kept, *out;
    uint32_t *list[2], *count, *cursor;
    float *f;
    uint32_t room;
    float *af[2];
    uint32_t astride;
};
struct CudaCutsState {
    cudaStream_t stream = nullptr;
    uint64_t *hout = nullptr, *idx = nullptr;
    uint32_t cap = 0, room = 0;
    int blocks = 0, scheme = 0, nlook = 0, fields = 0, cuts_end = 0, looks_end = 0, origin_end = 0, group_from = 0, group_end = 0;
    // passing: by profile, the share of the seeds each group of cuts lets pass, once measured
    Buffers b{};
    std::vector<Stage> stages;
    std::vector<AreaStage> areas;
    std::vector<RingStage> rings;
    AreaStart area_start{};
    std::map<uint64_t, std::vector<float>> passing;
    uint64_t key = 0;
    // rules: the targets' on the card, by the caller's address
    FloodRule *rule = nullptr;
    uint8_t *table = nullptr;
    std::map<const FloodRule *, std::pair<FloodRule *, uint8_t *>> rules;
    ~CudaCutsState() {
        drop();
        cudaFree(idx);
        cudaFree(b.out);
        cudaFree(b.count);
        for (auto &r : rules) {
            cudaFree(r.second.first);
            cudaFree(r.second.second);
        }
        if (hout) cudaFreeHost(hout);
        if (stream) cudaStreamDestroy(stream);
    }
    void drop() {
        cudaFree(b.kept);
        cudaFree(b.list[0]);
        cudaFree(b.list[1]);
        cudaFree(b.f);
        cudaFree(b.af[0]);
        cudaFree(b.af[1]);
        b.kept = nullptr;
        b.list[0] = b.list[1] = nullptr;
        b.f = nullptr;
        b.af[0] = b.af[1] = nullptr;
        room = 0;
    }
};

__device__ __forceinline__ uint64_t dmix(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
// an octave's cell and fractions at an input (x0, 0, z0), its state after the offsets
struct FOct {
    int ix, iy, iz;
    float x, y, z;
    FastRng r;
};
__device__ __forceinline__ float frac45(uint64_t m) { return float(uint32_t((m & ((1ULL << 45) - 1)) >> 13)) * 0x1p-32f; }
__device__ __forceinline__ FOct foct(uint64_t a, uint64_t b, float x0, float z0) {
    FOct o{0, 0, 0, 0.f, 0.f, 0.f, FastRng(a, b)};
    const uint64_t mx = o.r.next() >> 11, my = o.r.next() >> 11, mz = o.r.next() >> 11; // (offsets m 2^-45)
    const float x = frac45(mx) + x0, z = frac45(mz) + z0, bx = floorf(x), bz = floorf(z);
    o.ix = int(mx >> 45) + int(bx);
    o.iy = int(my >> 45);
    o.iz = int(mz >> 45) + int(bz);
    o.x = x - bx;
    o.y = frac45(my);
    o.z = z - bz;
    return o;
}
__device__ __forceinline__ float fbound(const FOct &o) { // perlin_bound(_at)
    const float f[3] = {o.x, o.y, o.z}, t[3] = {fp_fade(o.x), fp_fade(o.y), fp_fade(o.z)};
    float b = 0;
#pragma unroll
    for (int c = 0; c < 8; c++) {
        float d[3], w = 1;
#pragma unroll
        for (int k = 0; k < 3; k++) {
            const int e = (c >> k) & 1;
            d[k] = e ? 1.f - f[k] : f[k];
            w *= e ? t[k] : 1.f - t[k];
        }
        b += w * fmaxf(d[0] + d[1], fmaxf(d[0] + d[2], d[1] + d[2]));
    }
    return b;
}
__device__ __forceinline__ float fvar(const FOct &o) { // perlin_var
    float W[3], S[3];
    const float f[3] = {o.x, o.y, o.z};
#pragma unroll
    for (int k = 0; k < 3; k++) {
        const float t = fp_fade(f[k]), a = (1 - t) * (1 - t), b = t * t;
        W[k] = a + b;
        S[k] = a * f[k] * f[k] + b * (f[k] - 1) * (f[k] - 1);
    }
    return 0.625f * S[0] * W[1] * W[2] + 0.75f * W[0] * S[1] * W[2] + 0.625f * W[0] * W[1] * S[2];
}

// an octave's mean around the origin, a Gaussian's (core/look.hpp gauss_octave; as blur_grid with one point)
__device__ __forceinline__ void add_gradient(uint32_t h, float X, float Y, float Z, float &gx, float &gy, float &gz);
__device__ __forceinline__ float gauss_octave(const ColPerm &p, const FOct &o, const StageOctave &g, float ty) {
    const int lo = 1 - g.reach;
    const float half = .5f * g.is2, q = __expf(-g.is2), X0 = 1.f - ty, X1 = ty, Y0 = X0 * o.y, Y1 = X1 * (o.y - 1.f),
                Z0 = g.tau * X0, Z1 = g.tau * X1, w = o.z - float(lo), g0 = __expf(-half * w * w), r0 = __expf(g.is2 * (w - .5f));
    float u = o.x - float(lo), b = 0;
    for (int a = lo; a <= g.reach; a++, u -= 1.f) {
        const int A = p[(o.ix + a) & 255] + o.iy, b0 = p[A & 255] + o.iz, b1 = p[(A + 1) & 255] + o.iz;
        float P = 0, Q = 0, e = g0, r = r0, z = w;
        for (int c = lo; c <= g.reach; c++, z -= 1.f) {
            float gx = 0, gy = 0, gz = 0;
            add_gradient(p[(b0 + c) & 255], X0, Y0, Z0, gx, gy, gz);
            add_gradient(p[(b1 + c) & 255], X1, Y1, Z1, gx, gy, gz);
            P += e * gx;
            Q += e * (gy + gz * z);
            e *= r;
            r *= q;
        }
        b += __expf(-half * u * u) * (g.tau * u * P + Q);
    }
    return g.norm * b;
}
__device__ __forceinline__ float blur_var(const StageOctave &g, float y) {
    const float t = fp_fade(y), p = (1.f - t) * (1.f - t), q = t * t;
    return g.va * (p + q) + g.vb * (p * y * y + q * (1.f - y) * (1.f - y));
} // (its variance, given the y-phase)
// The block's four warps take their seeds in rounds of 128 together, and before each octave they write the identity of
// all four warps' tables as words (64 stores a thread in place of 256 bytes), between two barriers: 3-7% off the
// stages' time on a GTX 1080 Ti, the same seeds passing
__device__ __forceinline__ void block_identity() {
    __syncthreads();
    uint32_t *w = reinterpret_cast<uint32_t *>(col_sm);
#pragma unroll 8
    for (uint32_t r = 0; r < 64; r++) {
        const uint32_t k = threadIdx.x + 128 * r;
        w[k] = (k >> 5) * 0x01010101u;
    }
    __syncthreads();
}
template <int KIND, int NL>
__global__ void stage_kernel(const Stage S, const Buffers B, int si, uint32_t m, int scheme, const FloodRule *rule,
                             const uint8_t *table) {
    const ColPerm perm = col_of(threadIdx.x);
    const uint32_t lane = threadIdx.x & 31, n = si ? B.count[si] : m;
    auto field = [&](int k, uint32_t slot) -> float & { return B.f[size_t(k) * B.room + slot]; };
    for (uint32_t round = blockIdx.x * 128; round < n; round += gridDim.x * 128) {
        const uint32_t at = round + (threadIdx.x & ~31u);
        bool ok = at + lane < n;
        const uint32_t i = ok ? at + lane : at < n ? at : n - 1, slot = si ? B.list[si & 1][i] : 0;
        const uint64_t index = si ? B.kept[slot] : B.idx[i];
        const uint64_t seed = scheme == 0   ? (index * 0x9e3779b97f4a7c15ULL) ^ 0x6a09e667f3bcc909ULL
                              : scheme == 1 ? dmix(index)
                                            : index,
                       s = seed ^ 0x6a09e667f3bcc909ULL;
        FastRng w(dmix(s), dmix(s + 0x9e3779b97f4a7c15ULL));
        const uint64_t wa = w.next(), wb = w.next();
        FastRng root(wa ^ S.na, wb ^ S.nb);
        uint64_t ra[2], rb[2];
#pragma unroll
        for (int k = 0; k < 2; k++) {
            ra[k] = root.next();
            rb[k] = root.next();
        }
        constexpr bool GAUSS = KIND == GAUSS_FIRST || KIND == GAUSS_SECOND,
                       DISC = KIND == DISC_FIRST || KIND == DISC_SECOND || GAUSS,
                       ONE = KIND == FIRST_STACK || KIND == DISC_FIRST || KIND == GAUSS_FIRST,
                       TWO = KIND == SECOND_STACK || KIND == DISC_SECOND || KIND == GAUSS_SECOND;
        float cost = (DISC || KIND == PHASES) && S.scored ? field(COST, slot) : 0.f;
        // the y-phases of a profile's 'phasecost' octaves, both stacks: no permutation
        if (KIND == PHASES)
            for (int q = 0; q < S.nphase; q++) {
                const StagePhase &g = S.phase[q];
                if (!q || g.na != S.phase[q - 1].na || g.nb != S.phase[q - 1].nb) {
                    FastRng r2(wa ^ g.na, wb ^ g.nb);
                    for (int k = 0; k < 2; k++) {
                        ra[k] = r2.next();
                        rb[k] = r2.next();
                    }
                }
#pragma unroll
                for (int k = 0; k < 2; k++) {
                    const float d = fabsf(float(int(phase_top(FastRng(ra[k] ^ g.s0, rb[k] ^ g.s1)) - g.centre))) * 0x1p-31f;
                    cost += g.weight * d * d * (3.f - 2.f * d);
                }
            }
        float sum = S.more || (TWO && !(DISC && NL)) ? field(SUM, slot) : 0.f, px = KIND == CHANNEL ? field(SHIFT_BY, slot) : 0.f,
              sd2 = 0, bd2 = 0, look[NL ? NL : 1][8];
        int first = 0;
#pragma unroll
        for (int l = 0; l < NL; l++) {
#pragma unroll
            for (int d = 0; d < 8; d++) look[l][d] = S.looks_in >> l & 1 ? field(FIELDS + 8 * l + d, slot) : 0.f;
        }
        if (ONE) { // the stack with the larger spread first; the other's bound and spread
            float sd[2] = {0, 0}, bd[2] = {0, 0};
            for (int q = 0; q < S.noct; q++) {
                const StageOctave &g = S.o[q];
#pragma unroll
                for (int k = 0; k < 2; k++) {
                    const FOct o = foct(ra[k] ^ g.s0, rb[k] ^ g.s1, 0, 0);
                    sd[k] += g.w * g.w * (GAUSS ? blur_var(g, o.y) : fvar(o) * (DISC ? g.rho : 1.f));
                    if (!DISC) bd[k] += g.w * fbound(o);
                }
            }
            first = sd[0] >= sd[1] ? 0 : 1;
            sd2 = (DISC ? 1.f : S.factor) * sqrtf(first ? sd[0] : sd[1]);
            bd2 = S.factor * (first ? bd[0] : bd[1]);
        }
        if (TWO) first = field(SIDE, slot) > 0;
        for (int q = 0; q < S.noct; q++) {
            const StageOctave &g = S.o[q];
            const int side = ONE ? first : TWO ? 1 - first : g.side;
            const float fs = side ? g.fs[1] : g.fs[0], shift = KIND == CHANNEL ? px * fs : 0.f;
            const FOct o = foct((side ? ra[1] : ra[0]) ^ g.s0, (side ? rb[1] : rb[0]) ^ g.s1, shift, shift);
            block_identity();
            col_perm<false, false>(o.r, perm.col);
            const float ty = fp_fade(o.y);
            if (DISC && NL) { // (its points are below, with the looks')
            } else if (GAUSS) {
                sum += g.w * gauss_octave(perm, o, g, ty);
            } else if (DISC) {
                float v = 0;
                for (int i = 0; i < S.disc.np; i += 4) {
#pragma unroll
                    // (only the points there are: they were made in fours)
                    for (int d = i; d < i + 4; d++)
                        if (d < S.disc.np) {
                            const float x = o.x + S.disc.x[d] * fs, z = o.z + S.disc.z[d] * fs, bx = floorf(x), bz = floorf(z);
                            const float u = fp_sample(perm, o.ix + int(bx), o.iy, o.iz + int(bz), x - bx, o.y, z - bz, ty);
                            v += d ? u : float(S.disc.lead) * u;
                        }
                }
                sum += g.w * v;
            } else if (KIND != LOOK_ONLY) sum += g.w * fp_sample(perm, o.ix, o.iy, o.iz, o.x, o.y, o.z, ty);
#pragma unroll
            for (int l = 0; l < NL; l++)
                if (g.looks >> l & 1) {
#pragma unroll
                    for (int d = 0; d < 8; d++) {
                        const float x = o.x + S.look[l].x[d] * fs, z = o.z + S.look[l].z[d] * fs, bx = floorf(x), bz = floorf(z);
                        look[l][d] += g.w * fp_sample(perm, o.ix + int(bx), o.iy, o.iz + int(bz), x - bx, o.y, z - bz, ty);
                    }
                }
        }
        // the tests
        if (KIND == PHASES) ok &= cost <= S.limit;
        if (DISC && NL) {
            float m2 = 0;
#pragma unroll
            for (int l = 0; l < NL; l++) {
#pragma unroll
                for (int d = 0; d < 8; d++) sum += look[l][d];
            }
            if (TWO) {
                const float mean = sum * (.125f / NL);
#pragma unroll
                for (int l = 0; l < NL; l++) {
#pragma unroll
                    for (int d = 0; d < 8; d++) m2 += (look[l][d] - mean) * (look[l][d] - mean);
                }
                cost += S.disc.var * m2;
            }
        }
        if (DISC) {
            const float v = sum * S.factor, room = ONE ? S.disc.spread * sd2 : 0.f,
                        e = fmaxf(0.f, (S.disc.abs ? fminf(fabsf(v - S.disc.centre), fabsf(v + S.disc.centre))
                                                   : fabsf(v - S.disc.centre)) -
                                           room);
            cost += S.disc.scale * e * e;
            ok &= cost <= S.limit;
        }
        if (KIND == FIRST_STACK || KIND == SECOND_STACK)
            for (int t = 0; t < S.ntest; t++) {
                const StageTest &c = S.t[t];
                const float v = sum * S.factor, room = KIND == SECOND_STACK ? 0.f : c.skip > 0 ? fminf(bd2, c.skip * sd2) : bd2;
                ok &= c.le ? v - room <= c.value : v + room >= c.value;
            }
        if (KIND == CHANNEL) {
            const float r = sum * S.factor * 1e4f, room = S.whole ? 0.08f : S.left * S.factor * 1e4f + 0.08f;
            if (S.whole) {
                const int a = int(r - room), b = int(r + room);
                ok &= float(b) >= S.lo && float(a) <= S.hi;
                for (int q = 0; q < S.ncond; q++) ok &= S.cond_le[q] ? float(a) <= S.cond_v[q] : float(b) >= S.cond_v[q];
            } else {
                ok &= r + room >= S.lo - 2 && r - room <= S.hi + 2;
                for (int q = 0; q < S.ncond; q++) ok &= S.cond_le[q] ? r - room <= S.cond_v[q] + 2 : r + room >= S.cond_v[q] - 2;
            }
            // the target's rule at the origin; near a threshold the seed passes
            if (S.ruled && rule && ok) {
                float val[5];
                for (int k = 0; k < 5; k++) val[k] = k == S.axis ? sum * S.factor : field(VALUES + k, slot);
                bool near = false, dead = false;
                int cell = 0;
                for (int a = 0; a < 5; a++) {
                    const RuleAxis &ax = rule->axis[a];
                    bool ne;
                    const int q = classify_float(ax, val[a], ne);
                    near |= ne;
                    dead |= ax.dead >> q & 1;
                    cell += q * ax.stride;
                }
                ok = near || (!dead && (rule->cave.on ? cave_state(rule->cave, val, true) != 0 : table[cell] == 2));
            }
        }
#pragma unroll
        for (int l = 0; l < NL; l++)
            if (S.judge >> l & 1) {
                const StageLook &L = S.look[l];
                float v = look[l][0];
#pragma unroll
                for (int d = 1; d < 8; d++)
                    v = L.stat == 0 ? v + look[l][d] : L.stat == 1 ? fminf(v, look[l][d]) : fmaxf(v, look[l][d]);
                v *= L.stat == 0 ? L.factor * 0.125f : L.factor;
                ok &= L.le ? v <= L.value : v >= L.value;
            }
        const uint32_t mask = __ballot_sync(0xffffffffu, ok);
        if (!mask) continue;
        uint32_t to = 0;
        if (lane == 0) to = atomicAdd(B.count + si + 1, uint32_t(__popc(mask)));
        to = __shfl_sync(0xffffffffu, to, 0);
        if (!ok) continue;
        to += __popc(mask & ((1u << lane) - 1));
        if (S.last) {
            B.out[to] = index;
            continue;
        }
        const uint32_t mine = si ? slot : to;
        B.list[~si & 1][to] = mine;
        if (!si) B.kept[mine] = index;
        if (ONE) {
            field(SUM, mine) = sum;
            field(SIDE, mine) = float(first);
        }
        if ((KIND == PHASES || (DISC && TWO)) || (DISC && ONE && !si)) field(COST, mine) = DISC && ONE ? 0.f : cost;
        if (KIND == SHIFT_SUM) field(SHIFT_BY, mine) = 4.f * sum * S.factor;
        if (KIND == CHANNEL) {
            if (S.whole) field(VALUES + S.axis, mine) = sum * S.factor;
            else field(SUM, mine) = sum;
        }
#pragma unroll
        for (int l = 0; l < NL; l++)
            if (S.looks_out >> l & 1) {
#pragma unroll
                for (int d = 0; d < 8; d++) field(FIELDS + 8 * l + d, mine) = look[l][d];
            }
    }
}
// ---- the soft area
struct Pair {
    uint64_t ra[2], rb[2];
};
__device__ __forceinline__ Pair stacks_of(uint64_t wa, uint64_t wb, uint64_t na, uint64_t nb) {
    FastRng r(wa ^ na, wb ^ nb);
    Pair p;
#pragma unroll
    for (int k = 0; k < 2; k++) {
        p.ra[k] = r.next();
        p.rb[k] = r.next();
    }
    return p;
}
__device__ __forceinline__ float area_varf(float va, float vb, uint64_t a, uint64_t b) {
    const float f = float(phase_top(FastRng(a, b))) * 0x1p-32f, t = fp_fade(f), p = (1.f - t) * (1.f - t), q = t * t;
    return va * (p + q) + vb * (p * f * f + q * (1.f - f) * (1.f - f));
}
__device__ __forceinline__ float area_const(float centre, float w2, int abs, float var) {
    return 0.5f * logf(1.f + var / w2) + centre * centre / (2.f * (w2 + var)) - (abs ? 0.6931472f : 0.f);
} // (area_term at v = 0)
__device__ __forceinline__ uint32_t claim(uint32_t *cursor, uint32_t lane) {
    uint32_t at = 0;
    if (lane == 0) at = atomicAdd(cursor, 32u);
    return __shfl_sync(0xffffffffu, at, 0);
}
// the first stage: the phase cost and every channel's expected factor
__global__ void area_phases_kernel(const AreaStart S, const Buffers B, int si, uint32_t m, int scheme) {
    const uint32_t lane = threadIdx.x & 31;
    while (true) {
        const uint32_t at = claim(B.cursor + si, lane);
        if (at >= m) return;
        bool ok = at + lane < m;
        const uint64_t index = B.idx[ok ? at + lane : at];
        const uint64_t seed = scheme == 0   ? (index * 0x9e3779b97f4a7c15ULL) ^ 0x6a09e667f3bcc909ULL
                              : scheme == 1 ? dmix(index)
                                            : index,
                       s = seed ^ 0x6a09e667f3bcc909ULL;
        FastRng w(dmix(s), dmix(s + 0x9e3779b97f4a7c15ULL));
        const uint64_t wa = w.next(), wb = w.next();
        float cost = 0;
        Pair p{};
        for (int q = 0; q < S.nphase; q++) {
            const StagePhase &g = S.phase[q];
            if (!q || g.na != S.phase[q - 1].na || g.nb != S.phase[q - 1].nb) p = stacks_of(wa, wb, g.na, g.nb);
#pragma unroll
            for (int k = 0; k < 2; k++) {
                const float d = fabsf(float(int(phase_top(FastRng(p.ra[k] ^ g.s0, p.rb[k] ^ g.s1)) - g.centre))) * 0x1p-31f;
                cost += g.weight * d * d * (3.f - 2.f * d);
            }
        }
        for (int c = 0; c < S.nch; c++) {
            const AreaNoise &a = S.ch[c];
            p = stacks_of(wa, wb, a.na, a.nb);
            float var = 0;
            for (int q = 0; q < a.noct; q++) {
#pragma unroll
                for (int k = 0; k < 2; k++) var += a.amp2[q] * area_varf(a.va[q], a.vb[q], p.ra[k] ^ a.s0[q], p.rb[k] ^ a.s1[q]);
            }
            cost += area_const(a.centre, a.w2, a.abs, var) - a.base;
        }
        ok &= cost <= S.limit;
        const uint32_t mask = __ballot_sync(0xffffffffu, ok);
        if (!mask) continue;
        uint32_t to = 0;
        if (lane == 0) to = atomicAdd(B.count + si + 1, uint32_t(__popc(mask)));
        to = __shfl_sync(0xffffffffu, to, 0);
        if (!ok) continue;
        to += __popc(mask & ((1u << lane) - 1));
        B.list[~si & 1][to] = to;
        B.kept[to] = index;
        B.f[size_t(COST) * B.room + to] = cost;
    }
}
// an octave blurred at G x G points (areas_pass's area_blurred), b by rows of z: each row of corners is summed over z
// for the G rows of points, then over x for the G columns.
// A corner's part at a point (u, w) away: a Gaussian of both times its gradient's product with (tau u, y, tau w); the
// Gaussians along z by two products a corner adds hash h's gradient, its three parts times X, Y, Z (core/noise.hpp
// gradient: 0-3 x y, 4-7 x z, 8-11, 13, 15 y z, 12, 14 y x; bit 0 the first one's sign, bit 1 the second's): no
// conversion to float, four times a product's time
__device__ __forceinline__ void add_gradient(uint32_t h, float X, float Y, float Z, float &gx, float &gy, float &gz) {
    h &= 15;
    const uint32_t s0 = h << 31, s1 = (h << 30) & 0x80000000u;
    const bool a = h < 4, b = h < 8, c = (h & 13) == 12;
    auto flip = [](float v, uint32_t s) { return __uint_as_float(__float_as_uint(v) ^ s); };
    if (b || c) gx += flip(X, b ? s0 : s1);
    if (a || !b) gy += flip(Y, a ? s1 : s0);
    if (!a && !c) gz += flip(Z, s1);
}
template <int G>
__device__ __forceinline__ void blur_grid(const ColPerm &p, const FOct &o, const AreaStage &S, float ty, float *b) {
    constexpr int H = G / 2;
    const float half = .5f * S.is2, q = __expf(-S.is2);
    float g0[G], r0[G];
#pragma unroll
    // (from w to w - 1: times exp(is2 (w - 1/2)); that then times exp(-is2))
    for (int j = 0; j < G; j++) {
        const float w = o.z + float(j - H) * S.cells - float(S.lo);
        g0[j] = __expf(-half * w * w);
        r0[j] = __expf(S.is2 * (w - .5f));
    }
#pragma unroll
    for (int i = 0; i < G * G; i++) b[i] = 0;
    const float X0 = 1.f - ty, X1 = ty, Y0 = X0 * o.y, Y1 = X1 * (o.y - 1.f), Z0 = S.tau * X0, Z1 = S.tau * X1;
    float u = o.x - float(S.lo);
    for (int a = S.lo; a <= S.hi; a++, u -= 1.f) {
        const int A = p[(o.ix + a) & 255] + o.iy, b0 = p[A & 255] + o.iz, b1 = p[(A + 1) & 255] + o.iz;
        float P[G], Q[G], g[G], r[G], z = o.z - float(S.lo);
#pragma unroll
        for (int j = 0; j < G; j++) {
            P[j] = Q[j] = 0;
            g[j] = g0[j];
            r[j] = r0[j];
        }
        for (int c = S.lo; c <= S.hi; c++, z -= 1.f) {
            float gx = 0, gy = 0, gz = 0;
            add_gradient(p[(b0 + c) & 255], X0, Y0, Z0, gx, gy, gz);
            add_gradient(p[(b1 + c) & 255], X1, Y1, Z1, gx, gy, gz);
#pragma unroll
            for (int j = 0; j < G; j++) {
                P[j] += g[j] * gx;
                Q[j] += g[j] * (gy + gz * (z + float(j - H) * S.cells));
                g[j] *= r[j];
                r[j] *= q;
            }
        }
#pragma unroll
        for (int i = 0; i < G; i++) {
            const float w = u + float(i - H) * S.cells, e = S.norm * __expf(-half * w * w), f = e * S.tau * w;
#pragma unroll
            for (int j = 0; j < G; j++) b[j * G + i] += f * P[j] + e * Q[j];
        }
    }
}
// the same with whole numbers, for N corners a side known beforehand: a corner's gradient is three 2-bit numbers (-1,
// 0, 1) out of three words, the weights along z are made once a seed (2^14 = 1), so a corner costs a read, three fields
// and three 16-bit products a layer. The two layers' sums and the columns' weights are floats core/noise.hpp gradient:
// its x, y or z part for the hashes 0 .. 15
constexpr uint32_t grad_fields(int axis) {
    constexpr int g[3][16] = {{1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0, 1, 0, -1, 0},
                              {1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1},
                              {0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1, 0, 1, 0, -1}};
    uint32_t w = 0;
    for (int h = 0; h < 16; h++) w |= uint32_t(g[axis][h] & 3) << (2 * h);
    return w;
}
constexpr uint32_t FX = grad_fields(0), FY = grad_fields(1), FZ = grad_fields(2);
__device__ __forceinline__ int field2(uint32_t w, uint32_t at) {
    int r;
    asm("bfe.s32 %0, %1, %2, 2;" : "=r"(r) : "r"(w), "r"(at));
    return r;
}
__device__ __forceinline__ int mads16(short a, short b, int c) {
    int r;
    asm("mad.wide.s16 %0, %1, %2, %3;" : "=r"(r) : "h"(a), "h"(b), "r"(c));
    return r;
}
template <int G, int N>
__device__ __forceinline__ void blur_whole(const ColPerm &p, const FOct &o, const AreaStage &S, float ty, float *b) {
    constexpr int H = G / 2;
    const float half = .5f * S.is2;
    short gi[G][N], zi[G][N];
#pragma unroll
    for (int j = 0; j < G; j++) {
        const float w0 = o.z + float(j - H) * S.cells - float(S.lo);
#pragma unroll
        for (int c = 0; c < N; c++) {
            const float w = w0 - float(c), g = 16384.f * __expf(-half * w * w);
            gi[j][c] = short(__float2int_rn(g));
            zi[j][c] = short(__float2int_rn(g * w * S.tau));
        }
    }
#pragma unroll
    for (int i = 0; i < G * G; i++) b[i] = 0;
    const float X0 = 1.f - ty, X1 = ty, Y0 = X0 * o.y, Y1 = X1 * (o.y - 1.f), norm = S.norm / 16384.f;
    float u = o.x - float(S.lo);
#pragma unroll 1
    for (int a = 0; a < N; a++, u -= 1.f) {
        const int A = p[(o.ix + S.lo + a) & 255] + o.iy, s0 = p[A & 255] + o.iz + S.lo, s1 = p[(A + 1) & 255] + o.iz + S.lo;
        int P[2][G], Q[2][G], Z[2][G];
#pragma unroll
        for (int j = 0; j < G; j++) P[0][j] = P[1][j] = Q[0][j] = Q[1][j] = Z[0][j] = Z[1][j] = 0;
#pragma unroll
        for (int c = 0; c < N; c++) {
#pragma unroll
            for (int k = 0; k < 2; k++) {
                const uint32_t h = (uint32_t(p[((k ? s1 : s0) + c) & 255]) & 15) * 2;
                const short x = short(field2(FX, h)), y = short(field2(FY, h)), z = short(field2(FZ, h));
#pragma unroll
                for (int j = 0; j < G; j++) {
                    P[k][j] = mads16(gi[j][c], x, P[k][j]);
                    Q[k][j] = mads16(gi[j][c], y, Q[k][j]);
                    Z[k][j] = mads16(zi[j][c], z, Z[k][j]);
                }
            }
        }
        float px[G], qz[G];
#pragma unroll
        for (int j = 0; j < G; j++) {
            px[j] = X0 * float(P[0][j]) + X1 * float(P[1][j]);
            qz[j] = Y0 * float(Q[0][j]) + Y1 * float(Q[1][j]) + X0 * float(Z[0][j]) + X1 * float(Z[1][j]);
        }
#pragma unroll
        for (int i = 0; i < G; i++) {
            const float w = u + float(i - H) * S.cells, e = norm * __expf(-half * w * w), f = e * S.tau * w;
#pragma unroll
            for (int j = 0; j < G; j++) b[j * G + i] += f * px[j] + e * qz[j];
        }
    }
}
// a seed's area values (by its place in the list): per point the begun channels' terms (L), then each channel's sum
template <int G, int N = 0> __global__ void area_kernel(const AreaStage S, const Buffers B, int si, int scheme) {
    const ColPerm perm = col_of(threadIdx.x);
    const uint32_t lane = threadIdx.x & 31, n = B.count[si];
    auto field = [&](int k, uint32_t slot) -> float & { return B.f[size_t(k) * B.room + slot]; };
    while (true) {
        const uint32_t at = claim(B.cursor + si, lane);
        if (at >= n) return;
        bool ok = at + lane < n;
        const uint32_t slot = B.list[si & 1][ok ? at + lane : at];
        const uint64_t index = B.kept[slot];
        const uint64_t seed = scheme == 0   ? (index * 0x9e3779b97f4a7c15ULL) ^ 0x6a09e667f3bcc909ULL
                              : scheme == 1 ? dmix(index)
                                            : index,
                       s = seed ^ 0x6a09e667f3bcc909ULL;
        FastRng w(dmix(s), dmix(s + 0x9e3779b97f4a7c15ULL));
        const uint64_t wa = w.next(), wb = w.next();
        const Pair p = stacks_of(wa, wb, S.na, S.nb);
        float rest = 0;
        for (int q = 0; q < S.nrest; q++) {
#pragma unroll
            for (int k = 0; k < 2; k++) rest += S.ramp2[q] * area_varf(S.rva[q], S.rvb[q], p.ra[k] ^ S.r0[q], p.rb[k] ^ S.r1[q]);
        }
        const float amp2 = S.amp * S.amp, w2 = S.w2[S.cur], mid = S.centre[S.cur];
        const int ab = S.abs[S.cur];
        const bool begun = S.had || S.second, anyL = begun || S.nother > 0;
        float cost = field(COST, slot), var = rest;
        int side;
        if (S.second) side = field(SIDE, slot) > 0 ? 0 : 1;
        else {
            const float v0 = amp2 * area_varf(S.va, S.vb, p.ra[0] ^ S.s0, p.rb[0] ^ S.s1),
                        v1 = amp2 * area_varf(S.va, S.vb, p.ra[1] ^ S.s0, p.rb[1] ^ S.s1);
            side = v0 >= v1 ? 0 : 1;
            var += side ? v0 : v1;
            if (!S.had) cost -= area_const(mid, w2, ab, rest + v0 + v1) - S.base;
        }
        const float wo = w2 + (begun ? field(FIELDS + S.cur, slot) : 0.f), wn = w2 + var, ko = 0.5f / wo, kn = 0.5f / wn,
                    co = 0.5f * __logf(wo / w2), cn = 0.5f * __logf(wn / w2), ao = 2.f * mid / wo, an = 2.f * mid / wn;
        const FOct o = foct((side ? p.ra[1] : p.ra[0]) ^ S.s0, (side ? p.rb[1] : p.rb[0]) ^ S.s1, 0, 0);
        col_perm<false>(o.r, perm.col);
        const float ty = fp_fade(o.y), fs = side ? S.fs[1] : S.fs[0];
        const uint32_t me = ok ? at + lane : 0;
        float *in = B.af[si & 1], *out = B.af[~si & 1];
        const size_t R = B.room, own = size_t(1 + S.cur) * S.np;
        float acc = 0;
        // (blurred: kept in registers, written for the seeds that pass)
        float kl[G > 0 ? G * G : 1], kv[G > 0 ? G * G : 1];
        auto point = [&](int i, float add) {
            float l = anyL ? in[size_t(i) * R + me] : 0.f, v = begun ? in[(own + i) * R + me] : 0.f;
            // the channel's old term out (as area_term)
            if (begun) {
                const float a = ab ? fabsf(v) : v, d = a - mid;
                l -= co + ko * d * d - (ab ? __logf(1.f + __expf(-ao * a)) : 0.f);
            }
            v += add;
            const float a = ab ? fabsf(v) : v, d = a - mid;
            l += cn + kn * d * d - (ab ? __logf(1.f + __expf(-an * a)) : 0.f) - (begun ? 0.f : S.base);
            acc += __expf(-l); // and the new one in
            // (in place; the seeds that pass take them along below)
            if constexpr (G > 0) {
                kl[i] = l;
                kv[i] = v;
            } else if (ok && !S.tail) {
                in[size_t(i) * R + me] = l;
                in[(own + i) * R + me] = v;
            }
        };
        if constexpr (G > 0) {
            float bl[G * G];
            if constexpr (N > 0) blur_whole<G, N>(perm, o, S, ty, bl);
            else blur_grid<G>(perm, o, S, ty, bl);
#pragma unroll
            for (int i = 0; i < G * G; i++) point(i, S.amp * bl[i]);
        } else
            for (int i = 0; i < S.n; i++) {
                const float x = o.x + S.x[i] * fs, z = o.z + S.z[i] * fs, bx = floorf(x), bz = floorf(z);
                point(i, S.amp * fp_sample(perm, o.ix + int(bx), o.iy, o.iz + int(bz), x - bx, o.y, z - bz, ty));
            }
        ok &= cost - __logf(acc / float(S.n)) <= S.limit;
        const uint32_t mask = __ballot_sync(0xffffffffu, ok);
        if (!mask) continue;
        uint32_t to = 0;
        if (lane == 0) to = atomicAdd(B.count + si + 1, uint32_t(__popc(mask)));
        to = __shfl_sync(0xffffffffu, to, 0);
        if (!ok) continue;
        to += __popc(mask & ((1u << lane) - 1));
        if (S.last) {
            B.out[to] = index;
            continue;
        }
        B.list[~si & 1][to] = slot;
        field(FIELDS + S.cur, slot) = var;
        if (!S.second) {
            field(SIDE, slot) = float(side);
            field(COST, slot) = cost;
        }
        if (!S.tail) {
            if constexpr (G > 0) {
#pragma unroll
                for (int i = 0; i < G * G; i++) out[size_t(i) * R + to] = kl[i];
                if (S.carry >> S.cur & 1)
#pragma unroll
                    for (int i = 0; i < G * G; i++) out[(own + i) * R + to] = kv[i];
            } else
                for (int i = 0; i < S.n; i++) out[size_t(i) * R + to] = in[size_t(i) * R + me];
            for (int c = 0; c < 5; c++)
                if ((S.carry >> c & 1) && !(G > 0 && c == S.cur)) {
                    const size_t k = size_t(1 + c) * S.np;
                    for (int i = 0; i < S.n; i++) out[(k + i) * R + to] = in[(k + i) * R + me];
                }
        }
    }
}
// a seed's area values (by its place in the list): per point the begun channels' terms (L), then each channel's sum
template <int G, int N = 0> __global__ void area_rounds(const AreaStage S, const Buffers B, int si, int scheme) {
    const ColPerm perm = col_of(threadIdx.x);
    const uint32_t lane = threadIdx.x & 31, n = B.count[si];
    auto field = [&](int k, uint32_t slot) -> float & { return B.f[size_t(k) * B.room + slot]; };
    // (area_kernel in rounds of the block, as stage_kernel: for a grid of one point and for 3 x 3 points of 8 and 10
    // corners a side; plains' 12 a side read x.93 in rounds, the others x1.06-1.14)
    constexpr bool ROUNDS = true;
    uint32_t round = blockIdx.x * 128;
    while (true) {
        uint32_t at;
        if constexpr (ROUNDS) {
            if (round >= n) return;
            at = round + (threadIdx.x & ~31u);
            round += gridDim.x * 128;
        } else {
            at = claim(B.cursor + si, lane);
            if (at >= n) return;
        }
        bool ok = at + lane < n;
        const uint32_t slot = B.list[si & 1][ok ? at + lane : ROUNDS && at >= n ? n - 1 : at];
        const uint64_t index = B.kept[slot];
        const uint64_t seed = scheme == 0   ? (index * 0x9e3779b97f4a7c15ULL) ^ 0x6a09e667f3bcc909ULL
                              : scheme == 1 ? dmix(index)
                                            : index,
                       s = seed ^ 0x6a09e667f3bcc909ULL;
        FastRng w(dmix(s), dmix(s + 0x9e3779b97f4a7c15ULL));
        const uint64_t wa = w.next(), wb = w.next();
        const Pair p = stacks_of(wa, wb, S.na, S.nb);
        float rest = 0;
        for (int q = 0; q < S.nrest; q++) {
#pragma unroll
            for (int k = 0; k < 2; k++) rest += S.ramp2[q] * area_varf(S.rva[q], S.rvb[q], p.ra[k] ^ S.r0[q], p.rb[k] ^ S.r1[q]);
        }
        const float amp2 = S.amp * S.amp, w2 = S.w2[S.cur], mid = S.centre[S.cur];
        const int ab = S.abs[S.cur];
        const bool begun = S.had || S.second, anyL = begun || S.nother > 0;
        float cost = field(COST, slot), var = rest;
        int side;
        if (S.second) side = field(SIDE, slot) > 0 ? 0 : 1;
        else {
            const float v0 = amp2 * area_varf(S.va, S.vb, p.ra[0] ^ S.s0, p.rb[0] ^ S.s1),
                        v1 = amp2 * area_varf(S.va, S.vb, p.ra[1] ^ S.s0, p.rb[1] ^ S.s1);
            side = v0 >= v1 ? 0 : 1;
            var += side ? v0 : v1;
            if (!S.had) cost -= area_const(mid, w2, ab, rest + v0 + v1) - S.base;
        }
        const float wo = w2 + (begun ? field(FIELDS + S.cur, slot) : 0.f), wn = w2 + var, ko = 0.5f / wo, kn = 0.5f / wn,
                    co = 0.5f * __logf(wo / w2), cn = 0.5f * __logf(wn / w2), ao = 2.f * mid / wo, an = 2.f * mid / wn;
        const FOct o = foct((side ? p.ra[1] : p.ra[0]) ^ S.s0, (side ? p.rb[1] : p.rb[0]) ^ S.s1, 0, 0);
        if constexpr (ROUNDS) block_identity();
        col_perm<false, !ROUNDS>(o.r, perm.col);
        const float ty = fp_fade(o.y), fs = side ? S.fs[1] : S.fs[0];
        const uint32_t me = ok ? at + lane : 0;
        float *in = B.af[si & 1], *out = B.af[~si & 1];
        const size_t R = B.room, own = size_t(1 + S.cur) * S.np;
        float acc = 0;
        // (blurred: kept in registers, written for the seeds that pass)
        float kl[G > 0 ? G * G : 1], kv[G > 0 ? G * G : 1];
        auto point = [&](int i, float add) {
            float l = anyL ? in[size_t(i) * R + me] : 0.f, v = begun ? in[(own + i) * R + me] : 0.f;
            // the channel's old term out (as area_term)
            if (begun) {
                const float a = ab ? fabsf(v) : v, d = a - mid;
                l -= co + ko * d * d - (ab ? __logf(1.f + __expf(-ao * a)) : 0.f);
            }
            v += add;
            const float a = ab ? fabsf(v) : v, d = a - mid;
            l += cn + kn * d * d - (ab ? __logf(1.f + __expf(-an * a)) : 0.f) - (begun ? 0.f : S.base);
            acc += __expf(-l); // and the new one in
            // (in place; the seeds that pass take them along below)
            if constexpr (G > 0) {
                kl[i] = l;
                kv[i] = v;
            } else if (ok && !S.tail) {
                in[size_t(i) * R + me] = l;
                in[(own + i) * R + me] = v;
            }
        };
        if constexpr (G > 0) {
            float bl[G * G];
            if constexpr (N > 0) blur_whole<G, N>(perm, o, S, ty, bl);
            else blur_grid<G>(perm, o, S, ty, bl);
#pragma unroll
            for (int i = 0; i < G * G; i++) point(i, S.amp * bl[i]);
        } else
            for (int i = 0; i < S.n; i++) {
                const float x = o.x + S.x[i] * fs, z = o.z + S.z[i] * fs, bx = floorf(x), bz = floorf(z);
                point(i, S.amp * fp_sample(perm, o.ix + int(bx), o.iy, o.iz + int(bz), x - bx, o.y, z - bz, ty));
            }
        ok &= cost - __logf(acc / float(S.n)) <= S.limit;
        const uint32_t mask = __ballot_sync(0xffffffffu, ok);
        if (!mask) continue;
        uint32_t to = 0;
        if (lane == 0) to = atomicAdd(B.count + si + 1, uint32_t(__popc(mask)));
        to = __shfl_sync(0xffffffffu, to, 0);
        if (!ok) continue;
        to += __popc(mask & ((1u << lane) - 1));
        if (S.last) {
            B.out[to] = index;
            continue;
        }
        B.list[~si & 1][to] = slot;
        field(FIELDS + S.cur, slot) = var;
        if (!S.second) {
            field(SIDE, slot) = float(side);
            field(COST, slot) = cost;
        }
        if (!S.tail) {
            if constexpr (G > 0) {
#pragma unroll
                for (int i = 0; i < G * G; i++) out[size_t(i) * R + to] = kl[i];
                if (S.carry >> S.cur & 1)
#pragma unroll
                    for (int i = 0; i < G * G; i++) out[(own + i) * R + to] = kv[i];
            } else
                for (int i = 0; i < S.n; i++) out[size_t(i) * R + to] = in[size_t(i) * R + me];
            for (int c = 0; c < 5; c++)
                if ((S.carry >> c & 1) && !(G > 0 && c == S.cur)) {
                    const size_t k = size_t(1 + c) * S.np;
                    for (int i = 0; i < S.n; i++) out[(k + i) * R + to] = in[(k + i) * R + me];
                }
        }
    }
}
// The y-phases of a profile's 'phasecost' octaves, both stacks: no permutation, so no shared memory either, and with it
// as many warps as the registers allow. (Launched like the stages that make permutations, three blocks of 128 threads a
// processor, a scheduler had three warps to hide each instruction's latency with, and half of its turns went by empty.)
struct PhaseStage {
    int n, si, last, scored;
    float limit;
    StagePhase phase[16];
};
template <int N>
__global__ void phases_kernel(const PhaseStage S, const Buffers B, uint32_t m, int scheme) { // N: the terms (0: S.n of them)
    const uint32_t lane = threadIdx.x & 31, n = S.si ? B.count[S.si] : m;
    const int nt = N ? N : S.n;
    while (true) {
        uint32_t at = 0;
        if (lane == 0) at = atomicAdd(B.cursor + S.si, 32u);
        at = __shfl_sync(0xffffffffu, at, 0);
        if (at >= n) return;
        bool ok = at + lane < n;
        const uint32_t i = ok ? at + lane : at, slot = S.si ? B.list[S.si & 1][i] : 0;
        const uint64_t index = S.si ? B.kept[slot] : B.idx[i];
        const uint64_t seed = scheme == 0   ? (index * 0x9e3779b97f4a7c15ULL) ^ 0x6a09e667f3bcc909ULL
                              : scheme == 1 ? dmix(index)
                                            : index,
                       s = seed ^ 0x6a09e667f3bcc909ULL;
        FastRng w(dmix(s), dmix(s + 0x9e3779b97f4a7c15ULL));
        const uint64_t wa = w.next(), wb = w.next();
        uint64_t ra[2] = {0, 0}, rb[2] = {0, 0};
        float cost = S.scored ? B.f[size_t(COST) * B.room + slot] : 0.f;
#pragma unroll
        for (int q = 0; q < (N ? N : 16); q++) {
            if (!N && q >= nt) break;
            const StagePhase &g = S.phase[q];
            if (!q || g.na != S.phase[q - 1].na) {
                FastRng r(wa ^ g.na, wb ^ g.nb);
                for (int k = 0; k < 2; k++) {
                    ra[k] = r.next();
                    rb[k] = r.next();
                }
            }
#pragma unroll
            for (int k = 0; k < 2; k++) {
                const float d = fabsf(float(int(phase_top(FastRng(ra[k] ^ g.s0, rb[k] ^ g.s1)) - g.centre))) * 0x1p-31f;
                cost += g.weight * d * d * (3.f - 2.f * d);
            }
        }
        ok &= cost <= S.limit;
        const uint32_t mask = __ballot_sync(0xffffffffu, ok);
        if (!mask) continue;
        uint32_t to = 0;
        if (lane == 0) to = atomicAdd(B.count + S.si + 1, uint32_t(__popc(mask)));
        to = __shfl_sync(0xffffffffu, to, 0);
        if (!ok) continue;
        to += __popc(mask & ((1u << lane) - 1));
        if (S.last) {
            B.out[to] = index;
            continue;
        }
        const uint32_t mine = S.si ? slot : to;
        B.list[~S.si & 1][to] = mine;
        if (!S.si) B.kept[mine] = index;
        B.f[size_t(COST) * B.room + mine] = cost;
    }
}
// the same where the gate has made the cost: every seed goes on, in its order
__global__ void take_kernel(const Buffers B, const float *cost, uint32_t m) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < m; i += gridDim.x * blockDim.x) {
        B.kept[i] = B.idx[i];
        B.list[1][i] = i;
        B.f[size_t(COST) * B.room + i] = cost[i];
    }
    if (!blockIdx.x && !threadIdx.x) B.count[1] = m;
}
// ---- a cut with a ring
template <int SECOND> __global__ void ring_kernel(const RingStage S, const Buffers B, int si, uint32_t m, int scheme) {
    const ColPerm perm = col_of(threadIdx.x);
    const uint32_t lane = threadIdx.x & 31, n = si ? B.count[si] : m;
    auto field = [&](int k, uint32_t slot) -> float & { return B.f[size_t(k) * B.room + slot]; };
    // (in rounds of the block, as stage_kernel)
    for (uint32_t round = blockIdx.x * 128; round < n; round += gridDim.x * 128) {
        const uint32_t at = round + (threadIdx.x & ~31u);
        bool ok = at + lane < n;
        const uint32_t i = ok ? at + lane : at < n ? at : n - 1, slot = si ? B.list[si & 1][i] : 0;
        const uint64_t index = si ? B.kept[slot] : B.idx[i];
        const uint64_t seed = scheme == 0   ? (index * 0x9e3779b97f4a7c15ULL) ^ 0x6a09e667f3bcc909ULL
                              : scheme == 1 ? dmix(index)
                                            : index,
                       s = seed ^ 0x6a09e667f3bcc909ULL;
        FastRng w(dmix(s), dmix(s + 0x9e3779b97f4a7c15ULL));
        const uint64_t wa = w.next(), wb = w.next();
        const Pair p = stacks_of(wa, wb, S.na, S.nb);
        const int side =
            SECOND ? (field(SIDE, slot) > 0 ? 0 : 1)
            : area_varf(S.va, S.vb, p.ra[0] ^ S.s0, p.rb[0] ^ S.s1) >= area_varf(S.va, S.vb, p.ra[1] ^ S.s0, p.rb[1] ^ S.s1) ? 0
                                                                                                                             : 1;
        const FOct o = foct((side ? p.ra[1] : p.ra[0]) ^ S.s0, (side ? p.rb[1] : p.rb[0]) ^ S.s1, 0, 0);
        block_identity();
        col_perm<false, false>(o.r, perm.col);
        const float ty = fp_fade(o.y), fs = side ? S.fs[1] : S.fs[0];
        float v = fp_sample(perm, o.ix, o.iy, o.iz, o.x, o.y, o.z, ty);
        for (int q = 0; q < S.n; q += 8) {
#pragma unroll
            for (int d = q; d < q + 8; d++) {
                const float x = o.x + S.x[d] * fs, z = o.z + S.z[d] * fs, bx = floorf(x), bz = floorf(z);
                v += S.wt[d] * fp_sample(perm, o.ix + int(bx), o.iy, o.iz + int(bz), x - bx, o.y, z - bz, ty);
            }
        }
        v = v * S.w + (SECOND ? field(SUM, slot) : 0.f);
        ok &= S.le ? v <= S.level : v >= S.level;
        const uint32_t mask = __ballot_sync(0xffffffffu, ok);
        if (!mask) continue;
        uint32_t to = 0;
        if (lane == 0) to = atomicAdd(B.count + si + 1, uint32_t(__popc(mask)));
        to = __shfl_sync(0xffffffffu, to, 0);
        if (!ok) continue;
        to += __popc(mask & ((1u << lane) - 1));
        if (S.last) {
            B.out[to] = index;
            continue;
        }
        const uint32_t mine = si ? slot : to;
        B.list[~si & 1][to] = mine;
        if (!si) B.kept[mine] = index;
        if (!SECOND) {
            field(SUM, mine) = v;
            field(SIDE, mine) = float(side);
        }
    }
}
static void launch_ring(const CudaCutsState &st, const Stage &S, int si, uint32_t m) {
    RingStage r = st.rings[S.area];
    r.last = S.last;
    const int blocks = si ? st.blocks : std::min(st.blocks, int((m + 127) / 128));
    if (r.second) ring_kernel<1><<<blocks, 128, COL_BYTES, st.stream>>>(r, st.b, si, m, st.scheme);
    else ring_kernel<0><<<blocks, 128, COL_BYTES, st.stream>>>(r, st.b, si, m, st.scheme);
}
template <int KIND> static void launch(const Stage &S, const CudaCutsState &st, int si, uint32_t m) {
    if (KIND == PHASES) {
        // (8 blocks of 128 a processor: 32 warps)
        PhaseStage P{S.nphase, si, S.last, S.scored, S.limit, {}};
        for (int q = 0; q < 16; q++) P.phase[q] = S.phase[q];
        const int most = st.blocks / 3 * 8;
        const auto k = S.nphase == 3   ? phases_kernel<3>
                       : S.nphase == 4 ? phases_kernel<4>
                       : S.nphase == 5 ? phases_kernel<5>
                       : S.nphase == 6 ? phases_kernel<6>
                       : S.nphase == 7 ? phases_kernel<7>
                       : S.nphase == 8 ? phases_kernel<8>
                       : S.nphase == 9 ? phases_kernel<9>
                                       : phases_kernel<0>;
        k<<<si ? most : std::min(most, int((m + 127) / 128)), 128, 0, st.stream>>>(P, st.b, m, st.scheme);
        return;
    }
    const int nl = KIND == DISC_FIRST || KIND == DISC_SECOND                    ? __builtin_popcount(S.looks_in | S.looks_out)
                   : KIND >= SHIFT_SUM || !(S.looks_in | S.looks_out | S.judge) ? 0
                                                                                : st.nlook;
    constexpr int K = KIND < SHIFT_SUM || KIND == DISC_FIRST || KIND == DISC_SECOND ? KIND : 0; // (the kinds that take looks)
    const auto k = nl == 0   ? stage_kernel<KIND, 0>
                   : nl == 1 ? stage_kernel<K, 1>
                   : nl == 2 ? stage_kernel<K, 2>
                   : nl == 3 ? stage_kernel<K, 3>
                             : stage_kernel<(KIND < SHIFT_SUM ? KIND : 0), 6>;
    k<<<si ? st.blocks : std::min(st.blocks, int((m + 127) / 128)), 128, COL_BYTES, st.stream>>>(S, st.b, si, m, st.scheme,
                                                                                                 st.rule, st.table);
}

static void launch_area(const CudaCutsState &st, const Stage &S, int si, uint32_t m) {
    if (S.kind == AREA_PHASES) {
        area_phases_kernel<<<std::min(st.blocks / 3 * 8, int((m + 127) / 128)), 128, 0, st.stream>>>(st.area_start, st.b, si, m,
                                                                                                     st.scheme);
        return;
    }
    // (at a single point the whole numbers pay from 10 corners a side on: meadow at (0, 0), with 8 a side in its last
    // stage, read 5% fewer seeds a second with them)
    const AreaStage &A = st.areas[S.area];
    const int side = A.hi - A.lo + 1;
    auto pick = [&]() {
        if (A.grid == 1) switch (side) {
            case 10: return area_rounds<1, 10>;
            case 12: return area_rounds<1, 12>;
            case 14: return area_rounds<1, 14>;
            case 16: return area_rounds<1, 16>;
            }
        // (in rounds from 12 a side on: plains' x.93)
        if (A.grid == 3) switch (side) {
            case 8: return area_rounds<3, 8>;
            case 10: return area_rounds<3, 10>;
            case 12: return area_kernel<3, 12>;
            }
        return A.grid == 5 ? area_kernel<5> : A.grid == 3 ? area_kernel<3> : A.grid == 1 ? area_rounds<1> : area_rounds<0>;
    };
    pick()<<<st.blocks, 128, COL_BYTES, st.stream>>>(A, st.b, si, st.scheme);
}

bool CudaCuts::init(uint32_t capacity) {
    st = new CudaCutsState;
    st->cap = capacity;
    if (cudaStreamCreateWithFlags(&st->stream, cudaStreamNonBlocking) != cudaSuccess) return false;
    // (a block of 128 threads takes 32 KB of its processor's 96 KB of shared memory)
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, dev);
    st->blocks = p.multiProcessorCount * 3;
    return cudaMalloc(&st->b.count, 2 * MOST_STAGES * sizeof(uint32_t)) == cudaSuccess &&
           cudaMalloc(&st->b.out, size_t(capacity) * 8) == cudaSuccess &&
           cudaMallocHost(&st->hout, size_t(capacity) * 8) == cudaSuccess;
}
// the stages of a profile: its cuts, by groups of the same octaves (a group's sum gets all its tests), each stack a
// stage; then the looks and the origin test, or the other way round
void CudaCuts::set(const std::vector<CudaCutSpec> &cuts, int scheme, const CudaOriginSpec *origin, const FloodRule *rule,
                   const std::vector<uint8_t> *table) {
    st->rule = nullptr;
    st->table = nullptr;
    if (rule) { // (a rule is copied once: the caller keeps it where it is)
        auto r = st->rules.find(rule);
        if (r == st->rules.end()) {
            FloodRule *a = nullptr;
            uint8_t *b = nullptr;
            const bool ok = cudaMalloc(&a, sizeof(FloodRule)) == cudaSuccess && cudaMalloc(&b, table->size()) == cudaSuccess &&
                            cudaMemcpy(a, rule, sizeof(FloodRule), cudaMemcpyHostToDevice) == cudaSuccess &&
                            cudaMemcpy(b, table->data(), table->size(), cudaMemcpyHostToDevice) == cudaSuccess;
            // (no room: without it the seeds only pass)
            if (ok) r = st->rules.emplace(rule, std::make_pair(a, b)).first;
            else {
                cudaFree(a);
                cudaFree(b);
                cudaGetLastError();
            }
        }
        if (r != st->rules.end()) {
            st->rule = r->second.first;
            st->table = r->second.second;
        }
    }
    st->scheme = scheme;
    st->nlook = origin && !origin->front ? std::min(origin->nlook, 6) : 0;
    looks_first = cascade && st->nlook > 0;
    std::vector<Stage> &all = st->stages;
    all.clear();
    Stage blank{};
    auto scale = [](int side) { return side ? 337. / 331. : 1.; };
    uint32_t open = (1u << st->nlook) - 1, begun = 0, made[5][2] = {}; // made: the octaves the looks have seen
    for (int l = 0; l < st->nlook; l++) {
        const CudaLookSpec &L = origin->look[l];
        StageLook &q = blank.look[l];
        q.stat = L.stat;
        q.le = L.le;
        q.value = L.value;
        q.factor = float(origin->ch[L.ch].factor);
        for (int d = 0; d < 8; d++) {
            q.x[d] = L.x[d];
            q.z[d] = L.z[d];
        }
    }
    // the looks that want octave j of channel k; seen(): stack side's is sampled now; closing(S): what the looks' sums
    // need around a stage, once its octaves are seen
    auto wanted = [&](int k, int j) {
        uint32_t w = 0;
        for (int l = 0; l < st->nlook; l++)
            if (k >= 0 && origin->look[l].ch == k && j < origin->look[l].noct) w |= 1u << l;
        return w;
    };
    auto close = [&](Stage &S) {
        uint32_t now = 0;
        for (int q = 0; q < S.noct; q++) now |= S.o[q].looks;
        for (int l = 0; l < st->nlook; l++)
            if (open >> l & 1) {
                const CudaLookSpec &L = origin->look[l];
                const uint32_t need = (1u << L.noct) - 1;
                if ((made[L.ch][0] & need) == need && (made[L.ch][1] & need) == need) S.judge |= 1u << l;
            }
        S.looks_in = begun & open;
        begun |= now;
        open &= ~S.judge;
        S.looks_out = begun & open;
    };
    bool scored = false;
    st->areas.clear();
    st->rings.clear();
    // (its own first stage: the phase cost with every channel's expected factor)
    if (origin && origin->narea) {
        AreaStart &a = st->area_start;
        a = AreaStart{};
        a.nphase = origin->nphase;
        a.limit = origin->phase_limit;
        a.nch = origin->nareach;
        Stage S = blank;
        S.kind = AREA_PHASES;
        all.push_back(S);
        for (int i = 0; i < a.nphase; i++) {
            const CudaPhaseTerm &t = origin->phase[i];
            a.phase[i] = {t.na, t.nb, t.s0, t.s1, t.centre, t.weight};
        }
        for (int c = 0; c < a.nch; c++) {
            const CudaAreaChannel &q = origin->areach[c];
            const CudaNoiseSpec &m = origin->ch[q.ch];
            AreaNoise &r = a.ch[c];
            r.na = m.na;
            r.nb = m.nb;
            r.abs = q.abs;
            r.centre = q.centre;
            r.w2 = q.width * q.width;
            r.base = q.base;
            for (int i = 0; i < origin->narea; i++)
                if (origin->area[i].c == c && r.noct < 4) {
                    const int j = origin->area[i].j;
                    r.s0[r.noct] = m.salt[j][0];
                    r.s1[r.noct] = m.salt[j][1];
                    r.va[r.noct] = origin->area_va[i];
                    r.vb[r.noct] = origin->area_vb[i];
                    r.amp2[r.noct++] = float(m.weight[j] * m.weight[j] * m.factor * m.factor);
                }
        }
    } else if (origin && origin->nphase) {
        Stage S = blank;
        S.kind = PHASES;
        S.nphase = origin->nphase;
        S.limit = origin->phase_limit;
        for (int i = 0; i < S.nphase; i++) {
            const CudaPhaseTerm &t = origin->phase[i];
            S.phase[i] = {t.na, t.nb, t.s0, t.s1, t.centre, t.weight};
        }
        all.push_back(S);
        scored = true;
    }
    const int cuts_from = int(all.size());
    std::vector<std::vector<int>> groups;
    for (int i = 0; i < int(cuts.size()); i++) {
        const CudaCutSpec &a = cuts[i];
        bool joined = false;
        for (auto &g : groups) {
            const CudaCutSpec &b = cuts[g[0]];
            bool same = a.na == b.na && a.nb == b.nb && a.noct == b.noct && g.size() < 8 && !a.nring && !b.nring;
            for (int q = 0; q < a.noct && same; q++) same = a.salt[q][0] == b.salt[q][0] && a.salt[q][1] == b.salt[q][1];
            if (same) {
                g.push_back(i);
                joined = true;
                break;
            }
        }
        if (!joined) groups.push_back({i});
    }
    // a group's octaves are sampled for the looks while they are there only if many of its seeds go on to the looks: 8
    // points an octave take about half as long as making it again
    uint64_t key = groups.size();
    auto stir = [&](double v) {
        key = (key ^ uint64_t(int64_t(v * 1e6))) * 0x100000001b3ULL;
        key ^= key >> 29;
    };
    for (const auto &c : cuts) {
        stir(double(c.na >> 40));
        stir(double(c.salt[0][0] >> 40));
        stir(c.value);
        stir(c.skip);
    }
    for (int l = 0; l < st->nlook; l++) {
        stir(origin->look[l].value);
        stir(origin->look[l].x[0]);
    }
    st->key = key;
    const auto known = st->passing.find(key);
    for (size_t gi = 0; gi < groups.size(); gi++) {
        if (const CudaCutSpec &c = cuts[groups[gi][0]]; c.nring) {
            RingStage r{};
            r.na = c.na;
            r.nb = c.nb;
            r.s0 = c.salt[0][0];
            r.s1 = c.salt[0][1];
            r.le = c.le;
            r.n = c.nring;
            r.w = float(c.weight[0] * c.factor);
            for (int side = 0; side < 2; side++) r.fs[side] = float(scale(side) * c.frequency);
            // (va, vb: core/profile.hpp, AREA_VA and AREA_VB)
            r.va = 1.25f * 0.0593850593850594f * 0.7835497835497835f;
            r.vb = 0.75f * 0.7835497835497835f * 0.7835497835497835f;
            for (int i = 0; i < c.nring; i++) {
                r.x[i] = c.rx[i];
                r.z[i] = c.rz[i];
                r.wt[i] = c.rw[i];
            }
            for (int half = 0; half < 2; half++) {
                r.second = half;
                r.level = half ? float(c.value) : c.first;
                Stage S = blank;
                S.kind = RING;
                S.noct = 1;
                S.area = int(st->rings.size());
                st->rings.push_back(r);
                all.push_back(S);
            }
            continue;
        }
        const auto &g = groups[gi];
        const CudaCutSpec &a = cuts[g[0]];
        int k = -1;
        for (int c = 0; c < 5 && looks_first && known != st->passing.end() && known->second[gi] > 0.4f; c++)
            if (origin->ch[c].na == a.na && origin->ch[c].nb == a.nb) k = c;
        Stage S = blank;
        S.na = a.na;
        S.nb = a.nb;
        S.noct = a.noct;
        S.factor = float(a.factor);
        S.ntest = int(g.size());
        uint32_t bits = 0;
        for (int i = 0; i < S.ntest; i++) S.t[i] = {float(cuts[g[i]].value), float(cuts[g[i]].skip), cuts[g[i]].le};
        for (int q = 0; q < a.noct; q++) {
            StageOctave &o = S.o[q];
            o = {a.salt[q][0], a.salt[q][1], float(a.weight[q]), {0, 0}, 0, 0, 1.f};
            if (k < 0) continue;
            const CudaNoiseSpec &m = origin->ch[k];
            int j = -1;
            for (int h = 0; h < m.noct; h++)
                if (m.salt[h][0] == o.s0 && m.salt[h][1] == o.s1) j = h;
            if (j < 0 || (made[k][0] >> j & 1)) continue;
            o.looks = wanted(k, j) & open;
            bits |= 1u << j;
            for (int side = 0; side < 2; side++) o.fs[side] = float(scale(side) * m.frequency[j]);
        }
        for (int half = 0; half < 2; half++) {
            S.kind = half ? SECOND_STACK : FIRST_STACK;
            S.judge = 0;
            if (half && k >= 0) {
                made[k][0] |= bits;
                made[k][1] |= bits;
            }
            close(S);
            all.push_back(S);
        }
    }
    st->group_from = cuts_from;
    st->group_end = int(all.size());
    if (origin)
        for (int d = 0; d < origin->ndisc; d++) {
            const CudaDiscSpec &D = origin->disc[d];
            const CudaNoiseSpec &m = origin->ch[D.ch];
            Stage S = blank;
            S.na = m.na;
            S.nb = m.nb;
            S.noct = D.noct;
            S.factor = float(m.factor / D.n);
            S.limit = D.limit;
            S.disc.n = D.n;
            S.disc.abs = D.abs;
            S.disc.centre = D.centre;
            S.disc.scale = .5f / (D.width * D.width);
            S.disc.spread = float(D.z * m.factor);
            for (int i = 0; i < D.n; i++) {
                S.disc.x[i] = D.x[i];
                S.disc.z[i] = D.z_[i];
            }
            // (u + u + u is 3 u in float too, 4 u not always)
            S.disc.lead = 1;
            while (S.disc.lead < 3 && S.disc.lead < D.n && D.x[S.disc.lead] == D.x[0] && D.z_[S.disc.lead] == D.z_[0])
                S.disc.lead++;
            S.disc.np = D.n - S.disc.lead + 1;
            for (int i = 1; i < S.disc.np; i++) {
                S.disc.x[i] = D.x[i + S.disc.lead - 1];
                S.disc.z[i] = D.z_[i + S.disc.lead - 1];
            }
            for (int q = 0; q < D.noct; q++) {
                const int j = D.j[q];
                S.o[q] = {m.salt[j][0],
                          m.salt[j][1],
                          float(m.weight[j]),
                          {float(m.frequency[j]), float(scale(1) * m.frequency[j])},
                          0,
                          0,
                          D.rho[q]};
                if (D.reach[0]) {
                    StageOctave &g = S.o[q];
                    g.reach = D.reach[q];
                    g.is2 = 1.f / D.s2[q];
                    g.tau = D.tau[q];
                    g.va = D.va[q];
                    g.vb = D.vb[q];
                    g.norm = float(1 / (6.283185307179586 * D.s2[q]));
                }
            }
            const uint32_t slots = D.var > 0 ? (1u << D.n / 8) - 1 : 0;
            if (slots) {
                S.disc.var = float(.5 * m.factor * m.factor / D.n / (double(D.var) * D.var));
                for (int q = 0; q < D.noct; q++) S.o[q].looks = slots;
                for (int i = 0; i < D.n; i++) {
                    S.look[i / 8].x[i & 7] = D.x[i];
                    S.look[i / 8].z[i & 7] = D.z_[i];
                }
            }
            for (int half = 0; half < 2; half++) {
                S.kind = D.reach[0] ? half ? GAUSS_SECOND : GAUSS_FIRST : half ? DISC_SECOND : DISC_FIRST;
                S.scored = scored;
                S.looks_out = half ? 0 : slots;
                S.looks_in = half ? slots : 0;
                all.push_back(S);
            }
            scored = true;
        }
    if (origin)
        for (int i = 0; i < origin->narea; i++) {
            const CudaAreaStep &d = origin->area[i];
            const CudaNoiseSpec &m = origin->ch[origin->areach[d.c].ch];
            AreaStage a{};
            a.na = m.na;
            a.nb = m.nb;
            a.s0 = m.salt[d.j][0];
            a.s1 = m.salt[d.j][1];
            a.cur = d.c;
            a.base = origin->areach[d.c].base;
            a.amp = float(m.weight[d.j] * m.factor);
            a.va = origin->area_va[i];
            a.vb = origin->area_vb[i];
            if ((a.grid = origin->area_grid)) {
                const int reach = int(std::ceil((a.grid / 2) * origin->area_cells[i])) + origin->area_reach[i];
                a.lo = 1 - reach;
                a.hi = reach;
                a.cells = origin->area_cells[i];
                a.is2 = 1 / origin->area_s2[i];
                a.tau = origin->area_tau2 * a.is2;
                a.norm = a.is2 / 6.2831853f;
            }
            for (int k = 0; k < 2; k++) a.fs[k] = float(scale(k) * m.frequency[d.j] * origin->area_step);
            for (int c = 0; c < origin->nareach; c++) {
                a.abs[c] = origin->areach[c].abs;
                a.centre[c] = origin->areach[c].centre;
                a.w2[c] = origin->areach[c].width * origin->areach[c].width;
                bool begun = false;
                for (int q = 0; q < i; q++) begun |= origin->area[q].c == c;
                if (begun && c == d.c) a.had = 1;
                else if (begun) a.other[a.nother++] = c;
            }
            for (int q = i + 1; q < origin->narea; q++)
                if (origin->area[q].c == d.c && a.nrest < 4) {
                    const int j = origin->area[q].j;
                    a.r0[a.nrest] = m.salt[j][0];
                    a.r1[a.nrest] = m.salt[j][1];
                    a.rva[a.nrest] = origin->area_va[q];
                    a.rvb[a.nrest] = origin->area_vb[q];
                    a.ramp2[a.nrest++] = float(m.weight[j] * m.weight[j] * m.factor * m.factor);
                }
            a.n = origin->narea_points;
            a.np = a.n;
            for (int p = 0; p < a.n; p++) {
                a.x[p] = origin->area_x[p];
                a.z[p] = origin->area_z[p];
            }
            // (a channel begun now or before whose next octave comes later)
            for (int q = i + 1; q < origin->narea; q++) a.carry |= 1u << origin->area[q].c;
            {
                uint32_t keep = 0;
                for (int c = 0; c < origin->nareach; c++) {
                    bool before = c == d.c;
                    for (int q = 0; q < i; q++) before |= origin->area[q].c == c;
                    if (before) keep |= 1u << c;
                }
                a.carry &= keep;
            }
            for (int half = 0; half < 2; half++) {
                a.second = half;
                a.limit = d.limit[half];
                a.tail = half == 1 && i + 1 == origin->narea;
                uint32_t cy = a.carry;
                if (!half) a.carry |= 1u << d.c;
                Stage S = blank;
                S.kind = AREA;
                S.noct = 1;
                S.area = int(st->areas.size());
                st->areas.push_back(a);
                a.carry = cy;
                all.push_back(S);
            }
        }
    st->cuts_end = int(all.size());
    auto looks = [&]() {
        // (a look the cuts completed is closed already)
        for (int l = 0; l < st->nlook; l++)
            while (open >> l & 1) {
                const int k = origin->look[l].ch;
                const CudaNoiseSpec &m = origin->ch[k];
                Stage S = blank;
                S.kind = LOOK_ONLY;
                S.na = m.na;
                S.nb = m.nb;
                for (int j = 0; j < origin->look[l].noct; j++)
                    for (int side = 0; side < 2; side++)
                        if (!(made[k][side] >> j & 1) && S.noct < 6) {
                            S.o[S.noct++] = {m.salt[j][0],
                                             m.salt[j][1],
                                             float(m.weight[j]),
                                             {float(m.frequency[j]), float(scale(1) * m.frequency[j])},
                                             side,
                                             wanted(k, j) & open,
                                             1.f};
                            made[k][side] |= 1u << j;
                        }
                close(S);
                all.push_back(S);
            }
        st->looks_end = int(all.size());
    };
    auto origin_test = [&]() {
        Stage S = blank;
        const CudaNoiseSpec &sh = origin->shift;
        S.kind = SHIFT_SUM;
        S.na = sh.na;
        S.nb = sh.nb;
        S.factor = float(sh.factor);
        for (int j = 0; j < sh.noct; j++)
            for (int side = 0; side < 2; side++)
                S.o[S.noct++] = {sh.salt[j][0], sh.salt[j][1], float(sh.weight[j]), {0, 0}, side, 0, 1.f};
        S.looks_in = S.looks_out = 0;
        all.push_back(S);
        for (int c = 0; c < 5; c++) {
            const CudaNoiseSpec &m = origin->ch[c];
            const int total = 2 * m.noct;
            for (int k = 0; k < total;) {
                S = blank;
                S.kind = CHANNEL;
                S.na = m.na;
                S.nb = m.nb;
                S.factor = float(m.factor);
                S.axis = origin->axis[c];
                S.more = k > 0;
                S.lo = float(origin->lo[c]);
                S.hi = float(origin->hi[c]);
                for (int q = 0; q < origin->ncond; q++)
                    if (origin->cond_ch[q] == c) {
                        S.cond_le[S.ncond] = origin->cond_le[q];
                        S.cond_v[S.ncond++] = float(origin->cond_v[q]);
                    }
                const int end = total - k <= 6 && k ? total : std::min(total, k + 4);
                for (; k < end; k++) {
                    const int j = m.order[k >> 1], side = k & 1;
                    S.o[S.noct++] = {m.salt[j][0],
                                     m.salt[j][1],
                                     float(m.weight[j]),
                                     {float(m.frequency[j]), float(scale(1) * m.frequency[j])},
                                     side,
                                     0,
                                     1.f};
                }
                // (an octave at y = 0 never gives more than 1.03635: perlin_bound over all offsets)
                double left = 0;
                for (int q = k; q < total; q++) left += m.weight[m.order[q >> 1]] * 1.0365;
                S.left = float(left);
                S.whole = k == total;
                S.ruled = S.whole && c == 4;
                all.push_back(S);
            }
        }
        st->origin_end = int(all.size());
    };
    st->looks_end = st->origin_end = st->cuts_end;
    if (origin && !origin->front) {
        if (looks_first) {
            looks();
            origin_test();
        } else {
            origin_test();
            looks();
        }
    }
    if (!all.empty()) {
        all.back().last = 1;
        if (all.back().kind == AREA) st->areas.back().last = 1;
    }
    int slots = st->nlook;
    for (const Stage &S : st->stages)
        if (S.kind == DISC_FIRST) slots = std::max(slots, __builtin_popcount(S.looks_out));
    int fields = std::max(FIELDS + 8 * slots, st->areas.empty() ? 0 : FIELDS + 5);
    uint32_t astride = st->areas.empty() ? 0 : uint32_t((origin->nareach + 1) * origin->narea_points);
    // (room for the widest seen so far: several profiles take turns here, and each new room stops every stream of the card)
    if (fields > st->fields || astride > st->b.astride || !st->room) {
        fields = std::max(fields, st->fields);
        astride = std::max(astride, st->b.astride);
        const size_t bytes = size_t(astride ? 1024 : 256) << 20;
        cudaStreamSynchronize(st->stream);
        st->drop();
        st->fields = fields;
        st->room = uint32_t(std::min<size_t>(st->cap, bytes / ((size_t(fields) + 2 * size_t(astride)) * 4)));
        Buffers &b = st->b;
        b.room = st->room;
        b.cursor = b.count + MOST_STAGES;
        if (cudaMalloc(&b.kept, size_t(st->room) * 8) != cudaSuccess ||
            cudaMalloc(&b.list[0], size_t(st->room) * 4) != cudaSuccess ||
            cudaMalloc(&b.list[1], size_t(st->room) * 4) != cudaSuccess ||
            cudaMalloc(&b.f, size_t(st->room) * fields * 4) != cudaSuccess ||
            (astride && (cudaMalloc(&b.af[0], size_t(st->room) * astride * 4) != cudaSuccess ||
                         cudaMalloc(&b.af[1], size_t(st->room) * astride * 4) != cudaSuccess)))
            st->drop();
        b.astride = astride; // (the call's error stays: CudaGate::failed())
    }
}
void CudaCuts::run_card(const uint64_t *idx, uint32_t n, std::vector<uint64_t> &out, size_t *passed_cuts, const float *cost) {
    const std::vector<Stage> &all = st->stages;
    const int k = int(all.size());
    if (!st->room || !k || k >= MOST_STAGES) return;
    size_t cut_ok = 0;
    uint32_t c[MOST_STAGES];
    for (uint32_t at = 0; at < n; at += st->room) {
        const uint32_t m = std::min(st->room, n - at);
        st->b.idx = idx + at;
        cudaMemsetAsync(st->b.count, 0, 2 * MOST_STAGES * sizeof(uint32_t), st->stream);
        card_on(CARD_CUTS, st->stream);
        // (a look at each stage's own time: one feeder)
        static const bool timed = getenv("OCT_STAGE_TIMES");
        static double stage_s[MOST_STAGES];
        static uint64_t stage_n[MOST_STAGES];
        static int stage_calls = 0;
        static std::mutex stage_mu;
        double t0 = 0;
        auto now = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        if (timed) {
            cudaStreamSynchronize(st->stream);
            t0 = now();
        }
        for (int i = 0; i < k; i++) {
            switch (all[i].kind) {
            case FIRST_STACK: launch<FIRST_STACK>(all[i], *st, i, m); break;
            case SECOND_STACK: launch<SECOND_STACK>(all[i], *st, i, m); break;
            case LOOK_ONLY: launch<LOOK_ONLY>(all[i], *st, i, m); break;
            case SHIFT_SUM: launch<SHIFT_SUM>(all[i], *st, i, m); break;
            case PHASES:
                if (cost && !i && k > 1)
                    take_kernel<<<std::min(st->blocks / 3 * 8, int((m + 127) / 128)), 128, 0, st->stream>>>(st->b, cost + at, m);
                else launch<PHASES>(all[i], *st, i, m);
                break;
            case DISC_FIRST: launch<DISC_FIRST>(all[i], *st, i, m); break;
            case DISC_SECOND: launch<DISC_SECOND>(all[i], *st, i, m); break;
            case GAUSS_FIRST: launch<GAUSS_FIRST>(all[i], *st, i, m); break;
            case GAUSS_SECOND: launch<GAUSS_SECOND>(all[i], *st, i, m); break;
            case AREA_PHASES:
            case AREA: launch_area(*st, all[i], i, m); break;
            case RING: launch_ring(*st, all[i], i, m); break;
            default: launch<CHANNEL>(all[i], *st, i, m);
            }
            if (timed) {
                cudaStreamSynchronize(st->stream);
                const double t1 = now();
                std::lock_guard<std::mutex> l(stage_mu);
                stage_s[i] += t1 - t0;
                t0 = t1;
            }
        }
        if (timed) {
            uint32_t q[MOST_STAGES];
            cudaMemcpy(q, st->b.count, (k + 1) * sizeof(uint32_t), cudaMemcpyDeviceToHost);
            q[0] = m;
            std::lock_guard<std::mutex> l(stage_mu);
            for (int i = 0; i <= k; i++) stage_n[i] += q[i];
            if (++stage_calls % 200 == 0) {
                fprintf(stderr, "stages after %d calls:", stage_calls);
                for (int i = 0; i < k; i++)
                    fprintf(stderr, " [%d] %llu %.1f ms %.2f ns;", all[i].kind, (unsigned long long)stage_n[i], stage_s[i] * 1e3,
                            stage_s[i] * 1e9 / std::max<double>(1., double(stage_n[i])));
                fprintf(stderr, " out %llu\n", (unsigned long long)stage_n[k]);
            }
        }
        card_off();
        cudaMemcpyAsync(c, st->b.count, (k + 1) * sizeof(uint32_t), cudaMemcpyDeviceToHost, st->stream);
        if (cudaStreamSynchronize(st->stream) != cudaSuccess) return;
        c[0] = m;
        cut_ok += c[st->cuts_end];
        origin_ok += c[st->origin_end];
        if (looks_first) look_out += c[st->cuts_end] - c[st->looks_end];
        for (int i = 0; i < k; i++) turns += uint64_t(c[i]) * all[i].noct;
        if (looks_first && m > 100000 && !st->passing.count(st->key)) {
            std::vector<float> p;
            for (int i = st->group_from; i + 1 < st->group_end; i += 2) {
                float q = 1;
                for (int j = i; j < st->group_end; j += 2) q *= float(c[j + 2]) / float(std::max(1u, c[j]));
                p.push_back(q);
            }
            st->passing[st->key] = p;
        }
        const uint32_t got = c[k];
        if (!got) continue;
        cudaMemcpyAsync(st->hout, st->b.out, size_t(got) * 8, cudaMemcpyDeviceToHost, st->stream);
        if (cudaStreamSynchronize(st->stream) != cudaSuccess) return;
        out.insert(out.end(), st->hout, st->hout + got);
    }
    if (passed_cuts) *passed_cuts = cut_ok;
}
void CudaCuts::run(std::vector<uint64_t> &indices, size_t *passed_cuts) {
    if (passed_cuts) *passed_cuts = indices.size();
    if (st->stages.empty() || indices.empty()) return;
    if (!st->idx && cudaMalloc(&st->idx, size_t(st->cap) * 8) != cudaSuccess) return;
    std::vector<uint64_t> out;
    size_t ok = 0;
    for (size_t at = 0; at < indices.size(); at += st->cap) {
        const uint32_t n = uint32_t(std::min<size_t>(st->cap, indices.size() - at));
        size_t part = 0;
        cudaMemcpyAsync(st->idx, indices.data() + at, size_t(n) * 8, cudaMemcpyHostToDevice, st->stream);
        cudaStreamSynchronize(st->stream);
        run_card(st->idx, n, out, &part);
        ok += part;
    }
    if (passed_cuts) *passed_cuts = ok;
    std::sort(out.begin(), out.end());
    indices.swap(out);
}
CudaCuts::~CudaCuts() { delete st; }
}
#ifdef OCT_SYNTH
namespace octavian {
void synth_card_cuts(const GSynthTab &t) { synth_set(t); }
}
#endif
