// core/gpu/cudaflood.cu: see cudaflood.h. Built with -fmad=false (the exact sums must round as the CPU's and the game's).
#include "cudaflood.h"
#include "cudatables.h"
#include "cardbusy.h"
#include <cuda_runtime.h>
#include "fastperm.cuh"
#include "rule.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace octavian {
namespace {
constexpr uint32_t FLOOD_BIG = 4;
constexpr int MAXO = 46; // octaves of a seed
constexpr int FRAC = 44; // the fixed-point coordinates' bits under the quart
// sums of octaves are integers of 2^-28: the threads of a block add to one cell's in any order
constexpr float FIX = 0x1p28f, UNFIX = 0x1p-28f;
// The rules live in the card's constant memory (as a kernel's argument a rule would be copied to every thread's stack, and every
// weight read from there: 3-5 times slower). One slot a rule, shared by all the instances that have the same one.
constexpr int RSLOTS = 27;
static_assert(sizeof(FloodRule) * RSLOTS <= 60000);
__constant__ FloodRule cRule[RSLOTS];
__constant__ uint64_t cSalt[16][2];
#define R cRule[rs]
// an octave's offsets as fixed point quarts (offset << log2p); at y = 0 its y cell and fraction; its weight; sh: a
// coordinate's bits under 2^-32 cells; ax: its channel's place in the rule's order; its stack
struct Oct {
    uint64_t x, y, z;
    float fy, vy, w;
    uint8_t iy, sh, ax, side;
};
struct SeedNoise {
    uint8_t p[MAXO * 256];
    Oct o[MAXO];
};
__device__ __forceinline__ uint64_t mix64(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// octave q of the seed (all the noises the rule needs, stack A's octaves then stack B's), as Perlin::init makes it; w:
// its 64 words turn: turned_perm's; x, z and iy have as many cells added, y has not
__device__ __forceinline__ void make_octave(int rs, uint64_t index, int scheme, int q, uint32_t *w, Oct &o, uint32_t turn) {
    const uint64_t seed = scheme == 0   ? (index * 0x9e3779b97f4a7c15ULL) ^ 0x6a09e667f3bcc909ULL
                          : scheme == 1 ? mix64(index)
                                        : index;
    const uint64_t s = seed ^ 0x6a09e667f3bcc909ULL;
    FastRng u(mix64(s), mix64(s + 0x9e3779b97f4a7c15ULL));
    const uint64_t lo = u.next(), hi = u.next();
    int c = 0;
    while (q >= R.noise[c].base + 2 * R.noise[c].noct) c++;
    const RuleNoise &n = R.noise[c];
    const int k = q - n.base, side = k >= n.noct, j = k - side * n.noct;
    FastRng root(lo ^ n.na, hi ^ n.nb);
    uint64_t ra = 0, rb = 0;
    for (int i = 0; i <= side; i++) {
        ra = root.next();
        rb = root.next();
    }
    FastRng r(ra ^ cSalt[n.log2p[j]][0], rb ^ cSalt[n.log2p[j]][1]);
    // the offset is m 2^-45 cells, m = next() >> 11: in quarts, times 2^44: m << (log2p - 1)
    const int up = n.log2p[j] - 1;
    const uint64_t mx = r.next() >> 11, my = r.next() >> 11, mz = r.next() >> 11;
    o.x = mx << up;
    o.y = my << up;
    o.z = mz << up;
    o.iy = uint8_t(my >> 45);
    o.fy = float(uint32_t((my & ((1ULL << 45) - 1)) >> 13)) * 0x1p-32f;
    o.vy = fp_fade(o.fy);
    o.w = n.weight[j];
    o.sh = uint8_t(FRAC - 32 + n.log2p[j]);
    o.side = uint8_t(side);
    int a = 0;
    while (a < 4 && R.channel[a] != c) a++;
    o.ax = uint8_t(a);
    o.x += uint64_t(turn) << (o.sh + 32);
    o.z += uint64_t(turn) << (o.sh + 32);
    o.iy = uint8_t(o.iy + turn);
    turned_perm(r, w, turn);
}

// ---- float
__device__ __forceinline__ void split(uint64_t u, int sh, int &i, float &f) {
    const uint32_t lo = uint32_t(u), hi = uint32_t(u >> 32);
    i = int(hi >> sh);
    f = float(__funnelshift_rc(lo, hi, sh)) * 0x1p-32f;
} // (i: only its low 8 bits count)
constexpr uint64_t RATIO = uint64_t(337. / 331. * double(1ULL << FRAC) + 0.5);
constexpr long long RATIO30 = (long long)(337. / 331. * double(1 << 30) + 0.5);
// a quart coordinate in fixed point, per stack; shift: Sampler::shifted's sum in 2^-28 (it moves the coordinate by 4 times that)
__device__ __forceinline__ uint64_t along(int x, int side, int shift) {
    return side ? uint64_t(int64_t(x)) * RATIO + uint64_t((shift * RATIO30) >> 12)
                : (uint64_t(int64_t(x)) << FRAC) + uint64_t(int64_t(shift) << 18);
}
__device__ __forceinline__ int fix(float v) { return __float2int_rn(v * FIX); }
__device__ __forceinline__ float mix1(float t, float a, float b) { return fmaf(t, b - a, a); }
__device__ __forceinline__ float ffade(float t) { return t * t * t * fmaf(t, fmaf(t, 6.f, -15.f), 10.f); }
// fp_sample with fused multiply-adds (any value near a threshold is made again as the game does)
__device__ __forceinline__ float fsample(const uint8_t *p, int ix, int jy, int iz, float x, float dy, float z, float ty) {
    const int a0 = p[ix & 255] + jy, a1 = p[(ix + 1) & 255] + jy;
    const int b00 = p[a0 & 255] + iz, b01 = p[(a0 + 1) & 255] + iz, b10 = p[a1 & 255] + iz, b11 = p[(a1 + 1) & 255] + iz;
    const float tx = ffade(x), tz = ffade(z), x1 = x - 1.f, y1 = dy - 1.f, z1 = z - 1.f;
    const float lo = mix1(ty, mix1(tx, fp_grad(p[b00 & 255], x, dy, z), fp_grad(p[b10 & 255], x1, dy, z)),
                          mix1(tx, fp_grad(p[b01 & 255], x, y1, z), fp_grad(p[b11 & 255], x1, y1, z)));
    const float hi = mix1(ty, mix1(tx, fp_grad(p[(b00 + 1) & 255], x, dy, z1), fp_grad(p[(b10 + 1) & 255], x1, dy, z1)),
                          mix1(tx, fp_grad(p[(b01 + 1) & 255], x, y1, z1), fp_grad(p[(b11 + 1) & 255], x1, y1, z1)));
    return mix1(tz, lo, hi);
}
__device__ __forceinline__ int turn_of(const Oct &o) { return int((uint32_t(o.iy) - uint32_t(o.y >> (o.sh + 32))) & 255); }
// an octave at y = 0, times its weight; X, Z: along() for its stack
__device__ __forceinline__ int value_octave(const uint8_t *p, const Oct &o, uint64_t X, uint64_t Z) {
    int ix, iz;
    float x, z;
    const int sh = o.sh;
    split(X + o.x, sh, ix, x);
    split(Z + o.z, sh, iz, z);
    return fix(o.w * fsample(p, ix, o.iy, iz, x, o.fy, z, o.vy));
}
// an octave of the shift: half 0 its part of shift(x, 0, z), half 1 of shift(z, x, 0) (Sampler::shifted)
__device__ __forceinline__ int shift_octave(const uint8_t *p, const Oct &o, int half, int x, int z) {
    const int side = o.side, sh = o.sh;
    const uint64_t A = along(half ? z : x, side, 0) + o.x, B = half ? along(x, side, 0) + o.y : o.y,
                   D = half ? o.z : along(z, side, 0) + o.z;
    int i0, i1, i2;
    float f0, f1, f2;
    split(A, sh, i0, f0);
    split(B, sh, i1, f1);
    split(D, sh, i2, f2);
    i1 += turn_of(o);
    return fix(o.w * fsample(p, i0, i1, i2, f0, f1, f2, ffade(f1)));
}
struct Pos {
    uint64_t x[2], z[2];
}; // a point in fixed point quarts, per stack
__device__ __forceinline__ Pos position(int x, int z, int sx, int sz) {
    Pos p;
    for (int s = 0; s < 2; s++) {
        p.x[s] = along(x, s, sx);
        p.z[s] = along(z, s, sz);
    }
    return p;
}
// the same by one thread: the shift's sums; a channel's value (the first noct octaves of both stacks)
__device__ __forceinline__ void shift_alone(int rs, const uint8_t *perm, const Oct *oct, int x, int z, int &sx, int &sz) {
    sx = sz = 0;
    const int b = R.noise[4].base, n = 2 * R.noise[4].noct;
    for (int k = b; k < b + n; k++) {
        sx += shift_octave(perm + k * 256, oct[k], 0, x, z);
        sz += shift_octave(perm + k * 256, oct[k], 1, x, z);
    }
}
__device__ __forceinline__ float value_alone(int rs, int c, int noct, const uint8_t *perm, const Oct *oct, const Pos &at) {
    int v = 0;
    const int b = R.noise[c].base, n = R.noise[c].noct;
    for (int side = 0; side < 2; side++)
        for (int j = 0; j < noct; j++) {
            const int q = b + side * n + j;
            v += value_octave(perm + q * 256, oct[q], at.x[side], at.z[side]);
        }
    return float(v) * UNFIX;
}

// ---- the game's floats, operation for operation as core/noise.hpp (Perlin::value, NormalNoise::sample); its
// coordinates are doubles
constexpr double STRETCH = 337. / 331.; // stack B's coordinates
__device__ __forceinline__ float gfade(float t) { return t * t * t * (t * (t * 6.f - 15.f) + 10.f); }
__device__ __forceinline__ float gmix(float t, float a, float b) { return a + t * (b - a); }
__device__ __forceinline__ float ggrad(uint32_t h, float x, float y, float z) {
    h &= 15;
    const float u = h < 8 ? x : y, v = h < 4 ? y : (h & 13) == 12 ? x : z;
    return ((h & 1) ? -u : u) + ((h & 2) ? -v : v);
}
__device__ __forceinline__ double gwrap(double x) {
    return x >= -16777215.999999996 && x < 16777215.999999996 ? x : x - floor(x / 33554432. + .5) * 33554432.;
}
__device__ __noinline__ float gsample(const uint8_t *p, const Oct &o, int log2p, double x, double y, double z) {
    const double unit = 0x1p-45;
    const int up = log2p - 1;
    const int turn = turn_of(o);
    const uint64_t cells = uint64_t(turn) << (o.sh + 32);
    const double ox = double((o.x - cells) >> up) * unit, oy = double(o.y >> up) * unit, oz = double((o.z - cells) >> up) * unit;
    x = gwrap(x) + ox;
    y = gwrap(y) + oy;
    z = gwrap(z) + oz;
    const double bx = floor(x), by = floor(y), bz = floor(z);
    const int ix = int(bx), jy = int(by), iz = int(bz);
    const float dx = float(x - bx), dy = float(y - by), dz = float(z - bz), tx = gfade(dx), ty = gfade(dy), tz = gfade(dz);
    auto h = [&](int ex, int ey, int ez) {
        const int a = p[(ix + ex + turn) & 255];
        const int b = p[(a + jy + ey + turn) & 255];
        return p[(b + iz + ez + turn) & 255];
    };
    const float lo = gmix(ty, gmix(tx, ggrad(h(0, 0, 0), dx, dy, dz), ggrad(h(1, 0, 0), dx - 1.f, dy, dz)),
                          gmix(tx, ggrad(h(0, 1, 0), dx, dy - 1.f, dz), ggrad(h(1, 1, 0), dx - 1.f, dy - 1.f, dz)));
    const float hi = gmix(ty, gmix(tx, ggrad(h(0, 0, 1), dx, dy, dz - 1.f), ggrad(h(1, 0, 1), dx - 1.f, dy, dz - 1.f)),
                          gmix(tx, ggrad(h(0, 1, 1), dx, dy - 1.f, dz - 1.f), ggrad(h(1, 1, 1), dx - 1.f, dy - 1.f, dz - 1.f)));
    return gmix(tz, lo, hi);
}
// octave k of the block's list times its weight at (x, y, z)
__device__ __forceinline__ float gterm(const RuleNoise &n, int k, const uint8_t *perm, const Oct *oct, double x, double y,
                                       double z) {
    const int q = k - n.base, side = q >= n.noct, j = q - side * n.noct;
    const double s = side ? STRETCH : 1., f = 1. / double(1 << n.log2p[j]);
    return n.weight[j] * gsample(perm + k * 256, oct[k], n.log2p[j], x * s * f, y * s * f, z * s * f);
}
// NormalNoise::sample, of the first noct octaves
__device__ float gvalue(const RuleNoise &n, int noct, const uint8_t *perm, const Oct *oct, double x, double y, double z) {
    float v = 0;
    for (int j = 0; j < noct; j++)
        for (int side = 0; side < 2; side++) v += gterm(n, n.base + side * n.noct + j, perm, oct, x, y, z);
    return v;
}
__device__ __noinline__ float exact_value(int rs, int c, const uint8_t *perm, const Oct *oct, int x, int z, int lowpass,
                                          int noct) {
    if (lowpass) return gvalue(R.noise[c], noct, perm, oct, x, 0, z);
    const RuleNoise &sh = R.noise[4];
    const double px = double(x) + gvalue(sh, sh.noct, perm, oct, x, 0, z) * 4.f,
                 pz = double(z) + gvalue(sh, sh.noct, perm, oct, z, x, 0) * 4.f;
    return gvalue(R.noise[c], R.noise[c].noct, perm, oct, px, 0, pz);
}

// Target::state at quart (x, z) by one thread, from the floats alone (a screen: the looks at the anywhere engine's places)
__device__ __forceinline__ int quick_state(int rs, const uint8_t *table, const uint8_t *perm, const Oct *oct, int x, int z,
                                           bool shift) {
    int sx = 0, sz = 0;
    if (shift) shift_alone(rs, perm, oct, x, z, sx, sz);
    const Pos at = position(x, z, sx, sz);
    int k = 0;
    float v[5];
    for (int a = 0; a < 5; a++) {
        // (the channel does not matter to this target)
        const RuleAxis &ax = R.axis[a];
        if (ax.n == 0 && !R.cave.on) continue;
        const int c = R.channel[a];
        bool near;
        v[a] = value_alone(rs, c, R.noise[c].noct, perm, oct, at);
        const int i = classify_float(ax, v[a], near);
        if (ax.dead >> i & 1) return 0;
        k += i * ax.stride;
    }
    if (!R.cave.on) return table[k];
    return cave_state(R.cave, v, false) ? 2 : 0; // (an exact tie passes)
}

// the room for n floods at a time: each a bitmap of `words` (all 0 between floods), a queue (a ring) of qcap, a power of 2
// a free slot of n, from this processor's share of them on (blocks come and go in any order: from the block's number
// on, a search meets many taken ones)
struct Slots {
    uint32_t *lock, *bits, *queue;
    int n, sms;
    uint32_t words, qcap;
};
__device__ __forceinline__ int take_slot(uint32_t *lock, int n, int sms) {
    uint32_t sm;
    asm("mov.u32 %0, %%smid;" : "=r"(sm));
    const int share = n / sms > 0 ? n / sms : 1;
    int i = (int(sm) * share + blockIdx.x % share) % n;
    while (atomicCAS(&lock[i], 0u, 1u)) i = i + 1 == n ? 0 : i + 1;
    return i;
}

// A cell's answer from the game's own sums, when the fast floats cannot tell: by all threads of the block, an octave
// each, summed in the game's order (one thread alone took as long as thousands of cells). term: shared memory for L + 6
// doubles, L octaves at most (and 12 of the shift)
template <int L>
__device__ __noinline__ int exact_state(int rs, const uint8_t *table, const uint8_t *perm, const Oct *oct, int x, int z,
                                        int lowpass, const int *noct, float wscale, double *place) {
    const int t = threadIdx.x;
    double *at = place + L;
    float *term = reinterpret_cast<float *>(place), *v = reinterpret_cast<float *>(place + L + 2);
    int *said = reinterpret_cast<int *>(place + L + 5), *q = reinterpret_cast<int *>(place);
    const RuleNoise &N = R.noise[4]; // (q: once the terms are added up)
    __syncthreads();
    if (!lowpass) { // the shift
        if (t < 4 * N.noct) term[t] = gterm(N, N.base + (t >> 1), perm, oct, t & 1 ? z : x, t & 1 ? x : 0, t & 1 ? 0 : z);
        __syncthreads();
        // (the coordinates are doubles: an int plus a float would be a float)
        if (t < 2) {
            float a = 0;
            for (int j = 0; j < N.noct; j++)
                for (int side = 0; side < 2; side++) a += term[(side * N.noct + j) * 2 + t];
            at[t] = double(t ? z : x) + a * 4.f;
        }
    } else if (t < 2) at[t] = t ? z : x;
    __syncthreads();
    if (t < R.octaves && !(t >= N.base && t < N.base + 2 * N.noct)) {
        int c = 0;
        while (!(t >= R.noise[c].base && t < R.noise[c].base + 2 * R.noise[c].noct)) c++;
        term[t] = gterm(R.noise[c], t, perm, oct, at[0], 0, at[1]);
    }
    __syncthreads();
    if (t < 5) {
        const int c = R.channel[t];
        const RuleNoise &M = R.noise[c];
        const int m = lowpass && noct[c] < M.noct ? noct[c] : M.noct;
        float a = 0;
        if (R.axis[t].n || R.cave.on)
            for (int j = 0; j < m; j++)
                for (int side = 0; side < 2; side++) a += term[M.base + side * M.noct + j];
        v[t] = t == 4 ? a * wscale : a;
    }
    __syncthreads();
    if (t == 0) {
        int k = 0, s = 1;
        float w[5];
        for (int a = 0; a < 5; a++) {
            const RuleAxis &ax = R.axis[a];
            w[a] = v[a];
            if (ax.n == 0) continue;
            const int q = classify_exact(ax, v[a]);
            if (ax.dead >> q & 1) s = 0;
            k += q * ax.stride;
        }
        if (s && R.cave.on) {
            cave_q(R.cave, w, q);
            s = R.cave.decide(q, false);
        } else if (s) s = table[k];
        *said = s;
    }
    __syncthreads();
    int s = *said;
    __syncthreads();
    if (s < 0) { // (a cave target's exact tie with the surface)
        if (t == 0) *said = 2;
        __syncthreads();
        if (tied_before(R.cave, table, q, t, blockDim.x)) *said = 0;
        __syncthreads();
        s = *said;
        __syncthreads();
    }
    return s;
}
// The classes of m cells' values, a value a thread (one thread for a cell's five would leave most of the block
// waiting): in place of the sum the class, plus NEAR when only the exact sums can tell. Not for a cave target: its rule
// needs the values themselves
constexpr int NEAR = 256, SIGN = 512; // (SIGN: the weirdness is not negative)
__device__ __forceinline__ void classes(int rs, int NT, int t, int m, int (*acc)[5], float wscale) {
    const int a0 = t / m, c0 = t - a0 * m;
    for (int a = a0, c = c0; a < 5;) {
        const RuleAxis &ax = R.axis[a];
        if (ax.n) {
            bool near;
            float v = float(acc[c][a]) * UNFIX;
            if (a == 4) v *= wscale;
            const int q = classify_float(ax, v, near);
            acc[c][a] = q | (near ? NEAR : 0) | (v >= 0 ? SIGN : 0);
        }
        c += NT;
        while (c >= m && a < 5) {
            c -= m;
            a++;
        }
    }
}

#ifdef FLOOD_CLOCK
__device__ unsigned long long floodclk[12];
#define TICK(i)                                                                                                                  \
    if (t == 0) {                                                                                                                \
        const long long c = clock64();                                                                                           \
        atomicAdd(&floodclk[i], (unsigned long long)(c - tick0));                                                                \
        tick0 = c;                                                                                                               \
    }
#else
#define TICK(i)
#endif
// One block a job (most: a flood that has evaluated so many cells is left, FLOOD_BIG, for k_tiles; 0: none is). The
// block works through the front a round at a time, up to C cells: every octave of every cell is a piece of work of its
// own, dealt over the block's NT threads (a coarse flood's front is a few cells, and 46 octaves one after another in
// one thread are a long chain with the rest of the card idle). MO: room for so many octaves (the rule's).
template <int MO, int NT, int C>
__global__ void k_flood(int rs, const uint8_t *table, const FloodJob *jobs, int scheme, const int2 *probe, int nprobe,
                        const FloodStep *steps, int nsteps, Slots S, uint32_t most, FloodResult *out) {
    // (cell: its column and row in 16 bits each)
    __shared__ uint32_t permw[MO * 64];
    __shared__ Oct oct[MO];
    __shared__ uint8_t list[MO], state[C];
    __shared__ uint32_t cell[C];
    __shared__ Pos pos[C];
    __shared__ __align__(8) int acc[C][5];
    __shared__ int unsure, found, slot, cells, minx, maxx, minz, maxz, lo_i, hi_i, lo_j, hi_j, listed;
    __shared__ uint32_t tail;
    const uint8_t *perm = reinterpret_cast<const uint8_t *>(permw);
    const int t = threadIdx.x;
    const FloodJob job = jobs[blockIdx.x];
    FloodResult &res = out[blockIdx.x];
    long long tick0 = clock64();
    (void)tick0;
    if (t < R.octaves) make_octave(rs, job.index, scheme, t, permw + t * 64, oct[t], 4 * t & 255);
    if (t == 0) {
        unsure = 0;
        found = 0x7fffffff;
        res.flags = 0;
        res.edge = 0;
        res.steps = 0;
        for (int i = 0; i < 6; i++) res.cells[i] = 0;
        res.minx = res.maxx = res.minz = res.maxz = 0;
    }
    int x0 = job.x, z0 = job.z;
    const int nsh = 4 * R.noise[4].noct, shb = R.noise[4].base;
    // the value octaves of a flood: all of the rule's, or a lowpass flood's first ones
    auto make_list = [&](int lowpass, const int *noct) {
        __syncthreads();
        if (t == 0) {
            int n = 0;
            for (int a = 0; a < 5; a++) {
                const int c = R.channel[a];
                const RuleNoise &N = R.noise[c];
                const int m = lowpass && noct[c] < N.noct ? noct[c] : N.noct;
                if (R.axis[a].n == 0 && !R.cave.on) continue;
                for (int s = 0; s < 2; s++)
                    for (int j = 0; j < m; j++) list[n++] = uint8_t(N.base + s * N.noct + j);
            }
            listed = n;
        }
        __syncthreads();
    };
    // the states of cells [0, m): cell (i, j) lies at (x0 + (i - bias) mult, z0 + (j - bias) mult)
    auto evaluate = [&](int m, int bias, int mult, int lowpass, const int *noct, float wscale, bool contour = false) {
        const int nv = listed;
        if (t < m)
            for (int a = 0; a < 5; a++) acc[t][a] = 0;
        __syncthreads();
        if (!lowpass) {
            const uint32_t inv = ((1u << 20) + nsh - 1) / nsh;
            for (int it = t; it < m * nsh; it += NT) {
                const int c = int((it * inv) >> 20), q = it - c * nsh, k = shb + (q >> 1);
                const uint32_t g = cell[c];
                atomicAdd(&acc[c][q & 1], shift_octave(perm + k * 256, oct[k], q & 1, x0 + (int(g & 0xffff) - bias) * mult,
                                                       z0 + (int(g >> 16) - bias) * mult));
            }
            __syncthreads();
        }
        if (t < m) {
            const uint32_t g = cell[t];
            pos[t] = position(x0 + (int(g & 0xffff) - bias) * mult, z0 + (int(g >> 16) - bias) * mult, acc[t][0], acc[t][1]);
            acc[t][0] = acc[t][1] = 0;
        }
        __syncthreads();
        {
            const uint32_t inv = ((1u << 20) + nv - 1) / nv;
            for (int it = t; it < m * nv; it += NT) {
                const int c = int((it * inv) >> 20), k = list[it - c * nv];
                const Oct &o = oct[k];
                const int side = o.side;
                atomicAdd(&acc[c][o.ax], value_octave(perm + k * 256, o, pos[c].x[side], pos[c].z[side]));
            }
        }
        __syncthreads();
        if (!R.cave.on) {
            classes(rs, NT, t, m, acc, wscale);
            __syncthreads();
        }
        if (t < m) {
            const uint32_t g = cell[t];
            const int x = x0 + (int(g & 0xffff) - bias) * mult, z = z0 + (int(g >> 16) - bias) * mult;
            int k = 0, s = 0;
            float v[5];
            bool out = R.bounded && (x < -7499996 || x > 7499996 || z < -7499996 || z > 7499996);
            // 0: outside whatever the weirdness; 2, 3: the target (weirdness below 0, or not); 4, 5: outside by its
            // weirdness alone
            if (contour) {
                for (int a = 0; a < 4 && !out; a++)
                    if (R.axis[a].n) {
                        const int i = acc[t][a] & 255;
                        out = R.axis[a].dead >> i & 1;
                        k += i * R.axis[a].stride;
                    }
                const RuleAxis &ax = R.axis[4];
                const int i = acc[t][4] & 255, plus = acc[t][4] & SIGN ? 1 : 0;
                const bool land = ax.dead >> i & 1;
                int mid = i;
                if (land) {
                    mid = 0;
                    while (ax.dead >> mid & 1) mid++;
                }
                state[t] = uint8_t(out || !__ldg(table + k + mid * ax.stride) ? 0 : (land ? 4 : 2) + plus);
                out = true;
            }
            for (int a = 0; a < 5 && !out; a++) {
                const RuleAxis &ax = R.axis[a];
                if (ax.n == 0 && !R.cave.on) continue;
                bool near;
                int i;
                if (R.cave.on) {
                    v[a] = float(acc[t][a]) * UNFIX;
                    if (a == 4) v[a] *= wscale;
                    i = classify_float(ax, v[a], near);
                } else {
                    i = acc[t][a] & ~SIGN;
                    near = i & NEAR;
                }
                if (near) {
                    s = 3;
                    continue;
                }
                out = ax.dead >> i & 1;
                k += i * ax.stride;
            }
            if (out) s = 0;
            else if (!s) {
                s = R.cave.on ? cave_state(R.cave, v, true) : __ldg(table + k);
                if (s < 0) s = 3;
            }
            if (!contour) {
                state[t] = uint8_t(s);
                if (s == 3) unsure = 1;
            } // (3: only the exact sums can tell)
        }
        __syncthreads();
        const bool more = unsure;
        __syncthreads();
        if (more) {
            for (int c = 0; c < m; c++)
                if (state[c] == 3) {
                    const uint32_t g = cell[c];
                    const int s = exact_state<MO>(rs, table, perm, oct, x0 + (int(g & 0xffff) - bias) * mult,
                                                  z0 + (int(g >> 16) - bias) * mult, lowpass, noct, wscale,
                                                  reinterpret_cast<double *>(&acc[0][0]));
                    if (t == 0) state[c] = uint8_t(s);
                    __syncthreads();
                }
            if (t == 0) unsure = 0;
            __syncthreads();
        }
    };
    __syncthreads();
    TICK(0)
    if (nprobe) {
        make_list(0, nullptr);
        for (int b = 0; b < nprobe;) {
            // (the first place alone: often it is the only one, or the target)
            const int m = b == 0 ? 1 : nprobe - b < C ? nprobe - b : C;
            if (t < m) {
                const int2 d = probe[b + t];
                cell[t] = uint32_t(d.x + 32768) | uint32_t(d.y + 32768) << 16;
            }
            __syncthreads();
            evaluate(m, 32768, 1, 0, nullptr, 1.f);
            if (t < m && state[t] == 2) atomicMin(&found, b + t);
            __syncthreads();
            const bool have = found != 0x7fffffff;
            __syncthreads();
            if (have) break;
            b += m;
        }
        TICK(1)
        const int f = found;
        if (f == 0x7fffffff) {
            if (t == 0) res.flags = FLOOD_NO_START;
            return;
        }
        x0 += probe[f].x;
        z0 += probe[f].y;
    }
    if (t == 0) {
        res.x = x0;
        res.z = z0;
    }
    if (!nsteps) return;
    if (t == 0) slot = take_slot(S.lock, S.n, S.sms);
    __syncthreads();
    TICK(2)
    uint32_t *bits = S.bits + size_t(slot) * S.words, *queue = S.queue + size_t(slot) * S.qcap;
    for (int si = 0; si < nsteps; si++) {
        const FloodStep &F = steps[si];
        const int n = 2 * F.half + 1, step = F.step, half = F.half, conn = F.conn8 ? 8 : 4, lowpass = F.lowpass;
        if (si == 0 ? !(nprobe && !lowpass) : lowpass || steps[si - 1].lowpass) make_list(lowpass, F.noct);
        if (t == 0) {
            const uint32_t c = uint32_t(half) * n + half;
            bits[c >> 5] |= 1u << (c & 31);
            queue[0] = uint32_t(half) | uint32_t(half) << 16;
            tail = 1;
            cells = 0;
            minx = maxx = minz = maxz = half;
            lo_i = lo_j = half - F.near;
            hi_i = hi_j = half + F.near;
            found = 0;
            for (int k = 0, w = 2 * F.near + 1; F.near && k < w * w; k++)
                if (k != w * w / 2) {
                    const uint32_t a = half - F.near + k % w, b = half - F.near + k / w, v = b * n + a;
                    bits[v >> 5] |= 1u << (v & 31);
                    queue[tail++] = a | b << 16;
                }
        }
        uint32_t h = 0;
        bool over = false, big = false;
        const uint32_t W = F.contour ? (uint32_t(n) * n + 31) >> 5 : 0;
        // A contour flood: a river is the band of small weirdness along a contour of 0, narrower than the lattice in
        // many places, but the contour can be followed between the cells: a cell joins its eight neighbours if it is
        // the target, or if its weirdness has the other sign (the contour passes between the two). The cells that are
        // the target are counted. Five bitmaps of W words: queued once;
        // looked at and not joined, by its sign (1: below 0, 2); has a joined neighbour below 0 (3), above (4). A cell
        // not joined when it was looked at is queued again (bit 15) when a joined neighbour of the other sign comes
        while (F.contour) {
            __syncthreads();
            const uint32_t left = tail - h;
            over = left > S.qcap - 8 * C;
            if (left == 0 || over) break;
            const int m = left < uint32_t(C) ? int(left) : C;
            bool again = false;
            if (t < m) {
                const uint32_t e = queue[(h + t) & (S.qcap - 1)];
                again = (e >> 15 & 1) || h == 0;
                cell[t] = e & ~0x8000u;
            }
            h += m;
            evaluate(m, half, step, lowpass, F.noct, F.wscale, true);
            if (t < m && state[t]) {
                const int i = int(cell[t] & 0xffff), j = int(cell[t] >> 16), q = state[t], plus = q & 1;
                bool in = again || q < 4;
                if (q < 4) {
                    atomicAdd(&cells, 1);
                    if (i < minx) atomicMin(&minx, i);
                    if (i > maxx) atomicMax(&maxx, i);
                    if (j < minz) atomicMin(&minz, j);
                    if (j > maxz) atomicMax(&maxz, j);
                }
                if (!in) {
                    const uint32_t w = uint32_t(j) * n + i, bit = 1u << (w & 31);
                    if (bits[(4 - plus) * W + (w >> 5)] & bit) in = true;
                    else atomicOr(&bits[(1 + plus) * W + (w >> 5)], bit);
                }
                if (i < lo_i) atomicMin(&lo_i, i);
                if (i > hi_i) atomicMax(&hi_i, i);
                if (j < lo_j) atomicMin(&lo_j, j);
                if (j > hi_j) atomicMax(&hi_j, j);
                if (!in) state[t] = 0;
            }
            __syncthreads();
            for (int it = t; it < m * 8; it += NT) {
                const int c = it >> 3, k = it & 7, q = state[c];
                if (!q) continue;
                const int plus = q & 1;
                const signed char DX[8] = {-1, 1, 0, 0, -1, 1, -1, 1}, DZ[8] = {0, 0, -1, 1, -1, -1, 1, 1};
                const int a = int(cell[c] & 0xffff) + DX[k], b = int(cell[c] >> 16) + DZ[k];
                if (a < 0 || b < 0 || a >= n || b >= n) {
                    found = 1;
                    continue;
                }
                const uint32_t w = uint32_t(b) * n + a, at = w >> 5, bit = 1u << (w & 31), e = uint32_t(a) | uint32_t(b) << 16;
                volatile uint32_t *V = bits;
                if (!(V[(3 + plus) * W + at] & bit)) atomicOr(&bits[(3 + plus) * W + at], bit);
                if (!(V[at] & bit) && !(atomicOr(&bits[at], bit) & bit)) queue[atomicAdd(&tail, 1u) & (S.qcap - 1)] = e;
                else if ((V[(2 - plus) * W + at] & bit) && (atomicAnd(&bits[(2 - plus) * W + at], ~bit) & bit))
                    queue[atomicAdd(&tail, 1u) & (S.qcap - 1)] = e | 0x8000u;
            }
        }
        while (!F.contour) {
            __syncthreads();
            const uint32_t left = tail - h;
            over = left > S.qcap - 8 * C;
            big = most && left && h >= most;
            if (left == 0 || over || big) break;
            const int m = left < uint32_t(C) ? int(left) : C;
            if (t < m) cell[t] = queue[(h + t) & (S.qcap - 1)];
            h += m;
            TICK(3)
            evaluate(m, half, step, lowpass, F.noct, F.wscale);
            TICK(4) if (t == 0) {
#ifdef FLOOD_CLOCK
                atomicAdd(&floodclk[8], 1ULL);
                atomicAdd(&floodclk[9], (unsigned long long)m);
#endif
            }
            if (t < m && state[t]) {
                const int i = int(cell[t] & 0xffff), j = int(cell[t] >> 16);
                if (state[t] == 2) {
                    atomicAdd(&cells, 1);
                    if (i < minx) atomicMin(&minx, i);
                    if (i > maxx) atomicMax(&maxx, i);
                    if (j < minz) atomicMin(&minz, j);
                    if (j > maxz) atomicMax(&maxz, j);
                }
                if (i < lo_i) atomicMin(&lo_i, i);
                if (i > hi_i) atomicMax(&hi_i, i);
                if (j < lo_j) atomicMin(&lo_j, j);
                if (j > hi_j) atomicMax(&hi_j, j);
            }
            for (int it = t; it < m * conn; it += NT) {
                const int c = it / conn, k = it % conn;
                if (!state[c]) continue;
                const signed char DX[8] = {-1, 1, 0, 0, -1, 1, -1, 1}, DZ[8] = {0, 0, -1, 1, -1, -1, 1, 1};
                const int a = int(cell[c] & 0xffff) + DX[k], b = int(cell[c] >> 16) + DZ[k];
                if (a < 0 || b < 0 || a >= n || b >= n) {
                    found = 1;
                    continue;
                } // (found: the window's edge was met)
                const uint32_t w = uint32_t(b) * n + a, bit = 1u << (w & 31);
                if (bits[w >> 5] & bit) continue;
                if (!(atomicOr(&bits[w >> 5], bit) & bit))
                    queue[atomicAdd(&tail, 1u) & (S.qcap - 1)] = uint32_t(a) | uint32_t(b) << 16;
            }
        }
        const uint32_t got = cells;
        if (t == 0 && !over && !big) {
            res.cells[si] = got;
            res.steps = si + 1;
            if (found) res.edge |= 1u << si;
            if (si == 0) {
                res.minx = x0 + (minx - half) * step;
                res.maxx = x0 + (maxx - half) * step;
                res.minz = z0 + (minz - half) * step;
                res.maxz = z0 + (maxz - half) * step;
            }
        }
        if (t == 0 && over) res.flags |= FLOOD_OVERFLOW;
        else if (t == 0 && big) res.flags |= FLOOD_BIG;
        { // the bitmap back to 0, where the flood was (its cells and their neighbours)
            const int i0 = lo_i > 0 ? lo_i - 1 : 0, i1 = hi_i < n - 1 ? hi_i + 1 : n - 1, j0 = lo_j > 0 ? lo_j - 1 : 0,
                      j1 = hi_j < n - 1 ? hi_j + 1 : n - 1;
            for (int p = 0; p < (F.contour ? 5 : 1); p++)
                for (int j = j0 + t; j <= j1; j += NT) {
                    const uint32_t r = uint32_t(j) * n;
                    for (uint32_t w = (r + i0) >> 5; w <= (r + i1) >> 5; w++) bits[p * W + w] = 0;
                }
        }
        __syncthreads();
        if (over || big || (F.mean ? !flood_passes(steps, si, res.cells) : got < F.min_cells)) break;
    }
    TICK(5)
    // (every thread's zeros are in place before the next flood has the bitmap)
    __threadfence();
    __syncthreads();
    if (t == 0) atomicExch(&S.lock[slot], 0u);
}

// The lowpass first floods, `per` seeds a block. Most of such a flood is its few octaves' permutations, made by a
// thread each: with one seed a block half the threads or more stand by. A round takes cells of all the block's fronts
// from one queue. A block whose queue runs over leaves its seeds to k_flood (FLOOD_BIG).
// More threads than octaves (CudaFlood::low_threads): a block takes some 30 KB of its processor's 64 KB of shared
// memory, so only two run there at once, too few with a thread an octave (96)
constexpr int LOWT = 96, LOWC = 64, LOWS = 12; // octaves, cells a round, seeds a block at most
__global__ void k_low(int rs, const uint8_t *table, const FloodJob *jobs, int njobs, int per, int scheme, const FloodStep *steps,
                      Slots S, FloodResult *out) {
    // (cell: its column and row in 12 bits each, then its seed)
    __shared__ uint32_t permw[LOWT * 64];
    __shared__ Oct oct[LOWT];
    __shared__ uint32_t cell[LOWC];
    __shared__ __align__(8) int acc[LOWC][5];
    __shared__ uint8_t state[LOWC];
    __shared__ int x0[LOWS], z0[LOWS], cells[LOWS], minx[LOWS], maxx[LOWS], minz[LOWS], maxz[LOWS], edge[LOWS], group, unsure;
    __shared__ uint32_t tail;
    const uint8_t *perm = reinterpret_cast<const uint8_t *>(permw);
    const int LOWN = blockDim.x, t = threadIdx.x, first = blockIdx.x * per, many = njobs - first < per ? njobs - first : per,
              no = R.octaves;
    const FloodStep &F = steps[0];
    const int step = F.step, half = F.half, n = 2 * half + 1, conn = F.conn8 ? 8 : 4;
    const uint32_t inv = ((1u << 20) + no - 1) / no;
    long long tick0 = clock64();
    (void)tick0;
    if (t < many * no) make_octave(rs, jobs[first + t / no].index, scheme, t % no, permw + t * 64, oct[t], 4 * t & 255);
    if (t < many) {
        x0[t] = jobs[first + t].x;
        z0[t] = jobs[first + t].z;
        cells[t] = edge[t] = 0;
        minx[t] = maxx[t] = minz[t] = maxz[t] = half;
    }
    __syncthreads();
    TICK(0)
    if (t == 0) {
        group = take_slot(S.lock, S.n / per, S.sms);
        tail = many * (2 * F.near + 1) * (2 * F.near + 1);
        unsure = 0;
    }
    __syncthreads();
    TICK(2)
    uint32_t *bits = S.bits + size_t(group) * per * S.words, *queue = S.queue + size_t(group) * per * S.qcap;
    // (the origins, and with `near` the cells around them)
    for (uint32_t u = t, w = 2 * F.near + 1; u < tail; u += LOWN) {
        const uint32_t s = u % many, k = u / many, a = half - F.near + k % w, b = half - F.near + k / w, c = b * n + a;
        atomicOr(&bits[size_t(s) * S.words + (c >> 5)], 1u << (c & 31));
        queue[u] = a | b << 12 | s << 24;
    }
    uint32_t h = 0;
    bool over = false;
    while (true) {
        __syncthreads();
        const uint32_t left = tail - h;
        over = left > S.qcap - 8 * LOWC;
        if (left == 0 || over) break;
        const int m = left < uint32_t(LOWC) ? int(left) : LOWC;
        if (t < m) {
            cell[t] = queue[(h + t) & (S.qcap - 1)];
            for (int a = 0; a < 5; a++) acc[t][a] = 0;
        }
        h += m;
        __syncthreads();
        TICK(3)
        for (int it = t; it < m * no; it += LOWN) {
            const int c = int((it * inv) >> 20);
            const uint32_t g = cell[c];
            const int s = int(g >> 24), k = s * no + it - c * no;
            const Oct &o = oct[k];
            const int side = o.side;
            atomicAdd(&acc[c][o.ax], value_octave(perm + k * 256, o, along(x0[s] + (int(g & 4095) - half) * step, side, 0),
                                                  along(z0[s] + (int(g >> 12 & 4095) - half) * step, side, 0)));
        }
        __syncthreads();
        TICK(6)
        if (!R.cave.on) {
            classes(rs, LOWN, t, m, acc, F.wscale);
            __syncthreads();
        }
        if (t < m) {
            const uint32_t g = cell[t];
            const int s = int(g >> 24), i = int(g & 4095), j = int(g >> 12 & 4095), x = x0[s] + (i - half) * step,
                      z = z0[s] + (j - half) * step;
            int k = 0, st = 0;
            float v[5];
            bool dead = R.bounded && (x < -7499996 || x > 7499996 || z < -7499996 || z > 7499996);
            for (int a = 0; a < 5 && !dead; a++) {
                const RuleAxis &ax = R.axis[a];
                if (ax.n == 0 && !R.cave.on) continue;
                bool near;
                int q;
                if (R.cave.on) {
                    v[a] = float(acc[t][a]) * UNFIX;
                    if (a == 4) v[a] *= F.wscale;
                    q = classify_float(ax, v[a], near);
                } else {
                    q = acc[t][a] & ~SIGN;
                    near = q & NEAR;
                }
                if (near) {
                    st = 3;
                    continue;
                }
                dead = ax.dead >> q & 1;
                k += q * ax.stride;
            }
            if (dead) st = 0;
            else if (!st) {
                st = R.cave.on ? cave_state(R.cave, v, true) : __ldg(table + k);
                if (st < 0) st = 3;
            }
            state[t] = uint8_t(st);
            if (st == 3) unsure = 1;
        }
        __syncthreads();
        const bool more = unsure;
        __syncthreads();
        if (more) {
            for (int c = 0; c < m; c++)
                if (state[c] == 3) {
                    const uint32_t g = cell[c];
                    const int s = int(g >> 24);
                    const int st = exact_state<LOWT / 2>(
                        rs, table, perm + s * no * 256, oct + s * no, x0[s] + (int(g & 4095) - half) * step,
                        z0[s] + (int(g >> 12 & 4095) - half) * step, 1, F.noct, F.wscale, reinterpret_cast<double *>(&acc[0][0]));
                    if (t == 0) state[c] = uint8_t(st);
                    __syncthreads();
                }
            if (t == 0) unsure = 0;
            __syncthreads();
        }
        if (t < m && state[t] == 2) {
            const uint32_t g = cell[t];
            const int s = int(g >> 24), i = int(g & 4095), j = int(g >> 12 & 4095);
            atomicAdd(&cells[s], 1);
            if (i < minx[s]) atomicMin(&minx[s], i);
            if (i > maxx[s]) atomicMax(&maxx[s], i);
            if (j < minz[s]) atomicMin(&minz[s], j);
            if (j > maxz[s]) atomicMax(&maxz[s], j);
        }
        __syncthreads();
        TICK(4)
#ifdef FLOOD_CLOCK
        if (t == 0) {
            atomicAdd(&floodclk[8], 1ULL);
            atomicAdd(&floodclk[9], (unsigned long long)m);
        }
#endif
        for (int it = t; it < m * conn; it += LOWN) {
            const int c = it / conn, k = it % conn;
            if (!state[c]) continue;
            const signed char DX[8] = {-1, 1, 0, 0, -1, 1, -1, 1}, DZ[8] = {0, 0, -1, 1, -1, -1, 1, 1};
            const uint32_t g = cell[c], s = g >> 24;
            const int a = int(g & 4095) + DX[k], b = int(g >> 12 & 4095) + DZ[k];
            if (a < 0 || b < 0 || a >= n || b >= n) {
                edge[s] = 1;
                continue;
            }
            const uint32_t w = uint32_t(b) * n + a, bit = 1u << (w & 31);
            uint32_t *at = bits + size_t(s) * S.words + (w >> 5);
            if (*at & bit) continue;
            if (!(atomicOr(at, bit) & bit))
                queue[atomicAdd(&tail, 1u) & (S.qcap - 1)] = uint32_t(a) | uint32_t(b) << 12 | s << 24;
        }
    }
    if (t < many) {
        FloodResult &r = out[first + t];
        r.x = x0[t];
        r.z = z0[t];
        r.flags = over ? FLOOD_BIG : 0;
        r.steps = 1;
        r.edge = edge[t];
        r.cells[0] = cells[t];
        for (int i = 1; i < 6; i++) r.cells[i] = 0;
        r.minx = x0[t] + (minx[t] - half) * step;
        r.maxx = x0[t] + (maxx[t] - half) * step;
        r.minz = z0[t] + (minz[t] - half) * step;
        r.maxz = z0[t] + (maxz[t] - half) * step;
    }
    // the bitmaps back to 0: every cell that was set went through the queue
    if (tail <= S.qcap)
        for (uint32_t u = t; u < tail; u += LOWN) {
            const uint32_t g = queue[u], w = (g >> 12 & 4095) * n + (g & 4095);
            bits[size_t(g >> 24) * S.words + (w >> 5)] = 0;
        }
    else
        for (size_t w = t; w < size_t(many) * S.words; w += LOWN) bits[w] = 0;
    __threadfence();
    __syncthreads();
    TICK(5)
    if (t == 0) atomicExch(&S.lock[group], 0u);
}

// The count before the floods, `per` seeds a block: every seed still in takes the points up to the next check, a round
// for all of them; what misses a check leaves, the others share the threads
constexpr int CNTC = 96; // cells a round
__global__ void k_count(int rs, const uint8_t *table, const FloodJob *jobs, int njobs, int per, int scheme,
                        const CountStep *steps, const int2 *points, int *out) {
    __shared__ uint32_t permw[LOWT * 64];
    __shared__ Oct oct[LOWT];
    __shared__ __align__(8) int acc[CNTC][5];
    __shared__ uint8_t state[CNTC];
    __shared__ int hits[LOWS], who[LOWS], alive, unsure;
    const uint8_t *perm = reinterpret_cast<const uint8_t *>(permw);
    const int LOWN = blockDim.x, t = threadIdx.x, first = blockIdx.x * per, many = njobs - first < per ? njobs - first : per,
              no = R.octaves;
    const CountStep &F = steps[0];
    const uint32_t inv = ((1u << 20) + no - 1) / no;
    if (t < many * no) make_octave(rs, jobs[first + t / no].index, scheme, t % no, permw + t * 64, oct[t], 4 * t & 255);
    if (t < many) {
        hits[t] = 0;
        who[t] = t;
    }
    if (t == 0) {
        alive = many;
        unsure = 0;
    }
    __syncthreads();
    int from = 0, in = many;
    for (int r = 0; r < F.checks && in; r++) {
        const int len = F.n[r] - from, all = in * len;
        for (int b = 0; b < all; b += CNTC) {
            const int m = all - b < CNTC ? all - b : CNTC;
            auto place = [&](int c, int &s, int &x, int &z) {
                const int k = b + c;
                s = who[k / len];
                const int2 p = points[from + k % len];
                const FloodJob &J = jobs[first + s];
                x = J.x + p.x * F.step;
                z = J.z + p.y * F.step;
            };
            int s = 0, x = 0, z = 0;
            if (t < m) {
                place(t, s, x, z);
                for (int a = 0; a < 5; a++) acc[t][a] = 0;
            }
            __syncthreads();
            for (int it = t, was = -1, u = 0, px = 0, pz = 0; it < m * no; it += LOWN) {
                const int c = int((uint32_t(it) * inv) >> 20);
                if (c != was) {
                    place(c, u, px, pz);
                    was = c;
                }
                const int k = u * no + it - c * no;
                const Oct &o = oct[k];
                const int side = o.side;
                atomicAdd(&acc[c][o.ax], value_octave(perm + k * 256, o, along(px, side, 0), along(pz, side, 0)));
            }
            __syncthreads();
            if (!R.cave.on) {
                classes(rs, LOWN, t, m, acc, F.wscale);
                __syncthreads();
            }
            if (t < m) {
                int k = 0, st = 0;
                float v[5];
                bool dead = R.bounded && (x < -7499996 || x > 7499996 || z < -7499996 || z > 7499996);
                for (int a = 0; a < 5 && !dead; a++) {
                    const RuleAxis &ax = R.axis[a];
                    if (ax.n == 0 && !R.cave.on) continue;
                    bool near;
                    int q;
                    if (R.cave.on) {
                        v[a] = float(acc[t][a]) * UNFIX;
                        if (a == 4) v[a] *= F.wscale;
                        q = classify_float(ax, v[a], near);
                    } else {
                        q = acc[t][a] & ~SIGN;
                        near = q & NEAR;
                    }
                    if (near) {
                        st = 3;
                        continue;
                    }
                    dead = ax.dead >> q & 1;
                    k += q * ax.stride;
                }
                if (dead) st = 0;
                else if (!st) {
                    st = R.cave.on ? cave_state(R.cave, v, true) : __ldg(table + k);
                    if (st < 0) st = 3;
                }
                state[t] = uint8_t(st);
                if (st == 3) unsure = 1;
            }
            __syncthreads();
            const bool more = unsure;
            __syncthreads();
            if (more) {
                for (int c = 0; c < m; c++)
                    if (state[c] == 3) {
                        int u, px, pz;
                        place(c, u, px, pz);
                        const int st = exact_state<LOWT / 2>(rs, table, perm + u * no * 256, oct + u * no, px, pz, 1, F.noct,
                                                             F.wscale, reinterpret_cast<double *>(&acc[0][0]));
                        if (t == 0) state[c] = uint8_t(st);
                        __syncthreads();
                    }
                if (t == 0) unsure = 0;
                __syncthreads();
            }
            if (t < m && state[t] == 2) atomicAdd(&hits[s], 1);
            __syncthreads();
        }
        if (t == 0) {
            int n = 0;
            for (int i = 0; i < in; i++)
                if (hits[who[i]] >= F.least[r]) who[n++] = who[i];
                else out[first + who[i]] = -1;
            alive = n;
        }
        __syncthreads();
        in = alive;
        from = F.n[r];
        __syncthreads();
    }
    if (t < in) out[first + who[t]] = hits[who[t]];
}

// ---- an octave over a row or a tile of cells: the gradients at a lattice cell's corners are looked up once and folded
// into a few numbers, good for every cell inside (a sample looks up 14 bytes and picks 8 gradients: most of its cost)
__constant__ float GRAD[16][4] = {{1, 1, 0},  {-1, 1, 0},  {1, -1, 0}, {-1, -1, 0}, {1, 0, 1},  {-1, 0, 1},
                                  {1, 0, -1}, {-1, 0, -1}, {0, 1, 1},  {0, -1, 1},  {0, 1, -1}, {0, -1, -1},
                                  {1, 1, 0},  {0, -1, 1},  {-1, 1, 0}, {0, -1, -1}}; // (fp_grad's)
// the same in shared memory: the constant memory serves a warp one address after another
struct Grad {
    float2 xz[16];
    float y[16];
};
// over x and z at y = 0: per corner (x + 2 z) gx dx + gz dz + k
struct Face {
    float gx[4], gz[4], k[4];
};
__device__ __forceinline__ void fold_face(const uint8_t *p, const Grad &G, const Oct &o, int i, int k, Face &f) {
    const float vy = o.vy, fy = o.fy, y1 = fy - 1.f;
    for (int ex = 0; ex < 2; ex++) {
        const int a = p[(i + ex) & 255] + o.iy, b0 = p[a & 255] + k, b1 = p[(a + 1) & 255] + k;
        for (int ez = 0; ez < 2; ez++) {
            const int g0 = p[(b0 + ez) & 255] & 15, g1 = p[(b1 + ez) & 255] & 15, c = ex + 2 * ez;
            const float2 u = G.xz[g0], v = G.xz[g1];
            const float gx = mix1(vy, u.x, v.x), gz = mix1(vy, u.y, v.y);
            f.gx[c] = gx;
            f.gz[c] = gz;
            f.k[c] = mix1(vy, G.y[g0] * fy, G.y[g1] * y1) - (ex ? gx : 0.f) - (ez ? gz : 0.f);
        }
    }
}
__device__ __forceinline__ float face_at(const Face &f, float x, float z) {
    const float tx = ffade(x), tz = ffade(z);
    const float a = mix1(tx, fmaf(f.gx[0], x, fmaf(f.gz[0], z, f.k[0])), fmaf(f.gx[1], x, fmaf(f.gz[1], z, f.k[1]))),
                b = mix1(tx, fmaf(f.gx[2], x, fmaf(f.gz[2], z, f.k[2])), fmaf(f.gx[3], x, fmaf(f.gz[3], z, f.k[3])));
    return mix1(tz, a, b);
}
// an octave of the shift along a row of 8 cells: half 0 along the noise's x (its y and z fixed), half 1 along its y (its x and z
// fixed). u: the first cell's coordinate, du: from cell to cell; the 4 corners on either side of a cell are folded into g d + k
__device__ __forceinline__ void shift_row(const uint8_t *p, const Grad &G, const Oct &o, int half, uint64_t u, uint64_t du,
                                          uint64_t Z, int *acc) { // acc: 5 ints a cell
    // (the two fixed coordinates: half 0 y, z; half 1 x, z)
    const int sh = o.sh;
    int j, k;
    float fa, va, fb, vb;
    if (half) {
        split(Z + o.x, sh, j, fa);
        split(o.z, sh, k, fb);
        va = ffade(fa);
        u += o.y;
    } else {
        j = o.iy;
        fa = o.fy;
        va = o.vy;
        split(Z + o.z, sh, k, fb);
        u += o.x;
    }
    vb = ffade(fb);
    const float w[4] = {(1.f - va) * (1.f - vb), (1.f - va) * vb, va * (1.f - vb), va * vb},
                wa[4] = {w[0] * fa, w[1] * fa, w[2] * (fa - 1.f), w[3] * (fa - 1.f)},
                wb[4] = {w[0] * fb, w[1] * (fb - 1.f), w[2] * fb, w[3] * (fb - 1.f)};
    const int turn = half ? turn_of(o) : 0, a0 = half ? p[j & 255] + turn : 0, a1 = half ? p[(j + 1) & 255] + turn : 0;
    auto side = [&](int i, float &g, float &c) {
        int b0, b1;
        if (half) {
            b0 = p[(a0 + i) & 255] + k;
            b1 = p[(a1 + i) & 255] + k;
        } else {
            const int a = p[i & 255] + j;
            b0 = p[a & 255] + k;
            b1 = p[(a + 1) & 255] + k;
        }
        const int h[4] = {p[b0 & 255] & 15, p[(b0 + 1) & 255] & 15, p[b1 & 255] & 15, p[(b1 + 1) & 255] & 15};
        g = c = 0;
        for (int q = 0; q < 4; q++) {
            const float2 v = G.xz[h[q]];
            const float y = G.y[h[q]];
            g = fmaf(w[q], half ? y : v.x, g);
            c = fmaf(wa[q], half ? v.x : y, fmaf(wb[q], v.y, c));
        }
    };
    int seen = 0x7ffffff0;
    float g0 = 0, c0 = 0, g1 = 0, c1 = 0;
    for (int c = 0; c < 8; c++, u += du) {
        int i;
        float d;
        split(u, sh, i, d);
        if (i != seen) {
            if (i == seen + 1) {
                g0 = g1;
                c0 = c1;
            } else side(i, g0, c0);
            side(i + 1, g1, c1);
            seen = i;
        }
        atomicAdd(&acc[c * 5], fix(o.w * mix1(ffade(d), fmaf(g0, d, c0), fmaf(g1, d - 1.f, c1))));
    }
}

// ---- floods on tiles, any number of blocks on one patch. A flood's window is cut in tiles of 8 x 8 cells; a tile's 64 cells are
// evaluated together, once, by whichever block takes it from the flood's queue, and filled inside with bit operations;
// what reaches its border goes to the neighbours, and those not in the queue are put there. So a large patch has as
// many blocks as it has tiles at its front, where k_flood's one block goes round by round. The same answers: the cells
// joined to the start.
// the cells that may be crossed, that count, that are reached, that a neighbour reached; its place in the window; in
// the queue; open and full are known
struct Tile {
    unsigned long long open, full, seen, in;
    uint32_t at, queued, known, pad;
};
struct Field { // a flood
    // (state 0: free, 1: being set up, 2: running; head, tail: its queue's, never reset; left: tiles queued or in work;
    // made: tiles in the pool)
    uint32_t state, head, tail, left, made, cells, edge;
    int job, si, minx, maxx, minz, maxz, nostart, nt;
    SeedNoise noise;
};
// (stuck: a wait that never ended, and where: the pass is given up)
struct TileCtl {
    uint32_t next, done, stuck, at[5];
    unsigned long long cyc[10];
};
// per flood: window places -> tile + 1; the pool; the queue (cap: a power of 2)
struct Fields {
    Field *f;
    uint32_t *dir;
    Tile *tiles;
    uint32_t *ring;
    TileCtl *ctl;
    int n;
    uint32_t ndir, cap;
};
#ifdef FLOOD_CLOCK
#define LAP(i)                                                                                                                   \
    if (t == 0) {                                                                                                                \
        const long long c = clock64();                                                                                           \
        atomicAdd(&ctl->cyc[i], (unsigned long long)(c - lap0));                                                                 \
        lap0 = c;                                                                                                                \
    }
#else
#define LAP(i)
#endif
constexpr unsigned long long COL0 = 0x0101010101010101ULL, COL7 = COL0 << 7;
__device__ __forceinline__ unsigned long long spread(unsigned long long v, bool conn8) { // the cells beside v's, in the tile
    const unsigned long long h = ((v & ~COL7) << 1) | ((v & ~COL0) >> 1);
    if (!conn8) return h | v << 8 | v >> 8;
    const unsigned long long w = v | h;
    return h | w << 8 | w >> 8;
}
// the neighbour at a window place is reached at `bits`
__device__ __forceinline__ void put_tile(const Fields &S, int f, int place, unsigned long long bits) {
    Field &F = S.f[f];
    uint32_t *dir = S.dir + size_t(f) * S.ndir;
    Tile *pool = S.tiles + size_t(f) * S.cap;
    uint32_t d = *(volatile uint32_t *)&dir[place];
    if (!d) {
        const uint32_t i = atomicAdd(&F.made, 1u);
        if (i >= S.cap) return;
        Tile &T = pool[i];
        T.open = T.full = T.seen = T.in = 0;
        T.at = place;
        T.queued = T.known = 0;
        __threadfence();
        // (another block was first: this one stays unused)
        d = atomicCAS(&dir[place], 0u, i + 1);
        if (!d) d = i + 1;
    }
    Tile &T = pool[d - 1];
    if (*(volatile uint32_t *)&T.known) {
        __threadfence();
        bits &= *(volatile unsigned long long *)&T.open & ~*(volatile unsigned long long *)&T.seen;
        if (!bits) return;
    }
    atomicOr(&T.in, bits);
    __threadfence();
    if (!atomicExch(&T.queued, 1u)) {
        atomicAdd(&F.left, 1u);
        __threadfence();
        S.ring[size_t(f) * S.cap + (atomicAdd(&F.tail, 1u) & (S.cap - 1))] = d;
    }
}
__device__ __forceinline__ uint32_t pop_tile(const Fields &S, int f) {
    Field &F = S.f[f];
    const uint32_t h = *(volatile uint32_t *)&F.head;
    __threadfence();
    const uint32_t e = *(volatile uint32_t *)&F.tail;
    if (h == e || atomicCAS(&F.head, h, h + 1) != h) return 0;
    uint32_t *q = &S.ring[size_t(f) * S.cap + (h & (S.cap - 1))], d;
    int spin = 0;
    // (its writer has the place already and is about to write)
    while (!(d = atomicExch(q, 0u)))
        if (++spin > 2000000) {
            S.ctl->at[0] = f;
            S.ctl->at[1] = h;
            S.ctl->at[2] = e;
            S.ctl->at[3] = F.left;
            S.ctl->at[4] = F.made;
            __threadfence();
            atomicExch(&S.ctl->stuck, 1u);
            return 0;
        }
    return d;
}
template <int MO>
__global__ void k_tiles(int rs, const uint8_t *table, const FloodJob *jobs, int njobs, int scheme, int test,
                        const FloodStep *steps, int nsteps, Fields S, FloodResult *out, int patience) {
    constexpr int NT = 128;
    TileCtl *ctl = S.ctl;
    __shared__ uint32_t permw[MO * 64];
    __shared__ Oct oct[MO];
    __shared__ uint8_t list[MO];
    __shared__ int acc[64][5];
    __shared__ __align__(8) int rel[64][4];
    __shared__ uint32_t half_open[2], half_full[2];
    __shared__ int wf, wj, last, cnt;
    __shared__ uint8_t open_cells[64];
    __shared__ uint32_t wt;
    __shared__ unsigned long long fresh;
    __shared__ Grad grad;
    if (threadIdx.x < 16) {
        const int h = threadIdx.x;
        grad.xz[h] = make_float2(GRAD[h][0], GRAD[h][2]);
        grad.y[h] = GRAD[h][1];
    }
    const uint8_t *perm = reinterpret_cast<const uint8_t *>(permw);
    const int t = threadIdx.x, nsh = 4 * R.noise[4].noct, shb = R.noise[4].base;
    // the value octaves, longest first; a surface target's continentalness goes on without its octaves under 32 quarts
    // (0.04 of its weight) where they cannot change the answer: nl octaves for every cell, the ns after them only for
    // the others
    int nl = 0, ns = 0;
    float cut = 0;
    for (int a = 0; a < 5; a++) {
        const RuleNoise &N = R.noise[R.channel[a]];
        if (R.axis[a].n == 0 && !R.cave.on) continue;
        for (int j = 0; j < N.noct; j++)
            if (a == 3 && !R.cave.on && N.log2p[j] < 5) {
                ns += 2;
                cut += 2.08f * N.weight[j];
            } else nl += 2;
    } // (an octave stays within 1.04)
    {
        int c = 0;
        while (c < 5 && !(t >= R.noise[c].base && t < R.noise[c].base + 2 * R.noise[c].noct)) c++;
        int a = 0;
        while (a < 5 && R.channel[a] != c) a++;
        if (t < R.octaves && a < 5 && (R.axis[a].n || R.cave.on)) {
            auto rank = [&](int c2, int j) {
                const int a2 = R.channel[3] == c2;
                return R.noise[c2].log2p[j] + (a2 && !R.cave.on && R.noise[c2].log2p[j] < 5 ? 0 : 16);
            };
            const int me = rank(c, (t - R.noise[c].base) % R.noise[c].noct);
            int at = 0;
            for (int b = 0; b < 5; b++) {
                const int c2 = R.channel[b];
                const RuleNoise &N = R.noise[c2];
                if (R.axis[b].n == 0 && !R.cave.on) continue;
                for (int q = 0; q < 2 * N.noct; q++) {
                    const int r = rank(c2, q % N.noct);
                    at += r > me || (r == me && N.base + q < t);
                }
            }
            list[at] = uint8_t(t);
        }
    }
    int own = -1, ownjob = -1; // whose octaves the block holds
    long long lap0 = clock64();
    (void)lap0;
    while (true) {
        __syncthreads();
        if (t == 0) { // something to do: a tile of the same flood, a new flood, any flood's tile
            wf = -1;
            wj = -1;
            wt = 0;
            const long long since = clock64();
            while (true) {
                if (own >= 0 && (wt = pop_tile(S, own))) {
                    wf = own;
                    break;
                }
                if (*(volatile uint32_t *)&ctl->next < uint32_t(njobs)) {
                    int f = blockIdx.x % S.n, k = 0;
                    while (k < S.n && atomicCAS(&S.f[f].state, 0u, 1u)) {
                        f = f + 1 == S.n ? 0 : f + 1;
                        k++;
                    }
                    if (k < S.n) {
                        const uint32_t j = atomicAdd(&ctl->next, 1u);
                        if (j < uint32_t(njobs)) {
                            wf = f;
                            wj = int(j);
                            break;
                        }
                        atomicExch(&S.f[f].state, 0u);
                    }
                }
                for (int k = 0, f = blockIdx.x % S.n; k < S.n && !wt; k++, f = f + 1 == S.n ? 0 : f + 1)
                    if (*(volatile uint32_t *)&S.f[f].state == 2 && (wt = pop_tile(S, f))) wf = f;
                if (wt || *(volatile uint32_t *)&ctl->stuck || *(volatile uint32_t *)&ctl->done >= uint32_t(njobs) ||
                    clock64() - since > 1000LL * patience)
                    break;
            }
        }
        __syncthreads();
        const int f = wf, j = wj;
        const uint32_t d = wt;
        __syncthreads();
        LAP(0)
        if (f < 0) return;
        Field &F = S.f[f];
        uint32_t *dir = S.dir + size_t(f) * S.ndir;
        Tile *pool = S.tiles + size_t(f) * S.cap;
        bool begin = false;
        if (j >= 0) { // a new flood: its seed's octaves, for this block and the others
            if (t < R.octaves) {
                make_octave(rs, jobs[j].index, scheme, t, permw + t * 64, oct[t], 4 * t & 255);
                F.noise.o[t] = oct[t];
            }
            __syncthreads();
            uint32_t *to = reinterpret_cast<uint32_t *>(F.noise.p);
            for (int w = t; w < R.octaves * 64; w += NT) to[w] = permw[w];
            if (t == 0) {
                F.job = j;
                F.si = 0;
                F.nostart = 0;
                FloodResult &r = out[j];
                r.x = jobs[j].x;
                r.z = jobs[j].z;
                r.flags = 0;
                r.edge = 0;
                r.steps = 0;
                for (int i = 0; i < 6; i++) r.cells[i] = 0;
                r.minx = r.maxx = r.minz = r.maxz = 0;
            }
            own = f;
            ownjob = j;
            begin = true;
            LAP(1)
        } else {
            __threadfence();
            const int job = *(volatile int *)&F.job, si = *(volatile int *)&F.si;
            const FloodStep &P = steps[si];
            Tile &T = pool[d - 1];
            if (own != f || ownjob != job) {
                const uint32_t *from = reinterpret_cast<const uint32_t *>(F.noise.p);
                for (int w = t; w < R.octaves * 64; w += NT) permw[w] = from[w];
                if (t < R.octaves) oct[t] = F.noise.o[t];
                own = f;
                ownjob = job;
                __syncthreads();
            }
            LAP(2)
            const int n = 2 * P.half + 1, nt = (n + 7) >> 3, place = *(volatile int *)&T.at, i0 = (place % nt) * 8,
                      j0 = (place / nt) * 8, x0 = jobs[job].x, z0 = jobs[job].z;
            const bool conn8 = P.conn8;
            if (t == 0) {
                last = *(volatile int *)&T.known;
                __threadfence();
            }
            __syncthreads();
            const bool known = last;
            __syncthreads();
            if (!known) {                                                                     // its cells
                const int bx = x0 + (i0 - P.half) * P.step, bz = z0 + (j0 - P.half) * P.step; // its first cell
                if (t < 64)
                    for (int a = 0; a < 5; a++) acc[t][a] = 0;
                __syncthreads();
                for (int it = t; it < 8 * nsh; it += NT) {
                    const int q = it >> 3, j = it & 7, k = shb + (q >> 1), side = oct[k].side;
                    shift_row(perm + k * 256, grad, oct[k], q & 1, along(bx, side, 0), along(P.step, side, 0),
                              along(bz + j * P.step, side, 0), &acc[j * 8][q & 1]);
                }
                __syncthreads();
                if (t < 64) { // where its values are: from the tile's first cell, in 2^-20 quarts
                    for (int side = 0; side < 2; side++) {
                        rel[t][side] =
                            int(int64_t(along(bx + (t & 7) * P.step, side, acc[t][0]) - along(bx, side, 0)) >> (FRAC - 20));
                        rel[t][2 + side] =
                            int(int64_t(along(bz + (t >> 3) * P.step, side, acc[t][1]) - along(bz, side, 0)) >> (FRAC - 20));
                    }
                    acc[t][0] = acc[t][1] = 0;
                }
                __syncthreads();
                LAP(3)
                for (int it = t; it < 8 * nl; it += NT) { // the values: an octave along a row
                    const int k = list[it >> 3], side = oct[k].side, sf = oct[k].sh, ax = oct[k].ax;
                    const uint8_t *p = perm + k * 256;
                    const float w = oct[k].w;
                    const uint64_t ox = along(bx, side, 0) + oct[k].x, oz = along(bz, side, 0) + oct[k].z;
                    int si2 = 0x7fffffff, sk2 = 0;
                    Face g;
                    for (int c = (it & 7) * 8, e = c + 8; c < e; c++) {
                        int ix, iz;
                        float fx, fz;
                        split(ox + (uint64_t(int64_t(rel[c][side])) << (FRAC - 20)), sf, ix, fx);
                        split(oz + (uint64_t(int64_t(rel[c][2 + side])) << (FRAC - 20)), sf, iz, fz);
                        if (ix != si2 || iz != sk2) {
                            si2 = ix;
                            sk2 = iz;
                            fold_face(p, grad, oct[k], ix, iz, g);
                        }
                        atomicAdd(&acc[c][ax], fix(w * face_at(g, fx, fz)));
                    }
                }
                __syncthreads();
                LAP(4)
                int s = 0;
                const int ci = i0 + (t & 7), cj = j0 + (t >> 3), cx = bx + (t & 7) * P.step, cz = bz + (t >> 3) * P.step;
                const bool outside = t >= 64 || ci >= n || cj >= n ||
                                     (R.bounded && (cx < -7499996 || cx > 7499996 || cz < -7499996 || cz > 7499996));
                // a cell's answer; -2: a value lies so near a threshold that only the exact sums can tell; first: short
                // of the small octaves, -1 if they could change it (as classes(); continentalness short of its small
                // octaves stays a sum)
                if (!R.cave.on) {
                    for (int it = t; it < 320; it += NT) {
                        const int a = it >> 6, c = it & 63;
                        const RuleAxis &ax = R.axis[a];
                        if (ax.n == 0 || (a == 3 && ns)) continue;
                        bool near;
                        float v = float(acc[c][a]) * UNFIX;
                        if (a == 4) v *= P.wscale;
                        const int q = classify_float(ax, v, near);
                        acc[c][a] = q | (near ? NEAR : 0);
                    }
                    __syncthreads();
                }
                auto answer = [&](bool first) -> int {
                    int k = 0, c0 = 0, c1 = 0;
                    float v[5];
                    bool close = false;
                    for (int a = 0; a < 5; a++) {
                        const RuleAxis &ax = R.axis[a];
                        if (ax.n == 0 && !R.cave.on) continue;
                        if (!R.cave.on && !(a == 3 && ns)) {
                            const int q = acc[t][a];
                            if (q & NEAR) {
                                close = true;
                                continue;
                            }
                            if (ax.dead >> q & 1) return 0;
                            k += q * ax.stride;
                            continue;
                        }
                        v[a] = float(acc[t][a]) * UNFIX;
                        if (a == 4) v[a] *= P.wscale;
                        if (first && a == 3) {
                            bool near;
                            c0 = classify_float(ax, v[a] - cut, near);
                            c1 = classify_float(ax, v[a] + cut, near);
                            continue;
                        }
                        bool near;
                        const int q = classify_float(ax, v[a], near);
                        if (near) {
                            close = true;
                            continue;
                        }
                        if (ax.dead >> q & 1) return 0;
                        k += q * ax.stride;
                    }
                    if (close) return -2;
                    if (R.cave.on) {
                        const int r = cave_state(R.cave, v, true);
                        return r < 0 ? -2 : r;
                    }
                    if (!first) return __ldg(table + k);
                    const int stride = R.axis[3].stride, r = __ldg(table + k + c0 * stride);
                    for (int q = c0 + 1; q <= c1; q++)
                        if (__ldg(table + k + q * stride) != r) return -1;
                    return r;
                };
                auto gather = [&](int which) {
                    if (t == 0) cnt = 0;
                    __syncthreads();
                    if (t < 64 && s == which) open_cells[atomicAdd(&cnt, 1)] = uint8_t(t);
                    __syncthreads();
                    return cnt;
                };
                if (!outside) s = answer(ns > 0);
                __syncthreads();
                LAP(5)
                if (ns)
                    if (const int m = gather(-1) * ns) { // the cells left: their small octaves
                        for (int it = t; it < m; it += NT) {
                            const int c = open_cells[it / ns], k = list[nl + it % ns];
                            const Oct &o = oct[k];
                            const int side = o.side;
                            int ix, iz;
                            float fx, fz;
                            split(along(bx, side, 0) + o.x + (uint64_t(int64_t(rel[c][side])) << (FRAC - 20)), o.sh, ix, fx);
                            split(along(bz, side, 0) + o.z + (uint64_t(int64_t(rel[c][2 + side])) << (FRAC - 20)), o.sh, iz, fz);
                            atomicAdd(&acc[c][o.ax], fix(o.w * fsample(perm + k * 256, ix, o.iy, iz, fx, o.fy, fz, o.vy)));
                        }
                        __syncthreads();
                        if (s == -1) s = answer(false);
                        __syncthreads();
                    }
                if (const int m = gather(-2))
                    for (int u = 0; u < m; u++) { // (rel's room)
                        const int c = open_cells[u],
                                  r = exact_state<MO>(rs, table, perm, oct, bx + (c & 7) * P.step, bz + (c >> 3) * P.step, 0,
                                                      nullptr, P.wscale, reinterpret_cast<double *>(&rel[0][0]));
                        if (t == c) s = r;
                    }
                __syncthreads();
                LAP(6)
                const uint32_t bo = __ballot_sync(0xffffffffu, s != 0), bf = __ballot_sync(0xffffffffu, s == 2);
                if (t == 0 || t == 32) {
                    half_open[t >> 5] = bo;
                    half_full[t >> 5] = bf;
                }
                __syncthreads();
                if (t == 0) {
                    T.open = half_open[0] | (unsigned long long)(half_open[1]) << 32;
                    T.full = half_full[0] | (unsigned long long)(half_full[1]) << 32;
                    __threadfence();
                    T.known = 1;
                    __threadfence();
                }
            }
            if (!known && t == 0) atomicAdd(&ctl->cyc[9], 1ULL);
            // from the cells a neighbour reached, all that is joined to them in the tile
            if (t == 0) {
                atomicExch(&T.queued, 0u);
                __threadfence();
                const unsigned long long open = *(volatile unsigned long long *)&T.open,
                                         full = *(volatile unsigned long long *)&T.full;
                unsigned long long v = atomicExch(&T.in, 0ULL) & open;
                // (the pool's first tile is the start's)
                if (test && si == 0 && *(volatile uint32_t *)&dir[place] == 1 && !*(volatile unsigned long long *)&T.seen &&
                    !(v & full)) {
                    F.nostart = 1;
                    v = 0;
                }
                if (v) {
                    while (true) {
                        const unsigned long long w = v | (spread(v, conn8) & open);
                        if (w == v) break;
                        v = w;
                    }
                    v &= ~atomicOr(&T.seen, v);
                }
                fresh = v;
                if (const unsigned long long c = v & full) {
                    atomicAdd(&F.cells, uint32_t(__popcll(c)));
                    unsigned long long r = c | c >> 32;
                    r |= r >> 16;
                    r |= r >> 8;
                    const uint32_t cols = uint32_t(r) & 255;
                    const int a = i0 + __ffs(cols) - 1, b = i0 + 31 - __clz(cols), p = j0 + (__ffsll(c) - 1) / 8,
                              q = j0 + (63 - __clzll(c)) / 8;
                    if (a < F.minx) atomicMin(&F.minx, a);
                    if (b > F.maxx) atomicMax(&F.maxx, b);
                    if (p < F.minz) atomicMin(&F.minz, p);
                    if (q > F.maxz) atomicMax(&F.maxz, q);
                }
                if (v) { // cells on the window's edge
                    unsigned long long e = 0;
                    if (i0 == 0) e |= COL0;
                    if (j0 == 0) e |= 255;
                    if (n - 1 < i0 + 8) e |= COL0 << (n - 1 - i0);
                    if (n - 1 < j0 + 8) e |= 255ULL << (8 * (n - 1 - j0));
                    if (v & e) F.edge = 1;
                }
            }
            __syncthreads();
            if (t < 8 && fresh) { // the neighbours (4: only across the sides)
                const unsigned long long v = fresh;
                const int DI[8] = {-1, 1, 0, 0, -1, 1, -1, 1}, DJ[8] = {0, 0, -1, 1, -1, -1, 1, 1}, a = place % nt + DI[t],
                          b = place / nt + DJ[t];
                unsigned long long m = 0;
                const unsigned long long w = conn8 ? v | v << 8 | v >> 8 : v;
                unsigned long long r0 = v & 255, r7 = v >> 56;
                if (conn8) {
                    r0 = (r0 | r0 << 1 | r0 >> 1) & 255;
                    r7 = (r7 | r7 << 1 | r7 >> 1) & 255;
                }
                if (t == 0) m = (w & COL0) << 7;
                else if (t == 1) m = (w & COL7) >> 7;
                else if (t == 2) m = r0 << 56;
                else if (t == 3) m = r7;
                else if (conn8) m = t == 4 ? (v & 1) << 63 : t == 5 ? (v >> 7 & 1) << 56 : t == 6 ? (v >> 56 & 1) << 7 : v >> 63;
                if (m && a >= 0 && b >= 0 && a < nt && b < nt) put_tile(S, f, b * nt + a, m);
            }
            __threadfence();
            __syncthreads();
            if (t == 0) last = atomicSub(&F.left, 1u) == 1u;
            __syncthreads();
            const bool end = last;
            __syncthreads();
            LAP(7)
            if (!end) continue;
            // the flood of this step is done: its answer, its room cleared, the next step
            const uint32_t all = *(volatile uint32_t *)&F.made, made = all < S.cap ? all : S.cap;
            for (uint32_t i = t; i < made; i += NT) dir[*(volatile uint32_t *)&pool[i].at] = 0;
            __threadfence();
            __syncthreads();
            if (t == 0) {
                FloodResult &r = out[job];
                bool more = false;
                if (F.nostart) r.flags |= FLOOD_NO_START;
                else if (all > S.cap) r.flags |= FLOOD_OVERFLOW;
                else {
                    r.cells[si] = F.cells;
                    r.steps = si + 1;
                    if (F.edge) r.edge |= 1u << si;
                    if (si == 0) {
                        r.minx = x0 + (F.minx - P.half) * P.step;
                        r.maxx = x0 + (F.maxx - P.half) * P.step;
                        r.minz = z0 + (F.minz - P.half) * P.step;
                        r.maxz = z0 + (F.maxz - P.half) * P.step;
                    }
                    more = flood_passes(steps, si, r.cells) && si + 1 < nsteps;
                }
                if (more) F.si = si + 1;
                else {
                    __threadfence();
                    atomicExch(&F.state, 0u);
                    atomicAdd(&ctl->done, 1u);
                }
                last = more;
            }
            __syncthreads();
            begin = last;
            __syncthreads();
            LAP(8)
        }
        if (begin) { // its start
            __threadfence();
            __syncthreads();
            if (t == 0) {
                // (running before its first tile can be taken: another block may well finish it)
                const FloodStep &P = steps[F.si];
                const int nt = (2 * P.half + 8) >> 3;
                F.made = 0;
                F.cells = 0;
                F.edge = 0;
                F.left = 0;
                F.minx = F.maxx = F.minz = F.maxz = P.half;
                F.state = 2;
                __threadfence();
                put_tile(S, f, (P.half >> 3) * nt + (P.half >> 3), 1ULL << (8 * (P.half & 7) + (P.half & 7)));
            }
            __syncthreads();
        }
    }
}

__global__ void k_seeds(int rs, const uint64_t *seeds, int nseeds, int scheme, SeedNoise *out) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= nseeds * R.octaves) return;
    extern __shared__ uint32_t words[];
    uint32_t *w = words + threadIdx.x * 65;
    const int q = g % R.octaves;
    SeedNoise &s = out[g / R.octaves];
    Oct o;
    make_octave(rs, seeds[g / R.octaves], scheme, q, w, o, 0);
    s.o[q] = o;
    uint32_t *to = reinterpret_cast<uint32_t *>(s.p + q * 256);
    for (int i = 0; i < 64; i++) to[i] = w[i];
}
// k_share's threads and places a block; the widest lattice with its own starts
constexpr int NS = 256, PLACES = 64, ROWS = 17;
// Of a lattice's target cells (a bit each, a word a row): the largest group that touches by sides or corners, and in it
// the cell with the most of its eight neighbours in the group, of those the nearest to the group's middle. The middle
// of all target cells can lie in a hole or on a speck.
template <int ROWS = octavian::ROWS>
__device__ int inside(const uint32_t *row, int n, int &bx, int &bz) { // (the group's size; at most ROWS rows)
    uint32_t left[ROWS], g[ROWS], best[ROWS];
    int most = 0;
    for (int i = 0; i < n; i++) {
        left[i] = row[i];
        best[i] = 0;
    }
    for (int i = 0; i < n;) {
        if (!left[i]) {
            i++;
            continue;
        }
        for (int k = 0; k < n; k++) g[k] = 0;
        g[i] = left[i] & (0u - left[i]);
        for (bool more = true; more;) { // down the rows and up again until nothing joins
            more = false;
            for (int w = 0; w < 2 * n; w++) {
                const int k = w < n ? w : 2 * n - 1 - w;
                uint32_t v = g[k] | (k ? g[k - 1] : 0) | (k + 1 < n ? g[k + 1] : 0);
                v = (v | v << 1 | v >> 1) & left[k];
                for (uint32_t u; (u = (v | v << 1 | v >> 1) & left[k]) != v;) v = u;
                if (v & ~g[k]) {
                    g[k] |= v;
                    more = true;
                }
            }
        }
        int c = 0;
        for (int k = 0; k < n; k++) {
            c += __popc(g[k]);
            left[k] &= ~g[k];
        }
        if (c > most) {
            most = c;
            for (int k = 0; k < n; k++) best[k] = g[k];
        }
    }
    float mx = 0, mz = 0, d = 1e30f;
    int top = -1;
    bx = bz = n / 2;
    for (int k = 0; k < n; k++)
        for (uint32_t v = best[k]; v; v &= v - 1) {
            mx += float(__ffs(v) - 1);
            mz += float(k);
        }
    if (most) {
        mx /= float(most);
        mz /= float(most);
    }
    for (int k = 0; k < n; k++)
        for (uint32_t v = best[k]; v; v &= v - 1) {
            const int x = __ffs(v) - 1;
            int c = 0;
            for (int j = k - 1; j <= k + 1; j++)
                if (j >= 0 && j < n) c += __popc(uint32_t((uint64_t(best[j]) << 1 >> x) & 7u));
            const float e = (x - mx) * (x - mx) + (k - mz) * (k - mz);
            if (c > top || (c == top && e < d)) {
                top = c;
                d = e;
                bx = x;
                bz = k;
            }
        }
    return most;
}
struct ShareBlock {
    int seed, first, count;
};
// A block's points go through a chunk at a time, a channel at a time (`order`), and the points a channel rules out are
// gone before the next: with each thread taking its point to the end, 32 of them wait for the slowest. alive: how many
// points each channel left in (measure: of all points, none dropped: what the order is made from)
// a look's octaves: how many of each noise's a stack (its longest first), and all of them by their place in the block's list
struct LookOct {
    uint8_t nuse, n[6], use[MAXO];
};
template <int CHUNK, bool CAVE>
__global__ void k_share(const LookOct L, int rs, const uint8_t *table, const SeedNoise *seeds, const ShareBlock *blk,
                        const SharePlace *places, int step, int half, int shift, const int *order, bool measure,
                        unsigned long long *alive, ShareResult *out) {
    __shared__ uint32_t permw[MAXO * 64];
    __shared__ Oct oct[MAXO];
    __shared__ uint32_t cells[PLACES][ROWS];
    __shared__ int cnt[PLACES], sx[PLACES], sz[PLACES], ax[CHUNK], az[CHUNK], key[CHUNK], sum[CHUNK], left[2];
    __shared__ uint16_t list[2][CHUNK];
    __shared__ float val[CAVE ? CHUNK : 1][5];
    uint8_t *perm = reinterpret_cast<uint8_t *>(permw);
    const int t = threadIdx.x;
    const ShareBlock B = blk[blockIdx.x];
    const SeedNoise &s = seeds[B.seed];
    const uint32_t *src = reinterpret_cast<const uint32_t *>(s.p);
    for (int w = t; w < L.nuse * 64; w += NS) {
        const int q = L.use[w >> 6] * 64 + (w & 63);
        permw[q] = src[q];
    }
    if (t < L.nuse) oct[L.use[t]] = s.o[L.use[t]];
    if (t < PLACES) {
        cnt[t] = sx[t] = sz[t] = 0;
        for (int i = 0; i < ROWS; i++) cells[t][i] = 0;
    }
    const int n = 2 * half + 1, total = B.count * n * n;
    auto spot = [&](int g, int &k, int &dx, int &dz) {
        k = g / (n * n);
        g -= k * n * n;
        dx = (g % n - half) * step;
        dz = (g / n - half) * step;
    };
    for (int from = 0; from < total; from += CHUNK) {
        int m = min(CHUNK, total - from), now = 0;
        __syncthreads();
        for (int u = t; u < m; u += NS) {
            list[0][u] = uint16_t(u);
            key[u] = 0;
            ax[u] = az[u] = 0;
        }
        __syncthreads();
        // where the shift takes them: a half of it a thread
        if (shift)
            for (int it = t; it < 2 * m; it += NS) {
                const int u = it >> 1, h = it & 1, b = R.noise[4].base, no = 2 * R.noise[4].noct;
                int k, dx, dz;
                spot(from + u, k, dx, dz);
                const SharePlace &p = places[B.first + k];
                int v = 0;
                for (int q = b; q < b + no; q++) v += shift_octave(perm + q * 256, oct[q], h, p.x + dx, p.z + dz);
                (h ? az : ax)[u] = v;
            }
        for (int o = 0; o < 5 && order[o] >= 0 && m > 0; o++) {
            const int a = order[o], c = R.channel[a], b = R.noise[c].base, no = R.noise[c].noct;
            const RuleAxis &A = R.axis[a];
            __syncthreads();
            for (int j = t; j < m; j += NS) sum[list[now][j]] = 0;
            if (t == 0) left[now ^ 1] = 0;
            __syncthreads();
            for (int it = t; it < 2 * m; it += NS) { // its sum: a stack a thread
                const int u = list[now][it >> 1], side = it & 1;
                int k, dx, dz;
                spot(from + u, k, dx, dz);
                const SharePlace &p = places[B.first + k];
                const uint64_t X = along(p.x + dx, side, ax[u]), Z = along(p.z + dz, side, az[u]);
                int v = 0;
                for (int q = b + side * no, e = q + L.n[c]; q < e; q++) v += value_octave(perm + q * 256, oct[q], X, Z);
                atomicAdd(&sum[u], v);
            }
            __syncthreads();
            int mine = 0;
            for (int j = t; j < m; j += NS) {
                const int u = list[now][j];
                const float v = float(sum[u]) * UNFIX;
                bool near;
                const int i = classify_float(A, v, near), dead = A.dead >> i & 1;
                mine += !dead;
                if (dead && !measure) continue;
                key[u] = dead ? -1 : key[u] < 0 ? -1 : key[u] + i * A.stride;
                if (CAVE) val[u][a] = v;
                list[now ^ 1][atomicAdd(&left[now ^ 1], 1)] = uint16_t(u);
            }
            if (measure && mine) atomicAdd(&alive[a], (unsigned long long)mine);
            __syncthreads();
            now ^= 1;
            m = left[now];
        }
        for (int j = t; j < m; j += NS) {
            const int u = list[now][j];
            if (key[u] < 0) continue;
            int st;
            if (CAVE) {
                st = cave_state(R.cave, val[u], false) ? 2 : 0;
            } else st = table[key[u]];
            if (st == 2) {
                int k, dx, dz;
                spot(from + u, k, dx, dz);
                atomicAdd(&cnt[k], 1);
                atomicAdd(&sx[k], dx);
                atomicAdd(&sz[k], dz);
                if (n <= ROWS) atomicOr(&cells[k][dz / step + half], 1u << (dx / step + half));
            }
        }
    }
    __syncthreads();
    if (t < B.count) {
        const int c = cnt[t];
        int x = half, z = half;
        const float mx = c ? float(sx[t]) / c : 0.f, mz = c ? float(sz[t]) / c : 0.f;
        const bool own = c && n > 3 && n <= ROWS;
        const int group = own ? inside<>(cells[t], n, x, z) : c;
        out[B.first + t] = {c, mx, mz, own ? (x - half) * step : int(mx), own ? (z - half) * step : int(mz), group};
    }
}
// The soft area of many places a block (CudaFlood::soft). The target is a sum over a few groups g of A_g(temperature,
// humidity) B_g(erosion, continentalness, weirdness), each the chance to lie in the group's cells given the coarse
// octaves' sums: A and B are read from textures, four groups in one use: the channels the target asks for; scale: a
// channel's value to its texture's [-.5, .5]; mass: the share of the target in the groups kept; decides: for a cave,
// the channel its threshold is on (1 the humidity; 0, ice caves, the temperature), read in the humidity's place
struct SoftRule {
    int npt, groups;
    int use[5];
    float scale[5], mass, sign;
    int decides;
    cudaTextureObject_t A[2], B[2];
    short dx[900], dz[900];
};
__device__ __forceinline__ int at_x(const SharePlace &p) { return p.x; }
__device__ __forceinline__ int at_z(const SharePlace &p) { return p.z; }
__device__ __forceinline__ int at_x(const CudaSite &p) { return p.fx; }
__device__ __forceinline__ int at_z(const CudaSite &p) { return p.fz; }
__device__ __forceinline__ void move_to(SharePlace &p, int x, int z) {
    p.x = x;
    p.z = z;
}
__device__ __forceinline__ void move_to(CudaSite &p, int x, int z) {
    p.fx = x;
    p.fz = z;
}
// (all a point needs lies in shared memory or registers, no more than 12 KB and 64 registers a thread with OCTS 28 and
// POINTS 225, so that four blocks fit a processor: with two it waits most of the time)
// CAVE: a cave biome at its height is the target where the humidity is past a threshold that the other three channels
// set (soft_cave): one texture of the threshold, one over its spread, and the chance that there is one MOVE: a place
// then goes `shift` times as far as the centre of its points' mass lies from it (half of a disc's offset shows there,
// if the points span as wide a disc): the scan puts it on a cell of its tables, most of a patch's radius off
template <typename PLACE, int OCTS, int POINTS, bool MOVE = false, bool CAVE = false>
__launch_bounds__(NS, 4) __global__ void k_soft(const LookOct L, int rs, const SeedNoise *seeds, const ShareBlock *blk,
                                                PLACE *places, const SoftRule *sr, int *out, float shift) {
    __shared__ int mx[MOVE ? PLACES : 1], mz[MOVE ? PLACES : 1];
    // (first: a channel's octaves of a stack; many: 0 for one the target does not ask for)
    __shared__ uint32_t permw[OCTS * 64];
    __shared__ Oct oct[OCTS];
    __shared__ int acc[PLACES], at[POINTS], px[PLACES], pz[PLACES];
    __shared__ float scale[5];
    __shared__ uint8_t first[10], many[5];
    uint8_t *perm = reinterpret_cast<uint8_t *>(permw);
    const int t = threadIdx.x;
    const ShareBlock B = blk[blockIdx.x];
    const int npt = sr->npt, total = B.count * npt;
    const bool more = sr->groups > 4;
    // (the octaves in use, one after another)
    {
        const SeedNoise &s = seeds[B.seed];
        const uint32_t *src = reinterpret_cast<const uint32_t *>(s.p);
        for (int w = t; w < L.nuse * 64; w += NS) permw[w] = src[L.use[w >> 6] * 64 + (w & 63)];
        if (t < L.nuse) oct[t] = s.o[L.use[t]];
    }
    if (t < PLACES) {
        acc[t] = 0;
        if (MOVE) mx[t] = mz[t] = 0;
    }
    if (t < B.count) {
        const PLACE &p = places[B.first + t];
        px[t] = at_x(p);
        pz[t] = at_z(p);
    }
    for (int i = t; i < npt; i += NS) at[i] = int(uint32_t(uint16_t(sr->dx[i])) | uint32_t(uint16_t(sr->dz[i])) << 16);
    if (t < 5) {
        const int c = R.channel[CAVE && t == 1 ? sr->decides : t];
        int b = 0;
        for (int i = 0; i < c; i++) b += 2 * L.n[i];
        scale[t] = sr->scale[t];
        many[t] = sr->use[t] ? L.n[c] : 0;
        first[2 * t] = uint8_t(b);
        first[2 * t + 1] = uint8_t(b + L.n[c]);
    }
    __syncthreads();
    const auto A0 = sr->A[0], A1 = sr->A[1], B0 = sr->B[0], B1 = sr->B[1];
    for (int u = t; u < total; u += NS) {
        const int k = u / npt, d = at[u - k * npt], x = px[k] + int(short(d & 0xffff)), z = pz[k] + (d >> 16);
        float v[5];
        const uint64_t X0 = along(x, 0, 0), Z0 = along(z, 0, 0), X1 = along(x, 1, 0), Z1 = along(z, 1, 0);
        for (int a = 0; a < 5; a++) {
            const int n = many[a];
            int w = 0;
            for (int q = first[2 * a], e = q + n; q < e; q++) w += value_octave(perm + q * 256, oct[q], X0, Z0);
            for (int q = first[2 * a + 1], e = q + n; q < e; q++) w += value_octave(perm + q * 256, oct[q], X1, Z1);
            v[a] = n ? fmaf(float(w) * UNFIX, scale[a], .5f) : .5f;
        }
        float4 m, n = tex3D<float4>(B0, v[2], v[3], v[4]);
        float sum;
        if (CAVE) sum = n.z / (1.f + __expf(-1.702f * sr->sign * n.y * (v[1] - .5f - n.x))); // (the normal law's sum to .01)
        else {
            m = tex2D<float4>(A0, v[0], v[1]);
            sum = m.x * n.x + m.y * n.y + m.z * n.z + m.w * n.w;
        }
        if (!CAVE && more) {
            m = tex2D<float4>(A1, v[0], v[1]);
            n = tex3D<float4>(B1, v[2], v[3], v[4]);
            sum += m.x * n.x + m.y * n.y + m.z * n.z + m.w * n.w;
        }
        atomicAdd(&acc[k], int(sum * 65536.f + .5f));
        if (MOVE) {
            const float g = sum * 1024.f;
            atomicAdd(&mx[k], int(rintf(g * float(int(short(d & 0xffff))))));
            atomicAdd(&mz[k], int(rintf(g * float(d >> 16))));
        }
    }
    __syncthreads();
    if (t < B.count) {
        out[B.first + t] = acc[t] / npt;
        if (MOVE && acc[t] > 0) {
            const float f = 64.f * shift / float(acc[t]);
            move_to(places[B.first + t], px[t] + int(rintf(float(mx[t]) * f)), pz[t] + int(rintf(float(mz[t]) * f)));
        }
    }
}
// a block a world: the places with its `keep` largest values (by a histogram: what shares the last one's bin comes too,
// as far as there is room)
constexpr int BESTBINS = 8192;
__global__ void k_softbest(const int *val, const CudaSite *sites, size_t stride, const unsigned *n, unsigned keep, unsigned cap,
                           CudaSite *out, unsigned *nout) {
    __shared__ unsigned h[BESTBINS], sum[256], cnt, least;
    const int s = blockIdx.x, t = threadIdx.x;
    const unsigned m = n[s];
    val += size_t(s) * stride;
    sites += size_t(s) * stride;
    out += size_t(s) * cap;
    auto bin = [](int v) { return unsigned(min(max(v, 0) >> 3, BESTBINS - 1)); };
    for (int i = t; i < BESTBINS; i += 256) h[i] = 0;
    __syncthreads();
    for (unsigned i = t; i < m; i += 256) atomicAdd(&h[bin(val[i])], 1u);
    __syncthreads();
    {
        unsigned q = 0;
        for (int i = 0; i < BESTBINS / 256; i++) q += h[t * (BESTBINS / 256) + i];
        sum[t] = q;
    }
    __syncthreads();
    if (t == 0) {
        cnt = 0;
        unsigned left = keep;
        int g = 255;
        while (g > 0 && sum[g] < left) left -= sum[g--];
        int b = BESTBINS / 256 - 1;
        while (b > 0 && h[g * (BESTBINS / 256) + b] < left) left -= h[g * (BESTBINS / 256) + b--];
        least = m > keep ? unsigned(g * (BESTBINS / 256) + b) : 0u;
    }
    __syncthreads();
    for (unsigned i = t; i < m; i += 256)
        if (bin(val[i]) >= least) {
            const unsigned q = atomicAdd(&cnt, 1u);
            if (q < cap) out[q] = sites[i];
        }
    __syncthreads();
    if (t == 0) nout[s] = min(cnt, cap);
}
// Many places a block, each a coarse flood of its own on the lattice of `step` quarts through it (32 x 32 cells, bit
// maps): it starts from every target cell of the 3 x 3 cells `mul` lattice cells apart around the place, if there are
// `least` of them, and goes on over sides and corners. A patch that is large shows most of its size already (a look of
// fixed width only what lies in its square), a small one ends after a few cells. The cells of all places are worked off
// together, a chunk at a time, a channel at a time like k_share's.
constexpr int SPREADS = 32;
template <int CHUNK, bool CAVE>
__global__ void k_spread(const LookOct L, int rs, const uint8_t *table, const SeedNoise *seeds, const ShareBlock *blk,
                         const SharePlace *places, int step, int mul, int least, float wscale, const int *order,
                         SpreadResult *out) {
    __shared__ uint32_t permw[MAXO * 64], tgt[SPREADS * 32], vis[SPREADS * 32], todo[SPREADS * 32];
    __shared__ Oct oct[MAXO];
    __shared__ int key[CHUNK], sum[CHUNK], left[2], cnt, first[SPREADS];
    __shared__ uint16_t list[2][CHUNK], ent[CHUNK];
    __shared__ float val[CAVE ? CHUNK : 1][5];
    uint8_t *perm = reinterpret_cast<uint8_t *>(permw);
    const int t = threadIdx.x;
    const ShareBlock B = blk[blockIdx.x];
    const SeedNoise &s = seeds[B.seed];
    const int words = B.count * 32;
    const uint32_t *src = reinterpret_cast<const uint32_t *>(s.p);
    for (int w = t; w < L.nuse * 64; w += NS) {
        const int q = L.use[w >> 6] * 64 + (w & 63);
        permw[q] = src[q];
    }
    if (t < L.nuse) oct[L.use[t]] = s.o[L.use[t]];
    for (int w = t; w < words; w += NS) {
        const int j = (w & 31) - 16;
        tgt[w] = vis[w] = 0;
        todo[w] = j == 0 || j == mul || j == -mul ? 1u << 16 | 1u << (16 - mul) | 1u << (16 + mul) : 0u;
    }
    for (int round = 0;; round++) {
        __syncthreads();
        if (t == 0) cnt = 0;
        __syncthreads();
        for (int w = t; w < words; w += NS) {
            uint32_t v = todo[w], took = 0;
            while (v) {
                const int slot = atomicAdd(&cnt, 1);
                if (slot >= CHUNK) break;
                const uint32_t bit = v & (0u - v);
                ent[slot] = uint16_t(w << 5 | (__ffs(v) - 1));
                took |= bit;
                v ^= bit;
            }
            vis[w] |= took;
            todo[w] = v;
        }
        __syncthreads();
        int m = min(cnt, CHUNK), now = 0;
        __syncthreads();
        if (!m) break;
        for (int u = t; u < m; u += NS) {
            list[0][u] = uint16_t(u);
            key[u] = 0;
        }
        for (int o = 0; o < 5 && order[o] >= 0 && m > 0; o++) {
            const int a = order[o], c = R.channel[a], b = R.noise[c].base, no = R.noise[c].noct;
            const RuleAxis &A = R.axis[a];
            __syncthreads();
            for (int j = t; j < m; j += NS) sum[list[now][j]] = 0;
            if (t == 0) left[now ^ 1] = 0;
            __syncthreads();
            for (int it = t; it < 2 * m; it += NS) { // its sum: a stack a thread
                const int u = list[now][it >> 1], side = it & 1, e = ent[u];
                const SharePlace &p = places[B.first + (e >> 10)];
                const uint64_t X = along(p.x + ((e & 31) - 16) * step, side, 0),
                               Z = along(p.z + ((e >> 5 & 31) - 16) * step, side, 0);
                int v = 0;
                for (int q = b + side * no, f = q + L.n[c]; q < f; q++) v += value_octave(perm + q * 256, oct[q], X, Z);
                atomicAdd(&sum[u], v);
            }
            __syncthreads();
            for (int j = t; j < m; j += NS) {
                const int u = list[now][j];
                float v = float(sum[u]) * UNFIX;
                if (a == 4) v *= wscale;
                bool near;
                const int i = classify_float(A, v, near);
                if (A.dead >> i & 1) continue;
                key[u] += i * A.stride;
                if (CAVE) val[u][a] = v;
                list[now ^ 1][atomicAdd(&left[now ^ 1], 1)] = uint16_t(u);
            }
            __syncthreads();
            now ^= 1;
            m = left[now];
        }
        for (int j = t; j < m; j += NS) {
            const int u = list[now][j];
            int st;
            if (CAVE) {
                st = cave_state(R.cave, val[u], false) ? 2 : 0;
            } else st = table[key[u]];
            if (st == 2) atomicOr(&tgt[ent[u] >> 5], 1u << (ent[u] & 31));
        }
        __syncthreads();
        if (round == 0) {
            for (int k = t; k < B.count; k += NS) {
                uint32_t *g = tgt + k * 32;
                const int n = __popc(g[16 - mul]) + __popc(g[16]) + __popc(g[16 + mul]);
                first[k] = n;
                if (n < least) g[16 - mul] = g[16] = g[16 + mul] = 0;
            }
            __syncthreads();
        }
        for (int w = t; w < words; w += NS) {
            const int j = w & 31;
            uint32_t v = tgt[w] | (j ? tgt[w - 1] : 0u) | (j < 31 ? tgt[w + 1] : 0u);
            v |= v << 1 | v >> 1;
            todo[w] = (todo[w] | v) & ~vis[w];
        }
    }
    // the largest group of the target cells met, and a start well inside it (inside(), as for the looks: a coarse
    // lattice shows a patch ragged and with holes, and a flood from a cell on its rim ends in a speck)
    if (t < B.count) {
        const uint32_t *g = tgt + t * 32;
        int total = 0, edge = 0, x = 16, z = 16;
        for (int j = 0; j < 32; j++) {
            total += __popc(g[j]);
            if (g[j] && (j == 0 || j == 31 || (g[j] & 0x80000001u))) edge = 1;
        }
        SpreadResult r{total ? inside<32>(g, 32, x, z) : 0, total, first[t], (x - 16) * step, (z - 16) * step, edge};
        out[B.first + t] = r;
    }
}
#include "contour.cuh"
__global__ void k_error(int rs, const FloodJob *jobs, int scheme, float *out) { // one block of 64 a place
    __shared__ uint32_t permw[MAXO * 64];
    __shared__ Oct oct[MAXO];
    __shared__ float d[8];
    uint8_t *perm = reinterpret_cast<uint8_t *>(permw);
    const int t = threadIdx.x;
    const FloodJob j = jobs[blockIdx.x];
    if (t < R.octaves) make_octave(rs, j.index, scheme, t, permw + t * 64, oct[t], 4 * t & 255);
    __syncthreads();
    if (t < 5) {
        const int c = R.channel[t];
        int sx, sz;
        shift_alone(rs, perm, oct, j.x, j.z, sx, sz);
        d[t] = R.noise[c].noct ? 10000.f * fabsf(value_alone(rs, c, R.noise[c].noct, perm, oct, position(j.x, j.z, sx, sz)) -
                                                 exact_value(rs, c, perm, oct, j.x, j.z, 0, 0))
                               : 0.f;
    }
    __syncthreads();
    if (t == 0) {
        float m = 0;
        for (int i = 0; i < 5; i++) m = fmaxf(m, d[i]);
        out[blockIdx.x] = m;
    }
}
#undef R
// the rules in constant memory: a slot for each different one, counted by its users
struct RuleShelf {
    std::mutex mu;
    int refs[RSLOTS] = {};
    FloodRule r[RSLOTS];
    int take(const FloodRule &x) {
        std::lock_guard<std::mutex> l(mu);
        for (int i = 0; i < RSLOTS; i++)
            if (refs[i] && !std::memcmp(&r[i], &x, sizeof x)) {
                refs[i]++;
                return i;
            }
        for (int i = 0; i < RSLOTS; i++)
            if (!refs[i]) {
                r[i] = x;
                if (cudaMemcpyToSymbol(cRule, &x, sizeof x, size_t(i) * sizeof x) != cudaSuccess ||
                    cudaMemcpyToSymbol(cSalt, rule_salt, sizeof rule_salt) != cudaSuccess)
                    return -1;
                refs[i] = 1;
                return i;
            }
        return -1;
    }
    void give(int i) {
        std::lock_guard<std::mutex> l(mu);
        if (i >= 0) refs[i]--;
    }
} shelf;
// the rule with only the octaves it reads: a surface target's channels without a threshold are never summed; low: a
// lowpass flood's own
FloodRule compact(const FloodRule &x, const FloodStep *low) {
    FloodRule L = x;
    int base = 0;
    for (int c = 0; c < 6; c++) {
        bool used = c == 4 ? !low : x.cave.on != 0;
        for (int a = 0; a < 5; a++) used |= x.channel[a] == c && x.axis[a].n > 0;
        L.noise[c].noct = !used ? 0 : low ? std::min(low->noct[c], x.noise[c].noct) : x.noise[c].noct;
        L.noise[c].base = base;
        base += 2 * L.noise[c].noct;
    }
    L.octaves = base;
    return L;
}
}

struct CudaFloodState {
    FloodRule rule;
    int rs = -1, low_rs = -1, octaves = 0, low_octaves = 0;
    float mean = 0;
    int scheme = 0, cap = 0, max_half = 0;
    cudaStream_t stream = nullptr;
    uint8_t *table = nullptr;
    FloodJob *jobs = nullptr, *hjobs = nullptr;
    FloodResult *res = nullptr, *hres = nullptr;
    Slots S{};
    // count's buffers, made at its first call
    CountStep *cstep = nullptr;
    int2 *cpoints = nullptr;
    int *cout = nullptr, *hcout = nullptr;
    std::vector<std::pair<int, int>> hcpoints;
    int2 *probe = nullptr;
    std::vector<std::pair<int, int>> hprobe;
    FloodStep *steps = nullptr;
    Fields F{};
    CudaFloodState *lender = nullptr;
    int sms = 0;
    // share's buffers, made at its first call and grown
    int soft_n[4] = {0, 0, 0, 0}; // (soft: the points of each setting)
    // (soft_best: its places, and how many a world has and keeps)
    CudaSite *best = nullptr;
    unsigned *count = nullptr;
    size_t nbest = 0, ncount = 0;
    SeedNoise *seeds = nullptr;
    uint64_t *dseed = nullptr;
    size_t nseed = 0;
    SharePlace *places = nullptr;
    ShareResult *sres = nullptr;
    ShareBlock *blk = nullptr;
    size_t nplace = 0, nblk = 0;
    SoftRule *soft[4] = {nullptr, nullptr, nullptr, nullptr};
    LookOct soft_oct[4] = {};
    cudaArray_t soft_arrays[16] = {};
    std::vector<cudaTextureObject_t> soft_tex;
    int *softs = nullptr;
    size_t nsoft = 0;
    std::vector<uint8_t> host_table;
    int *order = nullptr;
    unsigned long long *alive = nullptr;
    std::vector<uint64_t> seen;
    SpreadResult *spr = nullptr;
    size_t nspread = 0;
    // (the contour floods': made at the first)
    ContourRoom C{};
    int cont_rs[2] = {-1, -1}, ctiles = 0;
    SeedNoise *cseeds = nullptr;
    uint64_t *cworlds = nullptr;
    SharePlace *cplaces = nullptr;
    ContourMore *cmore = nullptr;
    size_t ncseed = 0, ncworld = 0;
};
template <class T> static bool take(T *&p, size_t n) { return cudaMalloc(&p, n * sizeof(T)) == cudaSuccess; }
template <class T> static bool grow(T *&p, size_t n) {
    if (p) cudaFree(p);
    p = nullptr;
    return take(p, n);
}

bool CudaFlood::init(const FloodRule &rule, const std::vector<uint8_t> &table, int scheme, int capacity, int max_half,
                     size_t max_bytes, uint32_t queue) {
    st = new CudaFloodState;
    st->rule = rule;
    st->host_table = table;
    {
        const FloodRule c = compact(rule, nullptr);
        st->octaves = c.octaves;
        st->rs = c.octaves <= MAXO ? shelf.take(c) : -1;
    }
    st->scheme = scheme;
    st->cap = capacity;
    st->max_half = max_half;
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, dev);
    st->sms = p.multiProcessorCount;
    const int n = 2 * max_half + 1;
    st->S.words = (uint32_t(n) * n + 31) / 32;
    st->S.qcap = queue;
    st->S.sms = st->sms;
    // (a block takes ~16 KB of its processor's shared memory, a small one ~8 KB: at most 12 at once)
    st->S.n =
        int(std::max<size_t>(1, std::min(size_t(p.multiProcessorCount) * 24, max_bytes / ((size_t(st->S.words) + queue) * 4))));
    if (st->rs < 0 || cudaStreamCreateWithFlags(&st->stream, cudaStreamNonBlocking) != cudaSuccess) return false;
    if (lender) {
        st->lender = lender->st;
        st->S = lender->st->S;
        if (st->max_half != st->lender->max_half) return false;
    }
    if (!take(st->table, table.size()) || !take(st->jobs, capacity) || !take(st->res, capacity) || !take(st->steps, 6))
        return false;
    if (!lender && (!take(st->S.lock, st->S.n) || !take(st->S.bits, size_t(st->S.n) * st->S.words) ||
                    !take(st->S.queue, size_t(st->S.n) * queue)))
        return false;
    if (cudaMallocHost(&st->hjobs, size_t(capacity) * sizeof(FloodJob)) != cudaSuccess ||
        cudaMallocHost(&st->hres, size_t(capacity) * sizeof(FloodResult)) != cudaSuccess)
        return false;
    return (lender || (cudaMemset(st->S.lock, 0, st->S.n * 4) == cudaSuccess &&
                       cudaMemset(st->S.bits, 0, size_t(st->S.n) * st->S.words * 4) == cudaSuccess)) &&
           cudaMemcpy(st->table, table.data(), table.size(), cudaMemcpyHostToDevice) == cudaSuccess;
}
// one pass of n jobs (st->hjobs) through the kernel; the answers in st->hres
// (per > 1: a lowpass first flood by k_low)
static bool pass(CudaFloodState *st, size_t n, int rs, int octaves, int nprobe, const FloodStep *steps, int nsteps, int stage,
                 uint32_t most, int per = 1, int threads = 128) {
    cudaMemcpyAsync(st->jobs, st->hjobs, n * sizeof(FloodJob), cudaMemcpyHostToDevice, st->stream);
    card_on(stage, st->stream);
    // (the room a block takes of its processor's 64 KB of shared memory: 4.5, 8, 11.7 and 16 KB)
    if (per > 1)
        k_low<<<unsigned((n + per - 1) / per), threads, 0, st->stream>>>(rs, st->table, st->jobs, int(n), per, st->scheme, steps,
                                                                         st->S, st->res);
    else if (octaves <= 12)
        k_flood<12, 32, 16><<<unsigned(n), 32, 0, st->stream>>>(rs, st->table, st->jobs, st->scheme, st->probe, nprobe, steps,
                                                                nsteps, st->S, most, st->res);
    else if (octaves <= 24)
        k_flood<24, 64, 16><<<unsigned(n), 64, 0, st->stream>>>(rs, st->table, st->jobs, st->scheme, st->probe, nprobe, steps,
                                                                nsteps, st->S, most, st->res);
    else if (octaves <= 32)
        k_flood<32, 128, 40><<<unsigned(n), 128, 0, st->stream>>>(rs, st->table, st->jobs, st->scheme, st->probe, nprobe, steps,
                                                                  nsteps, st->S, most, st->res);
    else
        k_flood<MAXO, 128, 44><<<unsigned(n), 128, 0, st->stream>>>(rs, st->table, st->jobs, st->scheme, st->probe, nprobe, steps,
                                                                    nsteps, st->S, most, st->res);
    card_off();
#ifdef FLOOD_CLOCK
    {
        unsigned long long c[12], z[12] = {};
        cudaStreamSynchronize(st->stream);
        cudaMemcpyFromSymbol(c, floodclk, sizeof c);
        cudaMemcpyToSymbol(floodclk, z, sizeof z);
        const char *nm[] = {"octaves", "start", "room", "front", "answers", "end", "values"};
        printf("    %zu jobs of %d octaves, cycles a job:", n, octaves);
        for (int i = 0; i < 7; i++) printf(" %s %.0f", nm[i], double(c[i]) / double(n));
        printf("; %.1f rounds, %.1f cells\n", double(c[8]) / double(n), double(c[9]) / double(n));
    }
#endif
    cudaMemcpyAsync(st->hres, st->res, n * sizeof(FloodResult), cudaMemcpyDeviceToHost, st->stream);
    return cudaStreamSynchronize(st->stream) == cudaSuccess && cudaPeekAtLastError() == cudaSuccess;
}
// the same by k_tiles (test: the start must count); its room is made at the first call
static bool pass_tiles(CudaFloodState *st, size_t n, bool test, const FloodStep *steps, int nsteps, int stage, int patience,
                       int most, uint32_t room, size_t bytes) {
    Fields &F = st->lender ? st->lender->F : st->F;
    if (!F.f) {
        size_t left = 0, all = 0;
        cudaMemGetInfo(&left, &all);
        bytes = std::min(bytes, std::max(left / 4, size_t(3) << 27)); // (other buffers grow later)
        const uint32_t nt = (2 * st->max_half + 8) / 8;
        F.ndir = nt * nt;
        F.cap = 64;
        while (F.cap < F.ndir && F.cap < room) F.cap *= 2;
        const size_t each = sizeof(Field) + size_t(F.ndir) * 4 + size_t(F.cap) * (sizeof(Tile) + 4);
        F.n = int(std::max<size_t>(1, std::min<size_t>(size_t(st->sms) * 4, bytes / each)));
        if (!take(F.f, F.n) || !take(F.dir, size_t(F.n) * F.ndir) || !take(F.tiles, size_t(F.n) * F.cap) ||
            !take(F.ring, size_t(F.n) * F.cap) || !take(F.ctl, 1))
            return false;
        // (in the stream: a plain memset would still be running when the kernel starts)
        for (auto q :
             {std::make_pair((void *)F.f, size_t(F.n) * sizeof(Field)), std::make_pair((void *)F.dir, size_t(F.n) * F.ndir * 4),
              std::make_pair((void *)F.ring, size_t(F.n) * F.cap * 4)})
            if (cudaMemsetAsync(q.first, 0, q.second, st->stream) != cudaSuccess) return false;
    }
    cudaMemcpyAsync(st->jobs, st->hjobs, n * sizeof(FloodJob), cudaMemcpyHostToDevice, st->stream);
    cudaMemsetAsync(F.ctl, 0, sizeof(TileCtl), st->stream);
    card_on(stage, st->stream);
    const unsigned g = unsigned(std::min<size_t>(size_t(st->sms) * 4, n * size_t(most)));
    if (st->octaves <= 32)
        k_tiles<32><<<g, 128, 0, st->stream>>>(st->rs, st->table, st->jobs, int(n), st->scheme, test, steps, nsteps, F, st->res,
                                               patience);
    else
        k_tiles<MAXO><<<g, 128, 0, st->stream>>>(st->rs, st->table, st->jobs, int(n), st->scheme, test, steps, nsteps, F, st->res,
                                                 patience);
    card_off();
#ifdef FLOOD_CLOCK
    {
        TileCtl c;
        cudaMemcpyAsync(&c, F.ctl, sizeof c, cudaMemcpyDeviceToHost, st->stream);
        cudaStreamSynchronize(st->stream);
        double sum = 0;
        for (int i = 0; i < 9; i++) sum += double(c.cyc[i]);
        const char *nm[] = {"look for work", "new seed",      "take seed",        "shift", "values",
                            "answers",       "small octaves", "fill and pass on", "finish"};
        printf("    tiles %llu, %u blocks, %.0f cycles a tile:", c.cyc[9], g, sum / double(c.cyc[9]));
        for (int i = 0; i < 9; i++) printf(" %s %.1f%%", nm[i], 100 * double(c.cyc[i]) / sum);
        printf("\n");
    }
#endif
    TileCtl c{};
    cudaMemcpyAsync(&c, F.ctl, sizeof c, cudaMemcpyDeviceToHost, st->stream);
    cudaMemcpyAsync(st->hres, st->res, n * sizeof(FloodResult), cudaMemcpyDeviceToHost, st->stream);
    if (cudaStreamSynchronize(st->stream) != cudaSuccess || cudaPeekAtLastError() != cudaSuccess) return false;
    if (c.done != n) {
        fprintf(stderr, "FLOODS ON TILES: %u of %zu done, stuck %u at %u %u %u %u %u\n", c.done, n, c.stuck, c.at[0], c.at[1],
                c.at[2], c.at[3], c.at[4]);
        return false;
    }
    return true;
}
// the contour floods of all jobs (k_contour), a pass of st->cap at a time
static bool pass_contour(CudaFloodState *st, int warps, bool gseen, const std::vector<FloodJob> &jobs, const FloodStep &step,
                         int stage, std::vector<FloodResult> &out, std::vector<ContourMore> &more) {
    more.resize(jobs.size());
    if (st->rule.cave.on || st->rule.channel[4] != 5) {
        fprintf(stderr, "contour floods: surface targets only\n");
        return false;
    }
    // (zero: each channel's class of the value 0)
    FloodRule x = st->rule;
    int zero[5], base = 0;
    for (int a = 0; a < 5; a++) {
        zero[a] = 0;
        while (zero[a] < x.axis[a].n && 0 >= x.axis[a].t[zero[a]]) zero[a]++;
    }
    // a channel that changes next to nothing where the weirdness is 0 is not made, but taken as 0 (the rivers'
    // humidity: 9 of 1680 combinations)
    for (int a = 0; a < 4; a++)
        if (x.axis[a].n) {
            auto at = [&](const int *i) {
                int k = zero[4] * st->rule.axis[4].stride;
                for (int b = 0; b < 4; b++) {
                    const RuleAxis &A = st->rule.axis[b];
                    if (A.n && A.dead >> i[b] & 1) return 0;
                    k += A.n ? i[b] * A.stride : 0;
                }
                return int(st->host_table[k]);
            };
            long all = 0, other = 0;
            int i[4];
            for (i[0] = 0; i[0] <= st->rule.axis[0].n; i[0]++)
                for (i[1] = 0; i[1] <= st->rule.axis[1].n; i[1]++)
                    for (i[2] = 0; i[2] <= st->rule.axis[2].n; i[2]++)
                        for (i[3] = 0; i[3] <= st->rule.axis[3].n; i[3]++) {
                            int j[4] = {i[0], i[1], i[2], i[3]};
                            j[a] = zero[a];
                            all++;
                            other += at(i) != at(j);
                        }
            if (other * 50 < all) {
                x.axis[a].n = 0;
                base += zero[a] * st->rule.axis[a].stride;
            }
        }
    // (a coarse and a fine contour flood: a rule each)
    const bool fine = step.step <= 8;
    const int tiles = fine ? 56 * 56 : 28 * 28;
    int &crs = st->cont_rs[fine];
    const FloodRule L = compact(x, &step);
    const int was = crs;
    crs = shelf.take(L);
    shelf.give(was);
    if (crs < 0 || L.octaves > COCTS) {
        fprintf(stderr, "contour floods: %d octaves, room for %d (a coarser MASK has fewer)\n", L.octaves, COCTS);
        return false;
    }
    if (!st->C.lock) {
        st->C.n = st->sms * 12;
        st->C.sms = st->sms;
        if (!take(st->C.lock, st->C.n) || !take(st->cplaces, st->cap) || !take(st->cmore, st->cap)) return false;
        cudaMemsetAsync(st->C.lock, 0, size_t(st->C.n) * 4, st->stream);
    }
    if (tiles > st->ctiles) {
        const size_t q = size_t(st->C.n) * tiles;
        if (!grow(st->C.masks, q * CMASKS) || !grow(st->C.seen, q) || !grow(st->C.ring, q) || !grow(st->C.cnt, q)) return false;
        st->ctiles = tiles;
    }
    std::vector<uint64_t> worlds;
    std::vector<SharePlace> places;
    for (size_t at = 0; at < jobs.size(); at += st->cap) {
        const size_t n = std::min(size_t(st->cap), jobs.size() - at);
        worlds.clear();
        places.clear();
        for (size_t i = 0; i < n; i++) {
            const FloodJob &j = jobs[at + i];
            if (worlds.empty() || worlds.back() != j.index) worlds.push_back(j.index);
            places.push_back({int(worlds.size()) - 1, j.x, j.z});
        }
        // (several places a world: its octaves are made once for all of them)
        const bool shared = worlds.size() * 3 <= n;
        if (worlds.size() > st->ncworld) {
            st->ncworld = worlds.size() * 5 / 4;
            if (!grow(st->cworlds, st->ncworld)) {
                st->ncworld = 0;
                return false;
            }
        }
        if (shared && worlds.size() > st->ncseed) {
            st->ncseed = worlds.size() * 5 / 4;
            if (!grow(st->cseeds, st->ncseed)) {
                st->ncseed = 0;
                return false;
            }
        }
        cudaMemcpyAsync(st->cworlds, worlds.data(), worlds.size() * 8, cudaMemcpyHostToDevice, st->stream);
        cudaMemcpyAsync(st->cplaces, places.data(), n * sizeof(SharePlace), cudaMemcpyHostToDevice, st->stream);
        card_on(stage, st->stream);
        if (shared)
            k_seeds<<<unsigned((worlds.size() * L.octaves + 127) / 128), 128, 128 * 65 * 4, st->stream>>>(
                crs, st->cworlds, int(worlds.size()), st->scheme, st->cseeds);
        const auto kernel = fine         ? k_contour<4, true, 56>
                            : warps == 1 ? k_contour<1, true>
                            : warps == 2 ? k_contour<2, true>
                            : warps == 8 ? k_contour<8, true>
                            : gseen      ? k_contour<4, true>
                                         : k_contour<4, false>;
        kernel<<<unsigned(n), unsigned(!fine && (warps == 1 || warps == 2 || warps == 8) ? 32 * warps : 128), 0, st->stream>>>(
            crs, st->table + base, shared ? st->cseeds : nullptr, st->cworlds, st->scheme, st->cplaces, step.step, step.contour,
            step.near, st->C, st->res, st->cmore);
        card_off();
        cudaMemcpyAsync(more.data() + at, st->cmore, n * sizeof(ContourMore), cudaMemcpyDeviceToHost, st->stream);
        cudaMemcpyAsync(st->hres, st->res, n * sizeof(FloodResult), cudaMemcpyDeviceToHost, st->stream);
        if (cudaStreamSynchronize(st->stream) != cudaSuccess || cudaPeekAtLastError() != cudaSuccess) return false;
        std::memcpy(out.data() + at, st->hres, n * sizeof(FloodResult));
    }
    return true;
}
bool CudaFlood::run(const std::vector<FloodJob> &jobs, const std::vector<FloodStep> &steps,
                    const std::vector<std::pair<int, int>> &probe, std::vector<FloodResult> &out) {
    out.resize(jobs.size());
    if (jobs.empty()) return true;
    // the contour floods first, then the start and the other steps of those it left in
    if (!steps.empty() && steps[0].contour > 1) {
        std::vector<FloodResult> f(jobs.size()), r;
        if (!pass_contour(st, contour_warps, contour_seen, jobs, steps[0], stage, f, more)) return false;
        std::vector<FloodJob> on;
        std::vector<size_t> which;
        for (size_t i = 0; i < jobs.size(); i++) {
            out[i] = f[i];
            if (f[i].cells[0] && f[i].cells[0] >= steps[0].min_cells) {
                which.push_back(i);
                on.push_back(probe.size() <= 1 ? jobs[i] : FloodJob{jobs[i].index, f[i].x, f[i].z});
            }
        }
        const std::vector<FloodStep> rest(steps.begin() + 1, steps.end());
        if (on.empty() || (rest.empty() && probe.empty())) return true;
        if (!run(on, rest, probe, r)) return false;
        for (size_t i = 0; i < on.size(); i++) {
            FloodResult q = r[i];
            const FloodResult &c = f[which[i]];
            if (!(q.flags & FLOOD_NO_START)) {
                for (int k = 5; k > 0; k--) q.cells[k] = q.cells[k - 1];
                q.cells[0] = c.cells[0];
                q.steps++;
                q.edge = q.edge << 1 | (c.edge & 1);
                q.minx = c.minx;
                q.maxx = c.maxx;
                q.minz = c.minz;
                q.maxz = c.maxz;
            }
            out[which[i]] = q;
        }
        return true;
    }
    if (steps.size() > 6) return false;
    for (const auto &s : steps)
        if (s.half > st->max_half) return false;
    if (probe != st->hprobe) {
        std::vector<int2> d;
        for (const auto &q : probe) d.push_back({q.first, q.second});
        if (!d.empty() && (!grow(st->probe, d.size()) ||
                           cudaMemcpy(st->probe, d.data(), d.size() * sizeof(int2), cudaMemcpyHostToDevice) != cudaSuccess))
            return false;
        st->hprobe = probe;
    }
    if (!steps.empty() && cudaMemcpyAsync(st->steps, steps.data(), steps.size() * sizeof(FloodStep), cudaMemcpyHostToDevice,
                                          st->stream) != cudaSuccess)
        return false;
    // a lowpass first flood from a known start goes first, alone, with only its own octaves made (a kernel of smaller
    // blocks, more of them at once); then the start's own test and the other floods, for the jobs it left in
    const bool low = !steps.empty() && steps[0].lowpass && probe.size() <= 1;
    std::vector<size_t> which;
    if (low) {
        // (the same rule as last time: the same slot)
        const FloodRule L = compact(st->rule, &steps[0]);
        const int was = st->low_rs;
        st->low_rs = shelf.take(L);
        shelf.give(was);
        st->low_octaves = L.octaves;
        if (st->low_rs < 0) return false;
        const int dx = probe.empty() ? 0 : probe[0].first, dz = probe.empty() ? 0 : probe[0].second;
        for (size_t at = 0; at < jobs.size(); at += st->cap) {
            const size_t n = std::min(size_t(st->cap), jobs.size() - at);
            for (size_t i = 0; i < n; i++) st->hjobs[i] = {jobs[at + i].index, jobs[at + i].x + dx, jobs[at + i].z + dz};
            const int per = std::min({LOWS, LOWT / std::max(1, st->low_octaves), st->S.n});
            const bool many = many_low && !steps[0].contour && per > 1 && 2 * steps[0].half + 1 < 4096;
            if (!pass(st, n, st->low_rs, st->low_octaves, 0, st->steps, 1, stage, 0, many ? per : 1, low_threads)) return false;
            std::memcpy(out.data() + at, st->hres, n * sizeof(FloodResult));
            if (many) { // (a front too large for a shared queue: the flood again, alone)
                std::vector<size_t> again;
                for (size_t i = 0; i < n; i++)
                    if (out[at + i].flags & FLOOD_BIG) {
                        st->hjobs[again.size()] = st->hjobs[i];
                        again.push_back(at + i);
                    }
                if (!again.empty()) {
                    if (!pass(st, again.size(), st->low_rs, st->low_octaves, 0, st->steps, 1, stage, 0)) return false;
                    for (size_t i = 0; i < again.size(); i++) out[again[i]] = st->hres[i];
                }
            }
        }
        for (size_t i = 0; i < jobs.size(); i++)
            if (!(out[i].flags & FLOOD_OVERFLOW) && out[i].cells[0] >= steps[0].min_cells) which.push_back(i);
        if (steps.size() == 1 && probe.empty()) return true; // (the starts are looked for later)
    } else {
        which.resize(jobs.size());
        for (size_t i = 0; i < which.size(); i++) which[i] = i;
    }
    // Few floods, or large ones: all on tiles; many: a block each, and those left early for their size on tiles, together,
    // after them. How large: by the last run's mean (a flood object serves one stage of a search). Measured on the same floods:
    // of 1000 cells or more a flood tiles are 1.1-1.6 times faster, of 100-400 0.8-1.0; caves, dearer a cell, 1.5 at 340.
    const int ns = int(steps.size()) - low;
    bool contour = false;
    for (const auto &q : steps) contour |= q.contour != 0; // (contour floods: by k_flood alone)
    const bool can = tiles && ns > 0 && !contour && !steps[low].lowpass &&
                     (probe.empty() || (probe.size() == 1 && probe[0].first == 0 && probe[0].second == 0));
    std::vector<size_t> big;
    // (beside other kernels a tile takes long, and a large patch's first tiles do not feed 64 blocks within a
    // millisecond: most left, and one or two counted 100M blocks in 2-5 s, not in .1 s)
    const int wait = stage == CARD_FINE ? std::max(patience, 30000) : patience;
    const bool few = can && (which.size() <= size_t(tiles) || st->mean > float(st->rule.cave.on ? cave_mean : mean));
    bool test = !probe.empty();
    double cells = 0;
    const size_t floods = which.size();
    // a widened first flood says nothing of the start itself: that test alone, first
    if (few && test && steps[low].wscale != 1.f) {
        std::vector<size_t> in;
        for (size_t at = 0; at < which.size(); at += st->cap) {
            const size_t n = std::min(size_t(st->cap), which.size() - at);
            for (size_t i = 0; i < n; i++) st->hjobs[i] = jobs[which[at + i]];
            if (!pass(st, n, st->rs, st->octaves, 1, st->steps, 0, stage, 0)) return false;
            for (size_t i = 0; i < n; i++)
                if (st->hres[i].flags & FLOOD_NO_START) out[which[at + i]] = st->hres[i];
                else in.push_back(which[at + i]);
        }
        which.swap(in);
        test = false;
    }
    for (int turn = few ? 1 : 0; turn < 2; turn++) {
        if (turn && !few) {
            if (big.empty()) break;
            which.swap(big);
        }
        for (size_t at = 0; at < which.size(); at += st->cap) {
            const size_t n = std::min(size_t(st->cap), which.size() - at);
            for (size_t i = 0; i < n; i++) st->hjobs[i] = jobs[which[at + i]];
            if (turn
                    ? !pass_tiles(st, n, test, st->steps + low, ns, stage, wait, most, room, tile_bytes)
                    : !pass(st, n, st->rs, st->octaves, int(probe.size()), st->steps + low, ns, stage, can ? uint32_t(large) : 0))
                return false;
            for (size_t i = 0; i < n; i++) {
                FloodResult r = st->hres[i];
                const FloodResult &f = out[which[at + i]];
                if (r.flags & FLOOD_BIG) {
                    big.push_back(which[at + i]);
                    continue;
                }
                for (int k = 0; k < r.steps; k++) cells += r.cells[k];
                if (low && !(r.flags & FLOOD_NO_START)) { // the first flood's answer in front
                    for (int k = 5; k > 0; k--) r.cells[k] = r.cells[k - 1];
                    r.cells[0] = f.cells[0];
                    r.steps++;
                    r.edge = r.edge << 1 | (f.edge & 1);
                    r.minx = f.minx;
                    r.maxx = f.maxx;
                    r.minz = f.minz;
                    r.maxz = f.maxz;
                }
                out[which[at + i]] = r;
            }
        }
    }
    if (floods) st->mean = float(cells / double(floods));
    return true;
}
// (the kernels' list of octaves leaves out the channels without a threshold)
static LookOct octaves_of(const FloodRule &rule, bool shift, int look_min) {
    LookOct L{};
    const FloodRule own = compact(rule, nullptr);
    for (int c = 0; c < 6; c++) {
        const RuleNoise &n = own.noise[c];
        if (c == 4 && !shift) continue;
        while (L.n[c] < n.noct && (c == 4 || (1 << n.log2p[L.n[c]]) >= look_min)) L.n[c]++;
        for (int j = 0; j < 2 * n.noct; j++)
            if (j % n.noct < L.n[c]) L.use[L.nuse++] = uint8_t(n.base + j);
    }
    return L;
}
bool CudaFlood::count(const std::vector<FloodJob> &jobs, const CountStep &step, const std::vector<std::pair<int, int>> &points,
                      std::vector<int> &out) {
    out.resize(jobs.size());
    if (jobs.empty()) return true;
    if (!st->cstep && (!take(st->cstep, 1) || !take(st->cout, st->cap) ||
                       cudaMallocHost(&st->hcout, size_t(st->cap) * sizeof(int)) != cudaSuccess))
        return false;
    if (points != st->hcpoints) {
        std::vector<int2> d;
        for (const auto &q : points) d.push_back({q.first, q.second});
        if (!grow(st->cpoints, d.size()) ||
            cudaMemcpy(st->cpoints, d.data(), d.size() * sizeof(int2), cudaMemcpyHostToDevice) != cudaSuccess)
            return false;
        st->hcpoints = points;
    }
    FloodStep low{};
    for (int c = 0; c < 6; c++) low.noct[c] = step.noct[c];
    low.lowpass = 1;
    const FloodRule L = compact(st->rule, &low);
    const int was = st->low_rs;
    st->low_rs = shelf.take(L);
    shelf.give(was);
    st->low_octaves = L.octaves;
    if (st->low_rs < 0 || L.octaves > LOWT / 2) return false;
    if (cudaMemcpy(st->cstep, &step, sizeof step, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    const int per = std::min(LOWS, LOWT / st->low_octaves);
    for (size_t at = 0; at < jobs.size(); at += st->cap) {
        const size_t n = std::min(size_t(st->cap), jobs.size() - at);
        std::memcpy(st->hjobs, jobs.data() + at, n * sizeof(FloodJob));
        cudaMemcpyAsync(st->jobs, st->hjobs, n * sizeof(FloodJob), cudaMemcpyHostToDevice, st->stream);
        const int threads = low_threads;
        card_on(stage, st->stream);
        k_count<<<unsigned((n + per - 1) / per), threads, 0, st->stream>>>(st->low_rs, st->table, st->jobs, int(n), per,
                                                                           st->scheme, st->cstep, st->cpoints, st->cout);
        card_off();
        cudaMemcpyAsync(st->hcout, st->cout, n * sizeof(int), cudaMemcpyDeviceToHost, st->stream);
        if (cudaStreamSynchronize(st->stream) != cudaSuccess || cudaPeekAtLastError() != cudaSuccess) return false;
        std::memcpy(out.data() + at, st->hcout, n * sizeof(int));
    }
    return true;
}
bool CudaFlood::share(const std::vector<uint64_t> &seeds, const std::vector<SharePlace> &places, int step, int half, bool shift,
                      std::vector<ShareResult> &out) {
    out.resize(places.size());
    if (places.empty()) return true;
    std::vector<ShareBlock> b;
    for (size_t i = 0; i < places.size(); i++)
        if (!b.empty() && b.back().seed == places[i].seed && b.back().count < PLACES) b.back().count++;
        else b.push_back({places[i].seed, int(i), 1});
    if (seeds.size() > st->nseed) {
        st->nseed = seeds.size();
        if (!grow(st->seeds, st->nseed) || !grow(st->dseed, st->nseed)) {
            st->nseed = 0;
            return false;
        }
    }
    if (places.size() > st->nplace) {
        st->nplace = places.size() * 5 / 4;
        if (!grow(st->places, st->nplace) || !grow(st->sres, st->nplace)) {
            st->nplace = 0;
            return false;
        }
    }
    if (b.size() > st->nblk) {
        st->nblk = b.size() * 5 / 4;
        if (!grow(st->blk, st->nblk)) {
            st->nblk = 0;
            return false;
        }
    }
    // (a second look at the same worlds: their octaves are there)
    const bool again = seeds == st->seen;
    if (!again) {
        st->seen = seeds;
        cudaMemcpyAsync(st->dseed, st->seen.data(), seeds.size() * 8, cudaMemcpyHostToDevice, st->stream);
    }
    card_on(CARD_SHARE, st->stream);
    if (!again)
        k_seeds<<<unsigned((seeds.size() * st->octaves + 127) / 128), 128, 128 * 65 * 4, st->stream>>>(
            st->rs, st->dseed, int(seeds.size()), st->scheme, st->seeds);
    cudaMemcpyAsync(st->places, places.data(), places.size() * sizeof(SharePlace), cudaMemcpyHostToDevice, st->stream);
    cudaMemcpyAsync(st->blk, b.data(), b.size() * sizeof(ShareBlock), cudaMemcpyHostToDevice, st->stream);
    const LookOct L = octaves_of(st->rule, shift, look_min);
    auto look = [&](bool measure) {
        const FloodRule &r = st->rule;
        (r.cave.on ? k_share<256, true> : k_share<768, false>)<<<unsigned(b.size()), NS, 0, st->stream>>>(
            L, st->rs, st->table, st->seeds, st->blk, st->places, step, half, shift, st->order, measure, st->alive, st->sres);
    };
    // the first looks: how many of their points each channel leaves in, and from it the order: cheap ones that rule out
    // much first
    if (!st->order) {
        const FloodRule &r = st->rule;
        std::vector<int> use;
        for (int a = 0; a < 5; a++)
            if (r.axis[a].n || r.cave.on) use.push_back(a);
        auto tell = [&] {
            std::vector<int> o = use;
            o.resize(5, -1);
            return cudaMemcpy(st->order, o.data(), 20, cudaMemcpyHostToDevice) == cudaSuccess;
        };
        if (!take(st->order, 5) || !take(st->alive, 5)) return false;
        cudaMemset(st->alive, 0, 40);
        if (!tell()) return false;
        look(true);
        unsigned long long in[5];
        long points = long(places.size()) * (2 * half + 1) * (2 * half + 1);
        if (cudaStreamSynchronize(st->stream) != cudaSuccess ||
            cudaMemcpy(in, st->alive, 40, cudaMemcpyDeviceToHost) != cudaSuccess)
            return false;
        auto worth = [&](int a) { return (1. - double(in[a]) / points) / std::max<int>(1, L.n[r.channel[a]]); };
        std::stable_sort(use.begin(), use.end(), [&](int a, int c) { return worth(a) > worth(c); });
        if (!tell()) return false;
    } else look(false);
    card_off();
    cudaMemcpyAsync(out.data(), st->sres, out.size() * sizeof(ShareResult), cudaMemcpyDeviceToHost, st->stream);
    return cudaStreamSynchronize(st->stream) == cudaSuccess && cudaPeekAtLastError() == cudaSuccess;
}
// the soft area's tables: the cells of (temperature, humidity) with the same cells of the other three channels form a
// group, the eight groups that hold most of the target stay. The rule's slivers (a value right on a threshold has a
// cell of its own) go to the cell before them
constexpr int SOFTA = 128, SOFTE = 48, SOFTC = 96, SOFTW = 96, SOFTG = 8;
static bool soft_rule(const FloodRule &r, const std::vector<uint8_t> &table, int cut, int step, int rad, SoftRule &o, LookOct &L,
                      std::vector<float> *A, std::vector<float> *B) {
    o = SoftRule{};
    L = LookOct{};
    int n[5];
    std::vector<int> cls[5];
    std::vector<double> t[5];
    double fine[5], sd[5];
    for (int a = 0; a < 5; a++) {
        const RuleAxis &X = r.axis[a];
        cls[a] = {0};
        for (int j = 0; j < X.n; j++)
            if (j + 1 >= X.n || X.t[j + 1] - X.t[j] > 3) {
                t[a].push_back(X.t[j] * 1e-4);
                cls[a].push_back(j + 1);
            }
        n[a] = int(cls[a].size());
        const RuleNoise &q = r.noise[r.channel[a]];
        double v = 0, w = 0;
        int k = 0;
        while (k < q.noct && q.log2p[k] >= -cut) k++;
        for (int j = 0; j < q.noct; j++) {
            const double e = 2 * .0728 * q.weight[j] * q.weight[j];
            w += e;
            if (j >= k) v += e;
        }
        fine[a] = std::max(1e-3, std::sqrt(v));
        sd[a] = std::sqrt(w) + 1e-6;
        L.n[r.channel[a]] = uint8_t(k); // (.0728: an octave's variance)
        o.scale[a] = float(1 / (2 * 3.6 * sd[a]));
    }
    // the chance of each cell of axis a at the value v, its spread s
    auto chance = [&](int a, double v, double s) {
        std::vector<double> c(n[a]);
        double was = 0;
        for (int i = 0; i < n[a]; i++) {
            const double f = i < n[a] - 1 ? .5 * std::erfc((v - t[a][i]) / s / std::sqrt(2.)) : 1;
            c[i] = f - was;
            was = f;
        }
        return c;
    };
    const int NT = n[0] * n[1], NR = n[2] * n[3] * n[4];
    std::vector<std::vector<char>> kinds;
    std::vector<std::vector<int>> cells;
    std::vector<double> mass;
    double all = 0;
    std::vector<double> m[5];
    for (int a = 0; a < 5; a++) m[a] = chance(a, 0, sd[a]);
    for (int h = 0; h < NT; h++) {
        std::vector<char> row(NR);
        double w = 0;
        for (int k = 0; k < NR; k++) {
            const int i[5] = {h % n[0], h / n[0], k % n[2], k / n[2] % n[3], k / n[2] / n[3]};
            int key = 0;
            bool dead = false;
            double p = 1;
            for (int a = 0; a < 5; a++) {
                const int q = cls[a][i[a]];
                key += q * r.axis[a].stride;
                dead |= r.axis[a].n && (r.axis[a].dead >> q & 1);
                p *= m[a][i[a]];
            }
            row[k] = !dead && size_t(key) < table.size() && table[key] == 2;
            if (row[k]) w += p;
        }
        if (w <= 0) continue;
        size_t g = 0;
        while (g < kinds.size() && kinds[g] != row) g++;
        if (g == kinds.size()) {
            kinds.push_back(row);
            cells.push_back({});
            mass.push_back(0);
        }
        cells[g].push_back(h);
        mass[g] += w;
        all += w;
    }
    if (kinds.empty()) return false;
    std::vector<int> order(kinds.size());
    for (size_t g = 0; g < order.size(); g++) order[g] = int(g);
    std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return mass[x] > mass[y]; });
    o.groups = std::min<int>(SOFTG, int(order.size()));
    for (int a = 0; a < 2; a++) {
        A[a].assign(size_t(SOFTA) * SOFTA * 4, 0.f);
        B[a].assign(size_t(SOFTE) * SOFTC * SOFTW * 4, 0.f);
    }
    auto grid = [&](int a, int N) {
        std::vector<std::vector<double>> c(N);
        for (int i = 0; i < N; i++) c[i] = chance(a, ((i + .5) / N - .5) / o.scale[a], fine[a]);
        return c;
    };
    const auto pt = grid(0, SOFTA), ph = grid(1, SOFTA), pe = grid(2, SOFTE), pc = grid(3, SOFTC), pw = grid(4, SOFTW);
    for (int g = 0; g < o.groups; g++) {
        const auto &row = kinds[order[g]];
        const auto &own = cells[order[g]];
        o.mass += float(mass[order[g]] / all);
        float *x = A[g / 4].data() + g % 4, *y = B[g / 4].data() + g % 4;
        for (int j = 0; j < SOFTA; j++)
            for (int i = 0; i < SOFTA; i++) {
                double p = 0;
                for (int h : own) p += pt[i][h % n[0]] * ph[j][h / n[0]];
                x[(size_t(j) * SOFTA + i) * 4] = float(p);
            }
        std::vector<double> u(size_t(SOFTE) * n[3] * n[4]), v(size_t(SOFTE) * SOFTC * n[4]); // (a channel at a time)
        for (int w = 0; w < n[4]; w++)
            for (int c = 0; c < n[3]; c++)
                for (int e = 0; e < n[2]; e++)
                    if (row[e + n[2] * (c + n[3] * w)])
                        for (int i = 0; i < SOFTE; i++) u[(size_t(w) * n[3] + c) * SOFTE + i] += pe[i][e];
        for (int w = 0; w < n[4]; w++)
            for (int c = 0; c < n[3]; c++)
                for (int j = 0; j < SOFTC; j++)
                    if (pc[j][c] > 1e-9)
                        for (int i = 0; i < SOFTE; i++)
                            v[(size_t(w) * SOFTC + j) * SOFTE + i] += pc[j][c] * u[(size_t(w) * n[3] + c) * SOFTE + i];
        for (int k = 0; k < SOFTW; k++)
            for (int w = 0; w < n[4]; w++)
                if (pw[k][w] > 1e-9)
                    for (int j = 0; j < SOFTC; j++)
                        for (int i = 0; i < SOFTE; i++)
                            y[((size_t(k) * SOFTC + j) * SOFTE + i) * 4] +=
                                float(pw[k][w] * v[(size_t(w) * SOFTC + j) * SOFTE + i]);
        // a channel is asked for if some cell of the group is the target and its neighbour along the channel is not
        for (int h = 0; h < NT; h++) {
            const bool in = std::find(own.begin(), own.end(), h) != own.end();
            if (!in) continue;
            if (n[0] > 1)
                for (int q = 0; q < n[0]; q++) o.use[0] |= std::find(own.begin(), own.end(), h / n[0] * n[0] + q) == own.end();
            if (n[1] > 1)
                for (int q = 0; q < n[1]; q++) o.use[1] |= std::find(own.begin(), own.end(), q * n[0] + h % n[0]) == own.end();
        }
        for (int k = 0; k < NR; k++)
            if (row[k]) {
                const int i[3] = {k % n[2], k / n[2] % n[3], k / n[2] / n[3]}, st[3] = {1, n[2], n[2] * n[3]};
                for (int a = 0; a < 3; a++)
                    for (int q = 0; q < n[a + 2]; q++) o.use[a + 2] |= !row[k + (q - i[a]) * st[a]];
            }
    }
    for (int a = 0; a < 5; a++)
        if (!o.use[a]) L.n[r.channel[a]] = 0;
    // (rad: every point within its low byte, every second one from there to its high byte)
    const int inner = rad & 255, wide = std::max(inner, rad >> 8);
    for (int i = -wide; i <= wide; i++)
        for (int k = -wide; k <= wide; k++)
            if (const long d = std::lround(std::sqrt(double(i * i + k * k))); d <= inner || (d <= wide && ((i + k) & 1) == 0)) {
                if (o.npt >= 900 || std::abs(i * step) > 32000 || std::abs(k * step) > 32000) return false;
                o.dx[o.npt] = short(i * step);
                o.dz[o.npt++] = short(k * step);
            }
    return true;
}
// The same for a cave target: with the other leaves' distances known, the humidity alone decides, over a threshold
// T(erosion, continentalness, weirdness) if the target's own leaf asks for humidity (lush caves), under it if another's
// does (all else: where the humid leaf would be nearer). The caves that end at a humidity of .7 (dripstone, sulfur,
// ice) leave lush caves what lies above it; ice caves count for as much of the world as is cold enough for them (the
// place's own temperature is not looked at). Ice caves: the temperature alone, under a threshold (no humidity over .7
// asked for: 1 cell in 100). T on a grid twice as fine as the texture, then its mean and spread over the fine octaves
static float host_spline(int index, const float *v) {
    const auto &s = splines[index];
    if (s.n == 0) return s.value;
    const float x = v[s.axis];
    int hi = 0;
    while (hi < s.n && x > s.x[hi]) hi++;
    if (hi == 0 || hi == s.n) {
        const int j = hi == 0 ? 0 : s.n - 1;
        return host_spline(s.child[j], v) + s.slope[j] * (x - s.x[j]);
    }
    const int lo = hi - 1;
    const float w = s.x[hi] - s.x[lo], t = (x - s.x[lo]) / w, a = host_spline(s.child[lo], v), b = host_spline(s.child[hi], v),
                p = s.slope[lo] * w - (b - a), q = -s.slope[hi] * w + (b - a);
    return a + t * (b - a) + t * (1.f - t) * (p + t * (q - p));
}
static bool soft_cave(const FloodRule &r, int cut, int step, int rad, SoftRule &o, LookOct &L, std::vector<float> &B) {
    o = SoftRule{};
    L = LookOct{};
    const CaveRule &C = r.cave;
    double fine[5], sd[5];
    int own = -1, humid = -1, ice = -1;
    for (int l = 0; l < C.n; l++) {
        if (C.leaf[l].target) own = l;
        if (C.leaf[l].lo[1] > -10000) humid = l;
        if (C.leaf[l].hi[0] < 0) ice = l;
    }
    if (own < 0) return false;
    const bool cold = C.leaf[own].hi[0] < 0, up = !cold && humid == own;
    o.sign = up ? 1.f : -1.f;
    o.groups = 1;
    const bool any = cold || humid >= 0;
    o.decides = cold ? 0 : 1;
    for (int a = 0; a < 5; a++) {
        // (slot 1: the channel that decides; ice caves leave the humidity out)
        const int ch = r.channel[a == 1 ? o.decides : a];
        if (cold && a == 0) {
            L.n[r.channel[1]] = 0;
            o.use[0] = 0;
            fine[0] = sd[0] = 1;
            o.scale[0] = 1;
            continue;
        }
        const RuleNoise &q = r.noise[ch];
        double v = 0, w = 0;
        int k = 0;
        while (k < q.noct && q.log2p[k] >= -cut) k++;
        for (int j = 0; j < q.noct; j++) {
            const double e = 2 * .0728 * q.weight[j] * q.weight[j];
            w += e;
            if (j >= k) v += e;
        }
        fine[a] = std::max(1e-3, std::sqrt(v));
        sd[a] = std::sqrt(w) + 1e-6;
        o.use[a] = a >= 2 || (a == 1 && any);
        L.n[ch] = uint8_t(o.use[a] ? k : 0);
        o.scale[a] = a == 1 ? 1.f : float(1 / (2 * 3.6 * sd[a]));
    }
    // (the share of the world cold enough for ice caves)
    const double freeze = up && ice >= 0 ? .5 * std::erfc(-C.leaf[ice].hi[0] * 1e-4 / sd[0] / std::sqrt(2.)) : 0;
    const int NE = 2 * SOFTE, NC = 2 * SOFTC, NW = 2 * SOFTW;
    auto at = [&](int a, double u) { return (u - .5) / o.scale[a]; };
    // (there is a threshold; times it; times its square)
    std::vector<float> f(size_t(NE) * NC * NW * 3), g, h;
    double mass = 0;
    for (int k = 0; k < NW; k++)
        for (int j = 0; j < NC; j++)
            for (int i = 0; i < NE; i++) {
                const float e = float(at(2, (i + .5) / NE)), c = float(at(3, (j + .5) / NC)), w = float(at(4, (k + .5) / NW)),
                            in[4] = {c, e, -(std::fabs(std::fabs(w) - 0.6666667f) - 0.33333334f) * 3.f, w};
                const double d = 1. - (C.qy * 4) / 128. - 83. / 160. + host_spline(0, in) + 0.015,
                             q[6] = {0, 0, c * 1e4, e * 1e4, d * 1e4, w * 1e4};
                auto far = [&](const int *lo, const int *hi) {
                    double s = 0;
                    for (int p = 2; p < 6; p++) {
                        const double x = std::max({0., q[p] - hi[p], lo[p] - q[p]});
                        s += x * x;
                    }
                    return s;
                };
                double rest;
                {
                    int lo[6], hi[6];
                    for (int p = 0; p < 6; p++) lo[p] = C.slo[p], hi[p] = C.shi[p];
                    lo[4] = hi[4] = 0;
                    rest = far(lo, hi);
                    lo[4] = hi[4] = 10000;
                    rest = std::min(rest, far(lo, hi));
                }
                double mine = 0, wet = 1e30, dry = 1e30, frozen = 1e30;
                for (int l = 0; l < C.n; l++) {
                    const double s = far(C.leaf[l].lo, C.leaf[l].hi);
                    if (l == own) mine = s;
                    if (l == humid) wet = s;
                    if (l == own || l == humid) continue;
                    if (up && C.leaf[l].hi[1] < C.leaf[own].lo[1])
                        (l == ice ? frozen : dry) = std::min(l == ice ? frozen : dry, s);
                    else rest = std::min(rest, s);
                }
                double T, Tc = 0;
                bool is;
                const double edge = cold ? C.leaf[own].hi[0] : any ? C.leaf[humid].lo[1] : 0;
                if (cold) {
                    is = rest > mine;
                    T = is ? edge + std::sqrt(rest - mine) : 0;
                } else if (up) {
                    is = rest > mine;
                    T = is ? edge - std::sqrt(rest - mine) : 0;
                    auto over = [&](double s) { return edge + (mine > s ? std::sqrt(mine - s) : -std::sqrt(s - mine)); };
                    T = std::max(T, over(dry));
                    Tc = std::max(T, over(frozen));
                } else {
                    is = rest > mine;
                    T = !is                        ? 0
                        : mine > wet               ? edge - std::sqrt(mine - wet)
                        : C.leaf[own].hi[1] < edge ? edge + std::sqrt(std::min(rest, wet) - mine)
                                                   : 1e4;
                }
                T = std::clamp(T * 1e-4, -1., 1.);
                if (up && T > .95) is = false;
                float *y = &f[((size_t(k) * NC + j) * NE + i) * 3];
                y[0] = is;
                y[1] = is ? float(T) : 0;
                y[2] = is ? float(T * T) : 0;
                if (is && freeze > 0) {
                    Tc = std::clamp(Tc * 1e-4, -1., 1.);
                    y[1] = float((1 - freeze) * T + freeze * Tc);
                    y[2] = float((1 - freeze) * T * T + freeze * Tc * Tc);
                }
            }
    // over the fine octaves, a channel at a time: from n[a] cells to half as many
    auto blur = [&](int a, int N, size_t inner, size_t outer, const std::vector<float> &x, std::vector<float> &y) {
        const int M = N / 2;
        std::vector<std::vector<float>> K(M, std::vector<float>(N));
        std::vector<std::pair<int, int>> span(M);
        for (int i = 0; i < M; i++) {
            double all = 0;
            const double s = std::max(fine[a] * o.scale[a], .35 / N), u = (i + .5) / M;
            int lo = N, hi = 0;
            for (int j = 0; j < N; j++) {
                const double z = ((j + .5) / N - u) / s, p = std::abs(z) < 4 ? std::exp(-.5 * z * z) : 0;
                K[i][j] = float(p);
                all += p;
                if (p > 0) {
                    lo = std::min(lo, j);
                    hi = j;
                }
            }
            for (float &p : K[i]) p = float(p / all);
            span[i] = {lo, hi};
        }
        y.assign(inner * M * outer, 0.f);
        for (size_t q = 0; q < outer; q++)
            for (int i = 0; i < M; i++) {
                float *to = &y[(q * M + i) * inner];
                for (int j = span[i].first; j <= span[i].second; j++) {
                    const float p = K[i][j], *from = &x[(q * N + j) * inner];
                    for (size_t z = 0; z < inner; z++) to[z] += p * from[z];
                }
            }
    };
    blur(2, NE, 3, size_t(NC) * NW, f, g);
    blur(3, NC, size_t(3) * SOFTE, NW, g, h);
    blur(4, NW, size_t(3) * SOFTE * SOFTC, 1, h, g);
    B.assign(size_t(SOFTE) * SOFTC * SOFTW * 4, 0.f);
    double last = .5;
    for (size_t i = 0; i < size_t(SOFTE) * SOFTC * SOFTW; i++) {
        const double p = g[3 * i], m = p > 1e-4 ? g[3 * i + 1] / p : last,
                     v = p > 1e-4 ? std::max(0., g[3 * i + 2] / p - m * m) : 0;
        last = m;
        B[4 * i] = float(m);
        B[4 * i + 1] = float(1 / std::sqrt(v + fine[1] * fine[1]));
        B[4 * i + 2] = float(p > 1e-4 ? p : 0);
        mass += p;
    }
    o.mass = float(mass / (double(SOFTE) * SOFTC * SOFTW));
    const int inner = rad & 255, wide = std::max(inner, rad >> 8); // (as in soft_rule)
    for (int i = -wide; i <= wide; i++)
        for (int k = -wide; k <= wide; k++)
            if (const long d = std::lround(std::sqrt(double(i * i + k * k))); d <= inner || (d <= wide && ((i + k) & 1) == 0)) {
                if (o.npt >= 900 || std::abs(i * step) > 32000 || std::abs(k * step) > 32000) return false;
                o.dx[o.npt] = short(i * step);
                o.dz[o.npt++] = short(k * step);
            }
    return true;
}
static bool texture_of(const std::vector<float> &v, int w, int h, int d, cudaArray_t &array,
                       cudaTextureObject_t &tex) { // (d 0: two dimensions)
    const cudaChannelFormatDesc f = cudaCreateChannelDesc<float4>();
    cudaExtent e{size_t(w), size_t(h), size_t(d)};
    if (cudaMalloc3DArray(&array, &f, e) != cudaSuccess) return false;
    cudaMemcpy3DParms c{};
    c.srcPtr = make_cudaPitchedPtr(const_cast<float *>(v.data()), size_t(w) * 16, size_t(w), size_t(h));
    c.dstArray = array;
    c.extent = cudaExtent{size_t(w), size_t(h), size_t(std::max(1, d))};
    c.kind = cudaMemcpyHostToDevice;
    if (cudaMemcpy3D(&c) != cudaSuccess) return false;
    cudaResourceDesc r{};
    r.resType = cudaResourceTypeArray;
    r.res.array.array = array;
    cudaTextureDesc t{};
    for (int i = 0; i < 3; i++) t.addressMode[i] = cudaAddressModeClamp;
    t.filterMode = cudaFilterModeLinear;
    t.readMode = cudaReadModeElementType;
    t.normalizedCoords = 1;
    return cudaCreateTextureObject(&tex, &r, &t, nullptr) == cudaSuccess;
}
static bool soft_ready(CudaFloodState *st, int cut, int step, int rad, int slot) { // the tables of this setting
    if (!st->soft[slot]) {
        SoftRule r;
        LookOct &L = st->soft_oct[slot];
        std::vector<float> A[2], B[2];
        cudaArray_t *arrays = st->soft_arrays + 4 * slot;
        const bool cave = st->rule.cave.on;
        if (cave) {
            for (auto &x : A) x.assign(size_t(SOFTA) * SOFTA * 4, 0.f);
            B[1].assign(size_t(SOFTE) * SOFTC * SOFTW * 4, 0.f);
        }
        if (cave ? !soft_cave(st->rule, cut, step, rad, r, L, B[0])
                 : !soft_rule(st->rule, st->host_table, cut, step, rad, r, L, A, B)) {
            fprintf(stderr, "soft: no target cell on the surface, or too many points\n");
            return false;
        }
        for (int g = 0; g < 2; g++)
            if (!texture_of(A[g], SOFTA, SOFTA, 0, arrays[g], r.A[g]) ||
                !texture_of(B[g], SOFTE, SOFTC, SOFTW, arrays[2 + g], r.B[g])) {
                fprintf(stderr, "soft: no room on the card\n");
                return false;
            }
        st->soft_tex.insert(st->soft_tex.end(), {r.A[0], r.A[1], r.B[0], r.B[1]});
        if (!take(st->soft[slot], 1) || cudaMemcpy(st->soft[slot], &r, sizeof r, cudaMemcpyHostToDevice) != cudaSuccess)
            return false;
        st->soft_n[slot] = r.npt;
        const FloodRule own = compact(st->rule, nullptr);
        for (int c = 0; c < 6; c++)
            for (int j = 0; j < 2 * own.noise[c].noct; j++)
                if (j % own.noise[c].noct < L.n[c]) L.use[L.nuse++] = uint8_t(own.noise[c].base + j);
        fprintf(stderr, "soft: %d groups with %.3f of the target, %d points, %d octaves\n", r.groups, r.mass, r.npt, int(L.nuse));
    }
    return true;
}
void CudaFlood::registers() { // (tools/bench/softbench.cpp)
    auto tell = [](const char *n, auto *f) {
        cudaFuncAttributes a;
        if (cudaFuncGetAttributes(&a, f) == cudaSuccess)
            printf("  %s: %d registers, %zu bytes shared, %zu local, at most %d threads\n", n, a.numRegs, a.sharedSizeBytes,
                   a.localSizeBytes, a.maxThreadsPerBlock);
    };
    tell("k_soft", k_soft<SharePlace, 28, 225>);
    tell("k_soft, all", k_soft<SharePlace, MAXO, 900>);
    tell("k_share", k_share<768, false>);
    tell("k_flood 12", k_flood<12, 32, 16>);
    tell("k_flood 24", k_flood<24, 64, 16>);
    tell("k_flood 32", k_flood<32, 128, 40>);
    tell("k_flood", k_flood<MAXO, 128, 44>);
    tell("k_low", k_low);
}
bool CudaFlood::soft_best(const std::vector<uint64_t> &seeds, CudaSite *sites, size_t stride, const std::vector<unsigned> &n,
                          int cut, int step, int rad, int keep, std::vector<std::vector<CudaSite>> &out, int slot, float shift) {
    const size_t m = seeds.size();
    out.assign(m, {});
    if (!m) return true;
    if (!soft_ready(st, cut, step, rad, slot)) return false;
    std::vector<ShareBlock> b;
    for (size_t i = 0; i < m; i++)
        for (unsigned at = 0; at < n[i]; at += PLACES)
            b.push_back({int(i), int(i * stride + at), int(std::min<unsigned>(PLACES, n[i] - at))});
    if (b.empty()) return true;
    const size_t cap = size_t(keep) + size_t(keep) / 4;
    if (m > st->nseed) {
        st->nseed = m;
        st->seen.clear();
        if (!grow(st->seeds, st->nseed) || !grow(st->dseed, st->nseed)) {
            st->nseed = 0;
            return false;
        }
    }
    if (m * stride > st->nsoft) {
        st->nsoft = m * stride;
        if (!grow(st->softs, st->nsoft)) {
            st->nsoft = 0;
            return false;
        }
    }
    if (b.size() > st->nblk) {
        st->nblk = b.size() * 5 / 4;
        if (!grow(st->blk, st->nblk)) {
            st->nblk = 0;
            return false;
        }
    }
    if (m * cap > st->nbest) {
        st->nbest = m * cap;
        if (!grow(st->best, st->nbest)) {
            st->nbest = 0;
            return false;
        }
    }
    if (m > st->ncount) {
        st->ncount = m;
        if (!grow(st->count, 2 * m)) {
            st->ncount = 0;
            return false;
        }
    }
    const bool again = seeds == st->seen;
    if (!again) {
        st->seen = seeds;
        cudaMemcpyAsync(st->dseed, st->seen.data(), m * 8, cudaMemcpyHostToDevice, st->stream);
    }
    cudaMemcpyAsync(st->blk, b.data(), b.size() * sizeof(ShareBlock), cudaMemcpyHostToDevice, st->stream);
    cudaMemcpyAsync(st->count, n.data(), m * sizeof(unsigned), cudaMemcpyHostToDevice, st->stream);
    card_on(CARD_SHARE, st->stream);
    if (!again)
        k_seeds<<<unsigned((m * st->octaves + 127) / 128), 128, 128 * 65 * 4, st->stream>>>(st->rs, st->dseed, int(m), st->scheme,
                                                                                            st->seeds);
    const bool small = st->soft_oct[slot].nuse <= 28 && st->soft_n[slot] <= 225;
    (st->rule.cave.on ? shift > 0 ? small ? k_soft<CudaSite, 28, 225, true, true> : k_soft<CudaSite, MAXO, 900, true, true>
                        : small ? k_soft<CudaSite, 28, 225, false, true>
                                  : k_soft<CudaSite, MAXO, 900, false, true>
     : shift > 0 ? small ? k_soft<CudaSite, 28, 225, true> : k_soft<CudaSite, MAXO, 900, true>
     : small ? k_soft<CudaSite, 28, 225>
                      : k_soft<CudaSite, MAXO, 900>)<<<unsigned(b.size()), NS, 0, st->stream>>>(
        st->soft_oct[slot], st->rs, st->seeds, st->blk, sites, st->soft[slot], st->softs, shift);
    k_softbest<<<unsigned(m), 256, 0, st->stream>>>(st->softs, sites, stride, st->count, unsigned(keep), unsigned(cap), st->best,
                                                    st->count + st->ncount);
    card_off();
    std::vector<unsigned> k(m);
    cudaMemcpyAsync(k.data(), st->count + st->ncount, m * sizeof(unsigned), cudaMemcpyDeviceToHost, st->stream);
    if (cudaStreamSynchronize(st->stream) != cudaSuccess) return false;
    for (size_t i = 0; i < m; i++)
        if (k[i]) {
            out[i].resize(k[i]);
            cudaMemcpyAsync(out[i].data(), st->best + i * cap, size_t(k[i]) * sizeof(CudaSite), cudaMemcpyDeviceToHost,
                            st->stream);
        }
    return cudaStreamSynchronize(st->stream) == cudaSuccess && cudaPeekAtLastError() == cudaSuccess;
}
bool CudaFlood::soft(const std::vector<uint64_t> &seeds, const std::vector<SharePlace> &places, int cut, int step, int rad,
                     std::vector<int> &out, int slot) {
    out.resize(places.size());
    if (places.empty()) return true;
    if (!soft_ready(st, cut, step, rad, slot)) return false;
    std::vector<ShareBlock> b;
    for (size_t i = 0; i < places.size(); i++)
        if (!b.empty() && b.back().seed == places[i].seed && b.back().count < PLACES) b.back().count++;
        else b.push_back({places[i].seed, int(i), 1});
    if (seeds.size() > st->nseed) {
        st->nseed = seeds.size();
        st->seen.clear();
        if (!grow(st->seeds, st->nseed) || !grow(st->dseed, st->nseed)) {
            st->nseed = 0;
            return false;
        }
    }
    if (places.size() > st->nplace) {
        st->nplace = places.size() * 5 / 4;
        if (!grow(st->places, st->nplace) || !grow(st->sres, st->nplace)) {
            st->nplace = 0;
            return false;
        }
    }
    if (places.size() > st->nsoft) {
        st->nsoft = places.size() * 5 / 4;
        if (!grow(st->softs, st->nsoft)) {
            st->nsoft = 0;
            return false;
        }
    }
    if (b.size() > st->nblk) {
        st->nblk = b.size() * 5 / 4;
        if (!grow(st->blk, st->nblk)) {
            st->nblk = 0;
            return false;
        }
    }
    const bool again = seeds == st->seen;
    if (!again) {
        st->seen = seeds;
        cudaMemcpyAsync(st->dseed, st->seen.data(), seeds.size() * 8, cudaMemcpyHostToDevice, st->stream);
    }
    card_on(CARD_SHARE, st->stream);
    if (!again)
        k_seeds<<<unsigned((seeds.size() * st->octaves + 127) / 128), 128, 128 * 65 * 4, st->stream>>>(
            st->rs, st->dseed, int(seeds.size()), st->scheme, st->seeds);
    cudaMemcpyAsync(st->places, places.data(), places.size() * sizeof(SharePlace), cudaMemcpyHostToDevice, st->stream);
    cudaMemcpyAsync(st->blk, b.data(), b.size() * sizeof(ShareBlock), cudaMemcpyHostToDevice, st->stream);
    const bool small = st->soft_oct[slot].nuse <= 28 && st->soft_n[slot] <= 225;
    (st->rule.cave.on ? small ? k_soft<SharePlace, 28, 225, false, true> : k_soft<SharePlace, MAXO, 900, false, true>
     : small ? k_soft<SharePlace, 28, 225>
     : st->soft_oct[slot].nuse <= 16 ? k_soft<SharePlace, 16, 900>
                                     : k_soft<SharePlace, MAXO, 900>)<<<unsigned(b.size()), NS, 0, st->stream>>>(
        st->soft_oct[slot], st->rs, st->seeds, st->blk, st->places, st->soft[slot], st->softs, 0.f);
    card_off();
    cudaMemcpyAsync(out.data(), st->softs, out.size() * 4, cudaMemcpyDeviceToHost, st->stream);
    return cudaStreamSynchronize(st->stream) == cudaSuccess && cudaPeekAtLastError() == cudaSuccess;
}
bool CudaFlood::spread(const std::vector<uint64_t> &seeds, const std::vector<SharePlace> &places, int step, int mul, int least,
                       float wscale, std::vector<SpreadResult> &out) {
    out.resize(places.size());
    if (places.empty()) return true;
    // (the worlds' octaves and the channels' order are the looks')
    if (!st->order || seeds != st->seen) {
        const std::vector<SharePlace> some(places.begin(),
                                           places.begin() + std::min<size_t>(places.size(), st->order ? 1 : 2048));
        std::vector<ShareResult> r;
        if (!share(seeds, some, step, 1, false, r)) return false;
    }
    std::vector<ShareBlock> b;
    for (size_t i = 0; i < places.size(); i++)
        if (!b.empty() && b.back().seed == places[i].seed && b.back().count < SPREADS) b.back().count++;
        else b.push_back({places[i].seed, int(i), 1});
    if (places.size() > st->nplace) {
        st->nplace = places.size() * 5 / 4;
        if (!grow(st->places, st->nplace) || !grow(st->sres, st->nplace)) {
            st->nplace = 0;
            return false;
        }
    }
    if (places.size() > st->nspread) {
        st->nspread = places.size() * 5 / 4;
        if (!grow(st->spr, st->nspread)) {
            st->nspread = 0;
            return false;
        }
    }
    if (b.size() > st->nblk) {
        st->nblk = b.size() * 5 / 4;
        if (!grow(st->blk, st->nblk)) {
            st->nblk = 0;
            return false;
        }
    }
    card_on(CARD_SHARE, st->stream);
    cudaMemcpyAsync(st->places, places.data(), places.size() * sizeof(SharePlace), cudaMemcpyHostToDevice, st->stream);
    cudaMemcpyAsync(st->blk, b.data(), b.size() * sizeof(ShareBlock), cudaMemcpyHostToDevice, st->stream);
    const LookOct L = octaves_of(st->rule, false, look_min);
    (st->rule.cave.on ? k_spread<256, true> : k_spread<512, false>)<<<unsigned(b.size()), NS, 0, st->stream>>>(
        L, st->rs, st->table, st->seeds, st->blk, st->places, step, mul, least, wscale, st->order, st->spr);
    card_off();
    cudaMemcpyAsync(out.data(), st->spr, out.size() * sizeof(SpreadResult), cudaMemcpyDeviceToHost, st->stream);
    return cudaStreamSynchronize(st->stream) == cudaSuccess && cudaPeekAtLastError() == cudaSuccess;
}
bool CudaFlood::float_error(const std::vector<FloodJob> &places, std::vector<float> &worst) {
    FloodJob *j = nullptr;
    float *d = nullptr;
    worst.resize(places.size());
    if (!take(j, places.size()) || !take(d, places.size())) return false;
    cudaMemcpy(j, places.data(), places.size() * sizeof(FloodJob), cudaMemcpyHostToDevice);
    k_error<<<unsigned(places.size()), 64>>>(st->rs, j, st->scheme, d);
    const bool ok = cudaMemcpy(worst.data(), d, places.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
    cudaFree(j);
    cudaFree(d);
    return ok && cudaGetLastError() == cudaSuccess;
}
CudaFlood::~CudaFlood() {
    if (!st) return;
    if (st->lender) st->S = Slots{}; // (the lender's)
    shelf.give(st->rs);
    shelf.give(st->low_rs);
    shelf.give(st->cont_rs[0]);
    shelf.give(st->cont_rs[1]);
    for (void *q : {(void *)st->C.lock, (void *)st->C.masks, (void *)st->C.seen, (void *)st->C.ring, (void *)st->C.cnt,
                    (void *)st->cseeds, (void *)st->cworlds, (void *)st->cplaces, (void *)st->cmore})
        if (q) cudaFree(q);
    for (void *q : {(void *)st->F.f, (void *)st->F.dir, (void *)st->F.tiles, (void *)st->F.ring, (void *)st->F.ctl})
        if (q) cudaFree(q);
    for (void *p : {(void *)st->table,   (void *)st->jobs,    (void *)st->res,    (void *)st->steps,   (void *)st->S.lock,
                    (void *)st->S.bits,  (void *)st->S.queue, (void *)st->probe,  (void *)st->seeds,   (void *)st->dseed,
                    (void *)st->best,    (void *)st->count,   (void *)st->places, (void *)st->sres,    (void *)st->blk,
                    (void *)st->order,   (void *)st->alive,   (void *)st->spr,    (void *)st->soft[0], (void *)st->soft[1],
                    (void *)st->soft[2], (void *)st->soft[3], (void *)st->softs,  (void *)st->cstep,   (void *)st->cpoints,
                    (void *)st->cout})
        if (p) cudaFree(p);
    for (auto t : st->soft_tex) cudaDestroyTextureObject(t);
    for (auto a : st->soft_arrays)
        if (a) cudaFreeArray(a);
    if (st->hcout) cudaFreeHost(st->hcout);
    if (st->hjobs) cudaFreeHost(st->hjobs);
    if (st->hres) cudaFreeHost(st->hres);
    if (st->stream) cudaStreamDestroy(st->stream);
    delete st;
}
}
#ifdef OCT_SYNTH
namespace octavian {
void synth_card_flood(const GSynthTab &t) { synth_set(t); }
}
#endif
