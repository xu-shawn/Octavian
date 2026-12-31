// core/gpu/cudaseq.cu: see cudaseq.h. One thread a world and step; the survivors of a step are packed for the next one.
#include "cudaseq.h"
#include "cardbusy.h"
#include "fastperm.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>

namespace octavian {
constexpr int MAXSTEP = 40;
struct CudaSeqState {
    cudaStream_t stream = nullptr;
    CudaSeqStep *steps = nullptr;
    float *level = nullptr;
    int nsteps = 0, scheme = 0;
    uint32_t cap = 0;
    uint64_t *idx[2] = {};
    float *acc[2] = {};
    uint32_t *count = nullptr, *hcount = nullptr;
    uint64_t *hidx = nullptr;
    float *hacc = nullptr;
    std::vector<CudaSeqWorth> w;
    CudaSeqStep *wsteps = nullptr;
    std::vector<float *> shape;
    uint64_t *widx = nullptr;
    float *wval = nullptr;
    struct SeqOct *oct = nullptr;
    CudaSeqStep *jsteps = nullptr;
    struct JointOct *jpar = nullptr;
    struct SeqOct *joct = nullptr;
    float4 *jout = nullptr;
    int jn[4] = {}, jfine[4] = {}, jwide[4] = {}, jtaps[4] = {}, jside = 1, jevery = 1;
    float jbars = 2;
    CudaSeqStep *gsteps = nullptr;
    struct CostPar *gpar = nullptr;
    struct SeqOct *goct = nullptr;
    uint32_t *gcells = nullptr;
    int gn = 0, gtaps = 0;
};
// an octave: its permutation, the fractions of its offsets, its half variance, the whole part of the y offset, the
// whole offsets along x and z
struct SeqOct {
    uint32_t p[64];
    float x, y, z, q;
    int iy;
    double fx, fz;
    uint8_t ix, iz;
};
// an octave of the joint worth: its tilt, blur shapes, and rel: 2^rel of its lattice cells lie on one of the lead's
struct JointOct {
    float k;
    int taps, reach, per, np, rel;
    const float *p0, *p1;
};
constexpr int GOCT = 10, GVIEW = 5, GLIST = 2048, GKEEP = 512, GTAPS = 12;
struct CostOct {
    float k;
    int taps, reach, per, np, shift, view;
    const float *p0, *p1;
};
struct CostPar {
    int nq, nv;
    float bar1, bar2;
    CostOct o[GOCT];
    CudaCostView v[GVIEW];
};
struct PairPar {
    float k;
    int taps, reach, per, np, shift;
    const float *p0, *p1;
}; // an octave of a stack for the pairs
namespace {
__device__ __forceinline__ uint64_t mixs(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
__device__ __forceinline__ FastRng root(int scheme, uint64_t k, const CudaSeqStep &S) { // the octave's generator
    constexpr uint64_t G = 0x9e3779b97f4a7c15ULL, X = 0x6a09e667f3bcc909ULL;
    const uint64_t s = scheme == 0 ? k * G : (scheme == 1 ? mixs(k) : k) ^ X;
    FastRng w(mixs(s), mixs(s + G));
    const uint64_t lo = w.next(), hi = w.next();
    FastRng r(lo ^ S.na, hi ^ S.nb);
    if (S.side) {
        r.step();
        r.step();
    }
    const uint64_t a = r.next(), b = r.next();
    return FastRng(a ^ S.slo, b ^ S.shi);
}
// the low four bits of a permutation's entries as bit planes: h[k] holds bit k, entry i at bit i % 32 of word i / 32
struct Planes {
    uint32_t h[4][8];
};
// four words of nibbles, entry 4 e + w in nibble e of word w: a 4 x 4 transposition in every nibble place gives the
// planes in the entries' order
__device__ __forceinline__ void planes_of(const uint32_t *n, Planes &P, int q) {
    uint32_t a = n[0], b = n[1], c = n[2], d = n[3], t;
    t = ((a >> 2) ^ c) & 0x33333333u;
    c ^= t;
    a ^= t << 2;
    t = ((b >> 2) ^ d) & 0x33333333u;
    d ^= t;
    b ^= t << 2;
    t = ((a >> 1) ^ b) & 0x55555555u;
    b ^= t;
    a ^= t << 1;
    t = ((c >> 1) ^ d) & 0x55555555u;
    d ^= t;
    c ^= t << 1;
    P.h[0][q] = a;
    P.h[1][q] = b;
    P.h[2][q] = c;
    P.h[3][q] = d;
}
template <class Entry> __device__ __forceinline__ void planes_from(Entry p, Planes &P) { // from a finished permutation
    for (int q = 0; q < 8; q++) {
        uint32_t n[4] = {};
        for (int i = 0; i < 32; i++) n[i & 3] = __funnelshift_rc(n[i & 3], p(32 * q + i), 4);
        planes_of(n, P, q);
    }
}
// the planes of the octave whose generator (after its three offsets) is r: the shuffle of col_perm (fastperm.cuh),
// whose entry i is final after step i, so it goes straight into the planes and is never written back
__device__ __forceinline__ void shuffled_planes(FastRng r, uint32_t col, Planes &P) {
#ifdef OCT_SYNTH
    if (r.syn) {
        const GSynthOct *o = r.syn;
        planes_from([&](int i) { return uint32_t(o->p[i]); }, P);
        return;
    }
#endif
    const FastRng r0 = r;
#pragma unroll 8
    for (uint32_t i = 0; i < 256; i++) col_sm[128 * i + col] = uint8_t(i);
    uint32_t n = 256, odd = 0xffffffffu, base = col;
    for (int w = 0; w < 8; w++, base += 128 * 32) {
        uint32_t nib[4] = {};
#pragma unroll
        for (uint32_t q = 0; q < 32; q++, n--) {
            const uint32_t x = r.low(), t = mul16(x, n), u = mad16(x >> 16, n, t >> 16), at = mad16(u >> 16, 128, base);
            const uint32_t f = (u & 0xffff) | ((t & 0xffff) >> 8);
            odd = f < odd ? f : odd;
            const uint8_t a = col_sm[base + 128 * q];
            const uint32_t v = col_sm[at + 128 * q];
            col_sm[at + 128 * q] = a;
            nib[q & 3] = __funnelshift_rc(nib[q & 3], v, 4);
        }
        planes_of(nib, P, w);
    }
    if (odd == 0) {
        slow_col_perm(r0, col);
        planes_from([&](int i) { return uint32_t(col_sm[128 * i + col]); }, P);
    }
}
__device__ __forceinline__ float planes_value(const CudaSeqStep &S, const Planes &P, float fy);
// the step's value; fy < 0: the octave's own fraction
__device__ __forceinline__ float value(FastRng o, const CudaSeqStep &S, uint32_t col, float fy) {
    o.step();
    const uint64_t y = o.next() >> 11;
    o.step();
    if (fy < 0) fy = float(uint32_t((y & ((1ULL << 45) - 1)) >> 13)) * 0x1p-32f;
    Planes P;
    shuffled_planes(o, col, P);
    return planes_value(S, P, fy);
}
__device__ __forceinline__ float planes_value(const CudaSeqStep &S, const Planes &P, float fy) {
    // the signs and the nonzero places of the three gradient components
    uint32_t Mx[8], Sx[8], My[8], Sy[8], Mz[8], Sz[8];
#pragma unroll
    for (int q = 0; q < 8; q++) {
        const uint32_t h0 = P.h[0][q], h1 = P.h[1][q], h2 = P.h[2][q], h3 = P.h[3][q];
        Mx[q] = ~h3 | (h2 & ~h0);
        Sx[q] = (~h3 & h0) | (h3 & h1);
        My[q] = h3 | ~h2;
        Sy[q] = (h3 & h0) | (~h3 & h1);
        Mz[q] = (h2 ^ h3) | (h2 & h3 & h0);
        Sz[q] = h1;
    }
    int cxx[16], cyy[16], czz[16], cx[16]; // (lag 0 is the same for every permutation)
    for (int d = 1; d < S.lags; d++) {
        int xx = 0, yy = 0, zz = 0, zy = 0, yz = 0;
#pragma unroll
        for (int q = 0; q < 8; q++) {
            const int n = (q + 1) & 7;
#define ROT(A) __funnelshift_rc(A[q], A[n], d)
            const uint32_t mx = ROT(Mx), sx = ROT(Sx), my = ROT(My), sy = ROT(Sy), mz = ROT(Mz), sz = ROT(Sz);
            uint32_t m;
            m = Mx[q] & mx;
            xx += __popc(m) - 2 * __popc(m & (Sx[q] ^ sx));
            m = My[q] & my;
            yy += __popc(m) - 2 * __popc(m & (Sy[q] ^ sy));
            m = Mz[q] & mz;
            zz += __popc(m) - 2 * __popc(m & (Sz[q] ^ sz));
            m = Mz[q] & my;
            zy += __popc(m) - 2 * __popc(m & (Sz[q] ^ sy));
            m = My[q] & mz;
            yz += __popc(m) - 2 * __popc(m & (Sy[q] ^ sz));
#undef ROT
        }
        cxx[d] = 2 * xx;
        cyy[d] = 2 * yy;
        czz[d] = 2 * zz;
        cx[d] = 2 * (yz - zy);
    }
    const float t = fp_fade(fy), w0 = (1.f - t) * (1.f - t), w1 = t * t, d0 = fy, d1 = fy - 1.f;
    float sum = 0;
    for (int f = 0; f < S.forms; f++) {
        const CudaSeqForm &F = S.f[f];
        float a = 160.f * F.i00[0], b = 160.f * F.i11[0], c = 192.f * F.i00[0], e = 0;
        for (int d = 1; d < F.lags; d++) {
            a += F.i00[d] * float(cxx[d]);
            b += F.i11[d] * float(czz[d]);
            c += F.i00[d] * float(cyy[d]);
            e += F.i01[d] * float(cx[d]);
        }
        sum += F.k2 * (w0 * (F.i11[0] * a + F.i00[0] * (b + d0 * (d0 * c + e))) +
                       w1 * (F.i11[0] * a + F.i00[0] * (b + d1 * (d1 * c + e))));
    }
    return sum;
}
__global__ void step_kernel(const CudaSeqStep *steps, int s, int scheme, float level, const uint64_t *idx, const float *acc,
                            const uint32_t *count, uint32_t fixed, uint64_t *oidx, float *oacc, uint32_t *ocount) {
    const uint32_t n = count ? *count : fixed, t = threadIdx.x, col = col_of(t).col;
    const CudaSeqStep &S = steps[s];
    for (uint32_t i = blockIdx.x * blockDim.x + t; i < n; i += gridDim.x * blockDim.x) {
        const uint64_t k = idx[i];
        const float v = (acc ? acc[i] : 0.f) + value(root(scheme, k, S), S, col, -1.f);
        if (v >= level) {
            const uint32_t at = atomicAdd(ocount, 1u);
            oidx[at] = k;
            oacc[at] = v;
        }
    }
}
__global__ void sample_kernel(const CudaSeqStep *steps, int nsteps, int scheme, uint64_t base, uint32_t n, const float *fy,
                              float *out) {
    const uint32_t t = threadIdx.x, col = col_of(t).col;
    for (uint32_t i = blockIdx.x * blockDim.x + t; i < n; i += gridDim.x * blockDim.x) {
        float v = 0;
        for (int s = 0; s < nsteps; s++) {
            v += value(root(scheme, base + i, steps[s]), steps[s], col, fy[size_t(s) * n + i]);
            out[size_t(s) * n + i] = v;
        }
    }
}
__global__ void total_kernel(const CudaSeqStep *steps, int nsteps, int scheme, const uint64_t *idx, uint32_t n, float *out) {
    const uint32_t t = threadIdx.x, col = col_of(t).col;
    for (uint32_t i = blockIdx.x * blockDim.x + t; i < n; i += gridDim.x * blockDim.x) {
        float v = 0;
        for (int s = 0; s < nsteps; s++) v += value(root(scheme, idx[i], steps[s]), steps[s], col, -1.f);
        out[i] = v;
    }
}
// ---- one octave's exact worth. The blurred octave at lattice cell X, row z is the sum over the columns c around X of
// p1(X - c) A_c(z) + p0(X - c) B_c(z), and A_c(z) is the sum over the two y layers e of the SAME sequence a_e, read
// from z + perm[perm[c] + y + e] on. So a block makes a_e and b_e (256 numbers each), then its 256 threads walk along
// the columns, each at its own row: two reads a column, and the taps are added in registers.
struct WorthPar {
    float k;
    int reach, per, np;
    const float *p0, *p1;
};
__global__ void oct_kernel(const CudaSeqStep *steps, int s, int scheme, const uint64_t *idx, uint32_t n, SeqOct *out) {
    extern __shared__ uint32_t sh[];
    const uint32_t t = threadIdx.x;
    uint32_t *w = sh + 64 * t;
    const uint32_t turn = (4 * t) & 255;
    const CudaSeqStep &S = steps[s];
    for (uint32_t i = blockIdx.x * blockDim.x + t; i < n; i += gridDim.x * blockDim.x) {
        FastRng o = root(scheme, idx[i], S);
        const uint64_t x = o.next() >> 11, y = o.next() >> 11, z = o.next() >> 11;
        turned_perm(o, w, turn);
        auto frac = [](uint64_t m) { return float(uint32_t((m & ((1ULL << 45) - 1)) >> 13)) * 0x1p-32f; };
        SeqOct &q = out[i];
        q.x = frac(x);
        q.y = frac(y);
        q.z = frac(z);
        q.iy = int(y >> 45);
        q.fx = double(x) * 0x1p-45;
        q.fz = double(z) * 0x1p-45;
        q.ix = uint8_t(x >> 45);
        q.iz = uint8_t(z >> 45);
        for (int j = 0; j < 64; j++) q.p[j] = w[(j + (turn >> 2)) & 63];
        const uint8_t *b = reinterpret_cast<const uint8_t *>(w);
        Planes P;
        planes_from([&](int e) { return uint32_t(b[(e + turn) & 255]); }, P);
        q.q = planes_value(S, P, q.y);
    }
}
// EVERY: only every second or fourth row, and point of a row: a first look at an octave (its number is off where one
// narrow peak carries the sum)
// 256 threads a block, a world a block (and every gridDim-th after it)
template <int TAPS, int EVERY> __global__ void worth_kernel(WorthPar W, const SeqOct *oct, uint32_t n, float *out) {
    // (a thread: one of EVERY parts of a row)
    __shared__ uint8_t p[256];
    __shared__ float2 ab[2][512];
    __shared__ uint32_t col[256];
    __shared__ float u0[TAPS], u1[TAPS], x0[TAPS + EVERY], x1[TAPS + EVERY], part[8];
    const int t = threadIdx.x;
    constexpr int R = TAPS / 2, N = (TAPS + EVERY - 1) / EVERY, PAD = N * EVERY - TAPS, SIDE = 256 / EVERY;
    // where row z's numbers lie: a warp's rows are EVERY apart, so they lie side by side (EVERY float2 apart they would
    // fall on a few of the 32 banks)
    auto place = [](int z) { return (z & (EVERY - 1)) * (512 / EVERY) + z / EVERY; };
    for (uint32_t i = blockIdx.x; i < n; i += gridDim.x) {
        const SeqOct &O = oct[i];
        if (t < 64) reinterpret_cast<uint32_t *>(p)[t] = O.p[t];
        const float fx = O.x, fy = O.y, fz = O.z;
        const int iy = O.iy;
        auto shape = [&](float u, float &a, float &b) {
            const float f = (u + W.reach) * W.per;
            const int j = min(max(int(f), 0), W.np - 2);
            const float q = f - j;
            a = W.p0[j] + q * (W.p0[j + 1] - W.p0[j]);
            b = W.p1[j] + q * (W.p1[j + 1] - W.p1[j]);
        };
        // (once a block: the shapes lie in the card's memory)
        if (t < TAPS) {
            shape(fz - (t - R + 1), u0[t], u1[t]);
            shape(fx - (t - R + 1), x0[PAD + t], x1[PAD + t]);
        }
        if (t < PAD) x0[t] = x1[t] = 0;
        __syncthreads();
        { // the sequences at row t (the taps start at its cell - R + 1), the columns' shifts
            float A = 0, B = 0, C = 0;
            // (the gradients of fp_grad, a component at a time)
            for (int m = 0; m < TAPS; m++) {
                const int h = p[(t + m) & 255] & 15;
                const float s = h & 1 ? -1.f : 1.f, r = h & 2 ? -1.f : 1.f;
                const float X = h < 8     ? s
                                : h == 12 ? 1.f
                                : h == 14 ? -1.f
                                          : 0.f,
                            Y = h < 4   ? r
                                : h < 8 ? 0.f
                                        : s,
                            Z = h < 4     ? 0.f
                                : h < 12  ? r
                                : (h & 1) ? r
                                          : 0.f;
                A += u0[m] * X;
                B += u1[m] * Z;
                C += u0[m] * Y;
            }
            const float v = fp_fade(fy);
            for (int e = 0; e < 2; e++) {
                const float w = W.k * (e ? v : 1.f - v), d = fy - e;
                ab[e][place(t)] = ab[e][place(t + 256)] = make_float2(w * A, w * (B + d * C));
            }
            const int a = p[t] + iy;
            col[t] = uint32_t(place(p[a & 255])) | uint32_t(place(p[(a + 1) & 255])) << 16;
        }
        __syncthreads();
        float w0[N * EVERY], w1[N * EVERY], acc[N];
        for (int m = 0; m < N * EVERY; m++) {
            w0[m] = x0[m];
            w1[m] = x1[m];
        }
        for (int j = 0; j < N; j++) acc[j] = 0;
        const int row = t % SIDE, from = t / SIDE * SIDE;
        float sum = 0;
        const float2 *ab0 = ab[0] + row, *ab1 = ab[1] + row;
#pragma unroll 4
        // columns c to c + EVERY - 1: acc[j] is the sum so far of the point whose last columns are j such steps on
        for (int c = 0; c < SIDE + N * EVERY; c += EVERY) {
            float a[EVERY], b[EVERY];
#pragma unroll
            for (int e = 0; e < EVERY; e++) {
                const uint32_t q = col[(from + c + e) & 255];
                const float2 f = ab0[q & 0xffff], g = ab1[q >> 16];
                a[e] = f.x + g.x;
                b[e] = f.y + g.y;
            }
#pragma unroll
            for (int j = 0; j < N; j++) {
                float v = j + 1 < N ? acc[j + 1] : 0.f;
#pragma unroll
                for (int e = 0; e < EVERY; e++) {
                    const int m = (N - 1 - j) * EVERY + e;
                    if (EVERY == 1 || m >= PAD) v += w1[m] * a[e] + w0[m] * b[e];
                }
                acc[j] = v;
            }
            // (the first columns only warm the sums up)
            if (c >= N * EVERY) sum += __expf(acc[0] - 30.f);
        }
        for (int o = 16; o; o >>= 1) sum += __shfl_down_sync(~0u, sum, o);
        if ((t & 31) == 0) part[t >> 5] = sum;
        __syncthreads();
        if (t == 0) {
            float a = 0;
            for (int j = 0; j < 8; j++) a += part[j];
            out[i] = logf(a / float(SIDE * SIDE)) + 30.f - O.q;
        }
        __syncthreads();
    }
}
// the same on every S-th column and row (S 2 or 4, TAPS a multiple of it): a blurred octave needs no more points than
// one in .85 of its blur for the same number to .001, one in 1.7 for a first cut. 256 / S rows; S groups of threads
// share a row's columns. A step takes S columns and ends one point
template <int TAPS, int S> __global__ void worth_strided(WorthPar W, const SeqOct *oct, uint32_t n, float *out) {
    __shared__ uint8_t p[256];
    __shared__ float2 ab[2][512];
    __shared__ uint32_t col[256];
    __shared__ float u0[TAPS], u1[TAPS], x0[TAPS], x1[TAPS], part[8];
    const int t = threadIdx.x;
    constexpr int R = TAPS / 2, SIDE = 256 / S, N = TAPS / S;
    const int row = t & (SIDE - 1), c0 = (t / SIDE) * SIDE;
    // where row z's numbers lie: a warp's rows are S apart, so side by side here (S float2 apart they fall on 32 / 2S
    // of the 32 banks)
    auto place = [](int z) { return (z & (S - 1)) * (512 / S) + z / S; };
    for (uint32_t i = blockIdx.x; i < n; i += gridDim.x) {
        const SeqOct &O = oct[i];
        if (t < 64) reinterpret_cast<uint32_t *>(p)[t] = O.p[t];
        const float fx = O.x, fy = O.y, fz = O.z;
        const int iy = O.iy;
        auto shape = [&](float u, float &a, float &b) {
            const float f = (u + W.reach) * W.per;
            const int j = min(max(int(f), 0), W.np - 2);
            const float q = f - j;
            a = W.p0[j] + q * (W.p0[j + 1] - W.p0[j]);
            b = W.p1[j] + q * (W.p1[j + 1] - W.p1[j]);
        };
        // (every thread reading them from the card's memory took three times as long as the rest)
        if (t < TAPS) {
            shape(fz - (t - R + 1), u0[t], u1[t]);
            shape(fx - (t - R + 1), x0[t], x1[t]);
        }
        __syncthreads();
        {
            float A = 0, B = 0, C = 0;
            for (int m = 0; m < TAPS; m++) {
                const int h = p[(t + m) & 255] & 15;
                const float s = h & 1 ? -1.f : 1.f, r = h & 2 ? -1.f : 1.f;
                const float X = h < 8     ? s
                                : h == 12 ? 1.f
                                : h == 14 ? -1.f
                                          : 0.f,
                            Y = h < 4   ? r
                                : h < 8 ? 0.f
                                        : s,
                            Z = h < 4     ? 0.f
                                : h < 12  ? r
                                : (h & 1) ? r
                                          : 0.f;
                A += u0[m] * X;
                B += u1[m] * Z;
                C += u0[m] * Y;
            }
            const float v = fp_fade(fy);
            for (int e = 0; e < 2; e++) {
                const float w = W.k * (e ? v : 1.f - v), d = fy - e;
                ab[e][place(t)] = ab[e][place(t + 256)] = make_float2(w * A, w * (B + d * C));
            }
            const int a = p[t] + iy;
            col[t] = uint32_t(place(p[a & 255])) | (uint32_t(place(p[(a + 1) & 255])) << 16);
        }
        __syncthreads();
        float w0[TAPS], w1[TAPS], acc[N];
        for (int m = 0; m < TAPS; m++) {
            w0[m] = x0[m];
            w1[m] = x1[m];
        }
        for (int k = 0; k < N; k++) acc[k] = 0;
        float sum = 0;
        const float2 *ab0 = ab[0] + row, *ab1 = ab[1] + row;
        // acc[k]: the sum so far of the point whose last columns are those of step g + k
        for (int g = 0; g < SIDE / S + N - 1; g++) {
#pragma unroll
            for (int k = 0; k < N; k++) acc[k] = k + 1 < N ? acc[k + 1] : 0.f;
#pragma unroll
            for (int j = 0; j < S; j++) {
                const uint32_t q = col[(c0 + g * S + j) & 255];
                const float2 f = ab0[q & 0xffff], h = ab1[q >> 16];
                const float a = f.x + h.x, b = f.y + h.y;
#pragma unroll
                for (int k = 0; k < N; k++) acc[k] += w1[TAPS - S + j - k * S] * a + w0[TAPS - S + j - k * S] * b;
            }
            if (g >= N - 1) sum += __expf(acc[0] - 30.f);
        }
        for (int o = 16; o; o >>= 1) sum += __shfl_down_sync(~0u, sum, o);
        if ((t & 31) == 0) part[t >> 5] = sum;
        __syncthreads();
        if (t == 0) {
            float a = 0;
            for (int j = 0; j < 8; j++) a += part[j];
            out[i] = logf(a / float(SIDE * SIDE)) + 30.f - O.q;
        }
        __syncthreads();
    }
}
#include "costworth.cuh"
#include "jointworth.cuh"
// (LANES: blocks of the kernels with column tables, COL_BYTES of shared memory)
constexpr uint32_t THREADS = 64, LANES = 128, WCAP = 1u << 16, JCAP = 1u << 14, JMOST = 10, GCAP = 8192;
// ---- a stack's joint worth from its peaks, with a channel of either sign (cudaseq.h, CudaPairs). 256 threads a block,
// a stack of a world a block (list sizes: a half for even rows, a half for odd ones)
constexpr int PAIR1 = 2048, PAIR2 = 2048, PAIRTAPS = 12;
constexpr float PAIRQ = 1024.f;
__device__ __forceinline__ void pair_shape(const PairPar &W, float u, float &a, float &b) {
    const float f = (u + W.reach) * W.per;
    const int j = min(max(int(f), 0), W.np - 2);
    const float q = f - j;
    a = W.p0[j] + q * (W.p0[j + 1] - W.p0[j]);
    b = W.p1[j] + q * (W.p1[j + 1] - W.p1[j]);
}
template <int T0, int T1>
__global__ void pairs_kernel(const PairPar *par, int nq, float bar1, float bar2, const SeqOct *oct, uint32_t stride, uint32_t n,
                             float *out) {
    __shared__ uint8_t p[256];
    __shared__ float2 ab[2][512];
    __shared__ uint16_t col[256];
    __shared__ float u0[PAIRTAPS], u1[PAIRTAPS], w0[2][PAIRTAPS], w1[2][PAIRTAPS], part[2][8];
    __shared__ int16_t fine[4096];
    __shared__ uint32_t list[PAIR1], pos[PAIR2], n1[2], n2[2];
    __shared__ float val[PAIR2];
    const int t = threadIdx.x;
    for (uint32_t i = blockIdx.x; i < n; i += gridDim.x) {
        // an octave's two sequences for rows of the fraction fz, its columns' shifts and their shapes at the fractions fx and hx
        auto rows = [&](const SeqOct &O, const PairPar &W, float fz, float fx, float hx) {
            const int R = W.taps / 2;
            __syncthreads();
            if (t < 64) reinterpret_cast<uint32_t *>(p)[t] = O.p[t];
            if (t < W.taps) {
                pair_shape(W, fz - (t - R + 1), u0[t], u1[t]);
                pair_shape(W, fx - (t - R + 1), w0[0][t], w1[0][t]);
                if (W.shift < 0) pair_shape(W, hx - (t - R + 1), w0[1][t], w1[1][t]);
            }
            __syncthreads();
            float A = 0, B = 0, C = 0;
            for (int m = 0; m < W.taps; m++) {
                const int h = p[(t + m) & 255] & 15;
                const float s = h & 1 ? -1.f : 1.f, r = h & 2 ? -1.f : 1.f;
                const float X = h < 8     ? s
                                : h == 12 ? 1.f
                                : h == 14 ? -1.f
                                          : 0.f,
                            Y = h < 4   ? r
                                : h < 8 ? 0.f
                                        : s,
                            Z = h < 4     ? 0.f
                                : h < 12  ? r
                                : (h & 1) ? r
                                          : 0.f;
                A += u0[m] * X;
                B += u1[m] * Z;
                C += u0[m] * Y;
            }
            const float v = fp_fade(O.y), k = W.k;
            for (int e = 0; e < 2; e++) {
                const float w = k * (e ? v : 1.f - v), d = O.y - e;
                ab[e][t] = ab[e][t + 256] = make_float2(w * A, w * (B + d * C));
            }
            const int a = p[t] + O.iy;
            col[t] = uint16_t(p[a & 255] | (p[(a + 1) & 255] << 8));
            __syncthreads();
        };
        auto at = [&](int R, int X, int Z, int half) {
            const int c = X - R + 1, s = (Z - R + 1) & 255;
            float v = 0; // the octave at its lattice cell (X, Z)
            for (int m = 0; m < 2 * R; m++) {
                const uint32_t q = col[(c + m) & 255];
                const float2 f = ab[0][s + (q & 255)], g = ab[1][s + (q >> 8)];
                v += w1[half][m] * (f.x + g.x) + w0[half][m] * (f.y + g.y);
            }
            return v;
        };
        if (t < 2) n1[t] = n2[t] = 0;
        { // the finest octave: 64 x 64 points, every fourth cell; a thread a quarter of a row
            const SeqOct &O = oct[i];
            const PairPar W = par[0];
            constexpr int R = T0 / 2;
            rows(O, W, O.z, O.x, O.x);
            const int j = t & 63, i0 = (t >> 6) * 16, s = (4 * j + O.iz - R + 1) & 255;
            int c = 4 * i0 + O.ix - R + 1;
            float a[T0], b[T0], x0[T0], x1[T0];
            for (int m = 0; m < T0; m++) {
                x0[m] = w0[0][m];
                x1[m] = w1[0][m];
            }
            auto read = [&](int m) {
                const uint32_t q = col[c++ & 255];
                const float2 f = ab[0][s + (q & 255)], g = ab[1][s + (q >> 8)];
                a[m] = f.x + g.x;
                b[m] = f.y + g.y;
            };
#pragma unroll
            for (int m = 4; m < T0; m++) read(m);
            for (int q = 0; q < 16; q++) {
#pragma unroll
                for (int m = 0; m < T0 - 4; m++) {
                    a[m] = a[m + 4];
                    b[m] = b[m + 4];
                }
#pragma unroll
                for (int m = T0 - 4; m < T0; m++) read(m);
                float v = 0;
#pragma unroll
                for (int m = 0; m < T0; m++) v += x1[m] * a[m] + x0[m] * b[m];
                fine[j * 64 + i0 + q] = int16_t(min(max(v * PAIRQ, -32767.f), 32767.f));
            }
        }
        // the other one: 128 x 128 points, every second cell; a thread half a row. The sum's peaks of either sign go to
        // the list, even rows from its start, odd ones from its middle
        {
            const SeqOct &O = oct[stride + i];
            const PairPar W = par[1];
            constexpr int R = T1 / 2;
            rows(O, W, O.z, O.x, O.x);
            const int j = t & 127, i0 = (t >> 7) * 64, s = (2 * j + O.iz - R + 1) & 255, odd = j & 1;
            int c = 2 * i0 + O.ix - R + 1;
            float a[T1], b[T1], x0[T1], x1[T1];
            for (int m = 0; m < T1; m++) {
                x0[m] = w0[0][m];
                x1[m] = w1[0][m];
            }
            auto read = [&](int m) {
                const uint32_t q = col[c++ & 255];
                const float2 f = ab[0][s + (q & 255)], g = ab[1][s + (q >> 8)];
                a[m] = f.x + g.x;
                b[m] = f.y + g.y;
            };
#pragma unroll
            for (int m = 2; m < T1; m++) read(m);
#pragma unroll 4
            for (int q = 0; q < 64; q++) {
#pragma unroll
                for (int m = 0; m < T1 - 2; m++) {
                    a[m] = a[m + 2];
                    b[m] = b[m + 2];
                }
#pragma unroll
                for (int m = T1 - 2; m < T1; m++) read(m);
                float v = fine[(j & 63) * 64 + ((i0 + q) & 63)] * (1.f / PAIRQ);
#pragma unroll
                for (int m = 0; m < T1; m++) v += x1[m] * a[m] + x0[m] * b[m];
                const float h = fabsf(v);
                if (h >= bar1) {
                    const uint32_t to = atomicAdd(&n1[odd], 1u);
                    if (to < PAIR1 / 2)
                        list[odd * (PAIR1 / 2) + to] = uint32_t(j) << 24 | uint32_t(i0 + q) << 17 | uint32_t(v < 0) << 16 |
                                                       uint32_t(min(h * PAIRQ, 65535.f));
                }
            }
        }
        // the widest of the others at the list's 16 copies, then the rest where the sum is still high
        for (int o = 2; o < nq; o++) {
            const SeqOct &O = oct[size_t(o) * stride + i];
            const PairPar W = par[o];
            const int R = W.taps / 2;
            if (W.shift >= 0) {
                rows(O, W, O.z, O.x, O.x);
                for (int odd = 0; odd < 2; odd++) {
                    const uint32_t m2 = min(n2[odd], uint32_t(PAIR2 / 2));
                    for (uint32_t m = t; m < m2; m += 256) {
                        const uint32_t e = pos[odd * (PAIR2 / 2) + m];
                        val[odd * (PAIR2 / 2) + m] += at(R, ((e & 511) << W.shift) + O.ix, ((e >> 9 & 511) << W.shift) + O.iz, 0);
                    }
                }
                continue;
            }
            // (every other point lies half a cell on)
            const float hx = O.x + .5f, hz = O.z + .5f;
            const int cx = hx >= 1.f, cz = hz >= 1.f;
            for (int odd = 0; odd < 2; odd++) {
                rows(O, W, odd ? hz - cz : O.z, O.x, hx - cx);
                if (o == 2) {
                    const uint32_t m1 = min(n1[odd], uint32_t(PAIR1 / 2));
                    for (uint32_t m = t; m < m1; m += 256) {
                        const uint32_t e = list[odd * (PAIR1 / 2) + m];
                        const int j = e >> 24, q = e >> 17 & 127, h = q & 1, X = (q >> 1) + O.ix + (h ? cx : 0),
                                  Z = (j >> 1) + O.iz + (odd ? cz : 0);
                        const float v = (e & 65535) * (1.f / PAIRQ);
                        auto take = [&](float u, int gx, int gz) {
                            if (u >= bar2) {
                                const uint32_t to = atomicAdd(&n2[odd], 1u);
                                if (to < PAIR2 / 2) {
                                    pos[odd * (PAIR2 / 2) + to] =
                                        (e & 65536) << 2 | uint32_t(j + 128 * gz) << 9 | uint32_t(q + 128 * gx);
                                    val[odd * (PAIR2 / 2) + to] = u;
                                }
                            }
                        };
                        // (four columns: their shifts are read once for the four rows, the shapes once a cell)
                        if (R == 2) {
                            float x0[4], x1[4];
                            for (int m = 0; m < 4; m++) {
                                x0[m] = w0[h][m];
                                x1[m] = w1[h][m];
                            }
                            for (int gx = 0; gx < 4; gx++) {
                                uint32_t a[4], b[4];
                                for (int m = 0; m < 4; m++) {
                                    const uint32_t c = col[(X + 64 * gx - 1 + m) & 255];
                                    a[m] = c & 255;
                                    b[m] = c >> 8;
                                }
                                for (int gz = 0; gz < 4; gz++) {
                                    const int s = (Z + 64 * gz - 1) & 255;
                                    const float2 *f0 = ab[0] + s, *f1 = ab[1] + s;
                                    float u = v;
#pragma unroll
                                    for (int m = 0; m < 4; m++) {
                                        const float2 y = f0[a[m]], z = f1[b[m]];
                                        u += x1[m] * (y.x + z.x) + x0[m] * (y.y + z.y);
                                    }
                                    take(u, gx, gz);
                                }
                            }
                        } else
                            for (int g = 0; g < 16; g++) take(v + at(R, X + 64 * (g & 3), Z + 64 * (g >> 2), h), g & 3, g >> 2);
                    }
                } else {
                    const uint32_t m2 = min(n2[odd], uint32_t(PAIR2 / 2));
                    for (uint32_t m = t; m < m2; m += 256) {
                        const uint32_t e = pos[odd * (PAIR2 / 2) + m];
                        const int j = e >> 9 & 511, q = e & 511, h = q & 1;
                        val[odd * (PAIR2 / 2) + m] += at(R, (q >> 1) + O.ix + (h ? cx : 0), (j >> 1) + O.iz + (odd ? cz : 0), h);
                    }
                }
            }
            __syncthreads();
        }
        __syncthreads();
        float sum[2] = {0, 0};
        for (int odd = 0; odd < 2; odd++) {
            const uint32_t m2 = min(n2[odd], uint32_t(PAIR2 / 2));
            for (uint32_t m = t; m < m2; m += 256) {
                const float x = __expf(val[odd * (PAIR2 / 2) + m] - 20.f);
                if (pos[odd * (PAIR2 / 2) + m] >> 18) sum[1] += x;
                else sum[0] += x;
            }
        }
        for (int g = 0; g < 2; g++) {
            for (int o = 16; o; o >>= 1) sum[g] += __shfl_down_sync(~0u, sum[g], o);
            if ((t & 31) == 0) part[g][t >> 5] = sum[g];
        }
        __syncthreads();
        if (t < 2) {
            float a = 0;
            for (int j = 0; j < 8; j++) a += part[t][j];
            out[2 * i + t] = logf(a / 262144.f + 1e-30f) + 20.f;
        }
        __syncthreads();
    }
}
}
// ---- CudaPairs
struct CudaPairState {
    static constexpr uint32_t CAP = 8192;
    cudaStream_t stream = nullptr;
    CudaSeqStep *steps = nullptr;
    PairPar *par = nullptr;
    SeqOct *oct = nullptr;
    std::vector<float *> shape;
    uint64_t *idx = nullptr;
    float *val = nullptr;
    int n = 0, taps0 = 0, taps1 = 0, scheme = 0;
    float bar1 = 0, bar2 = 0;
};
bool CudaPairs::init(const std::vector<CudaPairOct> stack[2], float bar1, float bar2, int scheme) {
    st = new CudaPairState;
    const size_t n = stack[0].size();
    if (n < 3 || stack[1].size() != n) return false;
    st->n = int(n);
    st->bar1 = bar1;
    st->bar2 = bar2;
    st->scheme = scheme;
    st->taps0 = stack[0][0].w.taps;
    st->taps1 = stack[0][1].w.taps;
    std::vector<CudaSeqStep> steps;
    std::vector<PairPar> par;
    bool ok = cudaStreamCreateWithFlags(&st->stream, cudaStreamNonBlocking) == cudaSuccess;
    for (int s = 0; s < 2; s++)
        for (size_t i = 0; i < n; i++) {
            const auto &o = stack[s][i];
            if (o.shift != (i == 0   ? 2
                            : i == 1 ? 1
                            : i == 2 ? -1
                                     : o.shift) ||
                o.shift < -1 || (i > 2 && o.shift > 0) || o.w.taps > PAIRTAPS)
                return false;
            float *d[2] = {};
            const float *h[2] = {o.w.p0, o.w.p1};
            for (int q = 0; q < 2 && ok; q++) {
                ok = cudaMalloc(&d[q], size_t(o.w.np) * 4) == cudaSuccess &&
                     cudaMemcpy(d[q], h[q], size_t(o.w.np) * 4, cudaMemcpyHostToDevice) == cudaSuccess;
                st->shape.push_back(d[q]);
            }
            steps.push_back(o.w.part);
            par.push_back({o.w.k, o.w.taps, o.w.reach, o.w.per, o.w.np, o.shift, d[0], d[1]});
        }
    if (!((st->taps0 == 12 || st->taps0 == 8) && (st->taps1 == 8 || st->taps1 == 6))) return false;
    return ok && cudaMalloc(&st->steps, steps.size() * sizeof(CudaSeqStep)) == cudaSuccess &&
           cudaMemcpy(st->steps, steps.data(), steps.size() * sizeof(CudaSeqStep), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMalloc(&st->par, par.size() * sizeof(PairPar)) == cudaSuccess &&
           cudaMemcpy(st->par, par.data(), par.size() * sizeof(PairPar), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMalloc(&st->oct, n * st->CAP * sizeof(SeqOct)) == cudaSuccess &&
           cudaMalloc(&st->idx, st->CAP * 8) == cudaSuccess && cudaMalloc(&st->val, st->CAP * 16) == cudaSuccess;
}
bool CudaPairs::worth(const std::vector<uint64_t> &indices, std::vector<float> &val) {
    val.assign(indices.size(), 0.f);
    std::vector<float> d(size_t(st->CAP) * 4);
    for (size_t at = 0; at < indices.size(); at += st->CAP) {
        const uint32_t n = uint32_t(std::min<size_t>(st->CAP, indices.size() - at)), blocks = std::min<uint32_t>(n, 1024);
        cudaMemcpyAsync(st->idx, indices.data() + at, size_t(n) * 8, cudaMemcpyHostToDevice, st->stream);
        card_on(CARD_SCREEN, st->stream);
        for (int s = 0; s < 2; s++) {
            const int from = s * st->n;
            float *to = st->val + size_t(s) * 2 * n;
            for (int q = 0; q < st->n; q++)
                oct_kernel<<<std::min<uint32_t>(2048, (n + THREADS - 1) / THREADS), THREADS, THREADS * 256, st->stream>>>(
                    st->steps, from + q, st->scheme, st->idx, n, st->oct + size_t(q) * st->CAP);
            if (st->taps0 == 12) {
                if (st->taps1 == 8)
                    pairs_kernel<12, 8>
                        <<<blocks, 256, 0, st->stream>>>(st->par + from, st->n, st->bar1, st->bar2, st->oct, st->CAP, n, to);
                else
                    pairs_kernel<12, 6>
                        <<<blocks, 256, 0, st->stream>>>(st->par + from, st->n, st->bar1, st->bar2, st->oct, st->CAP, n, to);
            } else {
                if (st->taps1 == 8)
                    pairs_kernel<8, 8>
                        <<<blocks, 256, 0, st->stream>>>(st->par + from, st->n, st->bar1, st->bar2, st->oct, st->CAP, n, to);
                else
                    pairs_kernel<8, 6>
                        <<<blocks, 256, 0, st->stream>>>(st->par + from, st->n, st->bar1, st->bar2, st->oct, st->CAP, n, to);
            }
        }
        card_off();
        cudaMemcpyAsync(d.data(), st->val, size_t(n) * 16, cudaMemcpyDeviceToHost, st->stream);
        if (cudaStreamSynchronize(st->stream) != cudaSuccess) return false;
        for (uint32_t i = 0; i < n; i++) {
            const float a = d[2 * i] + d[2 * n + 2 * i], b = d[2 * i + 1] + d[2 * n + 2 * i + 1];
            val[at + i] = std::max(a, b) + std::log1p(std::exp(-std::fabs(a - b)));
        }
    }
    return true;
}
CudaPairs::~CudaPairs() {
    if (st) {
        for (float *p : st->shape) cudaFree(p);
        if (st->steps) cudaFree(st->steps);
        if (st->par) cudaFree(st->par);
        if (st->oct) cudaFree(st->oct);
        if (st->idx) cudaFree(st->idx);
        if (st->val) cudaFree(st->val);
        if (st->stream) cudaStreamDestroy(st->stream);
        delete st;
    }
}
static bool room(CudaSeqState *st) {
    return (st->widx || cudaMalloc(&st->widx, size_t(WCAP) * 8) == cudaSuccess) &&
           (st->wval || cudaMalloc(&st->wval, size_t(WCAP) * 4) == cudaSuccess);
}
bool CudaSeq::total(const std::vector<uint64_t> &indices, std::vector<float> &val) {
    val.resize(indices.size());
    if (!room(st)) return false;
    for (size_t at = 0; at < indices.size(); at += WCAP) {
        const uint32_t n = uint32_t(std::min<size_t>(WCAP, indices.size() - at));
        cudaMemcpyAsync(st->widx, indices.data() + at, size_t(n) * 8, cudaMemcpyHostToDevice, st->stream);
        card_on(CARD_CUTS, st->stream);
        total_kernel<<<std::min<uint32_t>(4096, (n + LANES - 1) / LANES), LANES, COL_BYTES, st->stream>>>(
            st->steps, st->nsteps, st->scheme, st->widx, n, st->wval);
        card_off();
        cudaMemcpyAsync(val.data() + at, st->wval, size_t(n) * 4, cudaMemcpyDeviceToHost, st->stream);
        if (cudaStreamSynchronize(st->stream) != cudaSuccess) return false;
    }
    return true;
}
bool CudaSeq::worth_init(const std::vector<CudaSeqWorth> &w) {
    st->w = w;
    bool ok = room(st) && cudaMalloc(&st->wsteps, (w.size() + 1) * sizeof(CudaSeqStep)) == cudaSuccess;
    for (size_t i = 0; i < w.size() && ok; i++)
        ok = cudaMemcpy(st->wsteps + i, &w[i].part, sizeof(CudaSeqStep), cudaMemcpyHostToDevice) == cudaSuccess;
    ok = ok && cudaMalloc(&st->oct, size_t(WCAP) * sizeof(SeqOct)) == cudaSuccess;
    for (auto &x : st->w) {
        if (x.taps != 4 && x.taps != 6 && x.taps != 8 && x.taps != 12) return false;
        float *d[2] = {};
        const float *h[2] = {x.p0, x.p1};
        for (int q = 0; q < 2 && ok; q++) {
            ok = cudaMalloc(&d[q], size_t(x.np) * 4) == cudaSuccess &&
                 cudaMemcpy(d[q], h[q], size_t(x.np) * 4, cudaMemcpyHostToDevice) == cudaSuccess;
            st->shape.push_back(d[q]);
        }
        x.p0 = d[0];
        x.p1 = d[1];
    }
    return ok;
}
bool CudaSeq::worth(int which, const std::vector<uint64_t> &indices, std::vector<float> &val, int every) {
    val.resize(indices.size());
    const CudaSeqWorth &x = st->w[which];
    const WorthPar W{x.k, x.reach, x.per, x.np, x.p0, x.p1};
    for (size_t at = 0; at < indices.size(); at += WCAP) {
        const uint32_t n = uint32_t(std::min<size_t>(WCAP, indices.size() - at));
        cudaMemcpyAsync(st->widx, indices.data() + at, size_t(n) * 8, cudaMemcpyHostToDevice, st->stream);
        card_on(CARD_SCREEN, st->stream);
        oct_kernel<<<std::min<uint32_t>(2048, (n + THREADS - 1) / THREADS), THREADS, THREADS * 256, st->stream>>>(
            st->wsteps, which, st->scheme, st->widx, n, st->oct);
        const uint32_t blocks = std::min<uint32_t>(n, 1024);
#define WK(T) (every == 1 ? worth_kernel<T, 1> : every == 2 ? worth_strided<T, 2> : worth_strided<T, 4>)
        const auto kernel = x.taps == 4   ? WK(4)
                            : x.taps == 6 ? (every == 1   ? worth_kernel<6, 1>
                                             : every == 2 ? worth_strided<6, 2>
                                                          : worth_kernel<6, 4>)
                            : x.taps == 8 ? WK(8)
                                          : WK(12);
        kernel<<<blocks, 256, 0, st->stream>>>(W, st->oct, n, st->wval);
#undef WK
        card_off();
        cudaMemcpyAsync(val.data() + at, st->wval, size_t(n) * 4, cudaMemcpyDeviceToHost, st->stream);
        if (cudaStreamSynchronize(st->stream) != cudaSuccess) return false;
    }
    return true;
}
bool CudaSeq::joint_init(const std::vector<CudaJoint> *stack, int side, float bars, int stacks, int every) {
    if ((side != 1 && side != 2 && side != 4) || (every != 1 && (every != 2 || side != 1))) return false;
    st->jside = side;
    st->jevery = every;
    st->jbars = bars;
    if (stacks > 4) return false;
    for (int s = 0; s < stacks; s++)
        if (stack[s].empty() || stack[s].size() > size_t(JMOST)) return false;
    std::vector<CudaSeqStep> steps(4 * JMOST);
    std::vector<JointOct> par(4 * JMOST);
    bool ok = room(st);
    for (int s = 0; s < stacks; s++) {
        st->jn[s] = int(stack[s].size());
        st->jfine[s] = 0;
        st->jwide[s] = 1;
        for (size_t q = 0; q < stack[s].size() && ok; q++) {
            // (the lead first, then those no wider than it, then the wider ones)
            const CudaSeqWorth &w = stack[s][q].w;
            const int rel = stack[s][q].rel;
            if (w.taps > JTAPS || w.taps % 2 || rel < -2 || rel > 4 || (!q && rel) || (rel < 0 && side << -rel > JFRAC))
                return false;
            if (rel >= 0) {
                if (st->jfine[s] != int(q)) return false;
                st->jfine[s]++;
            } else st->jwide[s] = std::max(st->jwide[s], 1 << -rel);
            float *d[2] = {};
            const float *h[2] = {w.p0, w.p1};
            for (int k = 0; k < 2 && ok; k++) {
                ok = cudaMalloc(&d[k], size_t(w.np) * 4) == cudaSuccess &&
                     cudaMemcpy(d[k], h[k], size_t(w.np) * 4, cudaMemcpyHostToDevice) == cudaSuccess;
                st->shape.push_back(d[k]);
            }
            steps[s * JMOST + q] = w.part;
            par[s * JMOST + q] = {w.k, w.taps, w.reach, w.per, w.np, rel, d[0], d[1]};
        }
        st->jtaps[s] = stack[s][0].w.taps;
        if (st->jtaps[s] != 4 && st->jtaps[s] != 6 && st->jtaps[s] != 8 && st->jtaps[s] != 12) return false;
        if (st->jtaps[s] > (side == 1 ? 12 : side == 2 ? 8 : 6)) return false;
    }
    ok = ok && (st->jsteps || cudaMalloc(&st->jsteps, steps.size() * sizeof(CudaSeqStep)) == cudaSuccess) &&
         (st->jpar || cudaMalloc(&st->jpar, par.size() * sizeof(JointOct)) == cudaSuccess) &&
         (st->joct || cudaMalloc(&st->joct, size_t(JCAP) * JMOST * sizeof(SeqOct)) == cudaSuccess) &&
         (st->jout || cudaMalloc(&st->jout, size_t(JCAP) * sizeof(float4)) == cudaSuccess);
    return ok &&
           cudaMemcpy(st->jsteps, steps.data(), steps.size() * sizeof(CudaSeqStep), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(st->jpar, par.data(), par.size() * sizeof(JointOct), cudaMemcpyHostToDevice) == cudaSuccess;
}
bool CudaSeq::joint(int s, const std::vector<uint64_t> &indices, std::vector<float> &val, std::vector<float> &half,
                    std::vector<float> *listed) {
    val.resize(indices.size());
    half.resize(indices.size());
    if (listed) listed->resize(indices.size());
    std::vector<float4> h(JCAP);
    for (size_t at = 0; at < indices.size(); at += JCAP) {
        const uint32_t n = uint32_t(std::min<size_t>(JCAP, indices.size() - at));
        cudaMemcpyAsync(st->widx, indices.data() + at, size_t(n) * 8, cudaMemcpyHostToDevice, st->stream);
        card_on(CARD_SCREEN, st->stream);
        for (int q = 0; q < st->jn[s]; q++)
            oct_kernel<<<std::min<uint32_t>(2048, (n + THREADS - 1) / THREADS), THREADS, THREADS * 256, st->stream>>>(
                st->jsteps, s * int(JMOST) + q, st->scheme, st->widx, n, st->joct + size_t(q) * JCAP);
        const JointPar J{st->jn[s], st->jfine[s], st->jwide[s], st->jbars};
        const int T = st->jtaps[s];
        const auto kernel = st->jevery == 2  ? (T == 4   ? joint_kernel<4, 1, 1, 2>
                                                : T == 6 ? joint_kernel<6, 1, 1, 2>
                                                : T == 8 ? joint_kernel<8, 1, 1, 2>
                                                         : joint_kernel<12, 1, 1, 2>)
                            : st->jside == 4 ? (T == 4 ? joint_kernel<4, 2, 2> : joint_kernel<6, 2, 2>)
                            : st->jside == 2 ? (T == 4   ? joint_kernel<4, 2, 1>
                                                : T == 6 ? joint_kernel<6, 2, 1>
                                                         : joint_kernel<8, 2, 1>)
                            : T == 4         ? joint_kernel<4, 1, 1>
                            : T == 6         ? joint_kernel<6, 1, 1>
                            : T == 8         ? joint_kernel<8, 1, 1>
                                             : joint_kernel<12, 1, 1>;
        kernel<<<std::min<uint32_t>(n, 1024), 256, 0, st->stream>>>(J, st->jpar + s * JMOST, st->joct, JCAP, n, st->jout);
        card_off();
        cudaMemcpyAsync(h.data(), st->jout, size_t(n) * sizeof(float4), cudaMemcpyDeviceToHost, st->stream);
        if (cudaStreamSynchronize(st->stream) != cudaSuccess) return false;
        for (uint32_t i = 0; i < n; i++) {
            val[at + i] = h[i].x;
            half[at + i] = h[i].y;
            if (listed) (*listed)[at + i] = h[i].z;
        }
    }
    return true;
}
bool CudaSeq::cost_init(const std::vector<CudaCostOct> &oct, const std::vector<CudaCostView> &views, float bar1, float bar2) {
    if (oct.empty() || oct.size() > size_t(GOCT) || views.size() < 2 || views.size() > size_t(GVIEW) || oct[0].view != 0 ||
        oct[0].shift != 0)
        return false;
    CostPar P{};
    P.nq = int(oct.size());
    P.nv = int(views.size());
    P.bar1 = bar1;
    P.bar2 = bar2;
    for (size_t v = 0; v < views.size(); v++) P.v[v] = views[v];
    std::vector<CudaSeqStep> steps;
    bool ok = room(st);
    int last = 0;
    bool wide = false;
    for (size_t q = 0; q < oct.size() && ok; q++) {
        const auto &o = oct[q];
        const auto &x = o.w;
        if (o.view < last || x.taps > GTAPS || o.shift < -1 || o.shift > 3 || (o.shift < 0 && o.view < 2) ||
            (o.view == last && wide))
            return false;
        last = o.view;
        wide = o.shift < 0;
        float *d[2] = {};
        const float *h[2] = {x.p0, x.p1};
        for (int k = 0; k < 2 && ok; k++) {
            ok = cudaMalloc(&d[k], size_t(x.np) * 4) == cudaSuccess &&
                 cudaMemcpy(d[k], h[k], size_t(x.np) * 4, cudaMemcpyHostToDevice) == cudaSuccess;
            st->shape.push_back(d[k]);
        }
        P.o[q] = {x.k, x.taps, x.reach, x.per, x.np, o.shift, o.view, d[0], d[1]};
        for (int s = 0; s < 2; s++) {
            steps.push_back(x.part);
            steps.back().side = s;
        }
    }
    st->gn = P.nq;
    st->gtaps = oct[0].w.taps;
    if (st->gtaps != 4 && st->gtaps != 6 && st->gtaps != 8) return false;
    return ok && cudaMalloc(&st->gsteps, steps.size() * sizeof(CudaSeqStep)) == cudaSuccess &&
           cudaMemcpy(st->gsteps, steps.data(), steps.size() * sizeof(CudaSeqStep), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMalloc(&st->gpar, sizeof P) == cudaSuccess &&
           cudaMemcpy(st->gpar, &P, sizeof P, cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMalloc(&st->goct, steps.size() * GCAP * sizeof(SeqOct)) == cudaSuccess &&
           cudaMalloc(&st->gcells, 12) == cudaSuccess;
}
bool CudaSeq::cost(const std::vector<uint64_t> &indices, std::vector<float> &val, uint64_t *cells) {
    val.resize(indices.size());
    for (size_t at = 0; at < indices.size(); at += GCAP) {
        const uint32_t n = uint32_t(std::min<size_t>(GCAP, indices.size() - at)), blocks = std::min<uint32_t>(n, 1024);
        cudaMemcpyAsync(st->widx, indices.data() + at, size_t(n) * 8, cudaMemcpyHostToDevice, st->stream);
        cudaMemsetAsync(st->gcells, 0, 12, st->stream);
        card_on(CARD_SCREEN, st->stream);
        for (int q = 0; q < 2 * st->gn; q++)
            oct_kernel<<<std::min<uint32_t>(2048, (n + THREADS - 1) / THREADS), THREADS, THREADS * 256, st->stream>>>(
                st->gsteps, q, st->scheme, st->widx, n, st->goct + size_t(q) * GCAP);
        switch (st->gtaps) {
        case 4: cost_kernel<4><<<blocks, 256, 0, st->stream>>>(st->gpar, st->goct, GCAP, n, st->wval, st->gcells); break;
        case 6: cost_kernel<6><<<blocks, 256, 0, st->stream>>>(st->gpar, st->goct, GCAP, n, st->wval, st->gcells); break;
        default: cost_kernel<8><<<blocks, 256, 0, st->stream>>>(st->gpar, st->goct, GCAP, n, st->wval, st->gcells);
        }
        card_off();
        cudaMemcpyAsync(val.data() + at, st->wval, size_t(n) * 4, cudaMemcpyDeviceToHost, st->stream);
        uint32_t c[3] = {};
        if (cells) cudaMemcpyAsync(c, st->gcells, 12, cudaMemcpyDeviceToHost, st->stream);
        if (cudaStreamSynchronize(st->stream) != cudaSuccess) return false;
        if (cells)
            for (int k = 0; k < 3; k++) cells[k] += c[k];
    }
    return true;
}
bool CudaSeq::init(const std::vector<CudaSeqStep> &steps, int scheme, uint32_t capacity) {
    st = new CudaSeqState;
    st->nsteps = int(steps.size());
    st->scheme = scheme;
    st->cap = capacity;
    if (steps.empty() || steps.size() > MAXSTEP) return false;
    bool ok = cudaStreamCreateWithFlags(&st->stream, cudaStreamNonBlocking) == cudaSuccess &&
              cudaMalloc(&st->steps, steps.size() * sizeof(CudaSeqStep)) == cudaSuccess &&
              cudaMalloc(&st->count, (MAXSTEP + 1) * 4) == cudaSuccess &&
              cudaMallocHost(&st->hcount, (MAXSTEP + 1) * 4) == cudaSuccess &&
              cudaMallocHost(&st->hidx, size_t(capacity) * 8) == cudaSuccess &&
              cudaMallocHost(&st->hacc, size_t(capacity) * 4) == cudaSuccess;
    for (int q = 0; q < 2; q++)
        ok = ok && cudaMalloc(&st->idx[q], size_t(capacity) * 8) == cudaSuccess &&
             cudaMalloc(&st->acc[q], size_t(capacity) * 4) == cudaSuccess;
    if (!ok) return false;
    st->level = new float[MAXSTEP];
    std::fill(st->level, st->level + MAXSTEP, -1e30f);
    return cudaMemcpy(st->steps, steps.data(), steps.size() * sizeof(CudaSeqStep), cudaMemcpyHostToDevice) == cudaSuccess;
}
void CudaSeq::levels(const std::vector<float> &level) {
    for (int s = 0; s < st->nsteps; s++) st->level[s] = level[s];
}
bool CudaSeq::sample(uint64_t base, uint32_t n, const std::vector<float> &fy, std::vector<float> &val) {
    float *f = nullptr, *v = nullptr;
    const size_t bytes = size_t(n) * st->nsteps * 4;
    val.resize(size_t(n) * st->nsteps);
    if (cudaMalloc(&f, bytes) != cudaSuccess || cudaMalloc(&v, bytes) != cudaSuccess) return false;
    cudaMemcpy(f, fy.data(), bytes, cudaMemcpyHostToDevice);
    sample_kernel<<<std::min<uint32_t>(4096, (n + LANES - 1) / LANES), LANES, COL_BYTES, st->stream>>>(st->steps, st->nsteps,
                                                                                                       st->scheme, base, n, f, v);
    cudaStreamSynchronize(st->stream);
    const bool ok = cudaMemcpy(val.data(), v, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    cudaFree(f);
    cudaFree(v);
    return ok;
}
bool CudaSeq::run(const uint64_t *card, uint32_t n, std::vector<uint64_t> &out, std::vector<float> &sum,
                  std::vector<uint64_t> &in) {
    if (!n) return true;
    if (n > st->cap) return false;
    in.resize(st->nsteps);
    cudaMemsetAsync(st->count, 0, (MAXSTEP + 1) * 4, st->stream);
    card_on(CARD_CUTS, st->stream);
    uint32_t blocks = std::min<uint32_t>(2048, (n + LANES - 1) / LANES);
    for (int s = 0; s < st->nsteps; s++)
        step_kernel<<<blocks, LANES, COL_BYTES, st->stream>>>(
            st->steps, s, st->scheme, st->level[s], s ? st->idx[(s + 1) & 1] : card, s ? st->acc[(s + 1) & 1] : nullptr,
            s ? st->count + s - 1 : nullptr, n, st->idx[s & 1], st->acc[s & 1], st->count + s);
    card_off();
    cudaMemcpyAsync(st->hcount, st->count, st->nsteps * 4, cudaMemcpyDeviceToHost, st->stream);
    if (cudaStreamSynchronize(st->stream) != cudaSuccess) return false;
    in[0] += n;
    for (int s = 1; s < st->nsteps; s++) in[s] += st->hcount[s - 1];
    const uint32_t m = st->hcount[st->nsteps - 1];
    const int q = (st->nsteps - 1) & 1;
    if (!m) return true;
    cudaMemcpyAsync(st->hidx, st->idx[q], size_t(m) * 8, cudaMemcpyDeviceToHost, st->stream);
    cudaMemcpyAsync(st->hacc, st->acc[q], size_t(m) * 4, cudaMemcpyDeviceToHost, st->stream);
    if (cudaStreamSynchronize(st->stream) != cudaSuccess) return false;
    out.insert(out.end(), st->hidx, st->hidx + m);
    sum.insert(sum.end(), st->hacc, st->hacc + m);
    return true;
}
CudaSeq::~CudaSeq() {
    if (st) {
        for (int q = 0; q < 2; q++) {
            cudaFree(st->idx[q]);
            cudaFree(st->acc[q]);
        }
        for (float *p : st->shape) cudaFree(p);
        if (st->widx) cudaFree(st->widx);
        if (st->wval) cudaFree(st->wval);
        if (st->oct) cudaFree(st->oct);
        if (st->wsteps) cudaFree(st->wsteps);
        if (st->gsteps) cudaFree(st->gsteps);
        if (st->gpar) cudaFree(st->gpar);
        if (st->goct) cudaFree(st->goct);
        if (st->gcells) cudaFree(st->gcells);
        if (st->jsteps) cudaFree(st->jsteps);
        if (st->jpar) cudaFree(st->jpar);
        if (st->joct) cudaFree(st->joct);
        if (st->jout) cudaFree(st->jout);
        cudaFree(st->steps);
        cudaFree(st->count);
        if (st->hcount) cudaFreeHost(st->hcount);
        if (st->hidx) cudaFreeHost(st->hidx);
        if (st->hacc) cudaFreeHost(st->hacc);
        if (st->stream) cudaStreamDestroy(st->stream);
        delete[] st->level;
        delete st;
    }
}
}
#ifdef OCT_SYNTH
namespace octavian {
void synth_card_seq(const GSynthTab &t) { synth_set(t); }
}
#endif
