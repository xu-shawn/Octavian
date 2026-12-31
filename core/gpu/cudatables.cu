#include <utility>
// core/gpu/cudatables.cu: see cudatables.h.
#include "cudatables.h"
#include "../blurshape.hpp"
#include "cardbusy.h"
#include "fastperm.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <map>
#include <cstring>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <array>
#include <set>
#include <string>
#include <type_traits>

namespace octavian {
// one octave of one stack (and its offsets split for float)
struct GOct {
    uint8_t p[256];
    double ox, oy, oz, fy, vy;
    int iy;
    int oxi, ozi;
    float oxf, ozf, fyf, vyf;
};

struct CudaTablesState {
    std::vector<CudaTerm> terms;
    int amp_terms = 0, sub = 2, batch = 64, scheme = 0;
    int64_t period = 0, ra = 0, rb = 0;
    CudaTerm *dterms = nullptr;
    GOct *doct = nullptr;
    uint64_t *didx = nullptr;
    float *dbuf = nullptr, *dsum = nullptr, *dmax = nullptr;
    // (build_fast's kernels go there: the default stream lets no other tabler's kernel run beside them)
    cudaStream_t s = nullptr;
    // (half: build() leaves 16-bit floats: the lean scan's tables)
    size_t buf_floats = 0;
    bool half = false;
    // (sigma, n) -> the kernel's weights on the card, radius
    std::map<std::pair<double, int>, std::pair<float *, int>> blur_w;
    // sigma in lattice cells -> the exact blur's shape on the card, radius
    std::map<std::pair<double, int>, std::pair<float2 *, int>> shapes;
    // (the worth by k_seqtab, 2: and by the tables too, to compare; its room: 16-bit cells)
    int sequences = 0;
    float *seq_buf[2] = {};
    size_t seq_cells = 0;
    bool fast = true; // the tables by lattice cells where their shapes allow it
    // the exact blurs by k_corners (0: by k_exact, to compare)
    bool corners = !getenv("OCTAVIAN_CORNERS") || atoi(getenv("OCTAVIAN_CORNERS"));
    // the tables in double (as the CPU's, slow on most cards) or float (the default)
    bool fp64 = false;
    // the scan: the copies (per A cell: offset and count into cw, cb), its parameters, its buffers
    int *coff = nullptr, *cn = nullptr, *cw = nullptr, *cb = nullptr;
    int maxcop = 0;
    std::vector<int> hcoff, hcn, hcw, hcb;
    double fa = 0.01;
    int stride = 1, keep = 0;
    float *dA = nullptr, *rowmax = nullptr, *browmax = nullptr, *tvals = nullptr;
    int *rowtop = nullptr, *rowcnt = nullptr;
    unsigned *hist = nullptr, *ncand = nullptr, *dkeys = nullptr;
    CudaCand *cand = nullptr, *cand2 = nullptr;
    float *cscore = nullptr;
    size_t cap = 0, tcap = 0;
    int *dcells = nullptr, *rowfirst = nullptr;
    double prof[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t prof_n = 0;
    int profile = 0;
    // the band scan: per band its terms, centre, half; the slope radius; its tables (A, B per band) and slope costs
    int nband = 0;
    std::pair<int, int> bterms[2];
    double bcentre[2], bhalf[2], band_r = 0;
    // sel, bn, bsites: the band scan without the host, its cuts, a batch's counts (4 a world) and places
    // (OCTAVIAN_SCAN_PROFILE=N: each phase's time, printed every N seeds)
    float *bA[2] = {nullptr, nullptr}, *bB[2] = {nullptr, nullptr}, *SA = nullptr, *SB = nullptr, *bcost = nullptr,
          *svals = nullptr;
    int *bcells = nullptr;
    size_t bcap = 0;
    struct CardSel *sel = nullptr;
    unsigned *bn = nullptr;
    CudaSite *bsites = nullptr;
    // the fine score: its terms and octaves, the bucket hash, the places and their scores
    int nfine = 0, fbucket = 0, fstep = 0, fhalf = 0, fsites = 0, fnband = 0;
    CudaTerm *fterms = nullptr;
    GOct *foct = nullptr;
    unsigned long long *fhash = nullptr;
    CudaSite *fs1 = nullptr, *fs2 = nullptr;
    float *fval = nullptr;
    static constexpr unsigned FCAP = 1u << 18, FSLOTS = 1u << 20, BPASS = 16;
    // the whole scan without the host (quick_batch): the card's own thresholds, its histogram, the sites of a batch
    cudaStream_t qs = nullptr;
    struct Quick *qk = nullptr;
    unsigned *qhist = nullptr;
    CudaSite *qsites = nullptr;
    unsigned *qn = nullptr;
    unsigned qcap = 0, qcand = 0;
    float qrange = 1;
    int qper = 0, qrowcap = 0; // qper: worlds a launch
    unsigned short *qrowtop = nullptr;
    int *qrowcnt = nullptr;
    float *qrowmax = nullptr, *qbrowmax = nullptr;
    CudaCand *qcands = nullptr;
    unsigned long long *qhash = nullptr;
    GOct *qoct = nullptr;
    std::vector<CudaSite> hsites;
};
struct Quick {
    float qa, t0;
    unsigned ncand;
};
struct CardSel {
    uint32_t prefix, pmask;
    size_t n, q;
    float t;
    int on;
}; // (k_selinit)

namespace {
struct R {
    uint64_t a, b;
#ifdef OCT_SYNTH // (core/gpu/synthrng.cuh)
    const GSynthOct *syn = nullptr;
    int at = -1;
    __device__ bool synth() {
        if (at < 0) {
            syn = synth_find(a, b);
            at = 0;
        }
        return syn;
    }
#define SYNTH_NEXT                                                                                                               \
    if (synth()) return synth_draw(syn, at++);
#else
#define SYNTH_NEXT
#endif
    __device__ static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    __device__ uint64_t next() {
        SYNTH_NEXT const uint64_t r = rotl(a + b, 17) + a;
        b ^= a;
        a = rotl(a, 49) ^ b ^ (b << 21);
        b = rotl(b, 28);
        return r;
    }
    __device__ double uniform() { return double(next() >> 11) * 0x1p-53; }
    __device__ uint32_t bounded(uint32_t n) {
        uint64_t r = uint64_t(uint32_t(next())) * n;
        if (uint32_t(r) < n)
            while (uint32_t(r) < uint32_t(-n) % n) r = uint64_t(uint32_t(next())) * n;
        return uint32_t(r >> 32);
    }
};
__device__ uint64_t gmix(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
__device__ double gfade(double t) { return t * t * t * (t * (t * 6. - 15.) + 10.); }
__device__ double glerp(double t, double a, double b) { return a + t * (b - a); }
__device__ double ggrad(unsigned h, double x, double y, double z) {
    const double gx[16] = {1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0, 1, 0, -1, 0};
    const double gy[16] = {1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1};
    const double gz[16] = {0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1, 0, 1, 0, -1};
    h &= 15;
    return gx[h] * x + gy[h] * y + gz[h] * z;
}
// Perlin::sample at (x, 0, z)
__device__ double gsample(const GOct &o, double x, double z) {
    x += o.ox;
    z += o.oz;
    const double bx = floor(x), bz = floor(z);
    const int ix = int(bx), iz = int(bz);
    x -= bx;
    z -= bz;
    const int jy = o.iy;
    const double dy = o.fy, ty = o.vy;
    auto hash = [&](int dx, int dyy, int dz) {
        const int a = o.p[(ix + dx) & 255];
        const int b = o.p[(a + jy + dyy) & 255];
        return o.p[(b + iz + dz) & 255];
    };
    const double tx = gfade(x), tz = gfade(z);
    const double zlo = glerp(ty, glerp(tx, ggrad(hash(0, 0, 0), x, dy, z), ggrad(hash(1, 0, 0), x - 1, dy, z)),
                             glerp(tx, ggrad(hash(0, 1, 0), x, dy - 1, z), ggrad(hash(1, 1, 0), x - 1, dy - 1, z)));
    const double zhi = glerp(ty, glerp(tx, ggrad(hash(0, 0, 1), x, dy, z - 1), ggrad(hash(1, 0, 1), x - 1, dy, z - 1)),
                             glerp(tx, ggrad(hash(0, 1, 1), x, dy - 1, z - 1), ggrad(hash(1, 1, 1), x - 1, dy - 1, z - 1)));
    return glerp(tz, zlo, zhi);
}
// thread (seed s, term t, stack side): the octave, made as Perlin::init makes it
__global__ void k_octaves(const uint64_t *idx, int nseeds, const CudaTerm *terms, int nterms, int scheme, GOct *out) {
    __shared__ uint32_t words[128 * 65]; // (blocks of 128 threads or fewer)
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= nseeds * nterms * 2) return;
    const int s = g / (nterms * 2), t = (g / 2) % nterms, side = g % 2;
    const uint64_t k = idx[s];
    const uint64_t seed = scheme == 0 ? (k * 0x9e3779b97f4a7c15ULL) ^ 0x6a09e667f3bcc909ULL : scheme == 1 ? gmix(k) : k;
    const uint64_t x = seed ^ 0x6a09e667f3bcc909ULL;
    R w{gmix(x), gmix(x + 0x9e3779b97f4a7c15ULL)};
    const uint64_t lo = w.next(), hi = w.next();
    const CudaTerm &T = terms[t];
    R root{lo ^ T.na, hi ^ T.nb};
    uint64_t ra = 0, rb = 0;
    for (int q = 0; q <= side; q++) {
        ra = root.next();
        rb = root.next();
    }
    R r{ra ^ T.slo, rb ^ T.shi};
    GOct &o = out[g];
    o.ox = r.uniform() * 256;
    o.oy = r.uniform() * 256;
    o.oz = r.uniform() * 256;
    // (65: the threads' tables in different banks)
    {
        uint32_t *w = words + threadIdx.x * 65;
        fast_perm(FastRng(r.a, r.b), w);
        for (int i = 0; i < 64; i++) reinterpret_cast<uint32_t *>(o.p)[i] = w[i];
    }
    o.iy = int(floor(o.oy));
    o.fy = o.oy - floor(o.oy);
    o.vy = gfade(o.fy);
    o.oxi = int(floor(o.ox));
    o.ozi = int(floor(o.oz));
    o.oxf = float(o.ox - floor(o.ox));
    o.ozf = float(o.oz - floor(o.oz));
    o.fyf = float(o.fy);
    o.vyf = float(o.vy);
}
// the same sample in float: the input's integer part is kept exact (the input i * res * frequency is a dyadic number,
// exact in float; the octave's offset is split into its integer part and a float fraction), so only the Perlin
// arithmetic itself rounds (~1e-6 against the double sample)
// (no switch: with 16 cases the threads of a warp take turns)
__device__ __forceinline__ float fgrad(unsigned h, float x, float y, float z) { return fp_grad(h, x, y, z); }
__device__ __forceinline__ float ffade(float t) { return t * t * t * (t * (t * 6.f - 15.f) + 10.f); }
__device__ __forceinline__ float flerp(float t, float a, float b) { return a + t * (b - a); }
__device__ float fsample(const GOct &o, float xs, float zs) {
    const float bx = floorf(xs), bz = floorf(zs);
    int ix = int(bx) + o.oxi, iz = int(bz) + o.ozi;
    float x = (xs - bx) + o.oxf, z = (zs - bz) + o.ozf;
    if (x >= 1.f) {
        x -= 1.f;
        ix++;
    }
    if (z >= 1.f) {
        z -= 1.f;
        iz++;
    }
    const int jy = o.iy;
    const float dy = o.fyf, ty = o.vyf;
    const int a0 = o.p[ix & 255], a1 = o.p[(ix + 1) & 255];
    const int b00 = o.p[(a0 + jy) & 255], b01 = o.p[(a0 + jy + 1) & 255], b10 = o.p[(a1 + jy) & 255],
              b11 = o.p[(a1 + jy + 1) & 255];
    const float tx = ffade(x), tz = ffade(z);
    const float zlo =
        flerp(ty, flerp(tx, fgrad(o.p[(b00 + iz) & 255], x, dy, z), fgrad(o.p[(b10 + iz) & 255], x - 1, dy, z)),
              flerp(tx, fgrad(o.p[(b01 + iz) & 255], x, dy - 1, z), fgrad(o.p[(b11 + iz) & 255], x - 1, dy - 1, z)));
    const float zhi = flerp(
        ty, flerp(tx, fgrad(o.p[(b00 + iz + 1) & 255], x, dy, z - 1), fgrad(o.p[(b10 + iz + 1) & 255], x - 1, dy, z - 1)),
        flerp(tx, fgrad(o.p[(b01 + iz + 1) & 255], x, dy - 1, z - 1), fgrad(o.p[(b11 + iz + 1) & 255], x - 1, dy - 1, z - 1)));
    return flerp(tz, zlo, zhi);
}
// one table cell of seed s, stack side, at resolution res: the sum of terms [t0, t1) (weight coef * weight * factor folded)
__global__ void k_table(int nseeds, const CudaTerm *terms, int nterms, int t0, int t1, const GOct *oct, int side, int n,
                        double res, float *out) {
    const size_t g = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t cells = size_t(n) * n;
    if (g >= cells * nseeds) return;
    const int s = int(g / cells);
    const int j = int((g % cells) / n), i = int(g % n);
    double v = 0;
    for (int t = t0; t < t1; t++) {
        const GOct &o = oct[(size_t(s) * nterms + t) * 2 + side];
        v += terms[t].coef * terms[t].weight * gsample(o, i * res * terms[t].frequency, j * res * terms[t].frequency);
    }
    out[g] = float(v);
}
// float: one block of threads a table row (of a seed): each term's permutation is copied into shared memory first, so a
// sample's lookups never leave the block (reading them from global memory was ~90% of a table's time on older cards)
__device__ __forceinline__ float ssample(const uint8_t *p, int jy, float dy, float ty, int ix, int iz, float x, float z) {
    const int a0 = p[ix & 255], a1 = p[(ix + 1) & 255];
    const int b00 = p[(a0 + jy) & 255] + iz, b01 = p[(a0 + jy + 1) & 255] + iz, b10 = p[(a1 + jy) & 255] + iz,
              b11 = p[(a1 + jy + 1) & 255] + iz;
    const float tx = ffade(x), tz = ffade(z);
    const float zlo = flerp(ty, flerp(tx, fgrad(p[b00 & 255], x, dy, z), fgrad(p[b10 & 255], x - 1, dy, z)),
                            flerp(tx, fgrad(p[b01 & 255], x, dy - 1, z), fgrad(p[b11 & 255], x - 1, dy - 1, z)));
    const float zhi =
        flerp(ty, flerp(tx, fgrad(p[(b00 + 1) & 255], x, dy, z - 1), fgrad(p[(b10 + 1) & 255], x - 1, dy, z - 1)),
              flerp(tx, fgrad(p[(b01 + 1) & 255], x, dy - 1, z - 1), fgrad(p[(b11 + 1) & 255], x - 1, dy - 1, z - 1)));
    return flerp(tz, zlo, zhi);
}
__global__ void k_table32(int nseeds, const CudaTerm *terms, int nterms, int t0, int t1, const GOct *oct, int side, int n,
                          double res, float *out) {
    const int s = blockIdx.x / n, j = blockIdx.x % n;
    if (s >= nseeds) return;
    __shared__ uint32_t pw[64];
    const uint8_t *p = reinterpret_cast<const uint8_t *>(pw);
    float *row = out + (size_t(s) * n + j) * n;
    const int m = (n + blockDim.x - 1) / blockDim.x; // cells a thread
    float v[16];
    for (int q = 0; q < m && q < 16; q++) v[q] = 0;
    for (int t = t0; t < t1; t++) {
        const GOct &o = oct[(size_t(s) * nterms + t) * 2 + side];
        const float rf = float(res * terms[t].frequency), k = float(terms[t].coef * terms[t].weight);
        __syncthreads();
        if (threadIdx.x < 64) pw[threadIdx.x] = reinterpret_cast<const uint32_t *>(o.p)[threadIdx.x];
        __syncthreads();
        const int jy = o.iy, oxi = o.oxi, ozi = o.ozi;
        const float dy = o.fyf, ty = o.vyf, oxf = o.oxf, ozf = o.ozf;
        const float zs = float(j) * rf, bz = floorf(zs);
        int iz = int(bz) + ozi;
        float z = (zs - bz) + ozf;
        if (z >= 1.f) {
            z -= 1.f;
            iz++;
        }
        for (int q = 0, i = threadIdx.x; i < n; q++, i += blockDim.x) {
            const float xs = float(i) * rf, bx = floorf(xs);
            int ix = int(bx) + oxi;
            float x = (xs - bx) + oxf;
            if (x >= 1.f) {
                x -= 1.f;
                ix++;
            }
            v[q] += k * ssample(p, jy, dy, ty, ix, iz, x, z);
        }
    }
    for (int q = 0, i = threadIdx.x; i < n; q++, i += blockDim.x) row[i] = v[q];
}
// a periodic Gaussian blur along rows (dir 0) or columns (dir 1) of nseeds n x n tables
__global__ void k_blur(const float *in, float *out, int nseeds, int n, int dir, const float *w, int r) { // (r <= n / 2)
    // (32 bits, and no division a term: they took longer than the reads)
    const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x, cells = uint32_t(n) * n;
    const uint32_t s = g / cells;
    if (s >= uint32_t(nseeds)) return;
    const uint32_t c = g - s * cells;
    const int j = int(c / n), i = int(c) - j * n;
    const float *t = in + size_t(s) * cells;
    float acc = 0;
    for (int d = -r; d <= r; d++) {
        int ii = i, jj = j;
        int &m = dir == 0 ? ii : jj;
        m += d;
        if (m < 0) m += n;
        else if (m >= n) m -= n;
        acc += w[d + r] * t[size_t(jj) * n + ii];
    }
    out[g] = acc;
}
__global__ void k_add(const float *in, float *acc, size_t m) {
    const size_t g = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g < m) acc[g] += in[g];
}
__global__ void k_max(const float *in, int nseeds, size_t cells, float *out) { // one block a seed
    __shared__ float m[256];
    const int s = blockIdx.x;
    float v = -3e38f;
    for (size_t c = threadIdx.x; c < cells; c += blockDim.x) v = fmaxf(v, in[size_t(s) * cells + c]);
    m[threadIdx.x] = v;
    __syncthreads();
    for (int h = blockDim.x / 2; h > 0; h /= 2) {
        if (threadIdx.x < h) m[threadIdx.x] = fmaxf(m[threadIdx.x], m[threadIdx.x + h]);
        __syncthreads();
    }
    if (threadIdx.x == 0) out[s] = m[0];
}
__global__ void k_worth(const float *in, int nseeds, size_t cells, float tilt,
                        float *out) { // one block a seed: ln mean exp(tilt v)
    __shared__ float m[256];
    const int s = blockIdx.x;
    float v = 0;
    for (size_t c = threadIdx.x; c < cells; c += blockDim.x) v += expf(tilt * in[size_t(s) * cells + c]);
    m[threadIdx.x] = v;
    __syncthreads();
    for (int h = blockDim.x / 2; h > 0; h /= 2) {
        if (threadIdx.x < h) m[threadIdx.x] += m[threadIdx.x + h];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[s] = logf(m[0] / float(cells));
}
// ---- the same tables faster. A table's step is a dyadic part of an octave's lattice cell (or a multiple), so
//  - all its cells have one of K = max(1, 1 / rf) fractions an axis: a corner's gradient product with its weight is one
//    of 16 numbers a fraction, made once;
//  - an octave repeats after 256 of its cells: only (256 K / mult)^2 cells of it differ, however large the table;
//  - one thread a lattice column keeps its hashes from row to row, and gives its right-hand part to its neighbour.
// The rows of a block are blurred in shared memory before they are written; the columns are blurred by k_cols from
// strips in shared memory.
struct Blur {
    int r;
    float w[33];
}; // (the weights of -r..r are symmetric: w[d] of +-d)
// {left, right} parts a corner row (cy, cz) and gradient, at x fraction q: W[q * 64 + (cy * 2 + cz) * 16 + h]
__device__ __forceinline__ float2 lat_weight(int e, float x, float dy, float z, float ty, float k) {
    const int h = e & 15, cz = e >> 4 & 1, cy = e >> 5 & 1;
    const float tx = ffade(x), tz = ffade(z), w = k * (cy ? ty : 1.f - ty) * (cz ? tz : 1.f - tz);
    return {w * (1.f - tx) * fgrad(h, x, dy - cy, z - cz), w * tx * fgrad(h, x - 1.f, dy - cy, z - cz)};
}
// one block: the terms [t0, t1) of a seed (all of one step and blur), R = 8 / K rows of one z fraction, blurred along x
template <int K>
__global__ void k_rows(int nterms, const CudaTerm *terms, int t0, int t1, const GOct *oct, int side, int mult, double res, Blur B,
                       float *out) {
    // (blocks a seed: K z fractions, their rows R at a time)
    constexpr int R = 8 / K;
    const int n = 256 * K / mult, per = 256 / mult / R * K;
    const int s = blockIdx.x / per, c = blockIdx.x % per, zq = c % K, m0 = c / K * R, X = threadIdx.x;
    __shared__ uint32_t pw[64];
    __shared__ float2 W[K * 64];
    __shared__ float ex[K][256];
    __shared__ float buf[R][256 * K];
    const uint8_t *p = reinterpret_cast<const uint8_t *>(pw);
    for (int t = t0; t < t1; t++) {
        const GOct &o = oct[(size_t(s) * nterms + t) * 2 + side];
        const float k = float(terms[t].coef * terms[t].weight);
        (void)res;
        __syncthreads();
        if (X < 64) pw[X] = reinterpret_cast<const uint32_t *>(o.p)[X];
        float z = float(zq) / K + o.ozf;
        int Z = m0 * mult + o.ozi;
        if (z >= 1.f) {
            z -= 1.f;
            Z++;
        }
        const float oxf = o.oxf;
        const int oxi = o.oxi;
        for (int e = X; e < K * 64; e += 256) {
            float x = float(e >> 6) / K + oxf;
            if (x >= 1.f) x -= 1.f;
            W[e] = lat_weight(e & 63, x, o.fyf, z, o.vyf, k);
        }
        __syncthreads();
        const int a = p[X] + o.iy;
        const int b0 = p[a & 255], b1 = p[(a + 1) & 255];
        int h00 = p[(b0 + Z) & 255] & 15, h10 = p[(b1 + Z) & 255] & 15;
        for (int i = 0; i < R; i++) {
            const int h01 = p[(b0 + Z + 1) & 255] & 15, h11 = p[(b1 + Z + 1) & 255] & 15;
            float l[K];
            for (int q = 0; q < K; q++) {
                const float2 *w = W + q * 64;
                const float2 u0 = w[h00], u1 = w[16 + h01], u2 = w[32 + h10], u3 = w[48 + h11];
                l[q] = (u0.x + u1.x) + (u2.x + u3.x);
                ex[q][X] = (u0.y + u1.y) + (u2.y + u3.y);
            }
            __syncthreads();
            for (int q = 0; q < K; q++) {
                const int m = (X - oxi - (float(q) / K + oxf >= 1.f ? 1 : 0)) & 255;
                const float v = l[q] + ex[q][(X + 1) & 255];
                if (m % mult == 0) {
                    float &y = buf[i][m / mult * K + q];
                    y = t == t0 ? v : y + v;
                }
            }
            __syncthreads();
            if (mult == 1) {
                h00 = h01;
                h10 = h11;
                Z++;
            } else {
                Z += mult;
                h00 = p[(b0 + Z) & 255] & 15;
                h10 = p[(b1 + Z) & 255] & 15;
            }
        }
    }
    for (int i = 0; i < R; i++) {
        float *row = out + (size_t(s) * n + (m0 + i) * K + zq) * n;
        for (int j = X; j < n; j += 256) {
            float acc = B.w[0] * buf[i][j];
            for (int d = 1; d <= B.r; d++) acc += B.w[d] * (buf[i][(j - d) & (n - 1)] + buf[i][(j + d) & (n - 1)]);
            row[j] = acc;
        }
    }
}
// the columns of nseeds un x un tables blurred, and the smaller (periodic) tables added: a block takes 32 columns of 64 rows
// (half: the tables are of 16-bit floats; half_out: so is the one made. What a table takes is then mostly the card's
// memory, and a value is as good to 1/2048 of itself)
constexpr int ADDS = 11;
struct Adds {
    int n, half, half_out;
    const float *t[ADDS];
    int side[ADDS];
};
__device__ __forceinline__ float cell_at(const float *t, size_t i, int half) {
    return half ? __half2float(reinterpret_cast<const __half *>(t)[i]) : t[i];
}
__device__ __forceinline__ void cell_put(float *t, size_t i, int half, float v) {
    if (half) reinterpret_cast<__half *>(t)[i] = __float2half(v);
    else t[i] = v;
}
// what the smaller tables add to a cell. (Constant indices, every one tried in turn: an argument's array indexed at run
// time is first copied to the card's memory and read from there, which took more time than all the rest of a table)
__device__ __forceinline__ float add_all(const Adds &A, int s, int j, int i) {
    float z = 0;
#pragma unroll
    for (int g = 0; g < ADDS; g++) {
        if (g >= A.n) break;
        const int u = A.side[g];
        z += cell_at(A.t[g], unsigned((s * u + (j & (u - 1))) * u + (i & (u - 1))), A.half);
    }
    return z;
}
__global__ void k_cols(const float *in, float *out, int n, Blur B, Adds A) {
    constexpr int W = 32, H = 64;
    const int nx = n / W, ny = n / H, s = blockIdx.x / (nx * ny), b = blockIdx.x % (nx * ny), x0 = b % nx * W, y0 = b / nx * H;
    const size_t cells = size_t(n) * n;
    __shared__ float v[(H + 2 * 32) * W];
    const float *t = in + s * cells;
    for (int e = threadIdx.x; e < (H + 2 * B.r) * W; e += blockDim.x)
        v[e] = t[size_t((y0 - B.r + e / W) & (n - 1)) * n + x0 + e % W];
    __syncthreads();
    for (int e = threadIdx.x; e < H * W; e += blockDim.x) {
        const float *c = v + e + B.r * W;
        float acc = B.w[0] * c[0];
        for (int d = 1; d <= B.r; d++) acc += B.w[d] * (c[-d * W] + c[d * W]);
        const int j = y0 + e / W, i = x0 + e % W;
        acc += add_all(A, s, j, i);
        out[s * cells + size_t(j) * n + i] = acc;
    }
}
// the amplitude screen of one term: a block makes one stack's whole table row by row, blurs it in shared memory (the
// last 2 r + 1 rows in a ring) and keeps its largest value
template <int K, int RING> __global__ void k_screen(int nseeds, const CudaTerm *terms, const GOct *oct, Blur B, float *out) {
    constexpr int N = 256 * K;
    const int g = blockIdx.x, X = threadIdx.x;
    if (g >= nseeds * 2) return; // (2 r + 1 <= RING)
    __shared__ uint32_t pw[64];
    __shared__ float2 W[K * K * 64];
    __shared__ float ex[K][256];
    __shared__ float line[N];
    __shared__ float ring[RING][N];
    const uint8_t *p = reinterpret_cast<const uint8_t *>(pw);
    const GOct &o = oct[g];
    const float k = float(terms[0].coef * terms[0].weight), oxf = o.oxf, ozf = o.ozf, dy = o.fyf, ty = o.vyf;
    const int oxi = o.oxi, iy = o.iy;
    if (X < 64) pw[X] = reinterpret_cast<const uint32_t *>(o.p)[X];
    for (int e = X; e < K * K * 64; e += 256) {
        float x = float((e >> 6) % K) / K + oxf, z = float((e >> 6) / K) / K + ozf;
        if (x >= 1.f) x -= 1.f;
        if (z >= 1.f) z -= 1.f;
        W[e] = lat_weight(e & 63, x, dy, z, ty, k);
    }
    __syncthreads();
    const int a = p[X] + iy;
    const int b0 = p[a & 255], b1 = p[(a + 1) & 255];
    const int r = B.r;
    float best = -3e38f;
    int have = -1000000, h00 = 0, h10 = 0, h01 = 0, h11 = 0;
    for (int j = 0; j < N + 2 * r; j++) {
        const int zq = j % K, Z = j / K + o.ozi + (float(zq) / K + ozf >= 1.f ? 1 : 0);
        if (Z != have) {
            if (Z == have + 1) {
                h00 = h01;
                h10 = h11;
            } else {
                h00 = p[(b0 + Z) & 255] & 15;
                h10 = p[(b1 + Z) & 255] & 15;
            }
            h01 = p[(b0 + Z + 1) & 255] & 15;
            h11 = p[(b1 + Z + 1) & 255] & 15;
            have = Z;
        }
        float l[K];
        for (int q = 0; q < K; q++) {
            const float2 *w = W + (zq * K + q) * 64;
            const float2 u0 = w[h00], u1 = w[16 + h01], u2 = w[32 + h10], u3 = w[48 + h11];
            l[q] = (u0.x + u1.x) + (u2.x + u3.x);
            ex[q][X] = (u0.y + u1.y) + (u2.y + u3.y);
        }
        __syncthreads();
        for (int q = 0; q < K; q++)
            line[((X - oxi - (float(q) / K + oxf >= 1.f ? 1 : 0)) & 255) * K + q] = l[q] + ex[q][(X + 1) & 255];
        __syncthreads();
        for (int i = X; i < N; i += 256) {
            float acc = B.w[0] * line[i];
            for (int d = 1; d <= r; d++) acc += B.w[d] * (line[(i - d) & (N - 1)] + line[(i + d) & (N - 1)]);
            ring[j & (RING - 1)][i] = acc;
        }
        __syncthreads();
        if (j >= 2 * r)
            for (int i = X; i < N; i += 256) {
                float acc = B.w[0] * ring[(j - r) & (RING - 1)][i];
                for (int d = 1; d <= r; d++)
                    acc += B.w[d] * (ring[(j - r - d) & (RING - 1)][i] + ring[(j - r + d) & (RING - 1)][i]);
                best = fmaxf(best, acc);
            }
        __syncthreads();
    }
    line[X] = best;
    __syncthreads();
    for (int h = 128; h > 0; h /= 2) {
        if (X < h) line[X] = fmaxf(line[X], line[X + h]);
        __syncthreads();
    }
    if (X == 0) out[g] = line[0];
}
// ---- the exact blur (core/tables.hpp, add_blurred_octave): a block makes 16 columns of the terms [t0, t1) of one seed
// and stack (all of one step and blur): first the 256 corner rows summed along x, in shared memory, then the columns.
// shape: p0, p1 blurred, PER entries a lattice cell from -r on. A term is added to what the block wrote before, the
// last one with the smaller tables on top. (shape: the one for x, behind it the one for z: a slope takes its derivative
// along one)
constexpr int XW = 16, XTAPS = 32, XPER = 512; // (BlurShape::PER; 2 r K <= XTAPS)
template <int K>
__global__ void k_exact(int nterms, const CudaTerm *terms, int t0, int t1, const GOct *oct, int side, int n, int mult, int r,
                        const float2 *shape, Adds A, float *out) {
    const int strips = n / XW, s = blockIdx.x / strips, x0 = blockIdx.x % strips * XW, X = threadIdx.x, D = blockDim.x, T = 2 * r;
    float *tab = out + size_t(s) * n * n;
    __shared__ uint32_t pw[64];
    __shared__ uint16_t two[256];
    __shared__ float2 U[XTAPS * 32], V[XTAPS], S[256 * XW];
    const uint8_t *p = reinterpret_cast<const uint8_t *>(pw);
    auto at = [&](float u, const float2 *shape) {
        const float f = (u + float(r)) * XPER;
        int i = int(f);
        i = i < 0 ? 0 : i > 2 * r * XPER - 1 ? 2 * r * XPER - 1 : i;
        const float w = f - float(i);
        const float2 a = shape[i], b = shape[i + 1];
        return float2{a.x + w * (b.x - a.x), a.y + w * (b.y - a.y)};
    };
    for (int t = t0; t < t1; t++) {
        const GOct &o = oct[(size_t(s) * nterms + t) * 2 + side];
        const float k = float(terms[t].coef * terms[t].weight), oxf = o.oxf, ozf = o.ozf, dy = o.fyf, ty = o.vyf;
        const int oxi = o.oxi - r + 1, ozi = o.ozi - r + 1, iy = o.iy;
        __syncthreads();
        if (X < 64) pw[X] = reinterpret_cast<const uint32_t *>(o.p)[X];
        // a tap's share of the two sums, by gradient and y corner
        for (int e = X; e < K * T * 32; e += D) {
            const int m = e >> 5, q = m / T, h = e & 15, up = e >> 4 & 1;
            float x = float(q) / K + oxf;
            if (x >= 1.f) x -= 1.f;
            const float2 w = at(x - float(m % T - r + 1), shape);
            const float c = k * (up ? ty : 1.f - ty);
            U[e] = {c * fgrad(h, w.y, (dy - up) * w.x, 0.f), c * fgrad(h, 0.f, 0.f, w.x)};
        }
        if (X < K * T) {
            float z = float(X / T) / K + ozf;
            if (z >= 1.f) z -= 1.f;
            V[X] = at(z - float(X % T - r + 1), shape + 2 * r * XPER + 1);
        }
        __syncthreads();
        for (int e = X; e < 256; e += D) {
            const int a = p[e] + iy;
            two[e] = uint16_t(p[a & 255] | p[(a + 1) & 255] << 8);
        }
        __syncthreads();
        for (int e = X; e < 256 * XW; e += D) {
            const int cz = e / XW, i = x0 + e % XW, q = i % K, c = i / K * mult + oxi + (float(q) / K + oxf >= 1.f ? 1 : 0);
            const float2 *u = U + q * T * 32;
            float a = 0, b = 0;
            for (int m = 0; m < T; m++, u += 32) {
                const unsigned w = two[(c + m) & 255];
                const float2 g = u[p[(w + cz) & 255] & 15], h = u[16 + (p[((w >> 8) + cz) & 255] & 15)];
                a += g.x + h.x;
                b += g.y + h.y;
            }
            S[e] = {a, b};
        }
        __syncthreads();
        for (int e = X; e < n * XW; e += D) {
            const int j = e / XW, col = e % XW, q = j % K, c = j / K * mult + ozi + (float(q) / K + ozf >= 1.f ? 1 : 0);
            const float2 *w = V + q * T;
            float v = 0;
            for (int m = 0; m < T; m++) {
                const float2 g = S[((c + m) & 255) * XW + col];
                v += w[m].x * g.x + w[m].y * g.y;
            }
            float &y = tab[size_t(j) * n + x0 + col];
            if (t > t0) v += y;
            if (t == t1 - 1) v += add_all(A, s, j, x0 + col);
            y = v;
        }
    }
}
// The same faster, for the shapes below. What limits these kernels is the reads of the shared memory, so a corner's
// gradient is made once (both y corners in one sum: its parts along x, y and z), and the blur along z takes none: a
// thread adds a row of corners to the T rows of the table it belongs to, in registers. A block has 256 columns of the
// table (all, if it has fewer) and all of its rows. With a TILT the last term's rows are not written: their exp(tilt v)
// are summed, a sum a block.
constexpr int GRAD = 16;
// a corner's gradient has two parts of +-1, by its hash h: the first along x (h < 8) or y, the second along y (h < 4),
// x (12 and 14) or z. {x, y, z} with c for 1 along x and z, cy along y (as bits)
__device__ __forceinline__ int bit_mask(int bits, int at) {
    int m;
    asm("bfe.s32 %0, %1, %2, 1;" : "=r"(m) : "r"(bits), "r"(at));
    return m;
}
__device__ __forceinline__ float3 gradient(int h, int c, int cy) {
    const int first = h << 31, second = (h << 30) & 0x80000000, my = bit_mask(0x000f, h), mx = bit_mask(0x5000, h),
              high = bit_mask(h, 3);
    return {__int_as_float(((c ^ first) & ~high) | ((c ^ second) & mx)),
            __int_as_float(((cy ^ first) & high) | ((cy ^ second) & my)), __int_as_float((c ^ second) & ~(mx | my))};
}
// an octave's permutation, and the 16 gradients times either y corner's weight
struct Corner {
    uint32_t pw[64];
    float3 G[2 * GRAD];
    float c0, c1, y0, y1;
};
// a column's two y corners, going along z from b0 and b1 on. FEW (tables coarser than the lattice, little else to do):
// the gradients from the bits, for the threads wait for each other at the 16
template <bool FEW> struct Hashes {
    int b0, b1;
    __device__ __forceinline__ float3 corner(const Corner &C) {
        const uint8_t *p = reinterpret_cast<const uint8_t *>(C.pw);
        const int h0 = p[b0++ & 255] & 15, h1 = p[b1++ & 255] & 15;
        float3 u, v;
        if (FEW) {
            u = gradient(h0, __float_as_int(C.c0), __float_as_int(C.y0));
            v = gradient(h1, __float_as_int(C.c1), __float_as_int(C.y1));
        } else {
            u = C.G[h0];
            v = C.G[GRAD + h1];
        }
        return {u.x + v.x, u.y + v.y, u.z + v.z};
    }
};
__device__ __forceinline__ float2 shape_at(const float2 *shape, int r, float u) {
    const float f = (u + float(r)) * XPER;
    int i = int(f);
    i = i < 0 ? 0 : i > 2 * r * XPER - 1 ? 2 * r * XPER - 1 : i;
    const float w = f - float(i);
    const float2 a = shape[i], b = shape[i + 1];
    return {a.x + w * (b.x - a.x), a.y + w * (b.y - a.y)};
}
__device__ __forceinline__ void corner_init(Corner &C, const GOct &o, const CudaTerm &t, int X) {
    if (X < 64) C.pw[X] = reinterpret_cast<const uint32_t *>(o.p)[X];
    if (X < 2 * GRAD) {
        const int h = X & 15, up = X >> 4;
        const float c = float(t.coef * t.weight) * (up ? o.vyf : 1.f - o.vyf);
        C.G[X] = {c * fgrad(h, 1.f, 0.f, 0.f), c * (o.fyf - up) * fgrad(h, 0.f, 1.f, 0.f), c * fgrad(h, 0.f, 0.f, 1.f)};
    }
    if (X == 0) {
        const float k = float(t.coef * t.weight);
        C.c0 = k * (1.f - o.vyf);
        C.c1 = k * o.vyf;
        C.y0 = C.c0 * o.fyf;
        C.y1 = C.c1 * (o.fyf - 1.f);
    }
}
__device__ __forceinline__ void sum_out(float *line, int D, int X, float v, float *out) {
    line[X] = v;
    __syncthreads();
    for (int h = D / 2; h > 0; h /= 2) {
        if (X < h) line[X] += line[X + h];
        __syncthreads();
    }
    if (X == 0) *out = line[0];
}
// a cell of the table every MULT corners: a thread a column of corners, first along z (two sums are left of the three
// parts), then along x (__launch_bounds__: how many blocks an SM should hold, so how many registers a thread may use: 4
// blocks 64, 3 blocks 80. Left alone the compiler takes 96 to 180, two blocks or one, and the card waits: up to 1.9
// times slower)
template <int T, int MULT>
__global__ __launch_bounds__(256, T <= 8 || MULT > 1 ? 4 : 3) void k_corners1(int nterms, const CudaTerm *terms, int t0, int t1,
                                                                              const GOct *oct, int side, const float2 *shape,
                                                                              Adds A, float *out, float tilt, float *sums) {
    // (grid y: a part of the rows, for tables of one term without a tilt)
    constexpr int n = 256 / MULT, r = T / 2, W = (T + MULT - 1) / MULT;
    const int s = blockIdx.x, X = threadIdx.x, R0 = blockIdx.y * (n / gridDim.y), R1 = R0 + n / gridDim.y + W - 1;
    const size_t tab = size_t(s) * n * n;
    float total = 0;
    __shared__ Corner C;
    __shared__ float P[256], Q[256];
    const uint8_t *p = reinterpret_cast<const uint8_t *>(C.pw);
    for (int t = t0; t < t1; t++) {
        const GOct &o = oct[(size_t(s) * nterms + t) * 2 + side];
        const bool last = t == t1 - 1;
        const int ozi = o.ozi - r + 1;
        float2 U[T], V[W * MULT];
        float a[W], b[W];
#pragma unroll
        for (int m = 0; m < T; m++) {
            U[m] = shape_at(shape, r, o.oxf - float(m - r + 1));
            V[m] = shape_at(shape + T * XPER + 1, r, o.ozf - float(m - r + 1));
        }
#pragma unroll
        for (int m = T; m < W * MULT; m++) V[m] = {0.f, 0.f};
#pragma unroll
        for (int i = 0; i < W; i++) a[i] = b[i] = 0;
        __syncthreads();
        corner_init(C, o, terms[t], X);
        __syncthreads();
        const int e = p[(X + o.oxi - r + 1) & 255] + o.iy;
        Hashes<(MULT > 2)> H{p[e & 255] + ozi + R0 * MULT, p[(e + 1) & 255] + ozi + R0 * MULT};
        // MULT rows of corners; the window that began W - 1 steps ago is complete with them
        for (int R = R0; R < R1; R++) {
            const float add =
                last && R - R0 >= W - 1 && X < n ? add_all(A, s, R - W + 1, X) : 0.f; // (asked for well before it is needed)
            float3 g[MULT];
#pragma unroll
            for (int h = 0; h < MULT; h++) g[h] = H.corner(C);
#pragma unroll
            for (int i = W - 1; i >= 0; i--) {
                float x = i ? a[i] : 0.f, y = i ? b[i] : 0.f;
#pragma unroll
                for (int h = 0; h < MULT; h++) {
                    const float2 v = V[i * MULT + h];
                    x = fmaf(v.x, g[h].x, x);
                    y = fmaf(v.x, g[h].y, fmaf(v.y, g[h].z, y));
                }
                if (i == W - 1) {
                    if (R - R0 >= W - 1) {
                        P[X] = x;
                        Q[X] = y;
                    }
                } else {
                    a[i + 1] = x;
                    b[i + 1] = y;
                }
            }
            if (R - R0 < W - 1) continue;
            __syncthreads();
            if (X < n) {
                float z = 0;
                const int j = R - W + 1;
#pragma unroll
                for (int m = 0; m < T; m++) {
                    const int c = (X * MULT + m) & 255;
                    z = fmaf(U[m].y, P[c], fmaf(U[m].x, Q[c], z));
                }
                const size_t at = tab + unsigned(j * n + X);
                if (t > t0) z += cell_at(out, at, A.half_out);
                if (last) z += add;
                if (last && tilt != 0) total += expf(tilt * z);
                else cell_put(out, at, A.half_out, z);
            }
            __syncthreads();
        }
    }
    if (tilt != 0) sum_out(P, 256, X, total, sums + s);
}
// K cells of the table a corner: along x first (K columns a corner share its reads), the K rows of a corner row from registers
template <int K, int T>
__global__ __launch_bounds__(256, (K == 2 && T <= 6) || (K == 4 && T == 2) ? 4
                                  : K * T <= 24                            ? 3
                                                : 2) void k_cornersk(int nterms, const CudaTerm *terms, int t0, int t1,
                                                                     const GOct *oct, int side, const float2 *shape, Adds A,
                                                                     float *out, float tilt, float *sums) {
    constexpr int D = 256, n = 256 * K, r = T / 2, NC = D / K + T;
    const int s = blockIdx.x / K, strip = blockIdx.x % K, x0 = strip * D, X = threadIdx.x, R0 = blockIdx.y * (256 / gridDim.y),
              R1 = R0 + 256 / gridDim.y + T - 1;
    const size_t tab = size_t(s) * n * n;
    float total = 0;
    __shared__ Corner C;
    __shared__ float gx[256], gy[256], gz[256];
    const uint8_t *p = reinterpret_cast<const uint8_t *>(C.pw);
    for (int t = t0; t < t1; t++) {
        const GOct &o = oct[(size_t(s) * nterms + t) * 2 + side];
        const bool last = t == t1 - 1;
        const int ozi = o.ozi - r + 1;
        int c0 = X / K, carry = 0;
        float2 U[T], V[K][T];
        float acc[K][T];
        {
            float x = float(X % K) / K + o.oxf;
            if (x >= 1.f) {
                x -= 1.f;
                c0++;
            }
#pragma unroll
            for (int m = 0; m < T; m++) U[m] = shape_at(shape, r, x - float(m - r + 1));
        }
#pragma unroll
        for (int q = 0; q < K; q++) {
            float z = float(q) / K + o.ozf;
            if (z >= 1.f) {
                z -= 1.f;
                carry |= 1 << q;
            }
#pragma unroll
            for (int m = 0; m < T; m++) {
                V[q][m] = shape_at(shape + T * XPER + 1, r, z - float(m - r + 1));
                acc[q][m] = 0;
            }
        }
        __syncthreads();
        corner_init(C, o, terms[t], X);
        __syncthreads();
        Hashes<false> H{0, 0};
        if (X < NC) {
            const int e = p[(strip * D / K + X + o.oxi - r + 1) & 255] + o.iy;
            H = {p[e & 255] + ozi + R0, p[(e + 1) & 255] + ozi + R0};
        }
        for (int R = R0; R < R1; R++) {
            float add[K];
#pragma unroll
            // (asked for well before they are needed)
            for (int q = 0; q < K; q++)
                add[q] = last && R - R0 >= T - 1 ? add_all(A, s, ((R - T + 1 - (carry >> q & 1)) & 255) * K + q, x0 + X) : 0.f;
            if (X < NC) {
                const float3 g = H.corner(C);
                gx[X] = g.x;
                gy[X] = g.y;
                gz[X] = g.z;
            }
            __syncthreads();
            float a = 0, b = 0;
#pragma unroll
            for (int m = 0; m < T; m++) {
                a = fmaf(U[m].y, gx[c0 + m], fmaf(U[m].x, gy[c0 + m], a));
                b = fmaf(U[m].x, gz[c0 + m], b);
            }
#pragma unroll
            for (int q = 0; q < K; q++) {
                float z = 0;
#pragma unroll
                for (int m = T - 1; m >= 0; m--) {
                    const float v = fmaf(V[q][m].x, a, fmaf(V[q][m].y, b, m ? acc[q][m] : 0.f));
                    if (m == T - 1) z = v;
                    else acc[q][m + 1] = v;
                }
                if (R - R0 >= T - 1) {
                    const int j = ((R - T + 1 - (carry >> q & 1)) & 255) * K + q;
                    const size_t at = tab + unsigned(j * n + x0 + X);
                    if (t > t0) z += cell_at(out, at, A.half_out);
                    if (last) z += add[q];
                    if (last && tilt != 0) total += expf(tilt * z);
                    else cell_put(out, at, A.half_out, z);
                }
            }
            __syncthreads();
        }
    }
    if (tilt != 0) sum_out(gx, D, X, total, sums + blockIdx.x);
}
// ---- the worth's tables from sequences (`worth ... seq`; CudaTables::worth). Along z all of a table's rows have one
// of K fractions, and a corner column c gives a row the sum over its two y layers e of the SAME 256 numbers a_e (the
// gradients under the z shape), read from z + p[p[c] + y + e] on. So a block makes a_e and b_e once, and a thread walks
// along a row: two reads a corner column, the taps along x added up in registers, no barrier on the way (k_corners1:
// two hashes, two gradients and 2 T reads a cell, two barriers a row). A thread's row is the fast index of what is
// written here (cell x, row j at x * n + j: turned against the other tables), so that a warp's writes and reads are
// neighbours. prev: the sum of the terms before, on np x np.
template <int K, int MULT, int T>
__global__ __launch_bounds__(256, T *K <= 14 ? 4 : 3) void k_seqtab(int nterms, const CudaTerm *terms, int t, const GOct *oct,
                                                                    const float2 *shape, const __half *prev, int np, __half *out,
                                                                    float tilt, float *sums) {
    // (a coarser table has fewer rows than the block threads: each row in MULT parts of LEN cells)
    constexpr int n = 256 * K / MULT, ROWS = 256 / MULT, LEN = 256 / MULT / MULT > 0 ? 256 / MULT / MULT : 1,
                  W = (T + MULT - 1) / MULT, r = T / 2;
    const int g = blockIdx.x / K, qz = blockIdx.x % K, X = threadIdx.x, row = X % ROWS, j = row * K + qz, x0 = X / ROWS * LEN;
    const GOct &o = oct[(size_t(g >> 1) * nterms + t) * 2 + (g & 1)];
    __shared__ uint32_t pw[64];
    __shared__ float2 ab[2][512], V[T];
    __shared__ uint16_t col[256];
    __shared__ float line[256];
    const uint8_t *p = reinterpret_cast<const uint8_t *>(pw);
    float fz = float(qz) / K + o.ozf;
    int iz = o.ozi - r + 1;
    if (fz >= 1.f) {
        fz -= 1.f;
        iz++;
    }
    if (X < 64) pw[X] = reinterpret_cast<const uint32_t *>(o.p)[X];
    if (X < T) V[X] = shape_at(shape + T * XPER + 1, r, fz - float(X - r + 1));
    float2 U[K][W * MULT];
    int carry[K];
#pragma unroll
    for (int q = 0; q < K; q++) {
        float fx = float(q) / K + o.oxf;
        carry[q] = fx >= 1.f;
        if (fx >= 1.f) fx -= 1.f;
#pragma unroll
        for (int m = 0; m < W * MULT; m++) U[q][m] = m < T ? shape_at(shape, r, fx - float(m - r + 1)) : float2{0.f, 0.f};
    }
    __syncthreads();
    {
        float A = 0, B = 0, C = 0;
        const int one = 0x3f800000;
        for (int m = 0; m < T; m++) {
            const float3 v = gradient(p[(X + m) & 255] & 15, one, one);
            const float2 w = V[m];
            A = fmaf(w.x, v.x, A);
            C = fmaf(w.x, v.y, C);
            B = fmaf(w.y, v.z, B);
        }
        const float k = float(terms[t].coef * terms[t].weight);
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const float w = k * (e ? o.vyf : 1.f - o.vyf), d = o.fyf - e;
            ab[e][X] = ab[e][X + 256] = {w * A, w * (B + d * C)};
        }
        const int a = p[X] + o.iy;
        col[X] = uint16_t(p[a & 255] | (p[(a + 1) & 255] << 8));
    }
    __syncthreads();
    const int z0 = (row * MULT + iz) & 255;
    const float2 *ab0 = ab[0] + z0, *ab1 = ab[1] + z0;
    float acc[K][W];
    float total = 0;
    int c = x0 * MULT + o.oxi - r + 1;
#pragma unroll
    for (int q = 0; q < K; q++)
        for (int i = 0; i < W; i++) acc[q][i] = 0;
    prev += size_t(g) * np * np + (j & (np - 1));
    out += size_t(g) * n * n + j;
    // MULT corner columns more: the window that began W - 1 steps ago is complete with them
    for (int s = 0; s < LEN + W - 1; s++, c += MULT) {
        const bool full = s >= W - 1;
        float add[K];
        int at[K];
#pragma unroll
        for (int q = 0; q < K; q++) {
            at[q] = ((x0 + s - W + 1 - (K > 1 ? carry[q] : 0)) & (ROWS - 1)) * K + q;
            add[q] = full && np ? __half2float(prev[size_t(at[q] & (np - 1)) * np]) : 0.f;
        } // (asked for well before it is needed)
        float a[MULT], b[MULT];
#pragma unroll
        for (int h = 0; h < MULT; h++) {
            const uint32_t w = col[(c + h) & 255];
            const float2 u = ab0[w & 255], v = ab1[w >> 8];
            a[h] = u.x + v.x;
            b[h] = u.y + v.y;
        }
#pragma unroll
        for (int q = 0; q < K; q++) {
            float done = 0;
#pragma unroll
            for (int i = W - 1; i >= 0; i--) {
                float v = i ? acc[q][i] : 0.f;
#pragma unroll
                for (int h = 0; h < MULT; h++) v = fmaf(U[q][i * MULT + h].y, a[h], fmaf(U[q][i * MULT + h].x, b[h], v));
                if (i == W - 1) done = v;
                else acc[q][i + 1] = v;
            }
            if (!full) continue;
            done += add[q];
            if (tilt != 0) total += __expf(tilt * done);
            else out[size_t(at[q]) * n] = __float2half(done);
        }
    }
    if (tilt != 0) {
        __syncthreads();
        sum_out(line, 256, X, total, sums + blockIdx.x);
    }
}
using SeqTab = void (*)(int, const CudaTerm *, int, const GOct *, const float2 *, const __half *, int, __half *, float, float *);
static SeqTab seqtab_of(int K, int mult, int r) {
#define S7(K, M)                                                                                                                 \
    r == 1   ? k_seqtab<K, M, 2>                                                                                                 \
    : r == 2 ? k_seqtab<K, M, 4>                                                                                                 \
    : r == 3 ? k_seqtab<K, M, 6>                                                                                                 \
    : r == 4 ? k_seqtab<K, M, 8>                                                                                                 \
    : r == 5 ? k_seqtab<K, M, 10>                                                                                                \
    : r == 6 ? k_seqtab<K, M, 12>                                                                                                \
             : r == 7 ? k_seqtab<K, M, 14>
    if (K == 1)
        return mult == 1             ? S7(1, 1)
               : nullptr : mult == 2 ? S7(1, 2)
               : r == 8              ? k_seqtab<1, 2, 16>
               : nullptr : mult == 4 ? S7(1, 4)
               : r == 8              ? k_seqtab<1, 4, 16>
               : r == 9              ? k_seqtab<1, 4, 18>
               : r == 10             ? k_seqtab<1, 4, 20>
                                     : nullptr : nullptr;
    if (K == 2)
        return r == 1   ? k_seqtab<2, 1, 2>
               : r == 2 ? k_seqtab<2, 1, 4>
               : r == 3 ? k_seqtab<2, 1, 6>
               : r == 4 ? k_seqtab<2, 1, 8>
                        : nullptr;
    return nullptr;
#undef S7
}
using Corners = void (*)(int, const CudaTerm *, int, int, const GOct *, int, const float2 *, Adds, float *, float, float *);
// the kernel of a shape (K cells of the table a lattice cell, or one every MULT; blur radius r), null if there is none
static Corners corners_of(int K, int mult, int r) {
#define R6(F) r == 2 ? F(4) : r == 3 ? F(6) : r == 4 ? F(8) : r == 5 ? F(10) : r == 6 ? F(12)
#define R10(F) R6(F) : r == 7 ? F(14) : r == 8 ? F(16) : r == 9 ? F(18) : r == 10 ? F(20) : nullptr
#define F1(T) k_corners1<T, 1>
#define F2(T) k_corners1<T, 2>
#define F4(T) k_corners1<T, 4>
#define F8(T) k_corners1<T, 8>
#define FK(T) k_cornersk<2, T>
    if (K == 1) return mult == 1 ? R10(F1) : mult == 2 ? R10(F2) : mult == 4 ? R10(F4) : mult == 8 ? R10(F8) : nullptr;
    if (K == 2) return R6(FK) : nullptr;
    if (K == 4)
        return r == 1   ? k_cornersk<4, 2>
               : r == 2 ? k_cornersk<4, 4>
               : r == 3 ? k_cornersk<4, 6>
               : r == 4 ? k_cornersk<4, 8>
                        : nullptr;
    if (K == 8) return r == 1 ? k_cornersk<8, 2> : r == 2 ? k_cornersk<8, 4> : nullptr;
    if (K == 16) return r == 1 ? k_cornersk<16, 2> : r == 2 ? k_cornersk<16, 4> : nullptr;
#undef FK
#undef F8
#undef F4
#undef F2
#undef F1
#undef R10
#undef R6
    return nullptr;
}
inline unsigned blocks(size_t n, int t = 256) { return unsigned((n + t - 1) / t); }
// ---- the scan's kernels
__device__ __forceinline__ uint32_t fkey(float f) {
    const uint32_t b = __float_as_uint(f);
    return b ^ ((b >> 31) ? 0xffffffffu : 0x80000000u);
} // (ascending floats, ascending keys)
__device__ __forceinline__ float funkey(uint32_t k) { return __uint_as_float(k ^ ((k >> 31) ? 0x80000000u : 0xffffffffu)); }
__global__ void k_hist(const float *a, size_t n, uint32_t prefix, uint32_t pmask, int shift,
                       unsigned *hist) { // a radix select's digit counts
    __shared__ unsigned h[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) h[i] = 0;
    __syncthreads();
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        const uint32_t k = fkey(a[i]);
        if ((k & pmask) == prefix) atomicAdd(&h[(k >> shift) & 255], 1u);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 256; i += blockDim.x)
        if (h[i]) atomicAdd(&hist[i], h[i]);
}
// per A row (every stride-th): its cells (every stride-th) at qa or more, by value (larger first; ties: smaller index first)
__global__ void k_rowtop(const float *A, int nA, int stride, float qa, int *rowtop, int *rowcnt, float *rowmax) {
    const int jz = blockIdx.x * stride;
    if (jz >= nA) return;
    __shared__ float v[1024];
    __shared__ int ix[1024];
    __shared__ int cnt;
    if (threadIdx.x == 0) cnt = 0;
    __syncthreads();
    const float *row = A + size_t(jz) * nA;
    for (int i = threadIdx.x * stride; i < nA; i += blockDim.x * stride)
        if (row[i] >= qa) {
            const int q = atomicAdd(&cnt, 1);
            if (q < 1024) {
                v[q] = row[i];
                ix[q] = i;
            }
        }
    __syncthreads();
    // (more than the block holds: the CPU scans this seed)
    const int c = cnt;
    if (c > 1024) {
        if (threadIdx.x == 0) {
            rowcnt[jz] = -1;
            rowmax[jz] = -3e38f;
        }
        return;
    }
    int n2 = 1;
    while (n2 < c) n2 <<= 1;
    for (int i = c + threadIdx.x; i < n2; i += blockDim.x) {
        v[i] = -3e38f;
        ix[i] = 0x7fffffff;
    }
    __syncthreads();
    // bitonic: the first by (value desc, index asc)
    for (int k = 2; k <= n2; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < n2; i += blockDim.x) {
                const int l = i ^ j;
                if (l <= i) continue;
                const bool before = v[l] > v[i] || (v[l] == v[i] && ix[l] < ix[i]); // (l should come before i)
                if (((i & k) == 0) == before) {
                    const float tv = v[i];
                    v[i] = v[l];
                    v[l] = tv;
                    const int ti = ix[i];
                    ix[i] = ix[l];
                    ix[l] = ti;
                }
            }
            __syncthreads();
        }
    for (int i = threadIdx.x; i < c; i += blockDim.x) rowtop[size_t(jz) * nA + i] = ix[i];
    if (threadIdx.x == 0) {
        rowcnt[jz] = c;
        rowmax[jz] = c ? v[0] : -3e38f;
    }
}
// the largest value's key (atomicMax over blocks)
__global__ void k_maxkey(const float *a, size_t n, unsigned *out) {
    __shared__ unsigned m[256];
    unsigned x = 0;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        x = max(x, fkey(a[i]));
    m[threadIdx.x] = x;
    __syncthreads();
    for (int h = blockDim.x / 2; h > 0; h /= 2) {
        if (threadIdx.x < h) m[threadIdx.x] = max(m[threadIdx.x], m[threadIdx.x + h]);
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicMax(out, m[0]);
}
__global__ void k_candscore(const CudaCand *c, unsigned n, float *out) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = c[i].score;
}
__global__ void k_compact(const CudaCand *c, unsigned n, float t, CudaCand *out, unsigned *nout) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && c[i].score >= t) out[atomicAdd(nout, 1u)] = c[i];
}
// the band scan's kernels: a table's slope cost (k times the central differences, periodic), added into out
__global__ void k_slope(const float *t, int n, float k, float *out) {
    const size_t g = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= size_t(n) * n) return;
    const int x = int(g % n), z = int(g / n);
    const float *r = t + size_t(z) * n;
    out[g] += k * (fabsf(r[(x + 1) % n] - r[(x + n - 1) % n]) +
                   fabsf(t[size_t((z + 1) % n) * n + x] - t[size_t((z + n - 1) % n) * n + x]));
}
// every stride-th cell of every stride-th row
__global__ void k_strided(const float *a, int n, int stride, float *out) {
    const int m = (n + stride - 1) / stride;
    const size_t g = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= size_t(m) * m) return;
    out[g] = a[size_t(int(g / m) * stride) * n + int(g % m) * stride];
}
__global__ void k_bandcells(const float *SA, int n, int stride, float qa, int *cells, unsigned *nc, unsigned cap) {
    const int m = (n + stride - 1) / stride;
    const size_t g = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= size_t(m) * m) return;
    const int jz = int(g / m) * stride, ix = int(g % m) * stride;
    if (SA[size_t(jz) * n + ix] <= qa) {
        const unsigned q = atomicAdd(nc, 1u);
        if (q < cap) {
            cells[2 * q] = jz;
            cells[2 * q + 1] = ix;
        }
    }
}
__constant__ float cBandC[2], cBandH[2];
__constant__ int cNBand;
// one block a cell: its every (z copy, x copy), the cost (as engines/anywhere.cpp's band scan, in the same float steps)
__global__ void k_bandcost(const int *cells, const unsigned *np, unsigned ncells, int nA, int nB, const float *A0,
                           const float *A1, const float *B0, const float *B1, const float *SA, const float *SB, const int *coff,
                           const int *cn, const int *cw, const int *cb, int maxcop, float *cost, CudaCand *out) {
    const unsigned c = blockIdx.x;
    if (c >= ncells || (np && c >= *np)) return;
    const int jz = cells[2 * c], ix = cells[2 * c + 1];
    const size_t ai = size_t(jz) * nA + ix;
    const float sa = SA[ai], a0 = A0[ai], a1 = cNBand > 1 ? A1[ai] : 0.f;
    for (int p = threadIdx.x; p < maxcop * maxcop; p += blockDim.x) {
        const int cz = p / maxcop, cx = p % maxcop;
        const size_t o = size_t(c) * maxcop * maxcop + p;
        if (cz >= cn[jz] || cx >= cn[ix]) {
            cost[o] = 3e38f;
            continue;
        }
        const size_t bi = size_t(cb[coff[jz] + cz]) * nB + cb[coff[ix] + cx];
        float v = sa + SB[bi];
        v += float(fabs(double(a0) + double(B0[bi]) - double(cBandC[0])) / double(cBandH[0]));
        if (cNBand > 1) v += float(fabs(double(a1) + double(B1[bi]) - double(cBandC[1])) / double(cBandH[1]));
        cost[o] = v;
        out[o] = {-v, cw[coff[ix] + cx], cw[coff[jz] + cz]};
    }
}
// a radix select with no read by the host: S->n values, the q-th smallest of them (0-based) into t; with no more than
// `most` of them t lets all pass top: the `most` largest, else the `most` smallest
__global__ void k_selinit(CardSel *S, const unsigned *np, unsigned cap, size_t mult, size_t most, int top) {
    if (threadIdx.x) return;
    const size_t n = size_t(np ? min(*np, cap) : cap) * mult;
    *S = {0u, 0u, n, top ? n - most : most - 1, top ? -3.4e38f : 3e37f, n > most};
}
__global__ void k_selhist(const float *a, const CardSel *S, int shift, unsigned *hist) {
    if (!S->on) return;
    const size_t n = S->n;
    const uint32_t prefix = S->prefix, pmask = S->pmask;
    __shared__ unsigned h[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) h[i] = 0;
    __syncthreads();
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        const uint32_t k = fkey(a[i]);
        if ((k & pmask) == prefix) atomicAdd(&h[(k >> shift) & 255], 1u);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 256; i += blockDim.x)
        if (h[i]) atomicAdd(&hist[i], h[i]);
}
// (256 threads, one block; the histogram is cleared)
__global__ void k_selpick(CardSel *S, int shift, unsigned *hist) {
    __shared__ unsigned h[256];
    h[threadIdx.x] = hist[threadIdx.x];
    hist[threadIdx.x] = 0;
    __syncthreads();
    if (threadIdx.x || !S->on) return;
    size_t q = S->q;
    int d = 0;
    for (; d < 255 && q >= h[d]; d++) q -= h[d];
    S->q = q;
    S->prefix |= uint32_t(d) << shift;
    S->pmask |= 0xffu << shift;
    if (shift == 0) S->t = funkey(S->prefix);
}
__global__ void k_selcells(const float *SA, int n, int stride, const CardSel *S, int *cells, unsigned *nc,
                           unsigned cap) { // (k_bandcells at the card's own cut)
    const int m = (n + stride - 1) / stride;
    const size_t g = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= size_t(m) * m) return;
    const int jz = int(g / m) * stride, ix = int(g % m) * stride;
    if (SA[size_t(jz) * n + ix] <= S->t) {
        const unsigned q = atomicAdd(nc, 1u);
        if (q < cap) {
            cells[2 * q] = jz;
            cells[2 * q + 1] = ix;
        }
    }
}
__global__ void k_selkeep(const float *cost, const CudaCand *in, const CardSel *S, CudaCand *out, unsigned *nout, unsigned cap) {
    const size_t g = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g < S->n && cost[g] <= S->t && cost[g] <= 3e37f) {
        const unsigned q = atomicAdd(nout, 1u);
        if (q < cap) out[q] = in[g];
    }
}
__global__ void k_selsites(const CudaSite *s, const CardSel *S, CudaSite *out, unsigned *nout, unsigned cap) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < S->n && s[i].fine >= S->t) {
        const unsigned q = atomicAdd(nout, 1u);
        if (q < cap) out[q] = s[i];
    }
}
__global__ void k_bandkeep(const float *cost, const CudaCand *in, size_t n, float t, CudaCand *out, unsigned *nout,
                           unsigned cap) {
    const size_t g = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g < n && cost[g] <= t) {
        const unsigned q = atomicAdd(nout, 1u);
        if (q < cap) out[q] = in[g];
    }
}
__global__ void k_first(const int *rowtop, int nA, int *out) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < nA) out[r] = rowtop[size_t(r) * nA];
}
__global__ void k_rowmax(const float *B, int nB, float *out) { // one block a row
    __shared__ float m[256];
    float x = -3e38f;
    const float *row = B + size_t(blockIdx.x) * nB;
    for (int i = threadIdx.x; i < nB; i += blockDim.x) x = fmaxf(x, row[i]);
    m[threadIdx.x] = x;
    __syncthreads();
    for (int h = blockDim.x / 2; h > 0; h /= 2) {
        if (threadIdx.x < h) m[threadIdx.x] = fmaxf(m[threadIdx.x], m[threadIdx.x + h]);
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = m[0];
}
// the scores of a few cells at all their copies (a bound under the keep-th best comes from them): cells[2g], cells[2g+1]: jz, ix
__global__ void k_cellscores(const float *A, const float *B, int nA, int nB, const int *cells, int ncells, const int *coff,
                             const int *cn, const int *cb, int maxcop, float *out) {
    const int g = blockIdx.x;
    if (g >= ncells) return;
    const int jz = cells[2 * g], ix = cells[2 * g + 1];
    const float a = A[size_t(jz) * nA + ix];
    for (int p = threadIdx.x; p < maxcop * maxcop; p += blockDim.x) {
        const int c = p / maxcop, d = p % maxcop;
        float sc = -3e38f;
        if (c < cn[jz] && d < cn[ix]) sc = a + B[size_t(cb[coff[jz] + c]) * nB + cb[coff[ix] + d]];
        out[size_t(g) * maxcop * maxcop + p] = sc;
    }
}
// the scan: a block a (row, z copy); its cells in order while they can still reach t0, each at every x copy
__global__ void k_scan(const float *A, const float *B, int nA, int nB, int stride, const int *rowtop, const int *rowcnt,
                       const float *rowmax, const float *browmax, const int *coff, const int *cn, const int *cw, const int *cb,
                       float t0, CudaCand *out, unsigned *nout, unsigned cap) {
    const int jz = blockIdx.x * stride, c = blockIdx.y;
    if (jz >= nA || c >= cn[jz]) return;
    const int cnt = rowcnt[jz];
    if (!cnt) return;
    const int brow = cb[coff[jz] + c];
    const float bm = browmax[brow];
    if (rowmax[jz] + bm < t0) return;
    const int zw = cw[coff[jz] + c];
    const float *B_row = B + size_t(brow) * nB;
    const float *A_row = A + size_t(jz) * nA;
    for (int k = 0; k < cnt; k++) {
        const int ix = rowtop[size_t(jz) * nA + k];
        const float a = A_row[ix];
        if (a + bm < t0) break;
        const int o = coff[ix], m = cn[ix];
        for (int q = threadIdx.x; q < m; q += blockDim.x) {
            const float sc = a + B_row[cb[o + q]];
            if (sc >= t0) {
                const unsigned slot = atomicAdd(nout, 1u);
                if (slot < cap) out[slot] = {sc, cw[o + q], zw};
            }
        }
    }
}

// ---- the fine score
__constant__ float fBandC[2], fBandH[2];
__constant__ int fBand0[2], fBand1[2];
__device__ __forceinline__ int fdiv(int a, int b) {
    const int q = a / b;
    return (a % b && (a < 0) != (b < 0)) ? q - 1 : q;
}
__device__ __forceinline__ unsigned fslot(int x, int z, int bucket) {
    const uint64_t h = gmix((uint64_t(uint32_t(fdiv(x, bucket))) << 32) | uint32_t(fdiv(z, bucket)));
    return unsigned(h) & (CudaTablesState::FSLOTS - 1);
}
__device__ __forceinline__ unsigned long long fslotkey(float score, unsigned i) {
    return ((unsigned long long)(fkey(score)) << 32) | (0xffffffffu - i);
}
// (np: the count where it is known on the card alone; n then the most)
__global__ void k_bucket(const CudaCand *c, const unsigned *np, unsigned n, int bucket, unsigned long long *H) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && (!np || i < *np)) atomicMax(&H[fslot(c[i].x, c[i].z, bucket)], fslotkey(c[i].score, i));
}
__global__ void k_bucketkeep(const CudaCand *c, const unsigned *np, unsigned n, int bucket, const unsigned long long *H,
                             CudaSite *out, unsigned *nout, unsigned cap) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || (np && i >= *np)) return;
    if (H[fslot(c[i].x, c[i].z, bucket)] != fslotkey(c[i].score, i)) return;
    const unsigned q = atomicAdd(nout, 1u);
    if (q < cap) out[q] = {c[i].score, 0.f, c[i].x, c[i].z, c[i].x, c[i].z};
}
// an octave at lattice position (integer part already with the octave's own, fraction any small float)
__device__ __forceinline__ float fsample_at(const GOct &o, int ix, int iz, float x, float z) {
    const float bx = floorf(x), bz = floorf(z);
    ix += int(bx);
    iz += int(bz);
    x -= bx;
    z -= bz;
    const int jy = o.iy;
    const float dy = o.fyf, ty = o.vyf;
    const int a0 = o.p[ix & 255], a1 = o.p[(ix + 1) & 255];
    const int b00 = o.p[(a0 + jy) & 255] + iz, b01 = o.p[(a0 + jy + 1) & 255] + iz, b10 = o.p[(a1 + jy) & 255] + iz,
              b11 = o.p[(a1 + jy + 1) & 255] + iz;
    const float tx = ffade(x), tz = ffade(z);
    const float zlo = flerp(ty, flerp(tx, fgrad(o.p[b00 & 255], x, dy, z), fgrad(o.p[b10 & 255], x - 1, dy, z)),
                            flerp(tx, fgrad(o.p[b01 & 255], x, dy - 1, z), fgrad(o.p[b11 & 255], x - 1, dy - 1, z)));
    const float zhi =
        flerp(ty, flerp(tx, fgrad(o.p[(b00 + 1) & 255], x, dy, z - 1), fgrad(o.p[(b10 + 1) & 255], x - 1, dy, z - 1)),
              flerp(tx, fgrad(o.p[(b01 + 1) & 255], x, dy - 1, z - 1), fgrad(o.p[(b11 + 1) & 255], x - 1, dy - 1, z - 1)));
    return flerp(tz, zlo, zhi);
}
// one thread a place: the fine score at each grid point, the best kept (ties: the first in the CPU's order)
__global__ void k_fine(CudaSite *s, const unsigned *np, unsigned n, const CudaTerm *terms, int nterms, const GOct *oct, int step,
                       int half, int nband, float *val) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || (np && i >= *np)) return;
    const int w = 2 * half + 1, m = w * w;
    float v[49], c[49];
    for (int q = 0; q < m; q++) {
        v[q] = 0;
        c[q] = 0;
    }
    const int groups = nband > 0 ? nband : 1;
    for (int g = 0; g < groups; g++) {
        const int t0 = nband > 0 ? fBand0[g] : 0, t1 = nband > 0 ? fBand1[g] : nterms;
        for (int t = t0; t < t1; t++)
            for (int side = 0; side < 2; side++) {
                const GOct &o = oct[t * 2 + side];
                const double f = terms[t].frequency * (side ? 337. / 331. : 1.);
                const float k = float(terms[t].coef * terms[t].weight), fs = float(f * step);
                const double px = s[i].x * f + o.ox, pz = s[i].z * f + o.oz, bx = floor(px), bz = floor(pz);
                const int ix = int(bx), iz = int(bz);
                const float fx = float(px - bx), fz = float(pz - bz);
                for (int q = 0; q < m; q++)
                    v[q] += k * fsample_at(o, ix, iz, fx + fs * float(q % w - half), fz + fs * float(q / w - half));
            }
        if (nband > 0)
            for (int q = 0; q < m; q++) {
                c[q] -= fabsf(v[q] - fBandC[g]) / fBandH[g];
                v[q] = 0;
            }
    }
    const float *r = nband > 0 ? c : v;
    int b = 0;
    for (int q = 1; q < m; q++)
        if (r[q] > r[b]) b = q;
    s[i].fine = r[b];
    s[i].fx = s[i].x + step * (b % w - half);
    s[i].fz = s[i].z + step * (b / w - half);
    val[i] = r[b];
}
__global__ void k_finekeep(const CudaSite *s, unsigned n, float t, CudaSite *out, unsigned *nout) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && s[i].fine >= t) out[atomicAdd(nout, 1u)] = s[i];
}

// ---- the scan with every decision made on the card (quick_batch): thresholds from histograms, no step waits for the host
constexpr int QBINS = 8192;
constexpr int QSAMPLE = 32;
__host__ __device__ __forceinline__ int qbin(float v, float range) {
    const int b = int((v + range) * (0.5f * QBINS / range));
    return b < 0 ? 0 : b >= QBINS ? QBINS - 1 : b;
}
__global__ void k_qhist(const float *a, size_t n, float range, unsigned *hist) { // a table's values
    __shared__ unsigned h[QBINS];
    for (int i = threadIdx.x; i < QBINS; i += blockDim.x) h[i] = 0;
    __syncthreads();
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        atomicAdd(&h[qbin(a[i], range)], 1u);
    __syncthreads();
    for (int i = threadIdx.x; i < QBINS; i += blockDim.x)
        if (h[i]) atomicAdd(&hist[i], h[i]);
}
// the value with WANT entries at it or above: into qa (which 0) or t0 (1); the histogram is cleared
// (128 threads: one alone walked thousands of bins, 0.6 ms a call)
__global__ void k_qcut(unsigned *hist, float range, unsigned want, int which, Quick *Q) {
    constexpr int PART = QBINS / 128;
    __shared__ unsigned h[QBINS], sum[128];
    const int t = threadIdx.x;
    unsigned mine = 0;
    hist += size_t(blockIdx.x) * QBINS;
    Q += blockIdx.x; // (a block a world)
    for (int i = 0; i < PART; i++) {
        h[t * PART + i] = hist[t * PART + i];
        mine += h[t * PART + i];
        hist[t * PART + i] = 0;
    }
    sum[t] = mine;
    __syncthreads();
    if (t == 0) {
        unsigned c = 0;
        int p = 127;
        for (; p > 0 && c + sum[p] < want; p--) c += sum[p];
        // (none in the last part: its first bin, bin 0 for too few in all)
        int b = p * PART + PART - 1;
        for (; b > p * PART; b--) {
            c += h[b];
            if (c >= want) break;
        }
        const float v = float(b) * (2.f * range / QBINS) - range;
        if (which == 0) Q->qa = v;
        else Q->t0 = v;
        Q->ncand = 0;
    }
}
__global__ void k_qbucket(const CudaCand *c, const Quick *Q, unsigned cap, int bucket, unsigned long long *H) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < Q->ncand && i < cap) atomicMax(&H[fslot(c[i].x, c[i].z, bucket)], ((unsigned long long)(fkey(c[i].score)) << 32) | i);
}
__global__ void k_qbucketkeep(const CudaCand *c, const Quick *Q, unsigned cap, int bucket, const unsigned long long *H,
                              CudaSite *out, unsigned *nout, unsigned ocap) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Q->ncand || i >= cap) return;
    if (H[fslot(c[i].x, c[i].z, bucket)] != (((unsigned long long)(fkey(c[i].score)) << 32) | i)) return;
    const unsigned q = atomicAdd(nout, 1u);
    if (q < ocap) out[q] = {c[i].score, 0.f, c[i].x, c[i].z, c[i].x, c[i].z};
}
// ---- the scan's steps for all the worlds of a pass in one launch each (quick_batch): world s has its own histogram,
// thresholds Q[s], lists and hash. Most steps are too small to fill a card for one world, and the launches then cost
// more than the work.
__global__ void k_bhist(const float *a, size_t n, int ns, float range, unsigned *hist) { // gridDim.x / ns blocks a world
    const int per = gridDim.x / ns, s = blockIdx.x / per, b = blockIdx.x % per;
    a += size_t(s) * n;
    hist += size_t(s) * QBINS;
    __shared__ unsigned h[QBINS];
    for (int i = threadIdx.x; i < QBINS; i += blockDim.x) h[i] = 0;
    __syncthreads();
    for (size_t i = size_t(b) * blockDim.x + threadIdx.x; i < n; i += size_t(per) * blockDim.x)
        atomicAdd(&h[qbin(a[i], range)], 1u);
    __syncthreads();
    for (int i = threadIdx.x; i < QBINS; i += blockDim.x)
        if (h[i]) atomicAdd(&hist[i], h[i]);
}
// (row, world): the row's cells at qa or more (any order), their most
__global__ void k_brows(const float *A, int nA, int stride, const Quick *Q, unsigned short *rowtop, int rowcap, int *rowcnt,
                        float *rowmax) {
    const int jz = blockIdx.x * stride, s = blockIdx.y;
    if (jz >= nA) return;
    __shared__ int cnt;
    __shared__ float m[256];
    if (threadIdx.x == 0) cnt = 0;
    __syncthreads();
    const float *row = A + (size_t(s) * nA + jz) * nA;
    unsigned short *out = rowtop + (size_t(s) * nA + jz) * rowcap;
    const float qa = Q[s].qa;
    float x = -3e38f;
    for (int i = threadIdx.x * stride; i < nA; i += blockDim.x * stride)
        if (row[i] >= qa) {
            const int k = atomicAdd(&cnt, 1);
            if (k < rowcap) {
                out[k] = (unsigned short)i;
                x = fmaxf(x, row[i]);
            }
        }
    m[threadIdx.x] = x;
    __syncthreads();
    for (int h = blockDim.x / 2; h > 0; h /= 2) {
        if (threadIdx.x < h) m[threadIdx.x] = fmaxf(m[threadIdx.x], m[threadIdx.x + h]);
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        rowcnt[s * nA + jz] = cnt < rowcap ? cnt : rowcap;
        rowmax[s * nA + jz] = m[0];
    }
}
// z copies a block takes one after the other: most are ruled out by the rows' maxima, and a loop is cheaper than a block
constexpr int QCOPIES = 8;
__global__ void k_bscan(
    const float *A, const float *B, int nA, int nB, int stride, const unsigned short *rowtop, int rowcap, const int *rowcnt,
    const float *rowmax, const float *browmax,
    // (row, copies, world). sample: a 32nd of the (row, z copy) pairs, their scores into the histogram; else the places
    // at t0 or more
    const int *coff, const int *cn, const int *cw, const int *cb, Quick *Q, int sample, unsigned *hist, float range,
    CudaCand *out, unsigned cap) {
    const int s = blockIdx.z, jz = blockIdx.x * stride;
    if (jz >= nA) return;
    const int r = s * nA + jz, cnt = rowcnt[r];
    if (!cnt) return;
    A += (size_t(s) * nA + jz) * nA;
    B += size_t(s) * nB * nB;
    browmax += s * nB;
    Q += s;
    hist += size_t(s) * QBINS;
    out += size_t(s) * cap;
    const unsigned short *cells = rowtop + size_t(r) * rowcap;
    const float rm = rowmax[r], t0 = sample ? -3e38f : Q->t0;
    const int c1 = min(cn[jz], int(blockIdx.y + 1) * QCOPIES);
    for (int c = blockIdx.y * QCOPIES; c < c1; c++) {
        if (sample && (blockIdx.x + 7 * c) % QSAMPLE) continue;
        const int brow = cb[coff[jz] + c];
        const float bm = browmax[brow];
        if (rm + bm < t0) continue;
        const int zw = cw[coff[jz] + c];
        const float *B_row = B + size_t(brow) * nB;
        for (int k = 0; k < cnt; k++) {
            const int ix = cells[k];
            const float a = A[ix];
            if (a + bm < t0) continue;
            const int o = coff[ix], m = cn[ix];
            for (int q = threadIdx.x; q < m; q += blockDim.x) {
                const float sc = a + B_row[cb[o + q]];
                if (sample) atomicAdd(&hist[qbin(sc, range)], 1u);
                else if (sc >= t0) {
                    const unsigned slot = atomicAdd(&Q->ncand, 1u);
                    if (slot < cap) out[slot] = {sc, cw[o + q], zw};
                }
            }
        }
    }
}
__global__ void k_bbucket(const CudaCand *c, const Quick *Q, unsigned cap, int bucket,
                          unsigned long long *H) { // (candidates, world)
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    Q += blockIdx.y;
    c += size_t(blockIdx.y) * cap;
    H += size_t(blockIdx.y) * CudaTablesState::FSLOTS;
    if (i < Q->ncand && i < cap) atomicMax(&H[fslot(c[i].x, c[i].z, bucket)], ((unsigned long long)(fkey(c[i].score)) << 32) | i);
}
__global__ void k_bbucketkeep(const CudaCand *c, const Quick *Q, unsigned cap, int bucket, const unsigned long long *H,
                              CudaSite *out, unsigned *nout, unsigned ocap) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const int s = blockIdx.y;
    Q += s;
    c += size_t(s) * cap;
    H += size_t(s) * CudaTablesState::FSLOTS;
    if (i >= Q->ncand || i >= cap) return;
    if (H[fslot(c[i].x, c[i].z, bucket)] != (((unsigned long long)(fkey(c[i].score)) << 32) | i)) return;
    const unsigned q = atomicAdd(nout + s, 1u);
    if (q < ocap) out[size_t(s) * ocap + q] = {c[i].score, 0.f, c[i].x, c[i].z, c[i].x, c[i].z};
}
// the slots used, cleared (the whole hash takes 8 MB a world)
__global__ void k_bunhash(const CudaCand *c, const Quick *Q, unsigned cap, int bucket, unsigned long long *H) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    Q += blockIdx.y;
    c += size_t(blockIdx.y) * cap;
    if (i < Q->ncand && i < cap) H[size_t(blockIdx.y) * CudaTablesState::FSLOTS + fslot(c[i].x, c[i].z, bucket)] = 0;
}
// the fine score, the octaves in shared memory: a block takes every gridDim-th group of its seed's places, a thread a place
__global__ void k_qfine(CudaSite *s, const unsigned *np, unsigned cap, const CudaTerm *terms, int nterms, const GOct *oct,
                        int step, int half, int nband) {
    s += size_t(blockIdx.y) * cap;
    np += blockIdx.y;
    oct += size_t(blockIdx.y) * nterms * 2; // (grid y: the world)
    __shared__ uint32_t pw[24 * 64];
    for (int w = threadIdx.x; w < nterms * 2 * 64; w += blockDim.x)
        pw[w] = reinterpret_cast<const uint32_t *>(oct[w >> 6].p)[w & 63];
    __syncthreads();
    const unsigned n = *np < cap ? *np : cap;
    const int w = 2 * half + 1, m = w * w;
    float v[49], c[49];
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        for (int q = 0; q < m; q++) {
            v[q] = 0;
            c[q] = 0;
        }
        const int groups = nband > 0 ? nband : 1;
        for (int g = 0; g < groups; g++) {
            const int t0 = nband > 0 ? fBand0[g] : 0, t1 = nband > 0 ? fBand1[g] : nterms;
            for (int t = t0; t < t1; t++)
                for (int side = 0; side < 2; side++) {
                    const GOct &o = oct[t * 2 + side];
                    const uint8_t *p = reinterpret_cast<const uint8_t *>(pw + (t * 2 + side) * 64);
                    const double f = terms[t].frequency * (side ? 337. / 331. : 1.);
                    const float k = float(terms[t].coef * terms[t].weight), fs = float(f * step);
                    const double px = s[i].x * f + o.ox, pz = s[i].z * f + o.oz, bx = floor(px), bz = floor(pz);
                    const int ix = int(bx), iz = int(bz);
                    const float fx = float(px - bx), fz = float(pz - bz);
                    const int jy = o.iy;
                    const float dy = o.fyf, ty = o.vyf;
                    for (int q = 0; q < m; q++) {
                        const float x = fx + fs * float(q % w - half), z = fz + fs * float(q / w - half), fbx = floorf(x),
                                    fbz = floorf(z);
                        v[q] += k * ssample(p, jy, dy, ty, ix + int(fbx), iz + int(fbz), x - fbx, z - fbz);
                    }
                }
            if (nband > 0)
                for (int q = 0; q < m; q++) {
                    c[q] -= fabsf(v[q] - fBandC[g]) / fBandH[g];
                    v[q] = 0;
                }
        }
        const float *r = nband > 0 ? c : v;
        int b = 0;
        for (int q = 1; q < m; q++)
            if (r[q] > r[b]) b = q;
        s[i].fine = r[b];
        s[i].fx = s[i].x + step * (b % w - half);
        s[i].fz = s[i].z + step * (b / w - half);
    }
}
}

// the blur's weights at sigma cells; false: too wide for the fast kernels
static bool blur_of(double sigma, Blur &B) {
    B = Blur{};
    B.r = sigma > 0 ? int(std::ceil(3 * sigma)) : 0;
    B.w[0] = 1;
    if (B.r > 32) return false;
    if (!B.r) return true;
    double sum = 0;
    for (int i = -B.r; i <= B.r; i++) sum += std::exp(-0.5 * i * i / (sigma * sigma));
    for (int i = 0; i <= B.r; i++) B.w[i] = float(std::exp(-0.5 * i * i / (sigma * sigma)) / sum);
    return true;
}
// a step of rf lattice cells: fractions a cell and cells a step; false: neither whole
static bool step_of(double rf, int &K, int &mult) {
    K = mult = 1;
    if (rf >= 1) {
        mult = int(rf);
        return mult == rf && (mult & (mult - 1)) == 0 && mult <= 8;
    }
    K = int(1 / rf);
    return K * rf == 1 && (K == 2 || K == 4 || K == 8 || K == 16);
}
// (the shape along x, then the one along z)
static void shape_of(CudaTablesState *st, double sigma, int slope, const float2 *&shape, int &r) {
    auto it = st->shapes.find({sigma, slope});
    if (it == st->shapes.end()) {
        const BlurShape &S = blur_shape(sigma);
        const int r1 = std::min(S.r, std::max(2, BlurShape::reach(sigma, true)));
        const size_t from = size_t(S.r - r1) * XPER, m = 2 * size_t(r1) * XPER + 1;
        std::vector<float2> v(2 * m);
        for (size_t i = 0; i < m; i++)
            for (int a = 0; a < 2; a++)
                v[a * m + i] = float2{S.first(slope_order(slope, a))[from + i], S.second(slope_order(slope, a))[from + i]};
        float2 *d;
        cudaMalloc(&d, v.size() * sizeof(float2));
        cudaMemcpy(d, v.data(), v.size() * sizeof(float2), cudaMemcpyHostToDevice);
        it = st->shapes.emplace(std::make_pair(sigma, slope), std::make_pair(d, r1)).first;
    }
    shape = it->second.first;
    r = it->second.second;
}
// the terms [t0, t1) of one table by blur and step, the smaller repeating tables first; false: a shape the fast kernels
// do not take
struct Group {
    int t0, t1, K, mult, n;
    Blur B;
    const float2 *shape;
    int r;
    Corners corners;
};
static bool groups_of(CudaTablesState *st, int t0, int t1, int n, double res, std::vector<Group> &gs) {
    if (n & (n - 1)) return false;
    for (int t = t0; t < t1;) {
        int e = t + 1;
        while (e < t1 && st->terms[e].blur == st->terms[t].blur && st->terms[e].frequency == st->terms[t].frequency &&
               st->terms[e].exact == st->terms[t].exact && st->terms[e].slope == st->terms[t].slope)
            e++;
        Group g{t, e, 1, 1, 0, {}, nullptr, 0, nullptr};
        const double rf = res * st->terms[t].frequency, sigma = st->terms[t].blur * st->terms[t].frequency;
        if (!step_of(rf, g.K, g.mult)) return false;
        g.n = 256 * g.K / g.mult;
        if (g.n > n || g.n < (g.mult == 8 ? 32 : 64)) return false;
        if (st->terms[t].exact && exact_blur_takes(rf, sigma)) shape_of(st, sigma, st->terms[t].slope, g.shape, g.r);
        else if (!blur_of(st->terms[t].blur / res, g.B) || g.B.r >= g.n / 2) return false;
        if (g.shape && (st->corners || g.K == 16)) g.corners = corners_of(g.K, g.mult, g.r);
        if ((g.K == 16 || g.mult == 8) && !g.corners) return false;
        gs.push_back(g);
        t = e;
    }
    std::stable_sort(gs.begin(), gs.end(), [](const Group &a, const Group &b) { return a.n < b.n; });
    if (gs.empty() || gs.back().n != n || gs.size() > 12) return false;
    return true;
}
// a sum of exp(tilt v) needs no whole table: only the smaller tables, and the full one if more than one term is added
// up in it. How many seeds then fit
static int seeds_fit(CudaTablesState *st, int nt, int n, double res) {
    std::vector<Group> gs;
    const size_t cells = size_t(n) * n;
    size_t small = 0;
    int full = 0;
    bool all = groups_of(st, 0, nt, n, res, gs);
    for (const auto &g : gs) {
        all &= g.corners != nullptr;
        if (g.n < n) small += size_t(g.n) * g.n;
        else full += g.t1 - g.t0;
    }
    if (!all) return int(st->buf_floats / cells);
    size_t fit = st->batch;
    if (small) fit = std::min(fit, 2 * st->buf_floats / small);
    if (full > 1) fit = std::min(fit, st->buf_floats / cells);
    return int(fit);
}
// build() by lattice cells (k_rows, k_cols; exact blurs: k_exact); false: a shape they do not take, nothing done
// With a tilt the caller wants only the sums of exp(tilt v): *strips of them a seed in SUMS if the last group's kernel
// could make them (else 0: the table as always).
// TABTIME: how long each shape's kernel takes (for tuning only)
struct TabTime {
    std::map<std::array<int, 6>, std::array<double, 3>> m;
    bool on = getenv("OCTAVIAN_TABTIME") != nullptr;
    ~TabTime() {
        for (auto &kv : m)
            fprintf(stderr, "tabtime K %d mult %d T %d n %d adds %d tilt %d: %.0f calls, %.2f us a table, %.1f ps a cell\n",
                    kv.first[0], kv.first[1], kv.first[2], kv.first[3], kv.first[4], kv.first[5], kv.second[0],
                    1e6 * kv.second[1] / kv.second[2], 1e12 * kv.second[1] / kv.second[2] / kv.first[3] / kv.first[3]);
    }
};
static TabTime tabtime;
static bool build_fast(CudaTablesState *st, int nseeds, int t0, int t1, int side, int n, double res, float tilt = 0,
                       float *sums = nullptr, int *strips = nullptr) {
    std::vector<Group> gs;
    if (!groups_of(st, t0, t1, n, res, gs)) return false;
    // (then nothing but the smaller tables needs the buffer)
    bool direct = true;
    for (const auto &g : gs) direct &= g.corners != nullptr;
    const size_t m = size_t(n) * n * nseeds, cap = direct ? 2 * st->buf_floats : m;
    float *tmp = st->dbuf, *room = direct ? st->dbuf : st->dbuf + m;
    size_t used = 0;
    Adds A{};
    A.half = direct;
    if (st->half && !direct) return false;
    for (const auto &g : gs)
        if (g.n < n) used += size_t(g.n) * g.n * nseeds;
    if (used > cap) return false;
    for (const auto &g : gs) {
        float *to = g.n < n ? room : st->dsum;
        if (g.corners) {
            if (tabtime.on) cudaDeviceSynchronize();
            const auto began = std::chrono::steady_clock::now();
            // (a card holds some 200 of these blocks at a time: with few worlds, the rows in parts)
            Adds B = g.n < n ? Adds{} : A;
            B.half_out = direct && (g.n < n || st->half);
            const bool sum = tilt != 0 && &g == &gs.back();
            unsigned part = 1;
            if (tilt == 0 && g.t1 - g.t0 == 1)
                while (part < 8 && unsigned(nseeds) * unsigned(g.K) * part < 192) part *= 2;
            g.corners<<<dim3(unsigned(nseeds) * unsigned(g.K), part), 256, 0, st->s>>>(
                int(st->terms.size()), st->dterms, g.t0, g.t1, st->doct, side, g.shape, B, to, sum ? tilt : 0.f, sums);
            if (sum) *strips = g.K;
            if (tabtime.on) {
                cudaDeviceSynchronize();
                auto &v = tabtime.m[{g.K, g.mult, 2 * g.r, g.n, g.n < n ? 0 : A.n, int(sum)}];
                v[0]++;
                v[1] += std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
                v[2] += nseeds;
            }
        } else if (g.shape) {
            const auto exact = g.K == 1 ? k_exact<1> : g.K == 2 ? k_exact<2> : g.K == 4 ? k_exact<4> : k_exact<8>;
            exact<<<unsigned(nseeds) * unsigned(g.n / XW), 512, 0, st->s>>>(int(st->terms.size()), st->dterms, g.t0, g.t1,
                                                                            st->doct, side, g.n, g.mult, g.r, g.shape,
                                                                            g.n < n ? Adds{} : A, to);
        } else {
            const unsigned nb = unsigned(nseeds) * unsigned(256 / g.mult / (8 / g.K) * g.K);
            const auto rows = g.K == 1 ? k_rows<1> : g.K == 2 ? k_rows<2> : g.K == 4 ? k_rows<4> : k_rows<8>;
            rows<<<nb, 256, 0, st->s>>>(int(st->terms.size()), st->dterms, g.t0, g.t1, st->doct, side, g.mult, res, g.B, tmp);
            k_cols<<<unsigned(nseeds) * unsigned(g.n / 32) * unsigned(g.n / 64), 256, 0, st->s>>>(tmp, to, g.n, g.B,
                                                                                                  g.n < n ? Adds{} : A);
        }
        // (a second group of the full size adds the first's)
        if (g.n < n) {
            A.t[A.n] = room;
            A.side[A.n++] = g.n;
            room += size_t(g.n) * g.n * nseeds;
        } else {
            A = Adds{};
            A.half = st->half;
            A.t[0] = st->dsum;
            A.side[0] = n;
            A.n = 1;
        }
    }
    return true;
}
// the terms [t0, t1) of nseeds seeds, one stack, n x n at res, each blur group blurred, summed into dsum
static void build(CudaTablesState *st, int nseeds, int t0, int t1, int side, int n, double res, float tilt = 0,
                  float *sums = nullptr, int *strips = nullptr) {
    const size_t cells = size_t(n) * n, m = cells * nseeds;
    if (strips) *strips = 0;
    if (!st->fp64 && st->fast && build_fast(st, nseeds, t0, t1, side, n, res, tilt, sums, strips)) return;
    if (!st->fp64) {
        bool plain = true;
        for (int t = t0; t < t1; t++) plain &= !(st->terms[t].blur > 0);
        if (plain) {
            k_table32<<<unsigned(nseeds) * unsigned(n), 256>>>(nseeds, st->dterms, int(st->terms.size()), t0, t1, st->doct, side,
                                                               n, res, st->dsum);
            return;
        }
    }
    for (int t = t0; t < t1; t++)
        if (static bool told = false; !told && st->terms[t].exact && res * st->terms[t].frequency > 1) {
            told = true;
            fprintf(
                stderr,
                "a table of a shape the fast kernels do not take, with cells wider than an octave's lattice: that octave comes out wrong (nothing finer than the table can be blurred here)\n");
        }
    cudaMemset(st->dsum, 0, m * sizeof(float));
    float *grp = st->dbuf, *tmp = st->dbuf + m;
    for (int t = t0; t < t1;) { // terms with the same blur go together
        int e = t + 1;
        while (e < t1 && st->terms[e].blur == st->terms[t].blur) e++;
        if (st->fp64) k_table<<<blocks(m), 256>>>(nseeds, st->dterms, int(st->terms.size()), t, e, st->doct, side, n, res, grp);
        else
            k_table32<<<unsigned(nseeds) * unsigned(n), 256>>>(nseeds, st->dterms, int(st->terms.size()), t, e, st->doct, side, n,
                                                               res, grp);
        const double sigma = st->terms[t].blur / res;
        if (sigma > 0) {
            auto it = st->blur_w.find({sigma, n});
            if (it == st->blur_w.end()) { // made once a (sigma, n)
                const int r = std::min(n / 2, int(std::ceil(3 * sigma)));
                std::vector<float> w(2 * r + 1);
                double sum = 0;
                for (int i = -r; i <= r; i++) {
                    w[i + r] = float(std::exp(-0.5 * i * i / (sigma * sigma)));
                    sum += w[i + r];
                }
                for (auto &x : w) x = float(x / sum);
                float *dw;
                cudaMalloc(&dw, w.size() * sizeof(float));
                cudaMemcpy(dw, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice);
                it = st->blur_w.emplace(std::make_pair(sigma, n), std::make_pair(dw, r)).first;
            }
            float *dw = it->second.first;
            const int r = it->second.second;
            k_blur<<<blocks(m), 256>>>(grp, tmp, nseeds, n, 0, dw, r);
            k_blur<<<blocks(m), 256>>>(tmp, grp, nseeds, n, 1, dw, r);
        }
        k_add<<<blocks(m), 256>>>(grp, st->dsum, m);
        t = e;
    }
}

bool CudaTables::init(const std::vector<CudaTerm> &terms, int amp_terms, int64_t period, int64_t ra, int64_t rb, int sub,
                      int batch, int scheme, bool fp64, int full) {
    st = new CudaTablesState;
    st->fp64 = fp64;
    st->terms = terms;
    st->amp_terms = amp_terms > 0 ? amp_terms : int(terms.size());
    st->period = period;
    st->ra = ra;
    st->rb = rb;
    st->sub = std::max(1, sub);
    st->batch = batch;
    st->scheme = scheme;
    const size_t big = size_t(period / std::min(ra, rb)) * size_t(period / std::min(ra, rb));
    const size_t screen = size_t(period / (ra * st->sub)) * size_t(period / (ra * st->sub)) +
                          size_t(period / (rb * st->sub)) * size_t(period / (rb * st->sub));
    // (a full-resolution screen takes up to 16 seeds a pass; k_screen needs none of it)
    st->buf_floats = std::max(big * full, screen * std::min(batch, 32));
    return cudaMalloc(&st->dterms, terms.size() * sizeof(CudaTerm)) == cudaSuccess &&
           cudaMemcpy(st->dterms, terms.data(), terms.size() * sizeof(CudaTerm), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMalloc(&st->doct, size_t(batch) * terms.size() * 2 * sizeof(GOct)) == cudaSuccess &&
           cudaMalloc(&st->didx, size_t(batch) * 8) == cudaSuccess &&
           cudaMalloc(&st->dbuf, 2 * st->buf_floats * sizeof(float)) == cudaSuccess &&
           cudaMalloc(&st->dsum, st->buf_floats * sizeof(float)) == cudaSuccess &&
           cudaMalloc(&st->dmax, 16 * size_t(batch) * sizeof(float)) == cudaSuccess;
}
void CudaTables::screen(const std::vector<uint64_t> &indices, std::vector<float> &value, int sub) {
    value.assign(indices.size(), 0.f);
    const int nt = int(st->terms.size()), sb = sub > 0 ? sub : st->sub;
    { // one term: both stacks' tables never leave the shared memory
        int K, mult;
        Blur B;
        const double rf = double(st->ra * sb) * st->terms[0].frequency;
        if (st->fast && !st->fp64 && st->batch >= 2 && st->amp_terms == 1 && st->ra == st->rb && step_of(rf, K, mult) &&
            mult == 1 && K <= 2 && 256 * K == st->period / (st->ra * sb) && blur_of(st->terms[0].blur / double(st->ra * sb), B) &&
            B.r <= 7) {
            std::vector<float> v;
            for (size_t at = 0; at < indices.size(); at += st->batch / 2) {
                const int ns = int(std::min<size_t>(st->batch / 2, indices.size() - at));
                v.resize(size_t(ns) * 2);
                cudaMemcpy(st->didx, indices.data() + at, size_t(ns) * 8, cudaMemcpyHostToDevice);
                card_on(CARD_SCREEN);
                k_octaves<<<blocks(size_t(ns) * 2, 128), 128>>>(st->didx, ns, st->dterms, 1, st->scheme, st->doct);
                (K == 1     ? B.r <= 3 ? k_screen<1, 8> : k_screen<1, 16>
                     : B.r <= 3 ? k_screen<2, 8>
                            : k_screen<2, 16>)<<<unsigned(ns) * 2, 256>>>(ns, st->dterms, st->doct, B, st->dmax);
                card_off();
                cudaMemcpy(v.data(), st->dmax, v.size() * sizeof(float), cudaMemcpyDeviceToHost);
                for (int i = 0; i < ns; i++) value[at + i] = v[i * 2] + v[i * 2 + 1];
            }
            return;
        }
    }
    const size_t na = size_t(st->period / (st->ra * sb)), nb = size_t(st->period / (st->rb * sb));
    const int per = std::max(1, std::min<int>(st->batch, int(st->buf_floats / std::max(na * na, nb * nb))));
    for (size_t at = 0; at < indices.size(); at += per) {
        const int ns = int(std::min<size_t>(per, indices.size() - at));
        cudaMemcpy(st->didx, indices.data() + at, size_t(ns) * 8, cudaMemcpyHostToDevice);
        card_on(CARD_SCREEN);
        k_octaves<<<blocks(size_t(ns) * nt * 2, 128), 128>>>(st->didx, ns, st->dterms, nt, st->scheme, st->doct);
        std::vector<float> mx(ns, 0.f), part(ns);
        for (int side = 0; side < 2; side++) {
            const int64_t res = (side ? st->rb : st->ra) * sb;
            const int n = int(st->period / res);
            card_on(CARD_SCREEN);
            build(st, ns, 0, st->amp_terms, side, n, double(res));
            k_max<<<ns, 256>>>(st->dsum, ns, size_t(n) * n, st->dmax);
            card_off();
            cudaMemcpy(part.data(), st->dmax, size_t(ns) * sizeof(float), cudaMemcpyDeviceToHost);
            for (int s = 0; s < ns; s++) mx[s] += part[s];
        }
        for (int s = 0; s < ns; s++) value[at + s] = mx[s];
    }
}
// the same from sequences (k_seqtab), both stacks in one launch a term, the terms with the fewest cells first, each on
// top of the one before; false: a term they do not take (nothing done)
static bool worth_seq(CudaTablesState *st, const std::vector<uint64_t> &indices, std::vector<float> &value, int nt, float tilt,
                      int sub) {
    if (st->fp64 || st->ra != st->rb || nt < 1) return false;
    const double res = double(st->ra) * sub;
    const int n = int(st->period / (st->ra * sub));
    struct Step {
        int t, K, mult, n;
        const float2 *shape;
        SeqTab f;
    };
    std::vector<Step> steps;
    size_t cells = 0;
    for (int t = 0; t < nt; t++) {
        Step s{t, 1, 1, 0, nullptr, nullptr};
        const double sigma = st->terms[t].blur * st->terms[t].frequency;
        int r;
        if (!st->terms[t].exact || st->terms[t].slope || !step_of(res * st->terms[t].frequency, s.K, s.mult)) return false;
        s.n = 256 * s.K / s.mult;
        if (s.n > n) return false;
        shape_of(st, sigma, 0, s.shape, r);
        s.f = seqtab_of(s.K, s.mult, r);
        if (!s.f) return false;
        steps.push_back(s);
    }
    std::stable_sort(steps.begin(), steps.end(), [](const Step &a, const Step &b) { return a.n < b.n; });
    if (steps.back().n != n) return false;
    for (size_t i = 0; i + 1 < steps.size(); i++) cells = std::max(cells, size_t(steps[i].n) * steps[i].n);
    const size_t room = size_t(192) << 20;
    int per = st->batch;
    if (cells) per = std::min<size_t>(per, room / (2 * cells * 2 * 2));
    if (per < 1) return false; // (two tables of two stacks a world)
    const size_t each = size_t(per) * 2 * cells;
    if (cells && each > st->seq_cells) {
        for (auto &b : st->seq_buf) {
            if (b) cudaFree(b);
            b = nullptr;
        }
        st->seq_cells = 0;
        for (auto &b : st->seq_buf)
            if (cudaMalloc(&b, each * 2) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
        st->seq_cells = each;
    }
    const int K = steps.back().K;
    value.assign(indices.size(), 0.f);
    std::vector<float> part(size_t(per) * 2 * K);
    if (part.size() > 16 * size_t(st->batch)) return false;
    for (size_t at = 0; at < indices.size(); at += per) {
        const int ns = int(std::min<size_t>(per, indices.size() - at));
        cudaMemcpy(st->didx, indices.data() + at, size_t(ns) * 8, cudaMemcpyHostToDevice);
        card_on(CARD_SCREEN);
        k_octaves<<<blocks(size_t(ns) * st->terms.size() * 2, 128), 128>>>(st->didx, ns, st->dterms, int(st->terms.size()),
                                                                           st->scheme, st->doct);
        const __half *prev = nullptr;
        int np = 0, b = 0;
        for (size_t i = 0; i < steps.size(); i++) {
            const Step &s = steps[i];
            const bool last = i + 1 == steps.size();
            __half *to = last ? nullptr : reinterpret_cast<__half *>(st->seq_buf[b]);
            if (tabtime.on) cudaDeviceSynchronize();
            const auto began = std::chrono::steady_clock::now();
            s.f<<<unsigned(ns) * 2 * unsigned(s.K), 256>>>(int(st->terms.size()), st->dterms, s.t, st->doct, s.shape, prev, np,
                                                           to, last ? tilt : 0.f, st->dmax);
            prev = to;
            np = s.n;
            b ^= 1;
            if (tabtime.on) {
                cudaDeviceSynchronize();
                auto &v = tabtime.m[{s.K, s.mult, -int(i) - 1, s.n, int(i), int(last)}];
                v[0]++;
                v[1] += std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
                v[2] += 2 * ns;
            }
        }
        card_off();
        cudaMemcpy(part.data(), st->dmax, size_t(ns) * 2 * K * sizeof(float), cudaMemcpyDeviceToHost);
        for (int s = 0; s < ns; s++)
            for (int side = 0; side < 2; side++) {
                double sum = 0;
                for (int q = 0; q < K; q++) sum += part[(s * 2 + side) * K + q];
                value[at + s] += float(std::log(sum / (double(n) * n)));
            }
    }
    return true;
}
// ln mean exp(tilt v) of both stacks' tables of the terms [0, nt), summed: the last term's cells are never written if
// its kernel takes the shape
static void worth_of(CudaTablesState *st, const std::vector<uint64_t> &indices, std::vector<float> &value, int nt, float tilt,
                     int sub) {
    if (st->sequences && worth_seq(st, indices, value, nt, tilt, sub)) {
        if (st->sequences > 1) {
            const int was = st->sequences;
            st->sequences = 0;
            std::vector<float> w;
            worth_of(st, indices, w, nt, tilt, sub);
            st->sequences = was;
            double most = 0, sum = 0;
            for (size_t i = 0; i < w.size(); i++) {
                const double d = std::fabs(w[i] - value[i]);
                most = std::max(most, d);
                sum += d;
            }
            fprintf(
                stderr,
                "worth by sequences: %zu worlds, differs from the tables by %.5f at most, %.6f in the mean (the first: %.4f %.4f)\n",
                w.size(), most, w.empty() ? 0. : sum / double(w.size()), w.empty() ? 0.f : w[0], w.empty() ? 0.f : value[0]);
        }
        return;
    }
    int per = st->batch;
    for (const int64_t r : {st->ra * sub, st->rb * sub}) per = std::min(per, seeds_fit(st, nt, int(st->period / r), double(r)));
    per = std::max(1, per);
    value.assign(indices.size(), 0.f);
    std::vector<float> part(16 * size_t(per));
    for (size_t at = 0; at < indices.size(); at += per) {
        const int ns = int(std::min<size_t>(per, indices.size() - at));
        int strips[2] = {0, 0};
        cudaMemcpy(st->didx, indices.data() + at, size_t(ns) * 8, cudaMemcpyHostToDevice);
        card_on(CARD_SCREEN);
        k_octaves<<<blocks(size_t(ns) * st->terms.size() * 2, 128), 128>>>(st->didx, ns, st->dterms, int(st->terms.size()),
                                                                           st->scheme, st->doct);
        for (int side = 0; side < 2; side++) {
            const int64_t res = (side ? st->rb : st->ra) * sub;
            const int n = int(st->period / res);
            float *to = st->dmax + size_t(side) * 8 * ns;
            build(st, ns, 0, nt, side, n, double(res), tilt, to, &strips[side]);
            if (!strips[side]) k_worth<<<ns, 256>>>(st->dsum, ns, size_t(n) * n, tilt, to);
        }
        card_off();
        cudaMemcpy(part.data(), st->dmax, 16 * size_t(ns) * sizeof(float), cudaMemcpyDeviceToHost);
        for (int side = 0; side < 2; side++)
            for (int s = 0; s < ns; s++) {
                const float *f = part.data() + size_t(side) * 8 * ns;
                const int k = strips[side];
                if (!k) {
                    value[at + s] += f[s];
                    continue;
                }
                const double n = double(st->period / ((side ? st->rb : st->ra) * sub));
                double sum = 0;
                for (int q = 0; q < k; q++) sum += f[s * k + q];
                value[at + s] += float(std::log(sum / (n * n)));
            }
    }
}
bool CudaTables::first(const std::vector<uint64_t> &indices, std::vector<float> &value, float tilt, int sub, int nterms) {
    if (st->fp64 || !st->fast || nterms < 1 || nterms > int(st->terms.size())) return false;
    for (const int64_t r : {st->ra * sub, st->rb * sub}) {
        std::vector<Group> gs;
        if (!groups_of(st, 0, nterms, int(st->period / r), double(r), gs)) return false;
        for (const auto &g : gs)
            if (!g.corners) return false;
    }
    worth_of(st, indices, value, nterms, tilt, sub);
    return true;
}
bool CudaTables::quick(int sub) const {
    if (st->fp64 || !st->fast) return false;
    for (const int64_t r : {st->ra * sub, st->rb * sub}) {
        std::vector<Group> gs;
        if (!groups_of(st, 0, int(st->terms.size()), int(st->period / r), double(r), gs)) return false;
    }
    return true;
}
void CudaTables::by_sequences(int mode) { st->sequences = mode; }
void CudaTables::worth(const std::vector<uint64_t> &indices, std::vector<float> &value, float tilt, int sub) {
    worth_of(st, indices, value, int(st->terms.size()), tilt, sub);
}
bool CudaTables::tables(uint64_t index, float amp, std::vector<float> &A, std::vector<float> &B) {
    const int nt = int(st->terms.size());
    cudaMemcpy(st->didx, &index, 8, cudaMemcpyHostToDevice);
    card_on(CARD_TABLES);
    k_octaves<<<blocks(size_t(nt) * 2, 128), 128>>>(st->didx, 1, st->dterms, nt, st->scheme, st->doct);
    // the screened terms alone first, at full resolution
    if (amp > -1e29f && st->amp_terms < nt) {
        float total = 0;
        for (int side = 0; side < 2; side++) {
            const int64_t res = side ? st->rb : st->ra;
            const int n = int(st->period / res);
            card_on(CARD_TABLES);
            build(st, 1, 0, st->amp_terms, side, n, double(res));
            k_max<<<1, 256>>>(st->dsum, 1, size_t(n) * n, st->dmax);
            float m;
            card_off();
            cudaMemcpy(&m, st->dmax, sizeof m, cudaMemcpyDeviceToHost);
            total += m;
        }
        if (total < amp) return false;
    }
    float total = 0;
    for (int side = 0; side < 2; side++) {
        const int64_t res = side ? st->rb : st->ra;
        const int n = int(st->period / res);
        card_on(CARD_TABLES);
        build(st, 1, 0, nt, side, n, double(res));
        std::vector<float> &out = side ? B : A;
        out.resize(size_t(n) * n);
        card_off();
        cudaMemcpy(out.data(), st->dsum, out.size() * sizeof(float), cudaMemcpyDeviceToHost);
        float m = -3e38f;
        for (const float x : out) m = x > m ? x : m;
        total += m;
    }
    return !(amp > -1e29f && st->amp_terms == nt && total < amp);
}
void CudaTables::tables_batch(const std::vector<uint64_t> &indices, std::vector<std::vector<float>> &A,
                              std::vector<std::vector<float>> &B) {
    const int nt = int(st->terms.size());
    A.resize(indices.size());
    B.resize(indices.size());
    const size_t na = size_t(st->period / st->ra), nb = size_t(st->period / st->rb);
    const int per = std::max(1, std::min<int>(st->batch, int(st->buf_floats / std::max(na * na, nb * nb))));
    for (size_t at = 0; at < indices.size(); at += per) {
        const int ns = int(std::min<size_t>(per, indices.size() - at));
        cudaMemcpy(st->didx, indices.data() + at, size_t(ns) * 8, cudaMemcpyHostToDevice);
        card_on(CARD_TABLES);
        k_octaves<<<blocks(size_t(ns) * nt * 2, 128), 128>>>(st->didx, ns, st->dterms, nt, st->scheme, st->doct);
        for (int side = 0; side < 2; side++) {
            const int64_t res = side ? st->rb : st->ra;
            const int n = int(st->period / res);
            const size_t cells = size_t(n) * n;
            card_on(CARD_TABLES);
            build(st, ns, 0, nt, side, n, double(res));
            card_off();
            for (int k = 0; k < ns; k++) {
                std::vector<float> &out = side ? B[at + k] : A[at + k];
                out.resize(cells);
                cudaMemcpy(out.data(), st->dsum + size_t(k) * cells, cells * sizeof(float), cudaMemcpyDeviceToHost);
            }
        }
    }
}
// the q-th smallest (0-based) of n floats on the card (a radix select, 8 bits a pass)
static float select_rank(CudaTablesState *st, const float *a, size_t n, size_t q) {
    uint32_t prefix = 0, pmask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        card_on(CARD_SCAN);
        cudaMemset(st->hist, 0, 256 * sizeof(unsigned));
        k_hist<<<std::min<unsigned>(blocks(n), 1024), 256>>>(a, n, prefix, pmask, shift, st->hist);
        unsigned h[256];
        card_off();
        cudaMemcpy(h, st->hist, sizeof h, cudaMemcpyDeviceToHost);
        int d = 0;
        for (; d < 255 && q >= h[d]; d++) q -= h[d];
        prefix |= uint32_t(d) << shift;
        pmask |= 0xffu << shift;
    }
    const uint32_t k = prefix;
    const uint32_t b = k ^ ((k >> 31) ? 0x80000000u : 0xffffffffu);
    float f;
    memcpy(&f, &b, 4);
    return f;
}
bool CudaTables::fine_init(const std::vector<CudaTerm> &terms, int bucket, int step, int half, int nsites,
                           const std::vector<std::pair<int, int>> &bands, const std::vector<double> &centre,
                           const std::vector<double> &bhalf) {
    if (half > 3) return false;
    st->nfine = int(terms.size());
    st->fbucket = bucket;
    st->fstep = step;
    st->fhalf = half;
    st->fsites = nsites;
    st->fnband = int(std::min<size_t>(bands.size(), 2));
    float c[2] = {0, 0}, h[2] = {1, 1};
    int b0[2] = {0, 0}, b1[2] = {0, 0};
    for (int b = 0; b < st->fnband; b++) {
        c[b] = float(centre[b]);
        h[b] = float(bhalf[b]);
        b0[b] = bands[b].first;
        b1[b] = bands[b].second;
    }
    cudaMemcpyToSymbol(fBandC, c, sizeof c);
    cudaMemcpyToSymbol(fBandH, h, sizeof h);
    cudaMemcpyToSymbol(fBand0, b0, sizeof b0);
    cudaMemcpyToSymbol(fBand1, b1, sizeof b1);
    return cudaMalloc(&st->fterms, terms.size() * sizeof(CudaTerm)) == cudaSuccess &&
           cudaMemcpy(st->fterms, terms.data(), terms.size() * sizeof(CudaTerm), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMalloc(&st->foct, terms.size() * 2 * sizeof(GOct)) == cudaSuccess &&
           cudaMalloc(&st->fhash, size_t(CudaTablesState::FSLOTS) * 8) == cudaSuccess &&
           cudaMalloc(&st->fs1, size_t(CudaTablesState::FCAP) * sizeof(CudaSite)) == cudaSuccess &&
           cudaMalloc(&st->fs2, size_t(CudaTablesState::FCAP) * sizeof(CudaSite)) == cudaSuccess &&
           cudaMalloc(&st->fval, size_t(CudaTablesState::FCAP) * sizeof(float)) == cudaSuccess;
}
// the places of one seed (its index in *didx_one) -> its best sites
static void fine_sites(CudaTablesState *st, const uint64_t *didx_one, const CudaCand *src, unsigned nc,
                       std::vector<CudaSite> &out, bool sorted) {
    out.clear();
    if (!nc) return;
    card_on(CARD_SCAN);
    k_octaves<<<blocks(size_t(st->nfine) * 2, 128), 128>>>(didx_one, 1, st->fterms, st->nfine, st->scheme, st->foct);
    cudaMemset(st->fhash, 0, size_t(CudaTablesState::FSLOTS) * 8);
    cudaMemset(st->ncand, 0, sizeof(unsigned));
    k_bucket<<<blocks(nc), 256>>>(src, nullptr, nc, st->fbucket, st->fhash);
    k_bucketkeep<<<blocks(nc), 256>>>(src, nullptr, nc, st->fbucket, st->fhash, st->fs1, st->ncand, CudaTablesState::FCAP);
    unsigned n;
    card_off();
    cudaMemcpy(&n, st->ncand, sizeof n, cudaMemcpyDeviceToHost);
    n = std::min(n, CudaTablesState::FCAP);
    if (!n) return;
    card_on(CARD_SCAN);
    k_fine<<<blocks(n, 128), 128>>>(st->fs1, nullptr, n, st->fterms, st->nfine, st->foct, st->fstep, st->fhalf, st->fnband,
                                    st->fval);
    const CudaSite *r = st->fs1;
    if (n > unsigned(st->fsites)) {
        const float t = select_rank(st, st->fval, n, n - size_t(st->fsites));
        card_on(CARD_SCAN);
        cudaMemset(st->ncand, 0, sizeof(unsigned));
        k_finekeep<<<blocks(n), 256>>>(st->fs1, n, t, st->fs2, st->ncand);
        card_off();
        cudaMemcpy(&n, st->ncand, sizeof n, cudaMemcpyDeviceToHost);
        r = st->fs2;
    }
    out.resize(n);
    card_off();
    cudaMemcpy(out.data(), r, size_t(n) * sizeof(CudaSite), cudaMemcpyDeviceToHost);
    if (sorted || out.size() > size_t(st->fsites))
        std::sort(out.begin(), out.end(), [](const CudaSite &a, const CudaSite &b) {
            return a.fine != b.fine ? a.fine > b.fine : a.x != b.x ? a.x < b.x : a.z < b.z;
        });
    if (out.size() > size_t(st->fsites)) out.resize(st->fsites);
}
bool CudaTables::scan_init(double fa, int stride, int keep, const std::vector<std::vector<std::pair<int, int>>> &copies) {
    st->fa = fa;
    st->stride = std::max(1, stride);
    st->keep = keep;
    const int nA = int(copies.size());
    st->hcoff.assign(nA, 0);
    st->hcn.assign(nA, 0);
    st->hcw.clear();
    st->hcb.clear();
    st->maxcop = 0;
    for (int i = 0; i < nA; i++) {
        st->hcoff[i] = int(st->hcw.size());
        st->hcn[i] = int(copies[i].size());
        st->maxcop = std::max(st->maxcop, st->hcn[i]);
        for (const auto &c : copies[i]) {
            st->hcw.push_back(c.first);
            st->hcb.push_back(c.second);
        }
    }
    const int64_t nB = st->period / st->rb;
    const size_t cellsA = size_t(nA) * nA;
    st->cap = size_t(1) << 22;
    st->tcap = size_t(256) * st->maxcop * st->maxcop;
    return cudaMalloc(&st->coff, nA * sizeof(int)) == cudaSuccess && cudaMalloc(&st->cn, nA * sizeof(int)) == cudaSuccess &&
           cudaMalloc(&st->cw, st->hcw.size() * sizeof(int)) == cudaSuccess &&
           cudaMalloc(&st->cb, st->hcb.size() * sizeof(int)) == cudaSuccess &&
           cudaMemcpy(st->coff, st->hcoff.data(), nA * sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(st->cn, st->hcn.data(), nA * sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(st->cw, st->hcw.data(), st->hcw.size() * sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(st->cb, st->hcb.data(), st->hcb.size() * sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMalloc(&st->dA, size_t(st->batch) * cellsA * sizeof(float)) == cudaSuccess &&
           cudaMalloc(&st->rowmax, nA * sizeof(float)) == cudaSuccess &&
           cudaMalloc(&st->browmax, size_t(nB) * sizeof(float)) == cudaSuccess &&
           cudaMalloc(&st->rowtop, cellsA * sizeof(int)) == cudaSuccess &&
           cudaMalloc(&st->rowcnt, nA * sizeof(int)) == cudaSuccess &&
           cudaMalloc(&st->hist, 256 * sizeof(unsigned)) == cudaSuccess &&
           cudaMalloc(&st->ncand, sizeof(unsigned)) == cudaSuccess &&
           cudaMalloc(&st->cand, st->cap * sizeof(CudaCand)) == cudaSuccess &&
           cudaMalloc(&st->tvals, st->tcap * sizeof(float)) == cudaSuccess &&
           cudaMalloc(&st->dcells, 512 * sizeof(int)) == cudaSuccess &&
           cudaMalloc(&st->rowfirst, nA * sizeof(int)) == cudaSuccess &&
           cudaMalloc(&st->dkeys, 2 * sizeof(unsigned)) == cudaSuccess &&
           cudaMalloc(&st->cscore, st->cap * sizeof(float)) == cudaSuccess &&
           cudaMalloc(&st->cand2, st->cap * sizeof(CudaCand)) == cudaSuccess &&
           ((st->profile = getenv("OCTAVIAN_SCAN_PROFILE") ? std::max(1, atoi(getenv("OCTAVIAN_SCAN_PROFILE"))) : 0), true);
}
void CudaTables::scan_batch(const std::vector<uint64_t> &indices, std::vector<std::vector<CudaCand>> &cand,
                            std::vector<float> &amax, std::vector<uint8_t> &ok, std::vector<std::vector<float>> &A,
                            std::vector<std::vector<float>> &B) {
    const int nt = int(st->terms.size());
    const size_t m = indices.size();
    cand.assign(m, {});
    amax.assign(m, 0.f);
    ok.assign(m, 1);
    A.resize(m);
    B.resize(m);
    sites.assign(st->nfine ? m : 0, {});
    const int nA = int(st->period / st->ra), nB = int(st->period / st->rb);
    const size_t cellsA = size_t(nA) * nA, cellsB = size_t(nB) * nB;
    const int per = std::max(1, std::min<int>(st->batch, int(st->buf_floats / std::max(cellsA, cellsB))));
    for (size_t at = 0; at < m; at += per) {
        const int ns = int(std::min<size_t>(per, m - at));
        auto tick = [&](int ph, std::chrono::steady_clock::time_point &t) {
            if (!st->profile) return;
            cudaDeviceSynchronize();
            const auto u = std::chrono::steady_clock::now();
            st->prof[ph] += std::chrono::duration<double>(u - t).count();
            t = u;
        };
        auto tb = std::chrono::steady_clock::now();
        cudaMemcpy(st->didx, indices.data() + at, size_t(ns) * 8, cudaMemcpyHostToDevice);
        card_on(CARD_TABLES);
        k_octaves<<<blocks(size_t(ns) * nt * 2, 128), 128>>>(st->didx, ns, st->dterms, nt, st->scheme, st->doct);
        build(st, ns, 0, nt, 0, nA, double(st->ra));
        cudaMemcpy(st->dA, st->dsum, size_t(ns) * cellsA * sizeof(float), cudaMemcpyDeviceToDevice);
        build(st, ns, 0, nt, 1, nB, double(st->rb));
        card_next(CARD_SCAN);
        tick(0, tb);
        for (int k = 0; k < ns; k++) {
            const size_t i = at + k;
            const float *dA = st->dA + size_t(k) * cellsA, *dB = st->dsum + size_t(k) * cellsB;
            auto t = std::chrono::steady_clock::now();
            card_on(CARD_SCAN);
            cudaMemset(st->dkeys, 0, 2 * sizeof(unsigned));
            k_maxkey<<<std::min<unsigned>(blocks(cellsA), 512), 256>>>(dA, cellsA, st->dkeys);
            k_maxkey<<<std::min<unsigned>(blocks(cellsB), 512), 256>>>(dB, cellsB, st->dkeys + 1);
            unsigned mk[2];
            card_off();
            cudaMemcpy(mk, st->dkeys, 8, cudaMemcpyDeviceToHost);
            float mab[2];
            for (int q = 0; q < 2; q++) {
                const uint32_t b = mk[q] ^ ((mk[q] >> 31) ? 0x80000000u : 0xffffffffu);
                memcpy(&mab[q], &b, 4);
            }
            amax[i] = mab[0] + mab[1];
            tick(1, t);
            // (as the CPU: nth_element at that rank)
            const float qa = select_rank(st, dA, cellsA, size_t((1 - st->fa) * double(cellsA)));
            tick(2, t);
            card_on(CARD_SCAN);
            k_rowtop<<<(nA + st->stride - 1) / st->stride, 256>>>(dA, nA, st->stride, qa, st->rowtop, st->rowcnt, st->rowmax);
            k_rowmax<<<nB, 256>>>(dB, nB, st->browmax);
            k_first<<<blocks(nA), 256>>>(st->rowtop, nA, st->rowfirst);
            // the bound: the keep-th best score of the best scan rows' best cells at all their copies (a subset of the
            // scan's scores)
            std::vector<float> rmax(nA);
            std::vector<int> rcnt(nA), rfirst(nA);
            card_off();
            cudaMemcpy(rmax.data(), st->rowmax, nA * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(rcnt.data(), st->rowcnt, nA * sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(rfirst.data(), st->rowfirst, nA * sizeof(int), cudaMemcpyDeviceToHost);
            tick(3, t);
            std::vector<int> rows;
            bool full = false;
            for (int r = 0; r < nA; r += st->stride) {
                if (rcnt[r] > 0) rows.push_back(r);
                full |= rcnt[r] < 0;
            }
            // a row with more cells than a block sorts: this seed's tables for the CPU scan
            if (full) {
                ok[i] = 0;
                A[i].resize(cellsA);
                B[i].resize(cellsB);
                cudaMemcpy(A[i].data(), dA, cellsA * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(B[i].data(), dB, cellsB * sizeof(float), cudaMemcpyDeviceToHost);
                continue;
            }
            // (~3e5 scores: enough for a tight bound, cheap to rank)
            const int g = std::min<int>(std::clamp(300000 / std::max(1, st->maxcop * st->maxcop), 8, 256), int(rows.size()));
            std::partial_sort(rows.begin(), rows.begin() + g, rows.end(), [&](int a, int b) { return rmax[a] > rmax[b]; });
            std::vector<int> cells(2 * g);
            for (int q = 0; q < g; q++) {
                cells[2 * q] = rows[q];
                cells[2 * q + 1] = rfirst[rows[q]];
            }
            float t0 = -3e38f;
            const size_t nsc = size_t(g) * st->maxcop * st->maxcop;
            if (g > 0 && nsc >= size_t(st->keep) && st->keep > 0) {
                cudaMemcpy(st->dcells, cells.data(), cells.size() * sizeof(int), cudaMemcpyHostToDevice);
                card_on(CARD_SCAN);
                k_cellscores<<<g, 256>>>(dA, dB, nA, nB, st->dcells, g, st->coff, st->cn, st->cb, st->maxcop, st->tvals);
                // (missing copies count as -3e38: they sit at the bottom)
                t0 = select_rank(st, st->tvals, nsc, nsc - size_t(st->keep));
            }
            tick(4, t);
            card_on(CARD_SCAN);
            cudaMemset(st->ncand, 0, sizeof(unsigned));
            k_scan<<<dim3((nA + st->stride - 1) / st->stride, st->maxcop), 64>>>(
                dA, dB, nA, nB, st->stride, st->rowtop, st->rowcnt, st->rowmax, st->browmax, st->coff, st->cn, st->cw, st->cb, t0,
                st->cand, st->ncand, unsigned(st->cap));
            unsigned nc;
            card_off();
            cudaMemcpy(&nc, st->ncand, sizeof nc, cudaMemcpyDeviceToHost);
            tick(5, t);
            if (nc > st->cap) { // too many: this seed's tables for the CPU scan
                ok[i] = 0;
                A[i].resize(cellsA);
                B[i].resize(cellsB);
                cudaMemcpy(A[i].data(), dA, cellsA * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(B[i].data(), dB, cellsB * sizeof(float), cudaMemcpyDeviceToHost);
                continue;
            }
            const CudaCand *src = st->cand;
            // only the places at the keep-th best score or more (ties kept): the CPU sorts those
            if (st->keep > 0 && nc > unsigned(st->keep)) {
                card_on(CARD_SCAN);
                k_candscore<<<blocks(nc), 256>>>(st->cand, nc, st->cscore);
                const float t1 = select_rank(st, st->cscore, nc, nc - size_t(st->keep));
                card_on(CARD_SCAN);
                cudaMemset(st->ncand, 0, sizeof(unsigned));
                k_compact<<<blocks(nc), 256>>>(st->cand, nc, t1, st->cand2, st->ncand);
                card_off();
                cudaMemcpy(&nc, st->ncand, sizeof nc, cudaMemcpyDeviceToHost);
                src = st->cand2;
            }
            if (st->nfine) fine_sites(st, st->didx + k, src, nc, sites[i], sorted);
            else {
                cand[i].resize(nc);
                cudaMemcpy(cand[i].data(), src, size_t(nc) * sizeof(CudaCand), cudaMemcpyDeviceToHost);
            }
            tick(6, t);
            if (st->profile && ++st->prof_n % st->profile == 0)
                fprintf(
                    stderr,
                    "scan on the card, ms a seed: tables %.3f max %.3f select %.3f rows %.3f bound %.3f scan %.3f copy %.3f (last: %u places)\n",
                    1e3 * st->prof[0] / st->prof_n, 1e3 * st->prof[1] / st->prof_n, 1e3 * st->prof[2] / st->prof_n,
                    1e3 * st->prof[3] / st->prof_n, 1e3 * st->prof[4] / st->prof_n, 1e3 * st->prof[5] / st->prof_n,
                    1e3 * st->prof[6] / st->prof_n, nc);
        }
    }
}
bool CudaTables::quick_init(int max_sites) {
    st->qcap = unsigned(max_sites);
    st->qcand = unsigned(std::min<size_t>(st->cap, std::max<size_t>(size_t(st->keep) * 4, 1u << 16)));
    double r = 0;
    for (const auto &t : st->terms) r += std::fabs(t.coef * t.weight) * 2.2;
    st->qrange = float(std::max(r, 1e-6));
    if (!(st->nfine > 0 && st->nfine <= 12 && st->nband == 0)) return false;
    // (a row's cells over the threshold: a few in all but the widest scans)
    const size_t nA = size_t(st->period / st->ra), nB = size_t(st->period / st->rb);
    st->qrowcap = int(st->fa > .02 ? nA : std::max<size_t>(64, nA / 4));
    if (cudaMalloc(&st->qsites, size_t(st->batch) * st->qcap * sizeof(CudaSite)) != cudaSuccess ||
        cudaMalloc(&st->qn, (st->batch + 1) * sizeof(unsigned)) != cudaSuccess)
        return false;
    // fewer worlds a launch where the card is short of room
    for (st->qper = getenv("OCTAVIAN_SCAN_WORLDS") ? std::clamp(atoi(getenv("OCTAVIAN_SCAN_WORLDS")), 1, st->batch) : st->batch;
         st->qper > 0; st->qper /= 2) {
        const size_t q = size_t(st->qper);
        void *got[9] = {};
        int n = 0;
        auto take = [&](auto *&p, size_t count) {
            p = nullptr;
            if (n < 0) return;
            void *v = nullptr;
            if (cudaMalloc(&v, count * sizeof(*p)) != cudaSuccess) {
                while (n > 0) cudaFree(got[--n]);
                n = -1;
                return;
            }
            got[n++] = v;
            p = static_cast<std::remove_reference_t<decltype(p)>>(v);
        };
        take(st->qk, q);
        take(st->qhist, q * QBINS);
        take(st->qrowtop, q * nA * st->qrowcap);
        take(st->qrowcnt, q * nA);
        take(st->qrowmax, q * nA);
        take(st->qbrowmax, q * nB);
        take(st->qcands, q * st->qcand);
        take(st->qhash, q * CudaTablesState::FSLOTS);
        take(st->qoct, q * st->nfine * 2);
        if (n < 0) continue;
        cudaGetLastError();
        return cudaMemset(st->qhist, 0, q * QBINS * sizeof(unsigned)) == cudaSuccess &&
               cudaMemset(st->qhash, 0, q * CudaTablesState::FSLOTS * 8) == cudaSuccess;
    }
    return false;
}
void CudaTables::quick_batch(const std::vector<uint64_t> &indices, std::vector<float> &amax) {
    const int nt = int(st->terms.size());
    const size_t m = indices.size();
    sites.assign(m, {});
    amax.assign(m, 0.f);
    const int nA = int(st->period / st->ra), nB = int(st->period / st->rb), rows = (nA + st->stride - 1) / st->stride;
    const size_t cellsA = size_t(nA) * nA, cellsB = size_t(nB) * nB;
    const int per = std::max(1, std::min<int>(st->batch, int(st->buf_floats / std::max(cellsA, cellsB))));
    auto t = std::chrono::steady_clock::now();
    auto tick = [&](int ph) {
        if (!st->profile) return;
        cudaDeviceSynchronize();
        const auto u = std::chrono::steady_clock::now();
        st->prof[ph] += std::chrono::duration<double>(u - t).count();
        t = u;
    };
    for (size_t at = 0; at < m; at += per) {
        tick(7);
        const int ns = int(std::min<size_t>(per, m - at));
        cudaMemcpy(st->didx, indices.data() + at, size_t(ns) * 8, cudaMemcpyHostToDevice);
        card_on(CARD_TABLES);
        k_octaves<<<blocks(size_t(ns) * nt * 2, 128), 128>>>(st->didx, ns, st->dterms, nt, st->scheme, st->doct);
        tick(0);
        build(st, ns, 0, nt, 0, nA, double(st->ra));
        cudaMemcpy(st->dA, st->dsum, size_t(ns) * cellsA * sizeof(float), cudaMemcpyDeviceToDevice);
        build(st, ns, 0, nt, 1, nB, double(st->rb));
        card_next(CARD_SCAN);
        tick(1);
        k_max<<<ns, 256>>>(st->dA, ns, cellsA, st->dmax);
        cudaMemset(st->qn, 0, ns * sizeof(unsigned));
        // (all worlds of the pass at once where there is room)
        for (int k = 0; k < ns; k += st->qper) {
            const int q = std::min(st->qper, ns - k);
            const float *dA = st->dA + size_t(k) * cellsA, *dB = st->dsum + size_t(k) * cellsB;
            CudaSite *out = st->qsites + size_t(k) * st->qcap;
            k_bhist<<<unsigned(q) * unsigned(std::clamp<size_t>(cellsA >> 15, 1, 64)), 256>>>(dA, cellsA, q, st->qrange,
                                                                                              st->qhist);
            k_qcut<<<q, 128>>>(st->qhist, st->qrange, unsigned(std::max(1., st->fa * double(cellsA))), 0, st->qk);
            tick(2);
            k_brows<<<dim3(rows, q), 256>>>(dA, nA, st->stride, st->qk, st->qrowtop, st->qrowcap, st->qrowcnt, st->qrowmax);
            k_rowmax<<<unsigned(nB) * q, 256>>>(dB, nB, st->qbrowmax);
            const dim3 g(rows, (st->maxcop + QCOPIES - 1) / QCOPIES, q);
            tick(3);
            for (int sample = 1; sample >= 0; sample--) {
                k_bscan<<<g, 64>>>(dA, dB, nA, nB, st->stride, st->qrowtop, st->qrowcap, st->qrowcnt, st->qrowmax, st->qbrowmax,
                                   st->coff, st->cn, st->cw, st->cb, st->qk, sample, st->qhist, st->qrange, st->qcands,
                                   st->qcand);
                if (sample) k_qcut<<<q, 128>>>(st->qhist, st->qrange, unsigned(std::max(1, st->keep / QSAMPLE)), 1, st->qk);
            }
            tick(4);
            const dim3 c(blocks(st->qcand), q);
            k_bbucket<<<c, 256>>>(st->qcands, st->qk, st->qcand, st->fbucket, st->qhash);
            k_bbucketkeep<<<c, 256>>>(st->qcands, st->qk, st->qcand, st->fbucket, st->qhash, out, st->qn + k, st->qcap);
            k_bunhash<<<c, 256>>>(st->qcands, st->qk, st->qcand, st->fbucket, st->qhash);
            tick(5);
            k_octaves<<<blocks(size_t(q) * st->nfine * 2, 128), 128>>>(st->didx + k, q, st->fterms, st->nfine, st->scheme,
                                                                       st->qoct);
            k_qfine<<<dim3(st->qcap > 4096 ? 64 : 16, q), 128>>>(out, st->qn + k, st->qcap, st->fterms, st->nfine, st->qoct,
                                                                 st->fstep, st->fhalf, st->fnband);
            tick(6);
        }
        if (st->profile && (st->prof_n += ns) % st->profile == 0) {
            fprintf(
                stderr,
                "quick scan, ms a seed: octaves %.3f tables %.3f quantile %.3f rows %.3f places %.3f buckets %.3f fine %.3f\n",
                1e3 * st->prof[0] / st->prof_n, 1e3 * st->prof[1] / st->prof_n, 1e3 * st->prof[2] / st->prof_n,
                1e3 * st->prof[3] / st->prof_n, 1e3 * st->prof[4] / st->prof_n, 1e3 * st->prof[5] / st->prof_n,
                1e3 * st->prof[6] / st->prof_n);
        }
        std::vector<unsigned> n(ns);
        std::vector<float> ma(ns), mb(ns);
        card_off();
        cudaMemcpy(n.data(), st->qn, ns * sizeof(unsigned), cudaMemcpyDeviceToHost);
        cudaMemcpy(ma.data(), st->dmax, ns * sizeof(float), cudaMemcpyDeviceToHost);
        card_on(CARD_SCAN);
        k_max<<<ns, 256>>>(st->dsum, ns, cellsB, st->dmax);
        card_off();
        cudaMemcpy(mb.data(), st->dmax, ns * sizeof(float), cudaMemcpyDeviceToHost);
        for (int k = 0; k < ns; k++) amax[at + k] = ma[k] + mb[k];
        // (the soft order's first pass, on the card as after the band scan: without it `soft`'s KEEP did nothing here
        // and every place got the whole pass)
        if (places) {
            for (unsigned &q : n) q = std::min(q, st->qcap);
            if (!places(std::vector<uint64_t>(indices.begin() + at, indices.begin() + at + ns), st->qsites, st->qcap, n,
                        sites.data() + at)) {
                sites.assign(m, {});
                return;
            }
        } else
            for (int k = 0; k < ns; k++) {
                auto &v = sites[at + k];
                v.resize(std::min(n[k], st->qcap));
                if (!v.empty())
                    cudaMemcpy(v.data(), st->qsites + size_t(k) * st->qcap, v.size() * sizeof(CudaSite), cudaMemcpyDeviceToHost);
            }
    }
}
bool CudaTables::band_init(const std::vector<std::pair<int, int>> &terms, const std::vector<double> &centre,
                           const std::vector<double> &half, double R, double fa, int stride, int keep,
                           const std::vector<std::vector<std::pair<int, int>>> &copies) {
    if (!scan_init(fa, stride, keep, copies)) return false; // (the copies, the selection buffers)
    st->nband = int(std::min<size_t>(terms.size(), 2));
    st->band_r = R;
    float c[2] = {0, 0}, h[2] = {1, 1};
    for (int b = 0; b < st->nband; b++) {
        st->bterms[b] = terms[b];
        st->bcentre[b] = centre[b];
        st->bhalf[b] = half[b];
        c[b] = float(centre[b]);
        h[b] = float(half[b]);
    }
    cudaMemcpyToSymbol(cBandC, c, sizeof c);
    cudaMemcpyToSymbol(cBandH, h, sizeof h);
    cudaMemcpyToSymbol(cNBand, &st->nband, sizeof(int));
    const size_t nA = size_t(st->period / st->ra), nB = size_t(st->period / st->rb);
    const size_t m = ((nA + st->stride - 1) / st->stride) * ((nA + st->stride - 1) / st->stride);
    st->bcap = std::max<size_t>(size_t(4) << 20, size_t(st->fa * double(m) * 2 + 64) * st->maxcop * st->maxcop);
    bool ok = cudaMalloc(&st->SA, nA * nA * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&st->SB, nB * nB * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&st->svals, m * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&st->bcells, 2 * size_t(st->fa * double(m) * 2 + 64) * sizeof(int)) == cudaSuccess &&
              cudaMalloc(&st->bcost, st->bcap * sizeof(float)) == cudaSuccess;
    // (the band scan's candidates: one per cell copy pair; cand2 keeps scan_init's 1 << 22)
    cudaFree(st->cand);
    cudaFree(st->cscore);
    st->cscore = nullptr;
    st->cap = st->bcap;
    ok = ok && cudaMalloc(&st->cand, st->bcap * sizeof(CudaCand)) == cudaSuccess;
    for (int b = 0; b < st->nband && ok; b++)
        ok = cudaMalloc(&st->bA[b], nA * nA * sizeof(float)) == cudaSuccess &&
             cudaMalloc(&st->bB[b], nB * nB * sizeof(float)) == cudaSuccess;
    return ok;
}
// each band's tables of both stacks and their slope costs
static void band_tables(CudaTablesState *st, int nA, int nB) {
    const size_t cellsA = size_t(nA) * nA, cellsB = size_t(nB) * nB;
    cudaMemset(st->SA, 0, cellsA * sizeof(float));
    cudaMemset(st->SB, 0, cellsB * sizeof(float));
    for (int b = 0; b < st->nband; b++) {
        build(st, 1, st->bterms[b].first, st->bterms[b].second, 0, nA, double(st->ra));
        cudaMemcpy(st->bA[b], st->dsum, cellsA * sizeof(float), cudaMemcpyDeviceToDevice);
        build(st, 1, st->bterms[b].first, st->bterms[b].second, 1, nB, double(st->rb));
        cudaMemcpy(st->bB[b], st->dsum, cellsB * sizeof(float), cudaMemcpyDeviceToDevice);
        if (st->band_r > 0) {
            k_slope<<<blocks(cellsA), 256>>>(st->bA[b], nA, float(st->band_r / (double(st->ra) * st->bhalf[b] * 2)), st->SA);
            k_slope<<<blocks(cellsB), 256>>>(st->bB[b], nB, float(st->band_r / (double(st->rb) * st->bhalf[b] * 2)), st->SB);
        }
    }
}
// the buffers of the scan without the host, at the first call
static bool band_room(CudaTablesState *st) {
    if (st->bsites) return true;
    return cudaMalloc(&st->sel, sizeof(CardSel)) == cudaSuccess &&
           cudaMalloc(&st->bn, 4 * CudaTablesState::BPASS * sizeof(unsigned)) == cudaSuccess &&
           cudaMalloc(&st->bsites, CudaTablesState::BPASS * size_t(st->fsites) * sizeof(CudaSite)) == cudaSuccess;
}
void CudaTables::band_batch(const std::vector<uint64_t> &indices, std::vector<std::vector<CudaCand>> &cand,
                            std::vector<uint8_t> &ok) {
    const size_t m = indices.size();
    cand.assign(m, {});
    ok.assign(m, 1);
    sites.assign(st->nfine ? m : 0, {});
    const int nA = int(st->period / st->ra), nB = int(st->period / st->rb);
    const size_t cellsA = size_t(nA) * nA, cellsB = size_t(nB) * nB;
    const int nt = int(st->terms.size());
    const int mA = (nA + st->stride - 1) / st->stride;
    const size_t ms = size_t(mA) * mA;
    const unsigned cellcap = unsigned(st->fa * double(ms) * 2 + 64);
    auto tick = [&](int ph, std::chrono::steady_clock::time_point &t) {
        if (!st->profile) return;
        cudaDeviceSynchronize();
        const auto u = std::chrono::steady_clock::now();
        st->prof[ph] += std::chrono::duration<double>(u - t).count();
        t = u;
    };
    // every decision on the card, one read a batch: the host's round trips (17 a world) and its sort took twice the card's time
    static const bool host = getenv("OCTAVIAN_BAND_HOST") && atoi(getenv("OCTAVIAN_BAND_HOST")); // (1: the old way, to compare)
    const size_t mostpairs = size_t(cellcap) * st->maxcop * st->maxcop;
    const unsigned mostplaces = unsigned(std::min<size_t>(size_t(1) << 22, std::max<size_t>(size_t(st->keep) * 4, 65536)));
    if (st->nfine && !host && mostpairs <= st->bcap && m <= size_t(st->batch) && band_room(st)) {
        auto t = std::chrono::steady_clock::now();
        constexpr size_t PASS = CudaTablesState::BPASS;
        for (size_t at = 0; at < m; at += PASS) {
            const size_t ns = std::min(PASS, m - at);
            cudaMemcpy(st->didx, indices.data() + at, ns * 8, cudaMemcpyHostToDevice);
            cudaMemset(st->bn, 0, ns * 4 * sizeof(unsigned));
            cudaMemset(st->hist, 0, 256 * sizeof(unsigned));
            auto select = [&](const float *a, size_t most) {
                const unsigned g = std::min<unsigned>(blocks(most), 1024);
                for (int shift = 24; shift >= 0; shift -= 8) {
                    k_selhist<<<g, 256>>>(a, st->sel, shift, st->hist);
                    k_selpick<<<1, 256>>>(st->sel, shift, st->hist);
                }
            };
            for (size_t k = 0; k < ns; k++) {
                const uint64_t *didx = st->didx + k;
                unsigned *bn = st->bn + 4 * k; // cells, places, buckets, sites
                card_on(CARD_TABLES);
                k_octaves<<<blocks(size_t(nt) * 2, 128), 128>>>(didx, 1, st->dterms, nt, st->scheme, st->doct);
                tick(0, t);
                band_tables(st, nA, nB);
                card_next(CARD_SCAN);
                tick(1, t);
                k_strided<<<blocks(ms), 256>>>(st->SA, nA, st->stride, st->svals);
                k_selinit<<<1, 1>>>(st->sel, nullptr, unsigned(ms), 1, std::min(ms - 1, size_t(st->fa * double(ms))) + 1, 0);
                select(st->svals, ms);
                k_selcells<<<blocks(ms), 256>>>(st->SA, nA, st->stride, st->sel, st->bcells, bn, cellcap);
                tick(2, t);
                k_bandcost<<<cellcap, 256>>>(st->bcells, bn, cellcap, nA, nB, st->bA[0], st->bA[1] ? st->bA[1] : st->bA[0],
                                             st->bB[0], st->bB[1] ? st->bB[1] : st->bB[0], st->SA, st->SB, st->coff, st->cn,
                                             st->cw, st->cb, st->maxcop, st->bcost, st->cand);
                tick(3, t);
                k_selinit<<<1, 1>>>(st->sel, bn, cellcap, size_t(st->maxcop) * st->maxcop, size_t(st->keep), 0);
                select(st->bcost, mostpairs);
                k_selkeep<<<blocks(mostpairs), 256>>>(st->bcost, st->cand, st->sel, st->cand2, bn + 1, mostplaces);
                tick(4, t);
                k_octaves<<<blocks(size_t(st->nfine) * 2, 128), 128>>>(didx, 1, st->fterms, st->nfine, st->scheme, st->foct);
                cudaMemset(st->fhash, 0, size_t(CudaTablesState::FSLOTS) * 8);
                k_bucket<<<blocks(mostplaces), 256>>>(st->cand2, bn + 1, mostplaces, st->fbucket, st->fhash);
                k_bucketkeep<<<blocks(mostplaces), 256>>>(st->cand2, bn + 1, mostplaces, st->fbucket, st->fhash, st->fs1, bn + 2,
                                                          CudaTablesState::FCAP);
                k_fine<<<blocks(CudaTablesState::FCAP, 128), 128>>>(st->fs1, bn + 2, CudaTablesState::FCAP, st->fterms, st->nfine,
                                                                    st->foct, st->fstep, st->fhalf, st->fnband, st->fval);
                k_selinit<<<1, 1>>>(st->sel, bn + 2, CudaTablesState::FCAP, 1, size_t(st->fsites), 1);
                select(st->fval, CudaTablesState::FCAP);
                k_selsites<<<blocks(CudaTablesState::FCAP), 256>>>(st->fs1, st->sel, st->bsites + k * size_t(st->fsites), bn + 3,
                                                                   unsigned(st->fsites));
                card_off();
                tick(5, t);
            }
            unsigned n[4 * PASS];
            cudaMemcpy(n, st->bn, ns * 4 * sizeof(unsigned), cudaMemcpyDeviceToHost);
            if (places) {
                std::vector<unsigned> many(ns);
                for (size_t k = 0; k < ns; k++)
                    if (n[4 * k] > cellcap) ok[at + k] = 0;
                    else many[k] = unsigned(std::min<size_t>(n[4 * k + 3], size_t(st->fsites)));
                if (!places(std::vector<uint64_t>(indices.begin() + at, indices.begin() + at + ns), st->bsites,
                            size_t(st->fsites), many, sites.data() + at))
                    ok.assign(m, 0);
            } else
                for (size_t k = 0; k < ns; k++) {
                    if (n[4 * k] > cellcap) {
                        ok[at + k] = 0;
                        continue;
                    }
                    auto &v = sites[at + k];
                    v.resize(std::min<size_t>(n[4 * k + 3], size_t(st->fsites)));
                    if (v.empty()) continue;
                    cudaMemcpy(v.data(), st->bsites + k * size_t(st->fsites), v.size() * sizeof(CudaSite),
                               cudaMemcpyDeviceToHost);
                    if (sorted)
                        std::sort(v.begin(), v.end(), [](const CudaSite &a, const CudaSite &b) {
                            return a.fine != b.fine ? a.fine > b.fine : a.x != b.x ? a.x < b.x : a.z < b.z;
                        });
                }
            tick(6, t);
            if (st->profile && (st->prof_n += ns) % st->profile < ns)
                fprintf(
                    stderr,
                    "band scan on the card, ms a seed: octaves %.3f tables+slopes %.3f select %.3f cost %.3f keep-select %.3f fine %.3f copy %.3f (%u cells, %u places, %u buckets, %u sites)\n",
                    1e3 * st->prof[0] / st->prof_n, 1e3 * st->prof[1] / st->prof_n, 1e3 * st->prof[2] / st->prof_n,
                    1e3 * st->prof[3] / st->prof_n, 1e3 * st->prof[4] / st->prof_n, 1e3 * st->prof[5] / st->prof_n,
                    1e3 * st->prof[6] / st->prof_n, n[0], n[1], n[2], n[3]);
        }
        return;
    }
    for (size_t i = 0; i < m; i++) {
        auto t = std::chrono::steady_clock::now();
        cudaMemcpy(st->didx, &indices[i], 8, cudaMemcpyHostToDevice);
        card_on(CARD_TABLES);
        k_octaves<<<blocks(size_t(nt) * 2, 128), 128>>>(st->didx, 1, st->dterms, nt, st->scheme, st->doct);
        tick(0, t);
        band_tables(st, nA, nB);
        card_next(CARD_SCAN);
        tick(1, t);
        // A's flattest cells: the rank the CPU takes (min(n - 1, fa n)) of the strided slope costs
        card_on(CARD_SCAN);
        k_strided<<<blocks(ms), 256>>>(st->SA, nA, st->stride, st->svals);
        const float qa = select_rank(st, st->svals, ms, std::min(ms - 1, size_t(st->fa * double(ms))));
        card_on(CARD_SCAN);
        cudaMemset(st->ncand, 0, sizeof(unsigned));
        k_bandcells<<<blocks(ms), 256>>>(st->SA, nA, st->stride, qa, st->bcells, st->ncand, cellcap);
        unsigned nc;
        card_off();
        cudaMemcpy(&nc, st->ncand, sizeof nc, cudaMemcpyDeviceToHost);
        tick(2, t);
        const size_t npairs = size_t(nc) * st->maxcop * st->maxcop;
        if (nc > cellcap || npairs > st->bcap) {
            ok[i] = 0;
            continue;
        }
        if (nc == 0) continue;
        card_on(CARD_SCAN);
        k_bandcost<<<nc, 256>>>(st->bcells, nullptr, nc, nA, nB, st->bA[0], st->bA[1] ? st->bA[1] : st->bA[0], st->bB[0],
                                st->bB[1] ? st->bB[1] : st->bB[0], st->SA, st->SB, st->coff, st->cn, st->cw, st->cb, st->maxcop,
                                st->bcost, st->cand);
        tick(3, t);
        float tk = 3e37f;
        if (npairs > size_t(st->keep))
            tk = select_rank(st, st->bcost, npairs, size_t(st->keep) - 1); // (the keep-th least: ties kept)
        tick(4, t);
        card_on(CARD_SCAN);
        cudaMemset(st->ncand, 0, sizeof(unsigned));
        k_bandkeep<<<blocks(npairs), 256>>>(st->bcost, st->cand, npairs, std::min(tk, 3e37f), st->cand2, st->ncand, 1u << 22);
        unsigned nk;
        card_off();
        cudaMemcpy(&nk, st->ncand, sizeof nk, cudaMemcpyDeviceToHost);
        nk = std::min<unsigned>(nk, 1u << 22);
        if (st->nfine) fine_sites(st, st->didx, st->cand2, nk, sites[i], sorted);
        else {
            cand[i].resize(nk);
            cudaMemcpy(cand[i].data(), st->cand2, size_t(nk) * sizeof(CudaCand), cudaMemcpyDeviceToHost);
        }
        tick(5, t);
        if (st->profile && ++st->prof_n % st->profile == 0)
            fprintf(
                stderr,
                "band scan on the card, ms a seed: octaves %.3f tables+slopes %.3f select %.3f cost %.3f keep-select %.3f copy %.3f (%u cells, %u places)\n",
                1e3 * st->prof[0] / st->prof_n, 1e3 * st->prof[1] / st->prof_n, 1e3 * st->prof[2] / st->prof_n,
                1e3 * st->prof[3] / st->prof_n, 1e3 * st->prof[4] / st->prof_n, 1e3 * st->prof[5] / st->prof_n, nc, nk);
    }
}
bool CudaTables::failed() { return cudaPeekAtLastError() != cudaSuccess; }

// ------------------------------------------------------------------------------------------------- the ideal scan
// (five channels a word of a cell; views made from points may be up to 14, seven a word)
constexpr int VMAX = 14, VTAB = 10;
// move: a pair's value and slopes at its middle: what a unit of the slopes' difference between the stacks is to the
// value, and of the curves' to each slope, a quart apart, in widths; cell: B's, in quarts of the world   // ab: |value|
// against the centre
struct IdealParams {
    int nch;
    int c0[VMAX], c1[VMAX], f0[VMAX], f1[VMAX];
    float c[VMAX], w[VMAX];
    int ab[VMAX];
    int move = 0;
    float mv[2], ms[2][3], cell = 0;
};
struct CudaIdealState {
    IdealParams P;
    CudaTerm *ct = nullptr, *ft = nullptr;
    int nc = 0, nf = 0, nA = 0, nB = 0, keep = 0, bucket = 0, step = 0, half = 0, batch = 0, scheme = 0, maxcop = 0;
    double ra = 0, rb = 0, fa = 0;
    unsigned cellcap = 0, candcap = 0, sitecap = 0;
    uint64_t *didx = nullptr, *A = nullptr, *B = nullptr;
    GOct *co = nullptr, *fo = nullptr;
    float *SA = nullptr, *mom = nullptr;
    int *cells = nullptr;
    unsigned *ncell = nullptr, *hist = nullptr, *qn = nullptr;
    Quick *Q = nullptr;
    int *coff = nullptr, *cn = nullptr, *cw = nullptr, *cb = nullptr;
    CudaCand *cand = nullptr;
    unsigned long long *hash = nullptr;
    CudaSite *sites = nullptr;
    cudaStream_t s = nullptr;
    // (views: their tables' maker, and a view's value to its packed unit)
    CudaTables *T = nullptr;
    float unit[VMAX] = {0};
    int fd[VMAX] = {0}, same[VMAX];
    int words = 1;
    // (views: per row of B the rows of A over it at any copy, with the world quart; A's best cells by row)
    int *roff = nullptr, *rjz = nullptr, *rwz = nullptr, *rowcnt = nullptr;
    float *rowmax = nullptr;
    unsigned short *rowtop = nullptr;
    // (views: the tables of `pass` worlds, made together; a view's own size and place in F)
    uint64_t *A0 = nullptr, *B0 = nullptr;
    float *mom0 = nullptr, *SA0 = nullptr, *F = nullptr;
    unsigned *hist0 = nullptr;
    Quick *Q0 = nullptr;
    int pass = 1, vn[2][VMAX];
    size_t vat[2][VMAX];
    unsigned *ph0 = nullptr, dph = 0;
    float *rdz = nullptr;
    int shift = 0;
    bool quick = false; // (views: k_vpairs' phases)
    // (views, stacks 2: the same for B's best cells)
    int stacks = 1;
    struct Other {
        float *score0 = nullptr, *mom0 = nullptr, *rowmax = nullptr;
        unsigned *hist0 = nullptr, *ph0 = nullptr, dph = 0;
        Quick *Q0 = nullptr;
        int shift = 0, maxcop = 0, *coff = nullptr, *cn = nullptr, *cw = nullptr, *roff = nullptr, *rjz = nullptr, *rwz = nullptr,
            *rowcnt = nullptr;
        unsigned short *rowtop = nullptr;
    } o;
    float *fine = nullptr; // (views of energy: their octaves' tables)
    struct PointState *pt = nullptr;
    struct RescanState *rs = nullptr; // (rescan.cuh)
    struct BoxTest *box = nullptr;
    unsigned *bA = nullptr, *bB = nullptr; // (boxpairs.cuh)
    double prof[16] = {0}, seen[4] = {0, 0, 0, 0};
    uint64_t prof_n = 0;
    int profile = 0;
    CudaCand *cand0 = nullptr;
};
namespace {
// (costs past it share a bin; a view little narrower than the world has its centre far out, and tens of nats at its best place)
constexpr float IDEAL_RANGE = 160.f;
__device__ __forceinline__ float unpack12(uint64_t v, int ch) {
    return float(int((v >> (12 * ch)) & 4095)) * (3.f / 4095.f) - 1.5f;
}
// (seven: more than ten views, 9 bits each)
__device__ __forceinline__ float unpackv(uint64_t w0, uint64_t w1, int ch, bool seven) {
    if (!seven) return unpack12(ch < 5 ? w0 : w1, ch % 5);
    return float(int(((ch < 7 ? w0 : w1) >> (9 * (ch % 7))) & 511)) * (3.f / 511.f) - 1.5f;
}
// one block a row: every channel's sum of terms, packed; the channels' sums and squares (over all cells) into mom
__global__ void k_itab(const IdealParams P, const CudaTerm *terms, const GOct *oct, int side, int n, double res, uint64_t *out,
                       float *mom) {
    const int j = blockIdx.x;
    if (j >= n) return;
    __shared__ uint32_t pw[64];
    const uint8_t *p = reinterpret_cast<const uint8_t *>(pw);
    __shared__ float acc[10];
    if (threadIdx.x < 10) acc[threadIdx.x] = 0;
    uint64_t *row = out + size_t(j) * n;
    const int m = (n + blockDim.x - 1) / blockDim.x;
    uint64_t pk[32];
    float v[32];
    for (int q = 0; q < m; q++) pk[q] = 0;
    for (int ch = 0; ch < P.nch; ch++) {
        for (int q = 0; q < m; q++) v[q] = 0;
        for (int t = P.c0[ch]; t < P.c1[ch]; t++) {
            const GOct &o = oct[t * 2 + side];
            const float rf = float(res * terms[t].frequency), k = float(terms[t].coef * terms[t].weight);
            __syncthreads();
            if (threadIdx.x < 64) pw[threadIdx.x] = reinterpret_cast<const uint32_t *>(o.p)[threadIdx.x];
            __syncthreads();
            const int jy = o.iy, oxi = o.oxi, ozi = o.ozi;
            const float dy = o.fyf, ty = o.vyf, oxf = o.oxf, ozf = o.ozf;
            const float zs = float(j) * rf, bz = floorf(zs);
            int iz = int(bz) + ozi;
            float z = (zs - bz) + ozf;
            if (z >= 1.f) {
                z -= 1.f;
                iz++;
            }
            for (int q = 0, i = threadIdx.x; i < n; q++, i += blockDim.x) {
                const float xs = float(i) * rf, bx = floorf(xs);
                int ix = int(bx) + oxi;
                float x = (xs - bx) + oxf;
                if (x >= 1.f) {
                    x -= 1.f;
                    ix++;
                }
                v[q] += k * ssample(p, jy, dy, ty, ix, iz, x, z);
            }
        }
        float a = 0, b = 0;
        for (int q = 0, i = threadIdx.x; i < n; q++, i += blockDim.x) {
            int c = int((v[q] + 1.5f) * (4095.f / 3.f) + 0.5f);
            c = c < 0 ? 0 : c > 4095 ? 4095 : c;
            pk[q] |= uint64_t(c) << (12 * ch);
            a += v[q];
            b += v[q] * v[q];
        }
        atomicAdd(&acc[2 * ch], a);
        atomicAdd(&acc[2 * ch + 1], b);
    }
    for (int q = 0, i = threadIdx.x; i < n; q++, i += blockDim.x) row[i] = pk[q];
    __syncthreads();
    if (threadIdx.x < 2 * P.nch) atomicAdd(&mom[threadIdx.x], acc[threadIdx.x]);
}
// A view of local energy: E = G f^2 - (G f)^2 - |G x f|^2 / G x^2 of one stack's sum f of the view's octaves, G a
// Gaussian window around the cell: what is left of f over a plane. (Terms of several channels or blurs: a sum f of
// each, their energies added up, the tables made before in A.) f comes from its octaves' own tables, FINE steps a cell
// (t, m: a table and its size, each repeating after its own period). Tiles of 32 x 32 steps, (tiles, world).
constexpr int EREACH = 10, EOCT = 5;
struct EnergyTabs {
    int noct, reach;
    const float *t[EOCT];
    int m[EOCT];
    float w[2 * EREACH + 1], x[2 * EREACH + 1], ivar;
};
template <int FINE> __global__ void k_energy(const EnergyTabs T, int n, float *out, int half, const Adds A) {
    constexpr int ESIDE = 32 / FINE, WIDE = 32 + 2 * EREACH;
    __shared__ float f[WIDE * WIDE], a[3][WIDE * ESIDE];
    const int X = threadIdx.x, D = blockDim.x, tiles = n / ESIDE, H = T.reach, side = 32 + 2 * H, s = blockIdx.y;
    const int J0 = int(blockIdx.x) / tiles * ESIDE, I0 = int(blockIdx.x) % tiles * ESIDE;
    for (int p = X; p < side * side; p += D) {
        const int j = FINE * J0 + p / side - H, i = FINE * I0 + p % side - H;
        float v = 0;
        for (int o = 0; o < T.noct; o++) {
            const int m = T.m[o];
            v += T.t[o][(size_t(s) * m + (j & (m - 1))) * m + (i & (m - 1))];
        }
        f[p] = v;
    }
    __syncthreads();
    for (int p = X; p < side * ESIDE; p += D) {
        const float *r = f + p / ESIDE * side + FINE * (p % ESIDE);
        float u = 0, v = 0, w = 0;
        for (int q = 0; q <= 2 * H; q++) {
            const float g = T.w[q] * r[q];
            u += g;
            v += g * T.x[q];
            w += g * r[q];
        }
        a[0][p] = u;
        a[1][p] = v;
        a[2][p] = w;
    }
    __syncthreads();
    for (int p = X; p < ESIDE * ESIDE; p += D) {
        const int j = p / ESIDE, i = p % ESIDE;
        float m = 0, gx = 0, gz = 0, e = 0;
        for (int q = 0; q <= 2 * H; q++) {
            const int k = (FINE * j + q) * ESIDE + i;
            m += T.w[q] * a[0][k];
            gz += T.w[q] * T.x[q] * a[0][k];
            gx += T.w[q] * a[1][k];
            e += T.w[q] * a[2][k];
        }
        e -= m * m + (gx * gx + gz * gz) * T.ivar;
        for (int g = 0; g < A.n; g++) {
            const int u = A.side[g];
            e += cell_at(A.t[g], (size_t(s) * u + ((J0 + j) & (u - 1))) * u + ((I0 + i) & (u - 1)), half);
        }
        cell_put(out, (size_t(s) * n + J0 + j) * n + I0 + i, half, e);
    }
}
// Views: each view's table repeats after its own lowest octave, so it is made at that size (n[c], a power of two; t[c]
// the tables of all the worlds of a pass)
// and only here spread over the scan's cells, 12 bits a view. Blocks of 256 cells of a row: (blocks, world).
struct ViewTabs {
    const float *t[VMAX];
    int n[VMAX];
    float unit[VMAX];
    int fd[VMAX] = {0};
    int half = 0;
}; // fd: CudaIdealChannel
// a cell's word, and a second one (views past the fifth) behind all the first ones
template <int C>
__device__ __forceinline__ void pack_views(const ViewTabs &V, int s, int j, int i, int n, uint64_t *out, float *x) {
    uint64_t bits[2] = {0, 0};
#pragma unroll
    for (int ch = 0; ch < C; ch++) {
        const int m = V.n[ch], fd = V.fd[ch];
        auto at = [&](int dj, int di) {
            return cell_at(V.t[ch], (size_t(s) * m + ((j + dj) & (m - 1))) * m + ((i + di) & (m - 1)), V.half);
        };
        x[ch] = (fd == 0   ? at(0, 0)
                 : fd == 1 ? at(0, 1) - at(0, -1)
                 : fd == 2 ? at(1, 0) - at(-1, 0)
                 : fd == 3 ? at(0, 1) + at(0, -1) - at(1, 0) - at(-1, 0)
                 : fd == 5 ? at(0, 1) + at(0, -1) + at(1, 0) + at(-1, 0) - 4 * at(0, 0)
                           : at(1, 1) - at(1, -1) - at(-1, 1) + at(-1, -1)) *
                V.unit[ch];
    }
#pragma unroll
    for (int ch = 0; ch < C; ch++) {
        int c = int((x[ch] + 1.5f) * (4095.f / 3.f) + 0.5f);
        c = c < 0 ? 0 : c > 4095 ? 4095 : c;
        bits[ch / 5] |= uint64_t(c) << (12 * (ch % 5));
    }
    out[size_t(j) * n + i] = bits[0];
    if (C > 5) out[(size_t(n) + j) * n + i] = bits[1];
}
// stack B, and its views' sums and squares into mom, 2 VMAX a world. (C, the views, is a constant: arrays indexed at
// run time live in the card's memory)
template <int C> __global__ void k_packb(const ViewTabs V, int n, uint64_t *out, float *mom) {
    __shared__ float acc[256];
    const int X = threadIdx.x, s = blockIdx.y, W = C > 5 ? 2 : 1;
    float a[2 * C], x[C];
    out += size_t(s) * W * n * n;
#pragma unroll
    for (int k = 0; k < 2 * C; k++) a[k] = 0;
    for (int j = blockIdx.x; j < n; j += gridDim.x)
        for (int i = X; i < n; i += 256) {
            pack_views<C>(V, s, j, i, n, out, x);
#pragma unroll
            for (int ch = 0; ch < C; ch++) {
                a[2 * ch] += x[ch];
                a[2 * ch + 1] += x[ch] * x[ch];
            }
        }
#pragma unroll
    for (int k = 0; k < 2 * C; k++) {
        __syncthreads();
        acc[X] = a[k];
        __syncthreads();
        for (int h = 128; h > 0; h /= 2) {
            if (X < h) acc[X] += acc[X + h];
            __syncthreads();
        }
        if (X == 0) atomicAdd(&mom[2 * VMAX * s + k], acc[0]);
    }
}
// stack A, and minus each cell's cost with what B may add (k_iodds) into SA; a quarter of the costs into the world's histogram
// own: A's sums and squares too, for B's cells
template <int C>
__global__ void k_packa(const IdealParams P, const ViewTabs V, int n, const float *mom, float nb, uint64_t *out, float *SA,
                        unsigned *hist, float *own) {
    __shared__ unsigned h[QBINS];
    __shared__ float acc[256];
    float a[2 * C];
    const int X = threadIdx.x, s = blockIdx.y;
#pragma unroll
    for (int k = 0; k < 2 * C; k++) a[k] = 0;
    for (int i = X; i < QBINS; i += 256) h[i] = 0;
    __syncthreads();
    const int W = C > 5 ? 2 : 1;
    out += size_t(s) * W * n * n;
    SA += size_t(s) * n * n;
    hist += size_t(s) * QBINS;
    mom += 2 * VMAX * s;
    float mu[C], iv[C], x[C];
#pragma unroll
    for (int ch = 0; ch < C; ch++) {
        mu[ch] = mom[2 * ch] / nb;
        iv[ch] = 0.5f / (fmaxf(mom[2 * ch + 1] / nb - mu[ch] * mu[ch], 0.f) + P.w[ch] * P.w[ch]);
    }
    for (int j = blockIdx.x; j < n; j += gridDim.x)
        for (int i = X; i < n; i += 256) {
            pack_views<C>(V, s, j, i, n, out, x);
            float c = 0;
#pragma unroll
            for (int ch = 0; ch < C; ch++) {
                const float y = mu[ch] + x[ch], d = P.c[ch] - (P.ab[ch] ? fabsf(y) : y);
                c += iv[ch] * d * d;
                a[2 * ch] += x[ch];
                a[2 * ch + 1] += x[ch] * x[ch];
            }
            SA[size_t(j) * n + i] = -c;
            if (((i + 3 * j) & 3) == 0) atomicAdd(&h[qbin(-c, IDEAL_RANGE)], 1u);
        }
    __syncthreads();
    for (int i = X; i < QBINS; i += 256)
        if (h[i]) atomicAdd(&hist[i], h[i]);
    if (!own) return;
#pragma unroll
    for (int k = 0; k < 2 * C; k++) {
        __syncthreads();
        acc[X] = a[k];
        __syncthreads();
        for (int q = 128; q > 0; q /= 2) {
            if (X < q) acc[X] += acc[X + q];
            __syncthreads();
        }
        if (X == 0) atomicAdd(&own[2 * VMAX * s + k], acc[0]);
    }
}
// a cell of B by what A may add to it (A's mean and spread), as k_packa ranks A's
template <int C>
__global__ void k_scoreb(const IdealParams P, const uint64_t *W, int n, const float *mom, float na, float *score,
                         unsigned *hist) { // (64, world)
    __shared__ unsigned h[QBINS];
    const int X = threadIdx.x, s = blockIdx.y;
    for (int i = X; i < QBINS; i += 256) h[i] = 0;
    __syncthreads();
    W += size_t(s) * (C > 5 ? 2 : 1) * n * n;
    score += size_t(s) * n * n;
    hist += size_t(s) * QBINS;
    mom += 2 * VMAX * s;
    float mu[C], iv[C];
#pragma unroll
    for (int ch = 0; ch < C; ch++) {
        mu[ch] = mom[2 * ch] / na;
        iv[ch] = 0.5f / (fmaxf(mom[2 * ch + 1] / na - mu[ch] * mu[ch], 0.f) + P.w[ch] * P.w[ch]);
    }
    for (int j = blockIdx.x; j < n; j += gridDim.x)
        for (int i = X; i < n; i += 256) {
            const uint64_t w0 = W[size_t(j) * n + i], w1 = C > 5 ? W[(size_t(n) + j) * n + i] : 0;
            float c = 0;
#pragma unroll
            for (int ch = 0; ch < C; ch++) {
                const float y = mu[ch] + unpackv(w0, w1, ch, C > VTAB), d = P.c[ch] - (P.ab[ch] ? fabsf(y) : y);
                c += iv[ch] * d * d;
            }
            score[size_t(j) * n + i] = -c;
            if (((i + 3 * j) & 3) == 0) atomicAdd(&h[qbin(-c, IDEAL_RANGE)], 1u);
        }
    __syncthreads();
    for (int i = X; i < QBINS; i += 256)
        if (h[i]) atomicAdd(&hist[i], h[i]);
}
template <int... C> static decltype(&k_scoreb<1>) scoreb_of(int n, std::integer_sequence<int, C...>) {
    decltype(&k_scoreb<1>) f[] = {k_scoreb<C + 1>...};
    return f[n - 1];
}
template <int... C> static decltype(&k_packa<1>) packa_of(int n, std::integer_sequence<int, C...>) {
    decltype(&k_packa<1>) f[] = {k_packa<C + 1>...};
    return f[n - 1];
}
template <int... C> static decltype(&k_packb<1>) packb_of(int n, std::integer_sequence<int, C...>) {
    decltype(&k_packb<1>) f[] = {k_packb<C + 1>...};
    return f[n - 1];
}
// a cell of A: minus half the sum of (centre - value - B's mean)^2 / (B's variance + width^2)
__global__ void k_iodds(const IdealParams P, const uint64_t *A, int nA, const float *mom, float nb, float *SA) {
    const size_t g = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= size_t(nA) * nA) return;
    const uint64_t v = A[g];
    float s = 0;
    for (int ch = 0; ch < P.nch; ch++) {
        const float mu = mom[2 * ch] / nb, var = fmaxf(mom[2 * ch + 1] / nb - mu * mu, 0.f), x = mu + unpack12(v, ch),
                    d = P.c[ch] - (P.ab[ch] ? fabsf(x) : x);
        s += 0.5f * d * d / (var + P.w[ch] * P.w[ch]);
    }
    SA[g] = -s;
}
__global__ void k_icells(const float *SA, int nA, const Quick *Q, int *cells, unsigned *nc, unsigned cap) {
    const size_t g = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= size_t(nA) * nA) return;
    if (SA[g] >= Q->qa) {
        const unsigned q = atomicAdd(nc, 1u);
        if (q < cap) cells[q] = int(g);
    }
}
// one block a cell: every copy (sample: a 32nd of them, their costs into the histogram)
__global__ void k_iscan(const IdealParams P, const uint64_t *A, const uint64_t *B, int nA, int nB, const int *cells,
                        const unsigned *nc, unsigned cap, const int *coff, const int *cn, const int *cw, const int *cb, Quick *Q,
                        int sample, unsigned *hist, CudaCand *out, unsigned ocap) {
    const unsigned c = blockIdx.x;
    if (c >= *nc || c >= cap) return;
    const int g = cells[c], jz = g / nA, ix = g % nA;
    const uint64_t a = A[g];
    float r[5], iw[5];
    for (int ch = 0; ch < P.nch; ch++) {
        r[ch] = unpack12(a, ch) - (P.ab[ch] ? 0.f : P.c[ch]);
        iw[ch] = 0.5f / (P.w[ch] * P.w[ch]);
    }
    const int oz = coff[jz], ox = coff[ix], mx = cn[ix], total = cn[jz] * mx;
    const float t0 = sample ? IDEAL_RANGE : -Q->t0;
    for (int p = sample ? (c * 7 + threadIdx.x * QSAMPLE) : threadIdx.x; p < total;
         p += sample ? blockDim.x * QSAMPLE : blockDim.x) {
        const int cz = p / mx, cx = p % mx;
        const uint64_t b = B[size_t(cb[oz + cz]) * nB + cb[ox + cx]];
        float s = 0;
        for (int ch = 0; ch < P.nch; ch++) {
            float d = r[ch] + unpack12(b, ch);
            if (P.ab[ch]) d = fabsf(d) - P.c[ch];
            s += iw[ch] * d * d;
        }
        if (s > t0) continue;
        if (sample) atomicAdd(&hist[qbin(-s, IDEAL_RANGE)], 1u);
        else {
            const unsigned slot = atomicAdd(&Q->ncand, 1u);
            if (slot < ocap) out[slot] = {-s, cw[ox + cx], cw[oz + cz]};
        }
    }
}
// the same by rows: every (row of A, z copy) over one row of B in one block, which holds that row in shared memory: the
// lookups, random over the whole of B in k_iscan, never leave it. The items (cell, x copy) are dealt out to the threads
// one after the other over all the block's rows of A.
template <int N>
__global__ void k_vscan(const IdealParams P, const uint64_t *A, const uint64_t *B, int nA, int nB, const unsigned short *rowtop,
                        const int *rowcnt, const int *roff, const int *rjz, const int *rwz, const int *coff, const int *cn,
                        const int *cw, const int *cb, int maxcop, Quick *Q, int sample, unsigned *hist, CudaCand *out,
                        unsigned ocap) {
    __shared__ uint64_t row[N];
    const int br = blockIdx.x, D = blockDim.x, X = threadIdx.x;
    if (br >= nB || nB > N) return;
    for (int i = X; i < nB; i += D) row[i] = B[size_t(br) * nB + i];
    __syncthreads();
    float ce[5], iw[5];
    for (int ch = 0; ch < P.nch; ch++) {
        ce[ch] = P.c[ch];
        iw[ch] = 0.5f / (P.w[ch] * P.w[ch]);
    }
    const float t0 = sample ? IDEAL_RANGE : -Q->t0;
    int at = 0;
    for (int q = roff[br]; q < roff[br + 1]; q++) {
        if (sample && (q - roff[br] + 7 * br) % QSAMPLE) continue;
        const int jz = rjz[q], total = rowcnt[jz] * maxcop;
        const unsigned short *cells = rowtop + size_t(jz) * nA;
        const uint64_t *rowA = A + size_t(jz) * nA;
        int have = -1, ix = 0, o = 0, m = 0;
        float r[5] = {0, 0, 0, 0, 0};
        for (int p = (X - at) & (D - 1); p < total; p += D) {
            const int k = p / maxcop, c = p - k * maxcop;
            if (k != have) {
                have = k;
                ix = cells[k];
                o = coff[ix];
                m = cn[ix];
                const uint64_t a = rowA[ix];
                for (int ch = 0; ch < P.nch; ch++) r[ch] = unpack12(a, ch) - (P.ab[ch] ? 0.f : ce[ch]);
            }
            if (c >= m) continue;
            const uint64_t b = row[cb[o + c]];
            float s = 0;
            for (int ch = 0; ch < P.nch; ch++) {
                float d = r[ch] + unpack12(b, ch);
                if (P.ab[ch]) d = fabsf(d) - ce[ch];
                s += iw[ch] * d * d;
            }
            if (s > t0) continue;
            if (sample) atomicAdd(&hist[qbin(-s, IDEAL_RANGE)], 1u);
            else {
                const unsigned slot = atomicAdd(&Q->ncand, 1u);
                if (slot < ocap) out[slot] = {-s, cw[o + c], rwz[q]};
            }
        }
        at = (at + total) & (D - 1);
    }
}
// k_vscan for all the worlds of a pass in one launch, (rows of B, world), with nothing to look up in the inner loop. A
// block reads at once how many cells each row of A over its row of B has, sums them up in shared memory, and every
// thread finds the row of its cell there and brings the cell's packed values; a copy's column of the row of B comes
// from a phase that wraps at 2^32 as B does at nB cells (ph0: a column of A at its first copy, dph: a copy). The items
// are (cell, a quarter of its copies). C: channels, 3 to 5, 7 or 10 (missing ones weigh nothing); past the fifth they
// are in a second word:
// what is within the bound by the first word goes into a list in shared memory, and full warps take the second from
// there. sample: a VSAMPLE-th of the rows, their costs into the world's histogram
constexpr int VSAMPLE = 128;
// A packed value becomes a number by its bits alone: 12 bits high in a mantissa are 1 + x / 4096 (a conversion takes
// four times an addition's time), and the pair's other half holds the rest
__device__ __forceinline__ float bits12(unsigned lo, unsigned hi, int w) {
    const unsigned u = w == 0 ? lo << 11 : w == 1 ? lo >> 1 : w == 2 ? (lo >> 13) | (hi << 19) : w == 3 ? hi << 7 : hi >> 5;
    return __int_as_float((u & 0x7ff800u) | 0x3f800000u);
}
template <int N, int C, bool AB, bool MV = false>
__global__ void k_vpairs(
    const IdealParams P, const uint64_t *A, const uint64_t *B, int nA, int nB, const unsigned short *rowtop, const int *rowcnt,
    const int *roff, const int *rjz, const int *rwz,
    // rdz (MV): how far B's row lies from A's. led, Ql: the scores and the bound of B's own best cells, whose pairs
    // were had before
    const int *coff, const int *cn, const int *cw, const unsigned *ph0, unsigned dph, int shift, int maxcop, Quick *Q, int sample,
    unsigned *hist, CudaCand *out, unsigned ocap, const float *led, const Quick *Ql, const float *rdz) {
    constexpr int W = C > 5 ? 2 : 1, M = N > 1024 && W > 1 ? 256 : 512, QS = 64;
    __shared__ uint64_t row[W * N], La[W * M];
    __shared__ unsigned Lp[M];
    __shared__ unsigned short Lx[M], Lq[M], Lc[M];
    __shared__ int at[QS + 1];
    constexpr int L = W > 1 ? 320 : 1; // (three blocks a multiprocessor)
    __shared__ float Sv[L];
    __shared__ unsigned Si[L];
    __shared__ int nS;
    const int br = blockIdx.x, s = blockIdx.y, D = blockDim.x, X = threadIdx.x;
    if (br >= nB || nB > N) return;
    const size_t a2 = size_t(nA) * nA, b2 = size_t(nB) * nB;
    A += s * W * a2;
    B += s * W * b2 + size_t(br) * nB;
    rowtop += s * a2;
    rowcnt += s * nA;
    Q += s;
    hist += size_t(s) * QBINS;
    out += size_t(s) * ocap;
    const int step = sample ? VSAMPLE : 1, q00 = roff[br], q1 = roff[br + 1], part = (maxcop + 3) / 4;
    const float t0 = sample ? IDEAL_RANGE : -Q->t0;
    bool have_row = false;
    constexpr float U = 3.f / 4095.f;
    float ce[C], sc[C];
    bool ab[C]; // (AB: some view is |value|)
#pragma unroll
    for (int ch = 0; ch < C; ch++) {
        const bool on = ch < P.nch;
        ab[ch] = on && P.ab[ch];
        sc[ch] = on ? 0.70710678f * U / P.w[ch] : 0.f;
        ce[ch] = on ? P.c[ch] / U * sc[ch] : 0.f;
    }
    for (int q0 = q00 + (sample ? (VSAMPLE - (7 * br) % VSAMPLE) % VSAMPLE : 0); q0 < q1; q0 += QS * step) {
        __syncthreads();
        if (X < QS) {
            const int q = q0 + X * step;
            at[X] = q < q1 ? rowcnt[rjz[q]] : 0;
        }
        __syncthreads();
        // (now at[i]: the cells up to and with row i)
        for (int h = 1; h < QS; h *= 2) {
            const int v = X < QS && (X & h) ? at[(X & ~(2 * h - 1)) + h - 1] : 0;
            __syncthreads();
            if (v) at[X] += v;
            __syncthreads();
        }
        const int total = at[QS - 1];
        if (!total) continue;
        if (!have_row) {
            have_row = true;
            for (int w = 0; w < W; w++)
                for (int i = X; i < nB; i += D) row[w * N + i] = B[w * b2 + i];
            if (led) {
                const float qa = Ql[s].qa, *l = led + s * b2 + size_t(br) * nB;
                for (int i = X; i < nB; i += D)
                    if (l[i] >= qa) row[i] |= 1ull << 63;
            }
        }
        auto put = [&](float v, int i, int c) {
            if (sample) atomicAdd(&hist[qbin(-v, IDEAL_RANGE)], 1u);
            else {
                const unsigned slot = atomicAdd(&Q->ncand, 1u);
                if (slot < ocap) out[slot] = {-v, cw[coff[Lx[i]] + c], rwz[q0 + Lq[i] * step]};
            }
        };
        // (a cell's own part of a view's distance, in widths)
        auto own = [&](uint64_t a, int ch) {
            return (float(int((a >> (12 * (ch % 5))) & 4095)) - 4095.f - 4096.f) * sc[ch] - (AB && ab[ch] ? 0.f : ce[ch]);
        };
        auto more = [&](float r, unsigned lo, unsigned hi, int ch, float v) {
            float d = fmaf(bits12(lo, hi, ch % 5), 4096.f * sc[ch], r);
            if (AB && ab[ch]) d = fabsf(d) - ce[ch];
            return fmaf(d, d, v);
        };
        // MV: the value (0) moved by the slopes (1, 2) and with it the views 3 and 4 bound a pair; the slopes, moved by
        // the curves (5 half the difference, 6 the mixed one, 7 the mean), only count in rest2
        auto dx_of = [&](unsigned ph) { return float(int((ph << (32 - shift)) ^ 0x80000000u)) * (-P.cell / 4294967296.f); };
        auto gap = [&](uint64_t a, unsigned lo, unsigned hi, int ch) {
            const int w = ch % 5;
            return (bits12(unsigned(a), unsigned(a >> 32), w) - bits12(lo, hi, w)) * 4096.f;
        };
        auto rest2 = [&](uint64_t a, uint64_t a2w, uint64_t b, uint64_t b2w, float dx, float dz, float v) {
            const unsigned lo = unsigned(b), hi = unsigned(b >> 32), l2 = unsigned(b2w), h2 = unsigned(b2w >> 32);
            const float gh = gap(a2w, l2, h2, 0), gm = gap(a2w, l2, h2, 1), gl = gap(a2w, l2, h2, 2);
            const float x = fmaf(bits12(lo, hi, 1), 4096.f * sc[1], own(a, 1)) + (gl * P.ms[0][2] + gh * P.ms[0][0]) * dx +
                            gm * P.ms[0][1] * dz,
                        z = fmaf(bits12(lo, hi, 2), 4096.f * sc[2], own(a, 2)) + gm * P.ms[1][1] * dx +
                            (gl * P.ms[1][2] - gh * P.ms[1][0]) * dz;
            v += x * x + z * z;
#pragma unroll
            for (int ch = 5; ch < C; ch++)
                if (ch != 7) v = more(own(a2w, ch), l2, h2, ch, v);
            return v;
        };
        auto rest = [&](uint64_t a, uint64_t b, float v) {
            const unsigned lo = unsigned(b), hi = unsigned(b >> 32);
#pragma unroll
            for (int ch = 5; ch < C; ch++) v = more(own(a, ch), lo, hi, ch, v);
            return v;
        };
        for (int w0 = 0; w0 < total; w0 += M) {
            const int n = min(M, total - w0);
            __syncthreads();
            for (int i = X; i < n; i += D) {
                const int g = w0 + i;
                int o = 0;
                for (int h = QS / 2; h; h /= 2)
                    if (at[o + h - 1] <= g) o += h;
                const size_t line = size_t(rjz[q0 + o * step]) * nA;
                const int ix = rowtop[line + (g - (o ? at[o - 1] : 0))];
                La[i] = A[line + ix];
                if (W > 1) La[M + i] = A[a2 + line + ix];
                Lp[i] = ph0[ix];
                Lx[i] = (unsigned short)ix;
                Lq[i] = (unsigned short)o;
                Lc[i] = (unsigned short)cn[ix];
            }
            __syncthreads();
            constexpr int C1 = C > 5 ? 5 : C;
            const int rounds = (4 * n + D - 1) / D;
            for (int turn = 0; turn < rounds; turn++) {
                if (W > 1) {
                    if (X == 0) nS = 0;
                    __syncthreads();
                }
                const int p = turn * D + X;
                if (p < 4 * n) {
                    const int i = p >> 2, h = p & 3, c1 = min((h + 1) * part, int(Lc[i]));
                    const uint64_t a = La[i];
                    unsigned ph = Lp[i] + unsigned(h * part) * dph;
                    float r[C1];
#pragma unroll
                    for (int ch = 0; ch < C1; ch++) r[ch] = own(a, ch);
                    for (int c = h * part; c < c1; c++, ph += dph) {
                        const uint64_t b = row[ph >> shift];
                        const unsigned lo = unsigned(b), hi = unsigned(b >> 32);
                        float v = 0;
#pragma unroll
                        for (int ch = MV ? 3 : 0; ch < C1; ch++) v = more(r[ch], lo, hi, ch, v);
                        if (MV) {
                            const float d = fmaf(bits12(lo, hi, 0), 4096.f * sc[0], r[0]) +
                                            gap(a, lo, hi, 1) * P.mv[0] * dx_of(ph) +
                                            gap(a, lo, hi, 2) * P.mv[1] * rdz[q0 + Lq[i] * step];
                            v += d * d;
                        }
                        if (v > t0 || b >> 63) continue;
                        if (W > 1) {
                            const int k = atomicAdd(&nS, 1);
                            if (k < L) {
                                Sv[k] = v;
                                Si[k] = unsigned(i) << 16 | unsigned(c);
                                continue;
                            }
                            v = MV ? rest2(a, La[M + i], b, row[(W - 1) * N + (ph >> shift)], dx_of(ph), rdz[q0 + Lq[i] * step],
                                           v)
                                   : rest(La[M + i], row[(W - 1) * N + (ph >> shift)], v);
                            if (v > t0) continue;
                        }
                        put(v, i, c);
                    }
                }
                if (W > 1) { // the second word's views, for what the first left: full warps again
                    __syncthreads();
                    const int m = min(nS, L);
                    for (int k = X; k < m; k += D) {
                        const int i = Si[k] >> 16, c = Si[k] & 65535;
                        const unsigned ph = Lp[i] + unsigned(c) * dph;
                        const float v = MV ? rest2(La[i], La[M + i], row[ph >> shift], row[(W - 1) * N + (ph >> shift)],
                                                   dx_of(ph), rdz[q0 + Lq[i] * step], Sv[k])
                                           : rest(La[M + i], row[(W - 1) * N + (ph >> shift)], Sv[k]);
                        if (v <= t0) put(v, i, c);
                    }
                    __syncthreads();
                }
            }
        }
    }
}
__global__ void k_ifine(const IdealParams P, CudaSite *s, const unsigned *np, unsigned cap, const CudaTerm *terms, int nterms,
                        const GOct *oct, int step, int half) {
    __shared__ uint32_t pw[24 * 2 * 64];
    for (int w = threadIdx.x; w < nterms * 2 * 64; w += blockDim.x)
        pw[w] = reinterpret_cast<const uint32_t *>(oct[w >> 6].p)[w & 63];
    __syncthreads();
    const unsigned n = *np < cap ? *np : cap;
    const int w = 2 * half + 1, m = w * w;
    float v[49], c[49];
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        for (int q = 0; q < m; q++) c[q] = 0;
        for (int g = 0; g < P.nch; g++) {
            for (int q = 0; q < m; q++) v[q] = P.ab[g] ? 0.f : -P.c[g];
            for (int t = P.f0[g]; t < P.f1[g]; t++)
                for (int side = 0; side < 2; side++) {
                    const GOct &o = oct[t * 2 + side];
                    const uint8_t *p = reinterpret_cast<const uint8_t *>(pw + (t * 2 + side) * 64);
                    const double f = terms[t].frequency * (side ? 337. / 331. : 1.);
                    const float k = float(terms[t].coef * terms[t].weight), fs = float(f * step);
                    const double px = s[i].x * f + o.ox, pz = s[i].z * f + o.oz, bx = floor(px), bz = floor(pz);
                    const int ix = int(bx), iz = int(bz);
                    const float fx = float(px - bx), fz = float(pz - bz);
                    const int jy = o.iy;
                    const float dy = o.fyf, ty = o.vyf;
                    for (int q = 0; q < m; q++) {
                        const float x = fx + fs * float(q % w - half), z = fz + fs * float(q / w - half), fbx = floorf(x),
                                    fbz = floorf(z);
                        v[q] += k * ssample(p, jy, dy, ty, ix + int(fbx), iz + int(fbz), x - fbx, z - fbz);
                    }
                }
            if (P.ab[g])
                for (int q = 0; q < m; q++) v[q] = fabsf(v[q]) - P.c[g];
            for (int q = 0; q < m; q++) c[q] -= 0.5f * v[q] * v[q] / (P.w[g] * P.w[g]);
        }
        int b = 0;
        for (int q = 1; q < m; q++)
            if (c[q] > c[b]) b = q;
        s[i].fine = c[b];
        s[i].fx = s[i].x + step * (b % w - half);
        s[i].fz = s[i].z + step * (b / w - half);
    }
}
template <class T> bool give(T *&p, size_t n) { return cudaMalloc(&p, n * sizeof(T)) == cudaSuccess; }
template <class T> bool put(T *&p, const std::vector<T> &v) {
    return give(p, v.size()) && cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess;
}
}
#include "boxpairs.cuh"
#include "rescan.cuh"
#include "points.cuh"
// the views of energy: their terms by channel and blur, the smaller tables first; a group's sum is taken `fine` steps a
// cell: 2, or 4 if its finest octave's lattice is closer than half a cell. floats: what all this takes a world
struct EnergyGroup {
    int c0, c1, n, fine;
};
static bool energy_groups(const std::vector<CudaTerm> &terms, int c0, int c1, int n, double res, std::vector<EnergyGroup> &gs,
                          size_t &floats) {
    size_t most = 0, tabs = 0;
    for (int t = c0; t < c1;) {
        int e = t + 1;
        while (e < c1 && terms[e].na == terms[t].na && terms[e].nb == terms[t].nb && terms[e].blur == terms[t].blur) e++;
        double high = 0;
        for (int k = t; k < e; k++) high = std::max(high, terms[k].frequency);
        EnergyGroup g{t, e, 0, 1 / high < res / 2 ? 4 : 2};
        const double step = res / g.fine;
        size_t sum = 0;
        if (e - t > EOCT || !(terms[t].blur > 0) || std::ceil(2.4 * terms[t].blur / step) > EREACH || 1 / high < step)
            return false;
        for (int k = t; k < e; k++) {
            const double m = 256 / terms[k].frequency / step;
            const int u = int(std::lround(m));
            if (m != u || (u & (u - 1)) || u < 64 || u > 4096) return false;
            sum += size_t(u) * u;
            g.n = std::max(g.n, u / g.fine);
        }
        most = std::max(most, sum);
        tabs += size_t(g.n) * g.n;
        gs.push_back(g);
        t = e;
    }
    std::stable_sort(gs.begin(), gs.end(), [](const EnergyGroup &a, const EnergyGroup &b) { return a.n < b.n; });
    floats = std::max(floats, most + tabs);
    return !gs.empty() && gs.back().n == n && gs.size() <= size_t(ADDS);
}
static void build_energy(CudaTablesState *st, int nseeds, int c0, int c1, int side, int n, double res,
                         float *room) { // into dsum, as build()
    size_t floats = 0;
    std::vector<EnergyGroup> gs;
    energy_groups(st->terms, c0, c1, n, res, gs, floats);
    Adds A{};
    for (const auto &g : gs) {
        EnergyTabs T;
        T.noct = g.c1 - g.c0;
        const double step = res / g.fine, s = st->terms[g.c0].blur / step;
        T.reach = int(std::ceil(2.4 * s));
        double sum = 0, var = 0;
        for (int q = 0; q <= 2 * T.reach; q++) sum += std::exp(-.5 * (q - T.reach) * (q - T.reach) / (s * s));
        for (int q = 0; q <= 2 * T.reach; q++) {
            const double x = q - T.reach, w = std::exp(-.5 * x * x / (s * s)) / sum;
            T.w[q] = float(w);
            T.x[q] = float(x);
            var += w * x * x;
        }
        T.ivar = float(1 / var);
        const bool last = &g == &gs.back();
        float *to = last ? st->dsum : room;
        if (!last) room += size_t(nseeds) * g.n * g.n;
        float *at = room;
        for (int t = g.c0; t < g.c1; t++) {
            const int m = int(std::lround(256 / st->terms[t].frequency / step));
            T.t[t - g.c0] = at;
            T.m[t - g.c0] = m;
            k_table32<<<unsigned(nseeds) * unsigned(m), 256, 0, st->s>>>(nseeds, st->dterms, int(st->terms.size()), t, t + 1,
                                                                         st->doct, side, m, step, at);
            at += size_t(nseeds) * m * m;
        }
        const unsigned tiles = unsigned(g.n) / unsigned(32 / g.fine);
        (g.fine == 2 ? k_energy<2> : k_energy<4>)<<<dim3(tiles * tiles, nseeds), 256, 0, st->s>>>(T, g.n, to, st->half,
                                                                                                  last ? A : Adds{});
        if (!last) {
            A.t[A.n] = to;
            A.side[A.n++] = g.n;
        }
    }
}
#include "leanscan.cuh"
// tau: the most a view alone may cost; below: the most an energy may be
static bool box_init(CudaIdealState &S, const std::vector<CudaTerm> &terms, double tau, double below, bool points) {
    if (!S.quick || S.stacks > 1 || S.nB > 2048) {
        fprintf(stderr, "viewbox: not with these tables\n");
        return false;
    }
    S.box = new BoxTest;
    BoxTest &T = *S.box;
    T.n = S.P.nch;
    T.mx = T.my = T.px = T.py = 0;
    std::vector<double> wide(T.n);
    for (int k = 0; k < VMAX; k++) {
        T.iu[k] = T.half[k] = 0;
        T.sh[k] = -1;
        T.mid[k] = 0;
    }
    // (how many of all pairs a view's window lets by)
    const auto pass = [&](int k, double sd) {
        const double h = std::sqrt(2 * tau) * S.P.w[k];
        return .5 * (std::erf((S.P.c[k] + h) / sd / std::sqrt(2.)) - std::erf((S.P.c[k] - h) / sd / std::sqrt(2.)));
    };
    if (points)
        for (int k = 0; k < T.n; k++) wide[k] = 1 - pass(k, .3);
    else
        for (int k = 0; k < T.n; k++) {
            double v = 0;
            for (int t = S.P.c0[k]; t < S.P.c1[k]; t++) {
                const double a = terms[t].coef * terms[t].weight;
                v += a * a *
                     (terms[t].slope && terms[t].slope != VIEW_ENERGY
                          ? blur_variance(blur_shape(terms[t].blur * terms[t].frequency), terms[t].slope)
                          : 1. / 16);
            }
            wide[k] = terms[S.P.c0[k]].slope == VIEW_ENERGY ? 0 : 1 - pass(k, std::sqrt(2 * v) * S.unit[k]);
        }
    // (a view that only says 'the more the better' has its centre where no pair lies, and a window around that would
    // turn down all of them: it counts in the cost alone)
    const auto far = [&](int k) { return points && std::fabs(S.P.c[k]) > 4 * .3; };
    for (int k = 0; k < T.n; k++)
        if (far(k)) wide[k] = -1;
    std::vector<int> by(T.n);
    for (int k = 0; k < T.n; k++) by[k] = k;
    std::stable_sort(by.begin(), by.end(), [&](int a, int b) { return wide[a] > wide[b]; });
    // (the five that turn down most in the first word)
    int at[2] = {0, 0};
    for (int q = 0; q < T.n; q++) {
        const int k = by[q];
        if (S.P.ab[k] || far(k)) continue;
        const int bits = q < 2 ? 7 : 6, w = at[0] + bits > 32;
        if (at[w] + bits > 32) continue;
        const bool energy = !points && terms[S.P.c0[k]].slope == VIEW_ENERGY;
        const double unit = (energy ? .15 : std::sqrt(2 * tau) / 4) * S.P.w[k],
                     lo = energy ? below * S.unit[k] - 8 * unit : S.P.c[k] - 4 * unit;
        T.iu[k] = float(1 / unit);
        T.half[k] = float((lo + .5 * unit) / 2);
        T.mid[k] = 1 << (bits - 2);
        T.sh[k] = 32 * w + at[w];
        const unsigned mask = ((1u << bits) - 8) << at[w], pat = (1u << (bits - 1)) << at[w];
        (w ? T.my : T.mx) |= mask;
        (w ? T.py : T.px) |= pat;
        at[w] += bits;
    }
    return give(S.bA, 2 * size_t(S.pass) * S.nA * S.nA) && give(S.bB, 2 * size_t(S.pass) * S.nB * S.nB);
}
static void band_params(CudaIdealState &S, const CudaRescan &r, RescanParams &P) {
    P.nA = S.nA;
    P.nB = S.nB;
    P.ra = S.ra;
    P.rb = S.rb;
    P.nt = int(r.terms.size());
    for (int c = 0; c < 3; c++) {
        P.t0[c] = P.t1[c] = P.nt;
        P.lo[c] = -1;
        P.st[c] = 1;
    }
    for (size_t c = 0; c < r.bands.size() && c < 3; c++) {
        const auto &b = r.bands[c];
        P.t0[c] = b.t0;
        P.t1[c] = b.t1;
        double sum = 0, sq = 0;
        for (int t = b.t0; t < b.t1; t++) {
            const double k = std::fabs(r.terms[t].coef * r.terms[t].weight);
            sum += k;
            sq += k * k;
        }
        // (five standard deviations of a stack's sum)
        const double range = std::min(sum, 1.25 * std::sqrt(sq));
        P.lo[c] = float(-range);
        P.st[c] = float(range / 63.5);
    }
}
static bool half_cells(const std::vector<CudaTerm> &terms, double step, int n, int *side, size_t *at, size_t &all) {
    all = 0;
    for (size_t t = 0; t < terms.size(); t++) {
        const double m = 256 / terms[t].frequency / step;
        const int u = int(std::lround(m));
        if (m != u || (u & (u - 1)) || u < 64 || u > n) {
            fprintf(stderr, "points: an octave does not fit the half cells\n");
            return false;
        }
        side[t] = u;
        at[t] = all;
        all += size_t(u) * u;
    }
    return true;
}
// the octaves of four half cells of A and longer, two channels
static unsigned smooth_terms(const CudaRescan &r, const RescanParams &P, double ra) {
    unsigned m = 0;
    for (int t = 0; t < P.nt && t < P.t1[1]; t++)
        if (r.terms[t].frequency <= 1. / (2 * ra) * 1.001) m |= 1u << t;
    return m;
}
static bool points_init(CudaIdealState &S, const CudaRescan &r) {
    if (!S.quick || S.stacks > 1 || r.terms.size() > size_t(RTERMS) || r.bands.empty() || r.bands.size() > 3 || S.nA % 8 ||
        S.nB % 8 || S.nA & (S.nA - 1)) {
        fprintf(stderr, "points: not with these tables or terms\n");
        return false;
    }
    S.pt = new PointState;
    PointState &R = *S.pt;
    band_params(S, r, R.B);
    R.nterms = int(r.terms.size());
    size_t most = 0;
    for (int side = 0; side < 2; side++) {
        size_t all;
        const double res = side ? S.rb : S.ra;
        if (!half_cells(r.terms, res / 2, 2 * (side ? S.nB : S.nA), R.side[side], R.at[side], all)) return false;
        most = std::max(most, all);
        PointParams &P = R.P[side];
        P.n = side ? S.nB : S.nA;
        P.nf = S.P.nch;
        double sum = 0, v = 0, q4 = 0, nl = 0, np = 0;
        for (int q = 0; q < 9; q++) {
            const double x = (q - 4) * .5 * res / r.sigma;
            P.x[q] = float(x);
            sum += std::exp(-.5 * x * x);
        }
        double g[9], x[9];
        for (int q = 0; q < 9; q++) {
            x[q] = (q - 4) * .5 * res / r.sigma;
            g[q] = std::exp(-.5 * x[q] * x[q]) / sum;
            P.g[q] = float(g[q]);
            v += g[q] * x[q] * x[q];
        }
        for (int a = 0; a < 9; a++)
            for (int b = 0; b < 9; b++) {
                const double w = g[a] * g[b], q = x[a] * x[a] + x[b] * x[b], d = x[a] * x[a] - x[b] * x[b];
                nl += w * (q - 2 * v) * (q - 2 * v);
                np += w * d * d;
                q4 += w;
            }
        P.iv = float(1 / v);
        P.q0 = float(2 * v);
        P.nl = float(1 / std::sqrt(nl));
        P.np = float(1 / std::sqrt(np));
        P.nq = float(1 / v);
        for (int c = 0; c < 3; c++) {
            P.lo[c] = R.B.lo[c];
            P.st[c] = R.B.st[c] * 127.f / (c ? 2047 : 1023);
        }
        P.unit = .3f;
        for (int k = 0; k < VMAX; k++) {
            P.off[k] = 0;
            for (int t = 0; t < 21; t++) P.M[k][t] = 0;
        }
        int k = 0;
        for (const auto &f : r.views)
            for (int part = 0; part < (f.kind == 's' ? 1 : 2); part++) {
                if (k == VMAX) return false;
                P.off[k] = float(f.off);
                for (int c = 0; c < 3; c++) {
                    if (f.kind == 's') {
                        P.M[k][7 * c] = float(f.a[c]);
                        P.M[k][7 * c + 3] = float(f.a[3 + c]);
                        P.M[k][7 * c + 6] = float(f.a[6 + c]);
                    } else P.M[k][7 * c + (f.kind == 'v' ? 1 : 4) + part] = float(f.a[c]);
                }
                k++;
            }
    }
    R.coarse = smooth_terms(r, R.B, S.ra);
    return put(R.terms, r.terms) && give(R.oct, size_t(R.nterms) * 2) && give(R.tab, most) &&
           (!R.coarse || give(R.smooth, 4 * size_t(S.pass) * S.nA * S.nA)) && give(R.map[0], 4 * size_t(S.nA) * S.nA) &&
           give(R.map[1], 4 * size_t(S.pass) * S.nB * S.nB);
}
template <int... C> static decltype(&k_pfeat<1>) pfeat_of(int n, std::integer_sequence<int, C...>) {
    decltype(&k_pfeat<1>) f[] = {k_pfeat<C + 1>...};
    return f[n - 1];
}
template <int... C> static decltype(&k_pmom<1>) pmom_of(int n, std::integer_sequence<int, C...>) {
    decltype(&k_pmom<1>) f[] = {k_pmom<C + 1>...};
    return f[n - 1];
}
// the packed views of the pass's worlds, A's scores
static void points_run(CudaIdealState &S, int k, int np, cudaStream_t q) {
    PointState &R = *S.pt;
    const auto all = std::make_integer_sequence<int, VMAX>();
    const size_t a2 = size_t(S.nA) * S.nA, b2 = size_t(S.nB) * S.nB;
    for (int w = 0; w < np; w++) {
        k_octaves<<<blocks(size_t(R.nterms) * 2, 64), 64, 0, q>>>(S.didx + k + w, 1, R.terms, R.nterms, S.scheme, R.oct);
        for (int side = 0; side < 2; side++) {
            RescanTabs T;
            const int n = side ? S.nB : S.nA;
            const double res = side ? S.rb : S.ra;
            unsigned *map = side ? R.map[1] + 4 * w * b2 : R.map[0];
            for (int t = 0; t < R.nterms; t++) {
                T.t[t] = R.tab + R.at[side][t];
                T.m[t] = R.side[side][t];
                k_table32<<<unsigned(T.m[t]), 256, 0, q>>>(1, R.terms, R.nterms, t, t + 1, R.oct, side, T.m[t], res / 2,
                                                           R.tab + R.at[side][t]);
            }
            if (!side && R.coarse) {
                float2 *c = R.smooth + 4 * w * a2;
                k_rcoarse<<<blocks(4 * a2), 256, 0, q>>>(R.B, T, R.coarse, 2 * n, c);
                k_rmoved<<<blocks(4 * a2), 256, 0, q>>>(R.B, T, R.coarse, c, 0.f, 0.f, 2 * n, map);
            } // (kept for the rescan)
            else
                k_rmap<<<blocks(4 * size_t(n) * n), 256, 0, q>>>(R.B, T, 2 * n, map);
            pfeat_of(S.P.nch, all)<<<unsigned(n / 8) * (n / 8), 64, 0, q>>>(
                R.P[side], map, (side ? S.B0 : S.A0) + size_t(w) * S.words * (side ? b2 : a2));
        }
    }
    pmom_of(S.P.nch, all)<<<dim3(64, np), 256, 0, q>>>(S.B0, S.nB, S.mom0);
    scoreb_of(S.P.nch, all)<<<dim3(64, np), 256, 0, q>>>(S.P, S.A0, S.nA, S.mom0, float(S.nB) * float(S.nB), S.SA0, S.hist0);
}
static bool rescan_init(CudaIdealState &S, const CudaRescan &r, int keep) {
    if (!S.quick || S.stacks > 1 || S.nA & (S.nA - 1) || r.terms.size() > size_t(RTERMS) || r.bands.empty() ||
        r.bands.size() > 3) {
        fprintf(stderr, "rescan: not with these tables or terms\n");
        return false;
    }
    S.rs = new RescanState;
    RescanState &R = *S.rs;
    RescanParams &P = R.P;
    band_params(S, r, P);
    P.shift = S.shift;
    P.weight = float(r.weight);
    R.nterms = P.nt;
    P.npt = 0;
    R.keep = keep;
    R.mid = r.mid > 0 ? r.mid : std::max(keep, r.pairs / 6);
    R.cap = unsigned(keep) * 2 + 65536;
    // (2^44: a phase of 32 bits and 12 more)
    P.phase = std::llround(337. / 331. / (S.rb * S.nB) * 17592186044416.);
    std::vector<std::array<int, 3>> pt;
    const int h = int(std::ceil(2 * r.radius / S.rb));
    for (int z = -h; z <= h; z++)
        for (int x = -h; x <= h; x++)
            if (std::hypot(x, z) * .5 * S.rb <= r.radius) pt.push_back({(x + z) & 1, x, z});
    // (the chessboard first, from the middle)
    std::stable_sort(pt.begin(), pt.end(), [](const std::array<int, 3> &a, const std::array<int, 3> &b) {
        return std::array<int, 2>{a[0], a[1] * a[1] + a[2] * a[2]} < std::array<int, 2>{b[0], b[1] * b[1] + b[2] * b[2]};
    });
    if (pt.empty()) {
        fprintf(stderr, "rescan: no points\n");
        return false;
    }
    if (pt.size() > size_t(2 * RPT)) pt.resize(2 * RPT); // (the outermost of the others go)
    for (const auto &q : pt) {
        P.dx[P.npt] = short(q[1]);
        P.dz[P.npt++] = short(q[2]);
    }
    std::vector<float> lut(RLUT, 1.f);
    for (int c = 0; c < 3; c++) { P.va[c] = P.vb[c] = 0; }
    // (a stack's sums within 2.15 deviations of half the band's middle)
    for (size_t c = 0; c < r.bands.size(); c++) {
        const auto &b = r.bands[c];
        const int top = c ? 15 : 31, most = c ? 2047 : 1023;
        const double range = 2.15 * .25 * (P.st[c] * 63.5 / 1.25),
                     mid = (b.hi - b.lo > 3 ? b.hi > 3 ? b.lo : b.hi : .5 * (b.lo + b.hi)) / 2, lo = mid - range,
                     st = 2 * range / top;
        P.va[c] = float(P.st[c] * 127. / most / st);
        P.vb[c] = float((P.lo[c] - lo) / st + .5);
        for (int i = 0; i < (c ? 1024 : 64); i++) {
            const int n = c == 0 ? i : c == 1 ? i & 31 : i >> 5;
            const double v = 2 * lo + n * st, d = std::max({0., b.lo - v, v - b.hi}) / b.width;
            lut[(c ? 64 : 0) + i] *= float(std::exp(-.5 * d * d));
        }
    }
    size_t all = 0;
    if (!half_cells(r.terms, S.rb / 2, 2 * S.nB, R.side, R.at, all)) return false;
    size_t allA = 0;
    if (!half_cells(r.terms, S.ra / 2, 2 * S.nA, R.sideA, R.atA, allA)) return false;
    all = std::max(all, allA);
    R.coarse = smooth_terms(r, P, S.ra);
    const size_t b2 = size_t(S.nB) * S.nB, a2 = size_t(S.nA) * S.nA;
    return put(R.terms, r.terms) && put(R.lut, lut) && give(R.oct, size_t(R.nterms) * 2) && give(R.tab, all) &&
           give(R.moved, size_t(R.nterms) * 2) && give(R.mapa, 16 * a2) && (S.pt || give(R.smooth, 4 * a2)) &&
           (S.pt || give(R.map, 4 * b2)) && give(R.vb, 2 * b2 * RW) && give(R.va, 2 * size_t(S.cellcap) * RSUB * RSUB * RW) &&
           give(R.list, S.candcap) && give(R.part, S.candcap) && give(R.slot, a2) && give(R.hist, QBINS) &&
           cudaMemset(R.hist, 0, QBINS * sizeof(unsigned)) == cudaSuccess && give(R.Q, 1) && give(R.out, R.cap);
}
// world k of the batch, its pairs in S.cand; leaves them in R.out
template <class F> static void rescan_run(CudaIdealState &S, int k, const float *SA, cudaStream_t q, F tick) {
    RescanState &R = *S.rs;
    const size_t b2 = size_t(S.nB) * S.nB, a2 = size_t(S.nA) * S.nA;
    RescanTabs T;
    const bool two = R.P.npt > RPT;
    k_octaves<<<blocks(size_t(R.nterms) * 2, 64), 64, 0, q>>>(S.didx + k, 1, R.terms, R.nterms, S.scheme, R.oct);
    const unsigned *map = S.pt ? S.pt->map[1] + 4 * size_t(k % S.pass) * b2 : R.map;
    auto tables = [&](const GOct *oct, int side, double step, const int *m, const size_t *at, unsigned which = ~0u) {
        for (int t = 0; t < R.nterms; t++) {
            if (!(which >> t & 1)) continue;
            T.t[t] = R.tab + at[t];
            T.m[t] = m[t];
            k_table32<<<unsigned(m[t]), 256, 0, q>>>(1, R.terms, R.nterms, t, t + 1, oct, side, m[t], step, R.tab + at[t]);
        }
    };
    if (!S.pt) {
        tables(R.oct, 1, S.rb / 2, R.side, R.at);
        k_rmap<<<blocks(4 * b2), 256, 0, q>>>(R.P, T, 2 * S.nB, R.map);
    }
    k_rvecb<<<dim3(blocks(b2), two ? 2 : 1), 256, 0, q>>>(R.P, map, R.vb);
    tick(8);
    const unsigned fan = blocks(4 * a2);
    const float2 *smooth = S.pt ? S.pt->smooth + 4 * size_t(k % S.pass) * a2 : R.smooth;
    if (R.coarse && !S.pt) {
        tables(R.oct, 0, S.ra / 2, R.sideA, R.atA, R.coarse);
        k_rcoarse<<<fan, 256, 0, q>>>(R.P, T, R.coarse, 2 * S.nA, R.smooth);
    }
    for (int v = 0; v < 4; v++) {
        k_rmove<<<1, 64, 0, q>>>(R.terms, R.nterms, R.oct, (v & 1 ? 3 : 1) * S.ra / 8, (v & 2 ? 3 : 1) * S.ra / 8, R.moved);
        tables(R.moved, 0, S.ra / 2, R.sideA, R.atA, ~R.coarse);
        if (R.coarse)
            k_rmoved<<<fan, 256, 0, q>>>(R.P, T, R.coarse, smooth, v & 1 ? .75f : .25f, v & 2 ? .75f : .25f, 2 * S.nA,
                                         R.mapa + 4 * v * a2);
        else k_rmap<<<fan, 256, 0, q>>>(R.P, T, 2 * S.nA, R.mapa + 4 * v * a2);
    }
    tick(9);
    cudaMemsetAsync(S.ncell, 0, sizeof(unsigned), q);
    k_icells<<<blocks(a2), 256, 0, q>>>(SA, S.nA, S.Q, S.cells, S.ncell, S.cellcap);
    k_rveca<<<dim3(448, two ? 2 : 1), 128, 0, q>>>(R.P, R.mapa, S.cells, S.ncell, S.cellcap, R.slot, R.va);
    tick(10);
    k_rescan<false><<<448, 128, 0, q>>>(R.P, S.cand, &S.Q->ncand, S.candcap, nullptr, R.part, R.slot, R.va, R.vb, R.lut, R.hist);
    tick(11);
    if (two) k_qcut<<<1, 128, 0, q>>>(R.hist, IDEAL_RANGE, unsigned(R.mid), 1, R.Q);
    k_rlist<<<blocks(S.candcap), 256, 0, q>>>(R.P, S.cand, S.Q, S.candcap, R.part, R.Q, R.list, two ? 0 : 1);
    if (two)
        k_rescan<true><<<448, 128, 0, q>>>(R.P, S.cand, &R.Q->ncand, S.candcap, R.list, R.part, R.slot,
                                           R.va + size_t(S.cellcap) * RSUB * RSUB * RW, R.vb + b2 * RW, R.lut, R.hist);
    k_qcut<<<1, 128, 0, q>>>(R.hist, IDEAL_RANGE, unsigned(R.keep), 1, R.Q);
    k_rkeep<<<blocks(S.candcap), 256, 0, q>>>(S.cand, S.Q, S.candcap, R.Q, R.out, R.cap);
    tick(12);
}
bool CudaIdeal::init(const std::vector<CudaTerm> &coarse, const std::vector<CudaTerm> &fine,
                     const std::vector<CudaIdealChannel> &ch, int64_t period, int64_t ra, int64_t rb, double fa, int keep,
                     const std::vector<std::vector<std::pair<int, int>>> &copies, int bucket, int step, int half, int max_sites,
                     int batch, int scheme) {
    st = new CudaIdealState;
    CudaIdealState &S = *st;
    if (ch.size() > (half ? 5 : VMAX) || half > 3 || fine.size() > 24) return false;
    S.P.nch = int(ch.size());
    for (size_t i = 0; i < ch.size(); i++) {
        S.P.c0[i] = ch[i].c0;
        S.P.c1[i] = ch[i].c1;
        S.P.f0[i] = ch[i].f0;
        S.P.f1[i] = ch[i].f1;
        S.P.c[i] = float(ch[i].centre);
        S.P.w[i] = float(ch[i].width);
        S.P.ab[i] = ch[i].abs;
    }
    S.nc = int(coarse.size());
    S.nf = int(fine.size());
    S.nA = int(period / ra);
    S.nB = int(period / rb);
    S.ra = double(ra);
    S.rb = double(rb);
    S.fa = fa;
    S.keep = keep;
    S.bucket = bucket;
    S.step = step;
    S.half = half;
    S.batch = batch;
    S.scheme = scheme;
    if (S.nB > 8192) return false;
    const size_t a2 = size_t(S.nA) * S.nA;
    S.cellcap = unsigned(std::min<double>(double(a2), fa * double(a2) * 1.3 + 1024));
    S.candcap = unsigned(keep > 1 << 20 ? std::min<size_t>(size_t(keep) * 3 / 2 + 65536, size_t(1) << 25)
                                        : std::min<size_t>(size_t(keep) * 3 + 65536, size_t(1) << 22));
    S.sitecap = unsigned(max_sites);
    std::vector<int> off, n, w, b;
    for (const auto &c : copies) {
        off.push_back(int(w.size()));
        n.push_back(int(c.size()));
        for (const auto &q : c) {
            w.push_back(q.first);
            b.push_back(q.second);
        }
    }
    return cudaStreamCreate(&S.s) == cudaSuccess && put(S.ct, coarse) && put(S.ft, fine) && put(S.coff, off) && put(S.cn, n) &&
           put(S.cw, w) && put(S.cb, b) && give(S.didx, batch) && give(S.A, a2) && give(S.B, size_t(S.nB) * S.nB) &&
           give(S.co, S.nc * 2) && give(S.fo, S.nf * 2) && give(S.SA, a2) && give(S.mom, 20) && give(S.cells, S.cellcap) &&
           give(S.ncell, 1) && give(S.hist, QBINS) && cudaMemset(S.hist, 0, QBINS * sizeof(unsigned)) == cudaSuccess &&
           give(S.qn, batch) && give(S.Q, 1) && give(S.cand, S.candcap) && give(S.hash, size_t(CudaTablesState::FSLOTS)) &&
           give(S.sites, size_t(batch) * S.sitecap);
}
bool CudaIdeal::init_views(const std::vector<CudaTerm> &terms, const std::vector<CudaIdealChannel> &ch, int64_t period,
                           int64_t ra, int64_t rb, double fa, int keep,
                           const std::vector<std::vector<std::pair<int, int>>> &copies, int bucket, int max_sites, int batch,
                           int scheme, int stacks, const CudaRescan *rescan, double box, double below, double pair_move) {
    std::vector<CudaIdealChannel> c = ch;
    float unit[VMAX];
    const int kept = keep;
    if (rescan) keep = rescan->pairs;
    if (c.size() > size_t(VMAX)) return false;
    const bool points = rescan && !rescan->views.empty();
    if (c.size() > size_t(points ? VMAX : VTAB)) return false;
    if (points)
        for (size_t i = 0; i < c.size(); i++) {
            unit[i] = .3f;
            c[i].centre *= .3;
            c[i].width *= .3;
            c[i].f0 = c[i].f1 = 0;
        }
    else
        // (a stack's value stays within 8 of its likely standard deviations, a quarter of a term's weight each)
        for (size_t i = 0; i < c.size(); i++) {
            double sum = 0, sq = 0;
            for (int t = c[i].c0; t < c[i].c1; t++) {
                const double k = std::fabs(terms[t].coef * terms[t].weight);
                sum += k;
                sq += k * k;
            }
            unit[i] = float(1.5 / std::min(sum, 2. * std::sqrt(sq)));
            if (c[i].fd) unit[i] = float(1.5 / (5 * std::sqrt(c[i].fdvar)));
            else
                // (an energy: what costs 18 and more need not be told apart)
                if (terms[c[i].c0].slope == VIEW_ENERGY) unit[i] = float(1.5 / (std::fabs(c[i].centre) + 6 * c[i].width));
                else if (terms[c[i].c0].slope) {
                    double v = 0;
                    for (int t = c[i].c0; t < c[i].c1; t++) {
                        const double k = terms[t].coef * terms[t].weight;
                        v += k * k * blur_variance(blur_shape(terms[t].blur * terms[t].frequency), terms[t].slope);
                    }
                    unit[i] = float(1.5 / (5 * std::sqrt(v)));
                } // (slopes: five standard deviations)
            c[i].centre *= unit[i];
            c[i].width *= unit[i];
            c[i].f0 = c[i].f1 = 0;
        }
    if (!init(terms, {terms[0]}, c, period, ra, rb, fa, keep, copies, bucket, 0, 0, max_sites, batch, scheme)) return false;
    CudaIdealState &S = *st;
    S.nf = 0;
    for (size_t i = 0; i < c.size(); i++) S.unit[i] = unit[i];
    for (size_t i = 0; i < c.size(); i++) { // (channels of the same terms share a table)
        S.fd[i] = c[i].fd;
        S.same[i] = -1;
        auto same = [&](const CudaIdealChannel &a, const CudaIdealChannel &b) {
            if (a.c1 - a.c0 != b.c1 - b.c0) return false;
            for (int k = 0; k < a.c1 - a.c0; k++) {
                const CudaTerm &p = terms[a.c0 + k], &q = terms[b.c0 + k];
                if (p.na != q.na || p.nb != q.nb || p.slo != q.slo || p.shi != q.shi || p.coef != q.coef || p.blur != q.blur ||
                    p.exact != q.exact || p.slope != q.slope)
                    return false;
            }
            return true;
        };
        for (size_t k = 0; !points && k < i && S.same[i] < 0; k++)
            if (S.same[k] < 0 && same(c[i], c[k])) S.same[i] = int(k);
    }
    if (S.nB > 4096 || S.nA > 65535) return false;
    std::vector<std::vector<std::pair<int, int>>> over(S.nB);
    for (int j = 0; j < S.nA; j++)
        for (const auto &q : copies[j]) over[q.second].push_back({j, q.first});
    std::vector<int> off{0}, jz, wz;
    for (const auto &v : over) {
        for (const auto &q : v) {
            jz.push_back(q.first);
            wz.push_back(q.second);
        }
        off.push_back(int(jz.size()));
    }
    S.maxcop = 0;
    for (const auto &v : copies) S.maxcop = std::max(S.maxcop, int(v.size()));
    // the columns of B as phases: they must agree with the copies' own (but for a rounding here and there)
    {
        S.shift = 32;
        while ((1 << (32 - S.shift)) < S.nB) S.shift--;
        const double f = 337. / 331. / (double(rb) * S.nB);
        auto phase = [](double u) {
            u -= std::floor(u);
            return unsigned(uint64_t(u * 4294967296.));
        };
        std::vector<unsigned> p0;
        S.dph = phase(double(period) * f);
        size_t all = 0, off1 = 0, far = 0;
        for (const auto &v : copies) {
            p0.push_back(v.empty() ? 0 : phase(double(v[0].first) * f + .5 / S.nB));
            for (size_t c = 0; c < v.size(); c++) {
                const int d = (int((p0.back() + unsigned(c) * S.dph) >> S.shift) - v[c].second) & (S.nB - 1);
                all++;
                off1 += d != 0;
                far += d != 0 && d != 1 && d != S.nB - 1;
            }
        }
        const char *e = getenv("OCTAVIAN_VSCAN");
        S.quick = (1 << (32 - S.shift)) == S.nB && !far && off1 * 1000 < all && !(e && atoi(e) == 0);
        if (S.quick && !put(S.ph0, p0)) return false;
        if (c[0].move == 1) { // (views.hpp: the value, its slopes, two more, the three curves)
            if (!S.quick || stacks > 1 || c.size() < 8 || rescan || box > 0) {
                fprintf(stderr, "scan of the views: no moved views with these tables\n");
                return false;
            }
            S.P.move = 1;
            S.P.cell = float(double(rb) * 331. / 337.);
            const double U = 3. / 4095. * .70710678;
            for (int k = 0; k < 2; k++) {
                S.P.mv[k] = float(pair_move * .5e-3 * U / unit[1 + k] * unit[0] / c[0].width);
                for (int h = 0; h < 3; h++)
                    S.P.ms[k][h] = float(pair_move * .5e-3 * U / unit[5 + h] * unit[1 + k] / c[1 + k].width);
            }
            std::vector<float> dz;
            for (int w : wz) {
                const double u = double(w) * f * S.nB + .5;
                dz.push_back(float(-(u - std::floor(u) - .5) * S.P.cell));
            }
            if (!put(S.rdz, dz)) return false;
        }
    }
    S.profile = getenv("OCTAVIAN_SCAN_PROFILE") ? std::max(1, atoi(getenv("OCTAVIAN_SCAN_PROFILE"))) : 0;
    S.words = c.size() > 5 ? 2 : 1;
    if (S.words == 2 && (!S.quick || S.nB > 2048)) return false;
    // worlds a launch: the table kernels take one to eight blocks a world, so a few worlds leave most of the card idle
    // (and nothing else runs meanwhile); as many as the room allows
    {
        const double mb = getenv("OCTAVIAN_VIEW_MB") ? atof(getenv("OCTAVIAN_VIEW_MB")) : 900;
        size_t tabs = points ? 6 * size_t(S.nB) * S.nB : 0;
        if (!points)
            for (int side = 0; side < 2; side++) {
                size_t a = 0;
                for (size_t i = 0; i < c.size(); i++) {
                    size_t low = 0;
                    for (int t = c[i].c0; t < c[i].c1; t++)
                        low = std::max(low, size_t(std::lround(256 / terms[t].frequency / (side ? rb : ra))));
                    a += low * low;
                }
                tabs = std::max(tabs, a);
            }
        const size_t a2 = size_t(S.nA) * S.nA, b2 = size_t(S.nB) * S.nB,
                     one = 4 * tabs + 8 * S.words * (a2 + b2) + 6 * a2 + 12 * (a2 + b2) + (stacks > 1 ? 6 * b2 : 0) +
                           sizeof(CudaCand) * S.candcap + 8 * CudaTablesState::FSLOTS;
        S.pass = std::clamp(int(mb * 1048576 / double(one)), 1, std::max(1, batch));
    }
    S.stacks = stacks;
    const size_t many = S.quick ? S.pass : 1;
    // B's best cells over A: stack B is A's lattice 331 / 337 times as wide, so its cell k lies at (k + m periods) 331 / 337
    if (stacks > 1) {
        if (!S.quick || S.nA > 2048) {
            fprintf(stderr, "scan of the views: no best cells of the second stack with these tables\n");
            return false;
        }
        auto phase = [](double u) {
            u -= std::floor(u);
            return unsigned(uint64_t(u * 4294967296.));
        };
        auto &L = S.o;
        const int n1 = S.nB, n2 = S.nA;
        int64_t radius = 0;
        for (const auto &v : copies)
            for (const auto &q : v) radius = std::max<int64_t>(radius, std::abs(q.first));
        const double wide = 331. / 337., p1 = double(period) * wide, f = 1. / double(period);
        L.shift = 32;
        while ((1 << (32 - L.shift)) < n2) L.shift--;
        L.dph = phase(p1 * f);
        std::vector<int> off, n, w, ro{0}, rj, rw;
        std::vector<unsigned> p0;
        std::vector<std::vector<std::pair<int, int>>> on(n2);
        size_t far = 0;
        for (int q = 0; q < n1; q++) {
            off.push_back(int(w.size()));
            const double x0 = q * double(rb) * wide;
            const int k = int(std::ceil((-double(radius) - x0) / p1));
            int m = 0;
            p0.push_back(phase((x0 + k * p1) * f + .5 / n2));
            for (; x0 + (k + m) * p1 <= double(radius); m++) {
                const double x = x0 + (k + m) * p1;
                const int64_t u = std::llround(x * f * n2);
                const int a = int(((u % n2) + n2) % n2), d = (int((p0.back() + unsigned(m) * L.dph) >> L.shift) - a) & (n2 - 1);
                far += d != 0 && d != 1 && d != n2 - 1;
                w.push_back(int(std::lround(x)));
                on[a].push_back({q, w.back()});
            }
            n.push_back(m);
            L.maxcop = std::max(L.maxcop, m);
        }
        for (const auto &v : on) {
            for (const auto &q : v) {
                rj.push_back(q.first);
                rw.push_back(q.second);
            }
            ro.push_back(int(rj.size()));
            if (v.size() > 65535) return false;
        }
        if (far || (1 << (32 - L.shift)) != n2) {
            fprintf(stderr, "scan of the views: the second stack's phases are off\n");
            return false;
        }
        const size_t b2 = size_t(n1) * n1;
        if (!(put(L.coff, off) && put(L.cn, n) && put(L.cw, w) && put(L.roff, ro) && put(L.rjz, rj) && put(L.rwz, rw) &&
              put(L.ph0, p0) && give(L.score0, size_t(S.pass) * b2) && give(L.mom0, 2 * VMAX * S.pass) &&
              give(L.hist0, size_t(S.pass) * QBINS) &&
              cudaMemset(L.hist0, 0, size_t(S.pass) * QBINS * sizeof(unsigned)) == cudaSuccess && give(L.Q0, S.pass) &&
              give(L.rowcnt, many * n1) && give(L.rowmax, many * n1) && give(L.rowtop, many * b2)))
            return false;
    }
    S.T = new CudaTables;
    cudaFree(S.A);
    cudaFree(S.B);
    cudaFree(S.SA);
    size_t room = 1, fine = 0;
    bool half = true;
    if (!points) {
        // (half: 16-bit tables, where the kernels that write them make them all)
        for (int side = 0; side < 2; side++)
            for (size_t i = 0; i < c.size(); i++) {
                int low = 0;
                for (int t = c[i].c0; t < c[i].c1; t++)
                    low = std::max(low, int(std::lround(256 / terms[t].frequency / (side ? rb : ra))));
                S.vn[side][i] = low;
            }
        // (the slower kernels sample before they blur, and know no slopes: no scan rather than a wrong one)
        {
            CudaTablesState probe;
            probe.terms = terms;
            bool all = true;
            for (int side = 0; side < 2; side++)
                for (size_t i = 0; i < c.size(); i++) {
                    if (terms[c[i].c0].slope == VIEW_ENERGY) {
                        std::vector<EnergyGroup> eg;
                        all &= energy_groups(terms, c[i].c0, c[i].c1, S.vn[side][i], double(side ? rb : ra), eg, fine);
                        continue;
                    }
                    std::vector<Group> gs;
                    all &= groups_of(&probe, c[i].c0, c[i].c1, S.vn[side][i], double(side ? rb : ra), gs);
                    for (const auto &g : gs) half &= g.corners != nullptr;
                }
            for (auto &kv : probe.shapes) cudaFree(kv.second.first);
            if (!all) {
                fprintf(stderr, "a view's terms need a table finer or coarser than the scan's cells: no scan of views\n");
                return false;
            }
        }
        for (int side = 0; side < 2; side++) {
            size_t at = 0;
            for (size_t i = 0; i < c.size(); i++) {
                S.vat[side][i] = at;
                if (S.same[i] < 0) at += size_t(S.pass) * S.vn[side][i] * S.vn[side][i];
            }
            room = std::max(room, at);
        }
    }
    if (fine && !give(S.fine, fine * S.pass)) return false;
    if (points && !points_init(S, *rescan)) return false;
    if (rescan && !rescan_init(S, *rescan, kept)) return false;
    if (box > 0 && !box_init(S, terms, box, below, points)) return false;
    return give(S.F, room) && give(S.A0, size_t(S.pass) * S.words * S.nA * S.nA) &&
           give(S.B0, size_t(S.pass) * S.words * S.nB * S.nB) && give(S.SA0, size_t(S.pass) * S.nA * S.nA) &&
           give(S.mom0, 2 * VMAX * S.pass) && give(S.Q0, S.pass) && give(S.hist0, size_t(S.pass) * QBINS) &&
           cudaMemset(S.hist0, 0, size_t(S.pass) * QBINS * sizeof(unsigned)) == cudaSuccess &&
           (points ||
            (S.T->init(terms, 0, period, ra, rb, 1, S.pass, scheme, false, S.pass) && ((S.T->st->half = half), true))) &&
           put(S.roff, off) && put(S.rjz, jz) && put(S.rwz, wz) && give(S.rowcnt, many * S.nA) && give(S.rowmax, many * S.nA) &&
           give(S.rowtop, many * S.nA * S.nA) &&
           (!S.quick || (give(S.cand0, many * S.candcap) && (cudaFree(S.hash), give(S.hash, many * CudaTablesState::FSLOTS)) &&
                         cudaMemset(S.hash, 0, many * CudaTablesState::FSLOTS * 8) == cudaSuccess));
}
void CudaIdeal::run(const std::vector<uint64_t> &indices, std::vector<std::vector<CudaSite>> &out) {
    if (lean) return lean->run(indices, out);
    CudaIdealState &S = *st;
    cudaStream_t q = S.s;
    out.assign(indices.size(), {});
    for (size_t at = 0; at < indices.size(); at += S.batch) {
        const int ns = int(std::min<size_t>(S.batch, indices.size() - at));
        cudaMemcpyAsync(S.didx, indices.data() + at, size_t(ns) * 8, cudaMemcpyHostToDevice, q);
        cudaMemsetAsync(S.qn, 0, ns * sizeof(unsigned), q);
        card_on(CARD_SCAN, q);
        for (int k = 0; k < ns; k++) {
            CudaSite *o = S.sites + size_t(k) * S.sitecap;
            const size_t a2 = size_t(S.nA) * S.nA;
            auto t = std::chrono::steady_clock::now();
            auto tick = [&](int ph) {
                if (!S.profile) return;
                cudaDeviceSynchronize();
                const auto u = std::chrono::steady_clock::now();
                S.prof[ph] += std::chrono::duration<double>(u - t).count();
                t = u;
            };
            tick(7);
            if (!S.T) k_octaves<<<blocks(size_t(S.nc) * 2, 64), 64, 0, q>>>(S.didx + k, 1, S.ct, S.nc, S.scheme, S.co);
            if (!S.T) cudaMemsetAsync(S.mom, 0, 20 * sizeof(float), q);
            // (build works on the default stream, which waits for the others and they for it)
            if (S.T) {
                if (k % S.pass == 0) {
                    static CudaTablesState none;
                    CudaTablesState &T = S.pt ? none : *S.T->st;
                    const int np = std::min(S.pass, ns - k);
                    cudaMemsetAsync(S.mom0, 0, 2 * VMAX * sizeof(float) * S.pass, q);
                    if (S.stacks > 1) cudaMemsetAsync(S.o.mom0, 0, 2 * VMAX * sizeof(float) * S.pass, q);
                    float *own = T.dsum;
                    if (S.pt) {
                        points_run(S, k, np, q);
                        tick(0);
                    } else {
                        T.s = q;
                        k_octaves<<<blocks(size_t(np) * S.nc * 2, 128), 128, 0, q>>>(S.didx + k, np, T.dterms, S.nc, S.scheme,
                                                                                     T.doct);
                    }
                    for (int side = S.pt ? -1 : 1; side >= 0; side--) {
                        ViewTabs V;
                        V.half = T.half;
                        for (int c = 0; c < S.P.nch; c++) {
                            const double h = side ? S.rb * 331 / 337 : S.ra;
                            V.fd[c] = S.fd[c];
                            V.n[c] = S.vn[side][c];
                            V.unit[c] = S.unit[c] * float(S.fd[c] == 0                   ? 1.
                                                          : S.fd[c] < 3                  ? 1000 / (2 * h)
                                                          : S.fd[c] == 3 || S.fd[c] == 5 ? 1e6 / (2 * h * h)
                                                                                         : 1e6 / (4 * h * h));
                            if (S.same[c] >= 0) {
                                V.t[c] = V.t[S.same[c]];
                                continue;
                            }
                            V.t[c] = T.dsum = S.F + S.vat[side][c];
                            if (T.terms[S.P.c0[c]].slope == VIEW_ENERGY)
                                build_energy(&T, np, S.P.c0[c], S.P.c1[c], side, V.n[c], side ? S.rb : S.ra, S.fine);
                            else build(&T, np, S.P.c0[c], S.P.c1[c], side, V.n[c], side ? S.rb : S.ra);
                        }
                        T.dsum = own;
                        tick(side ? 0 : 1);
                        const auto pa = packa_of(S.P.nch, std::make_integer_sequence<int, VTAB>());
                        const auto pb = packb_of(S.P.nch, std::make_integer_sequence<int, VTAB>());
                        if (side) pb<<<dim3(64, np), 256, 0, q>>>(V, S.nB, S.B0, S.mom0);
                        else
                            pa<<<dim3(64, np), 256, 0, q>>>(S.P, V, S.nA, S.mom0, float(S.nB) * float(S.nB), S.A0, S.SA0, S.hist0,
                                                            S.o.mom0);
                        tick(2);
                    }
                    if (S.stacks > 1) {
                        scoreb_of(S.P.nch, std::make_integer_sequence<int, VMAX>())<<<dim3(64, np), 256, 0, q>>>(
                            S.P, S.B0, S.nB, S.o.mom0, float(S.nA) * float(S.nA), S.o.score0, S.o.hist0);
                        k_qcut<<<np, 128, 0, q>>>(S.o.hist0, IDEAL_RANGE, unsigned(std::max(1., S.fa * double(S.nB) * S.nB / 4)),
                                                  0, S.o.Q0);
                        tick(2);
                    }
                    k_qcut<<<np, 128, 0, q>>>(S.hist0, IDEAL_RANGE, unsigned(std::max(1., S.fa * double(a2) / 4)), 0, S.Q0);
                    if (S.quick) { // the pairs of all these worlds
                        const int n = S.P.nch;
                        const bool both = S.stacks > 1;
                        bool sized = false;
                        for (int ch = 0; ch < n; ch++) sized |= S.P.ab[ch] != 0;
#define VP(N, AB)                                                                                                                \
    (n <= 3   ? k_vpairs<N, 3, AB>                                                                                               \
     : n == 4 ? k_vpairs<N, 4, AB>                                                                                               \
     : n == 5 ? k_vpairs<N, 5, AB>                                                                                               \
     : n <= 7 ? k_vpairs<N, 7, AB>                                                                                               \
              : k_vpairs<N, 10, AB>)
#define VR(N) (sized ? VP(N, true) : VP(N, false))
                        const auto f =
                            S.P.move
                                ? (S.nB <= 512    ? (n == 8 ? k_vpairs<512, 8, false, true> : k_vpairs<512, 10, false, true>)
                                   : S.nB <= 1024 ? (n == 8 ? k_vpairs<1024, 8, false, true> : k_vpairs<1024, 10, false, true>)
                                                  : (n == 8 ? k_vpairs<2048, 8, false, true> : k_vpairs<2048, 10, false, true>))
                            : S.nB <= 512  ? VR(512)
                            : S.nB <= 1024 ? VR(1024)
                            : S.nB <= 2048 ? VR(2048)
                            : n <= 3       ? k_vpairs<4096, 3, true>
                            : n == 4       ? k_vpairs<4096, 4, true>
                                           : k_vpairs<4096, 5, true>;
                        const auto fb = S.nA <= 512 ? VR(512) : S.nA <= 1024 ? VR(1024) : VR(2048);
#undef VR
#undef VP
                        k_brows<<<dim3(S.nA, np), 256, 0, q>>>(S.SA0, S.nA, 1, S.Q0, S.rowtop, S.nA, S.rowcnt, S.rowmax);
                        if (both)
                            k_brows<<<dim3(S.nB, np), 256, 0, q>>>(S.o.score0, S.nB, 1, S.o.Q0, S.o.rowtop, S.nB, S.o.rowcnt,
                                                                   S.o.rowmax);
                        tick(3);
                        if (S.box) {
                            k_boxes<<<blocks(size_t(np) * a2), 256, 0, q>>>(*S.box, S.A0, S.words, a2, np, S.bA);
                            k_boxes<<<blocks(size_t(np) * S.nB * S.nB), 256, 0, q>>>(*S.box, S.B0, S.words, size_t(S.nB) * S.nB,
                                                                                     np, S.bB);
                        }
#define VB(N)                                                                                                                    \
    (n <= 5      ? (sized ? k_bpairs<N, 5, true> : k_bpairs<N, 5, false>)                                                        \
     : n <= 7    ? (sized ? k_bpairs<N, 7, true> : k_bpairs<N, 7, false>)                                                        \
     : n <= VTAB ? (sized ? k_bpairs<N, 10, true> : k_bpairs<N, 10, false>)                                                      \
                 : (sized ? k_bpairs<N, 14, true> : k_bpairs<N, 14, false>))
                        const auto bx = S.nB <= 1024 ? VB(1024) : VB(2048);
#undef VB
                        for (int sample = 1; sample >= 0; sample--) {
                            if (S.box)
                                bx<<<dim3(S.nB, np), 256, 0, q>>>(S.P, *S.box, S.A0, S.B0, S.bA, S.bB, S.nA, S.nB, S.rowtop,
                                                                  S.rowcnt, S.roff, S.rjz, S.rwz, S.coff, S.cn, S.cw, S.ph0,
                                                                  S.dph, S.shift, S.maxcop, S.Q0, sample, S.hist0, S.cand0,
                                                                  S.candcap);
                            else {
                                if (both)
                                    fb<<<dim3(S.nA, np), 256, 0, q>>>(S.P, S.B0, S.A0, S.nB, S.nA, S.o.rowtop, S.o.rowcnt,
                                                                      S.o.roff, S.o.rjz, S.o.rwz, S.o.coff, S.o.cn, S.o.cw,
                                                                      S.o.ph0, S.o.dph, S.o.shift, S.o.maxcop, S.Q0, sample,
                                                                      S.hist0, S.cand0, S.candcap, S.SA0, S.Q0, nullptr);
                                f<<<dim3(S.nB, np), 256, 0, q>>>(S.P, S.A0, S.B0, S.nA, S.nB, S.rowtop, S.rowcnt, S.roff, S.rjz,
                                                                 S.rwz, S.coff, S.cn, S.cw, S.ph0, S.dph, S.shift, S.maxcop, S.Q0,
                                                                 sample, S.hist0, S.cand0, S.candcap, nullptr, nullptr, S.rdz);
                            }
                            if (sample)
                                k_qcut<<<np, 128, 0, q>>>(S.hist0, IDEAL_RANGE, unsigned(std::max(1, S.keep / VSAMPLE)), 1, S.Q0);
                            tick(sample ? 4 : 5);
                        }
                        // the best place a bucket, all worlds at once; the hash is left empty (a rescan ranks a world's
                        // places anew: below)
                        if (!S.rs) {
                            const dim3 g(blocks(S.candcap), np);
                            k_bbucket<<<g, 256, 0, q>>>(S.cand0, S.Q0, S.candcap, S.bucket, S.hash);
                            k_bbucketkeep<<<g, 256, 0, q>>>(S.cand0, S.Q0, S.candcap, S.bucket, S.hash, o, S.qn + k, S.sitecap);
                            k_bunhash<<<g, 256, 0, q>>>(S.cand0, S.Q0, S.candcap, S.bucket, S.hash);
                        }
                    }
                }
                if (S.quick) {
                    S.Q = S.Q0 + k % S.pass;
                    S.cand = S.cand0 + size_t(k % S.pass) * S.candcap;
                } else {
                    S.A = S.A0 + size_t(k % S.pass) * S.words * a2;
                    S.B = S.B0 + size_t(k % S.pass) * S.words * S.nB * S.nB;
                    S.SA = S.SA0 + size_t(k % S.pass) * a2;
                    S.Q = S.Q0 + k % S.pass;
                }
            } else {
                k_itab<<<S.nA, 256, 0, q>>>(S.P, S.ct, S.co, 0, S.nA, S.ra, S.A, S.mom);
                k_itab<<<S.nB, 256, 0, q>>>(S.P, S.ct, S.co, 1, S.nB, S.rb, S.B, S.mom + 10);
            }
            if (!S.T) {
                k_iodds<<<blocks(a2), 256, 0, q>>>(S.P, S.A, S.nA, S.mom + 10, float(S.nB) * float(S.nB), S.SA);
                k_qhist<<<128, 256, 0, q>>>(S.SA, a2, IDEAL_RANGE, S.hist);
                k_qcut<<<1, 128, 0, q>>>(S.hist, IDEAL_RANGE, unsigned(std::max(1., S.fa * double(a2))), 0, S.Q);
            }
            // (views whose phases do not agree with the copies: a world at a time, everything looked up)
            if (S.T && !S.quick) {
                k_brows<<<dim3(S.nA, 1), 256, 0, q>>>(S.SA, S.nA, 1, S.Q, S.rowtop, S.nA, S.rowcnt, S.rowmax);
                tick(3);
                const auto scan = S.nB <= 1024 ? k_vscan<1024> : S.nB <= 2048 ? k_vscan<2048> : k_vscan<4096>;
                for (int sample = 1; sample >= 0; sample--) {
                    scan<<<S.nB, 256, 0, q>>>(S.P, S.A, S.B, S.nA, S.nB, S.rowtop, S.rowcnt, S.roff, S.rjz, S.rwz, S.coff, S.cn,
                                              S.cw, S.cb, S.maxcop, S.Q, sample, S.hist, S.cand, S.candcap);
                    if (sample) k_qcut<<<1, 128, 0, q>>>(S.hist, IDEAL_RANGE, unsigned(std::max(1, S.keep / QSAMPLE)), 1, S.Q);
                    tick(sample ? 4 : 5);
                }
            } else if (!S.T) {
                cudaMemsetAsync(S.ncell, 0, sizeof(unsigned), q);
                k_icells<<<blocks(a2), 256, 0, q>>>(S.SA, S.nA, S.Q, S.cells, S.ncell, S.cellcap);
                for (int sample = 1; sample >= 0; sample--) {
                    k_iscan<<<S.cellcap, 128, 0, q>>>(S.P, S.A, S.B, S.nA, S.nB, S.cells, S.ncell, S.cellcap, S.coff, S.cn, S.cw,
                                                      S.cb, S.Q, sample, S.hist, S.cand, S.candcap);
                    if (sample) k_qcut<<<1, 128, 0, q>>>(S.hist, IDEAL_RANGE, unsigned(std::max(1, S.keep / QSAMPLE)), 1, S.Q);
                }
            }
            if (!S.quick || S.rs) {
                cudaMemsetAsync(S.hash, 0, size_t(CudaTablesState::FSLOTS) * 8, q);
                if (S.rs) {
                    rescan_run(S, k, S.SA0 + size_t(k % S.pass) * a2, q, tick);
                    RescanState &R = *S.rs;
                    k_qbucket<<<blocks(R.cap), 256, 0, q>>>(R.out, R.Q, R.cap, S.bucket, S.hash);
                    k_qbucketkeep<<<blocks(R.cap), 256, 0, q>>>(R.out, R.Q, R.cap, S.bucket, S.hash, o, S.qn + k, S.sitecap);
                } else {
                    k_qbucket<<<blocks(S.candcap), 256, 0, q>>>(S.cand, S.Q, S.candcap, S.bucket, S.hash);
                    k_qbucketkeep<<<blocks(S.candcap), 256, 0, q>>>(S.cand, S.Q, S.candcap, S.bucket, S.hash, o, S.qn + k,
                                                                    S.sitecap);
                }
            }
            // (a world: A's cost at its share, the pairs' at theirs, the rescan's at its places)
            if (S.profile) {
                tick(6);
                Quick h;
                unsigned ns1;
                cudaMemcpy(&h, S.Q, sizeof h, cudaMemcpyDeviceToHost);
                cudaMemcpy(&ns1, S.qn + k, sizeof ns1, cudaMemcpyDeviceToHost);
                S.seen[0] += h.ncand;
                static const bool each = getenv("OCTAVIAN_SCAN_WORLDS");
                if (each) {
                    Quick r;
                    r.t0 = 0;
                    if (S.rs) cudaMemcpy(&r, S.rs->Q, sizeof r, cudaMemcpyDeviceToHost);
                    fprintf(stderr, "scanned %llu: %.3f %.3f %.3f\n", (unsigned long long)(indices[at + k]), -h.qa, -h.t0, -r.t0);
                }
                S.seen[1] += ns1;
                S.seen[2] += h.t0;
                S.seen[3] += h.qa;
                if (++S.prof_n % S.profile == 0)
                    fprintf(
                        stderr,
                        "scan of the views, ms a world: tables %.2f + %.2f, packed %.2f, A's best %.2f, bound %.2f, scan %.2f, sites %.2f, rescan %.2f (B's points %.2f, A's maps %.2f, A's points %.2f, first half %.2f, second %.2f); places %.0f (room for %u), sites %.0f (%u), cost bound %.2f, A's %.2f\n",
                        1e3 * S.prof[0] / S.prof_n, 1e3 * S.prof[1] / S.prof_n, 1e3 * S.prof[2] / S.prof_n,
                        1e3 * S.prof[3] / S.prof_n, 1e3 * S.prof[4] / S.prof_n, 1e3 * S.prof[5] / S.prof_n,
                        1e3 * S.prof[6] / S.prof_n,
                        1e3 * (S.prof[8] + S.prof[9] + S.prof[10] + S.prof[11] + S.prof[12]) / S.prof_n,
                        1e3 * S.prof[8] / S.prof_n, 1e3 * S.prof[9] / S.prof_n, 1e3 * S.prof[10] / S.prof_n,
                        1e3 * S.prof[11] / S.prof_n, 1e3 * S.prof[12] / S.prof_n, S.seen[0] / S.prof_n, S.candcap,
                        S.seen[1] / S.prof_n, S.sitecap, -S.seen[2] / S.prof_n, -S.seen[3] / S.prof_n);
            }
            if (!S.nf) continue;
            k_octaves<<<blocks(size_t(S.nf) * 2, 64), 64, 0, q>>>(S.didx + k, 1, S.ft, S.nf, S.scheme, S.fo);
            k_ifine<<<64, 128, 0, q>>>(S.P, o, S.qn + k, S.sitecap, S.ft, S.nf, S.fo, S.step, S.half);
        }
        std::vector<unsigned> n(ns);
        card_off();
        cudaMemcpyAsync(n.data(), S.qn, ns * sizeof(unsigned), cudaMemcpyDeviceToHost, q);
        cudaStreamSynchronize(q);
        if (places) {
            for (unsigned &x : n) x = std::min(x, S.sitecap);
            if (!places(std::vector<uint64_t>(indices.begin() + at, indices.begin() + at + ns), S.sites, S.sitecap, n,
                        out.data() + at)) {
                out.assign(indices.size(), {});
                return;
            }
            if (!S.nf)
                for (int k = 0; k < ns; k++)
                    for (CudaSite &c : out[at + k]) c.fine = c.score;
            continue;
        }
        for (int k = 0; k < ns; k++) {
            auto &v = out[at + k];
            v.resize(std::min(n[k], S.sitecap));
            if (!v.empty())
                cudaMemcpyAsync(v.data(), S.sites + size_t(k) * S.sitecap, v.size() * sizeof(CudaSite), cudaMemcpyDeviceToHost,
                                q);
        }
        cudaStreamSynchronize(q);
        if (!S.nf)
            for (int k = 0; k < ns; k++)
                for (CudaSite &c : out[at + k]) c.fine = c.score;
    }
}
CudaIdeal::~CudaIdeal() {
    if (st) delete st->T;
    delete st;
    delete lean;
}
size_t CudaTables::free_memory() {
    size_t f = 0, t = 0;
    return cudaMemGetInfo(&f, &t) == cudaSuccess ? f : 0;
}
const char *CudaTables::error() { return cudaGetErrorString(cudaGetLastError()); }
CudaTables::~CudaTables() {
    if (st) {
        for (auto &b : st->seq_buf)
            if (b) cudaFree(b);
        for (auto &kv : st->blur_w) cudaFree(kv.second.first);
        cudaFree(st->dterms);
        cudaFree(st->doct);
        cudaFree(st->didx);
        cudaFree(st->dbuf);
        cudaFree(st->dsum);
        cudaFree(st->dmax);
        delete st;
    }
}
}
#ifdef OCT_SYNTH
namespace octavian {
void synth_card_tables(const GSynthTab &t) { synth_set(t); }
}
#endif
