// core/gpu/leanscan.cuh (part of cudatables.cu): the scan of a world for the few places that can hold a patch of the
// wanted size (profiles with a `lean` line).
//
// At a large size the best place of a whole world lies on the patch in every second case, so there is no need for the N
// best of each world: one bound on the cost of a place holds for all worlds, no world's own bound has to be found, and
// what is under it is so little that every view can be evaluated exactly.
//   1. The lead views (values, and slopes if the profile says so, that repeat within `cells` cells; at most five
//      channels) are tabulated for many worlds a launch. A patch's place is a cell of stack A over a cell of stack B,
//      and both score well, one of them very well: each stack's best cells are listed, and good ones paired with very
//      good ones (the join, below).
//      Pairs whose cost over the lead views is at most cut1 and that meet in the world go on.
//   2. There every view, slope and curvature is evaluated from the lattice itself (closed blurs, no table, no rounding
//      to a cell): first at the pair's own place, up to `slack` over cut2, then a step to where the views, taken as
//      linear, cost least. The better of the two stays if its cost is at most cut2.
// The host thins what is left to the best one a bucket. The tables are the lead views' only: temperature, whose lowest
// octave repeats four times as far as the next one's, is mostly not among them where the cells are small.
// distinct octaves a stack; corners each way; terms of all views; coefficients of their shapes, by four; places a world
// whose surroundings are looked at (to begin with: a full list doubles, CudaLeanState::nearcap)
constexpr int LEAN_U = 12, LEAN_R = 6, LEAN_T = 40, LEAN_C = 512;
constexpr unsigned LEAN_NEAR = 16384;
// an octave (u: its place among the world's distinct ones) under a blur; f: lattice cells a quart in 1 / 2^56, stack
// A's and B's; per: k for a slope a scan cell; r: corners each way; ax, az: where its shapes along x and z begin among
// the coefficients
struct LeanTerm {
    uint64_t f[2];
    float k, per[2];
    int u, r, ax, az;
};
struct LeanViews {
    int n, late, nd, use[LEAN_U], t0[VMAX], t1[VMAX], ab[VMAX];
    float c[VMAX], iw[VMAX];
};
// (own, x0, z0: the pair's own place and its cost, for the log)
struct LeanSite {
    float cost, lead;
    int x, z, world;
    float own;
    int x0, z0;
};
struct LeanNear {
    float cost, lead;
    int x, z;
};
// a stack's cells by what they score, while the scores are learnt
struct LeanSide {
    float *score = nullptr;
    unsigned *hist = nullptr;
};
// The join: a patch's two cells are both good ones, one very good (real patches: the shares of their stacks' cells that
// score better multiply to 1e-5 at most in 97 of 100), so each stack's best cells are listed in tiers, each reaching
// LEAN_G times as deep as the one before, and tier i of one is paired with tier j of the other for i + j <= LEAN_K,
// every cell with every cell, from the shared memory. Whether the two meet anywhere in the world, and where, is looked
// up for the few that fit.
constexpr int LEAN_K = 4, LEAN_G = 4, LEAN_CAL = 32;
// a stack's cells: the other's mean and 1 / (2 (its variance + width^2)), the views' centres and scales, the tiers'
// least scores and first slots
struct LeanRank {
    int nt, abs1, off[LEAN_K + 2];
    float mu[5], iv[5], c[5], s[5], thr[LEAN_K + 1];
};
// cells x0.. of tier t of a stack (at most 256) with cells y0.. of the other's tier u (at most LEAN_Y)
struct LeanJob {
    int side, t, x0, u, y0;
};
constexpr int LEAN_Y = 2048;
// a stack's lists: values (scaled: the cost is the sum of their squares), cells, how many a world and tier
struct LeanCells {
    float4 *v = nullptr;
    float *v5 = nullptr;
    ushort2 *at = nullptr;
    unsigned *count = nullptr;
};
// The same lists without the wide tables: the views that repeat within half the table's cells first, from their small
// tables, then the wide ones only at cells that can still make a list, summed from the lattice (an octave's rows
// blurred along z are one sequence a y corner, read at the column's hash: core/gpu/cudaseq.cu). One cell in four gets
// to the first wide view, one in fifty to the next, one in eighty into a list; the wide tables were two thirds of the
// scan.
// octaves of the wide views, corners each way; cells and copies of cells waiting in the shared memory
constexpr int WOCT = 6, WTAPS = 12, WVIEWS = 3, WCELLS = 2048, WCOPIES = 1536;
// term; cells a corner, corners a cell; corners each way; repeats within half the cells
struct WideOct {
    int t, K, mult, T, r, twice;
    const float2 *shape;
};
struct LeanWide {
    int no, nw, nsmall, parts, half, small[5], view[WVIEWS], o0[WVIEWS], o1[WVIEWS];
    WideOct o[WOCT];
};
struct CudaLeanState {
    // (0: whole tables; 2: the lists are set up)
    LeanWide W[2];
    int wide = getenv("OCTAVIAN_LEANWIDE") ? atoi(getenv("OCTAVIAN_LEANWIDE")) : 1;
    CudaTables T;
    IdealParams P;
    LeanViews V;
    LeanSide side[2];
    Quick *Q = nullptr;
    int nA = 0, nB = 0, batch = 0, scheme = 0, bucket = 0, nu = 0, nt = 0, nc = 0, vn[2][VMAX];
    size_t vat[2][VMAX];
    double ra = 0, rb = 0, fa = 0;
    float unit[VMAX];
    float cut1 = 0, cut2 = 0, slack = 0;
    unsigned candcap = 0, nearcap = LEAN_NEAR, sitecap = 0, maxsites = 0;
    float *F = nullptr, *mom[2] = {nullptr, nullptr};
    uint64_t *A = nullptr, *B = nullptr;
    unsigned *nout = nullptr;
    CudaCand *cand = nullptr;
    LeanTerm *terms = nullptr;
    float4 *coefs = nullptr;
    LeanSite *sites = nullptr;
    LeanNear *near = nullptr;
    unsigned *nnear = nullptr, *next = nullptr;
    int2 *moves = nullptr;
    std::vector<LeanSite> host;
    // full: worlds with more pairs than their list takes, with more places near the cut; launches with more places;
    // grow: the pairs', the near places' list was full in the last launch
    double prof[7] = {0, 0, 0, 0, 0, 0, 0}, seen[4] = {0, 0, 0, 0};
    uint64_t worlds = 0, full[3] = {0, 0, 0};
    bool grow[2] = {false, false};
    int profile = 0;
    FILE *log = nullptr, *ranks = nullptr;
    std::map<std::pair<int, int>, uint64_t> bins;
    LeanRank R[2];
    LeanCells L[2];
    int few = 0; // (worlds a launch while the scores are learnt)
    LeanJob *jobs = nullptr;
    int njobs = 0, slots = 0, cal = 0, order[VMAX];
    int *first = nullptr, *copies = nullptr;
    std::vector<double> pmom[2], phist[2];
    double listed[2] = {0, 0}, over[LEAN_K + 1] = {}, mean[LEAN_K + 1] = {}, fullest[LEAN_K + 1] = {};
};
namespace {
// a cell of a stack: minus its cost over the lead views with what the other stack may add (its mean and spread:
// k_packa's), and a quarter of the costs into the world's histogram
template <int C>
__global__ void k_leanscore(const IdealParams P, const uint64_t *W, int n, const float *mom, float nb, float *score,
                            unsigned *hist) { // (16, world)
    __shared__ unsigned h[QBINS];
    const int X = threadIdx.x, s = blockIdx.y;
    for (int i = X; i < QBINS; i += 256) h[i] = 0;
    __syncthreads();
    W += size_t(s) * n * n;
    score += size_t(s) * n * n;
    hist += size_t(s) * QBINS;
    mom += 2 * VMAX * s;
    float ce[C], iv[C];
    bool ab[C];
#pragma unroll
    for (int ch = 0; ch < C; ch++) {
        const float mu = mom[2 * ch] / nb;
        iv[ch] = 0.5f / (fmaxf(mom[2 * ch + 1] / nb - mu * mu, 0.f) + P.w[ch] * P.w[ch]);
        ce[ch] = 1.5f - mu;
        ab[ch] = P.ab[ch];
    }
    for (int j = blockIdx.x; j < n; j += gridDim.x)
        for (int i = X; i < n; i += 256) {
            const uint64_t w = W[size_t(j) * n + i];
            float c = 0;
#pragma unroll
            for (int ch = 0; ch < C; ch++) {
                const float y = float(int((w >> (12 * ch)) & 4095)) * (3.f / 4095.f) - ce[ch],
                            d = P.c[ch] - (ab[ch] ? fabsf(y) : y);
                c += iv[ch] * d * d;
            }
            score[size_t(j) * n + i] = -c;
            if (((i + 3 * j) & 3) == 0) atomicAdd(&h[qbin(-c, IDEAL_RANGE)], 1u);
        }
    __syncthreads();
    for (int i = X; i < QBINS; i += 256)
        if (h[i]) atomicAdd(&hist[i], h[i]);
}
// a stack's best cells into its tiers' lists: (16, world). A warp takes 4 x 32 cells before it reserves room
template <int C> __global__ void k_leancells(const ViewTabs V, const LeanRank R, int n, LeanCells L) {
    constexpr int U = 4;
    const int X = threadIdx.x, s = blockIdx.y, slots = R.off[LEAN_K + 1], total = n / gridDim.x * n;
    const unsigned below = (1u << (X & 31)) - 1;
    L.v += size_t(s) * slots;
    if (C > 4) L.v5 += size_t(s) * slots;
    L.at += size_t(s) * slots;
    L.count += s * (LEAN_K + 1);
    for (int g = X; g < total; g += 256 * U) {
        float x[U][C];
        int tier[U];
        bool any = false;
#pragma unroll
        for (int u = 0; u < U; u++) {
            const int q = g + 256 * u, j = blockIdx.x + gridDim.x * (q / n), i = q & (n - 1);
            float c = 0;
#pragma unroll
            for (int ch = 0; ch < C; ch++) {
                const int m = V.n[ch];
                const float v = cell_at(V.t[ch], unsigned((s * m + (j & (m - 1))) * m + (i & (m - 1))), V.half);
                x[u][ch] = v;
                float y = R.mu[ch] + v;
                if (ch == 0 && R.abs1) y = fabsf(y);
                const float d = R.c[ch] - y;
                c -= R.iv[ch] * d * d;
            }
            int t = 0;
#pragma unroll
            for (int k = 0; k <= LEAN_K; k++) t += c < R.thr[k];
            tier[u] = t;
            any |= t <= LEAN_K;
        }
        if (!__any_sync(~0u, any)) continue;
#pragma unroll
        for (int k = 0; k <= LEAN_K; k++) {
            unsigned m[U];
            int all = 0;
#pragma unroll
            for (int u = 0; u < U; u++) {
                m[u] = __ballot_sync(~0u, tier[u] == k);
                all += __popc(m[u]);
            }
            if (!all) continue;
            unsigned at = 0;
            if ((X & 31) == 0) at = atomicAdd(&L.count[k], unsigned(all));
            at = __shfl_sync(~0u, at, 0);
#pragma unroll
            for (int u = 0; u < U; u++) {
                const unsigned slot = at + __popc(m[u] & below);
                at += __popc(m[u]);
                if (tier[u] != k || slot >= unsigned(R.off[k + 1] - R.off[k])) continue;
                const int q = g + 256 * u, to = R.off[k] + int(slot);
                float w[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int ch = 0; ch < C; ch++) w[ch] = x[u][ch] * R.s[ch];
                L.v[to] = {w[0], w[1], w[2], w[3]};
                if (C > 4) L.v5[to] = w[4];
                L.at[to] = {(unsigned short)(q & (n - 1)), (unsigned short)(blockIdx.x + gridDim.x * (q / n))};
            }
        }
    }
}
// a stack's best cells into its tiers' lists without the wide views' tables: (world, rows of one fraction of a lattice
// cell: a sequence serves one)
template <int C>
__global__ __launch_bounds__(256, 2) void k_leanwide(const LeanWide W, const ViewTabs V, const LeanRank R, const CudaTerm *terms,
                                                     int nterms, const GOct *oct, int side, LeanCells L) {
    __shared__ float2 seq[WOCT][2][256], U[WOCT][4][WTAPS], Z[WTAPS];
    __shared__ Corner G;
    __shared__ uint16_t col[WOCT][256], pos[WCELLS];
    __shared__ int cx[WOCT][4], cz[WOCT];
    __shared__ unsigned n1, n2, at2[WCOPIES];
    __shared__ float val2[WCOPIES];
    const int X = threadIdx.x, s = blockIdx.x, part = blockIdx.y, slots = R.off[LEAN_K + 1], H = W.half;
    const uint8_t *p = reinterpret_cast<const uint8_t *>(G.pw);
    const unsigned below = (1u << (X & 31)) - 1;
    const float lim = -R.thr[LEAN_K];
    L.v += size_t(s) * slots;
    if (C > 4) L.v5 += size_t(s) * slots;
    L.at += size_t(s) * slots;
    L.count += s * (LEAN_K + 1);
    for (int q = 0; q < W.no; q++) {
        const WideOct &O = W.o[q];
        const GOct &o = oct[(size_t(s) * nterms + O.t) * 2 + side];
        __syncthreads();
        corner_init(G, o, terms[O.t], X);
        if (X < O.K * O.T) {
            const int f = X / O.T, m = X % O.T;
            float x = float(f) / O.K + o.oxf;
            const int a = x >= 1.f;
            x -= a;
            U[q][f][m] = shape_at(O.shape, O.r, x - float(m - O.r + 1));
            if (!m) cx[q][f] = o.oxi - O.r + 1 + a;
        }
        if (X < O.T) {
            float z = float(part & (O.K - 1)) / O.K + o.ozf;
            const int a = z >= 1.f;
            z -= a;
            Z[X] = shape_at(O.shape + O.T * XPER + 1, O.r, z - float(X - O.r + 1));
            if (!X) cz[q] = o.ozi - O.r + 1 + a;
        }
        __syncthreads();
        {
            const int a = p[X] + o.iy;
            col[q][X] = uint16_t(p[a & 255] | p[(a + 1) & 255] << 8);
        }
        for (int e = 0; e < 2; e++) {
            float a = 0, b = 0;
            for (int m = 0; m < O.T; m++) {
                const float3 g = G.G[e * GRAD + (p[(X + m) & 255] & 15)];
                const float2 v = Z[m];
                a += v.x * g.x;
                b += v.x * g.y + v.y * g.z;
            }
            seq[q][e][X] = {a, b};
        }
    }
    if (X == 0) n1 = n2 = 0;
    __syncthreads();
    auto value = [&](int q, int i, int j) { // an octave at cell (i, j)
        const WideOct &O = W.o[q];
        const int f = i & (O.K - 1), c = i / unsigned(O.K) * O.mult + cx[q][f], r = j / unsigned(O.K) * O.mult + cz[q];
        float v = 0;
        for (int m = 0; m < O.T; m++) {
            const unsigned h = col[q][(c + m) & 255];
            const float2 a = seq[q][0][(r + (h & 255)) & 255], b = seq[q][1][(r + (h >> 8)) & 255], u = U[q][f][m];
            v = fmaf(u.y, a.x + b.x, fmaf(u.x, a.y + b.y, v));
        }
        return v;
    };
    auto cost = [&](int ch, float v) {
        float y = R.mu[ch] + v;
        if (ch == 0 && R.abs1) y = fabsf(y);
        const float d = R.c[ch] - y;
        return R.iv[ch] * d * d;
    };
    auto small = [&](int k, int i, int j) {
        const int ch = W.small[k], m = V.n[ch];
        return cell_at(V.t[ch], unsigned((s * m + (j & (m - 1))) * m + (i & (m - 1))), V.half);
    };
    // the views that are left at the copies waiting, and into the lists
    auto finish = [&](unsigned n) {
        for (unsigned b = 0; b < n; b += 256) {
            float x[C];
            int i = 0, j = 0, tier = LEAN_K + 1;
#pragma unroll
            for (int ch = 0; ch < C; ch++) x[ch] = 0;
            if (b + X < n) {
                const unsigned a = at2[b + X];
                i = a & 0xffff;
                j = a >> 16;
                float c = 0;
                const float first = val2[b + X];
                for (int k = 0; k < W.nsmall; k++) {
                    const float v = small(k, i, j);
                    const int ch = W.small[k];
                    c += cost(ch, v);
#pragma unroll
                    for (int h = 0; h < C; h++)
                        if (h == ch) x[h] = v;
                }
                for (int k = 0; k < W.nw; k++) {
                    const int ch = W.view[k];
                    float v = first;
                    if (k) {
                        v = 0;
                        for (int q = W.o0[k]; q < W.o1[k]; q++) v += value(q, i, j);
                    }
                    c += cost(ch, v);
#pragma unroll
                    for (int h = 0; h < C; h++)
                        if (h == ch) x[h] = v;
                }
                tier = 0;
#pragma unroll
                for (int k = 0; k <= LEAN_K; k++) tier += -c < R.thr[k];
            }
            if (!__any_sync(~0u, tier <= LEAN_K)) continue;
#pragma unroll
            for (int k = 0; k <= LEAN_K; k++) {
                const unsigned m = __ballot_sync(~0u, tier == k);
                if (!m) continue;
                unsigned at = 0;
                if ((X & 31) == 0) at = atomicAdd(&L.count[k], unsigned(__popc(m)));
                at = __shfl_sync(~0u, at, 0);
                const unsigned slot = at + __popc(m & below);
                if (tier != k || slot >= unsigned(R.off[k + 1] - R.off[k])) continue;
                const int to = R.off[k] + int(slot);
                float w[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int ch = 0; ch < C; ch++) w[ch] = x[ch] * R.s[ch];
                L.v[to] = {w[0], w[1], w[2], w[3]};
                if (C > 4) L.v5[to] = w[4];
                L.at[to] = {(unsigned short)i, (unsigned short)j};
            }
        }
    };
    const int to = H * H / W.parts;
    constexpr int STEP = 1024;
    auto row = [&](int c) { return c / unsigned(H) * W.parts + part; };
    for (int g = 0; g < to; g += STEP) {
        for (int c0 = g + X; c0 < g + STEP; c0 += 256) {
            const int i = c0 & (H - 1), j = row(c0);
            float c = 0;
            for (int k = 0; k < W.nsmall; k++) c += cost(W.small[k], small(k, i, j));
            if (c <= lim) pos[atomicAdd(&n1, 1u)] = uint16_t(c0);
        }
        __syncthreads();
        const unsigned n = n1;
        const bool last = g + STEP >= to;
        __syncthreads();
        if (n <= WCELLS - STEP && !last) continue;
        for (unsigned b = 0; b < n; b += 256) {
            if (b + X < n) { // the first wide view at the cell's four copies
                const int c0 = pos[b + X], i = c0 & (H - 1), j = row(c0);
                float c = 0;
                for (int k = 0; k < W.nsmall; k++) c += cost(W.small[k], small(k, i, j));
                float v = 0;
                int q = W.o0[0];
                for (; q < W.o1[0] && W.o[q].twice; q++) v += value(q, i, j);
                for (int h = 0; h < 4; h++) {
                    const int x = i + H * (h & 1), y = j + H * (h >> 1);
                    float u = v;
                    for (int o = q; o < W.o1[0]; o++) u += value(o, x, y);
                    if (c + cost(W.view[0], u) <= lim) {
                        const unsigned slot = atomicAdd(&n2, 1u);
                        at2[slot] = unsigned(x) | unsigned(y) << 16;
                        val2[slot] = u;
                    }
                }
            }
            __syncthreads();
            const unsigned m = n2;
            __syncthreads();
            if (m <= WCOPIES - 1024 && !(last && b + 256 >= n)) continue;
            finish(m);
            __syncthreads();
            if (X == 0) n2 = 0;
            __syncthreads();
        }
        if (last && !n) {
            const unsigned m = n2;
            finish(m);
        }
        __syncthreads();
        if (X == 0) n1 = 0;
        __syncthreads();
    }
}
// one job a block: (jobs, world). first: where the copies of a pair of columns (stack A's, stack B's; rows alike) begin
// in `copies`, the world's x at which they meet
template <int C>
__global__ void k_leanjoin(const LeanRank RA, const LeanCells LA, const LeanCells LB, const LeanJob *jobs, const int *first,
                           const int *copies, int nB, float cut, Quick *Q, CudaCand *out, unsigned ocap) {
    // (both stacks' lists are laid out alike)
    constexpr int T = LEAN_K + 1;
    const LeanJob J = jobs[blockIdx.x];
    const int X = threadIdx.x, s = blockIdx.y, B = J.side, slots = RA.off[T];
    const float4 *vx = (B ? LB.v : LA.v) + s * slots, *vy = (B ? LA.v : LB.v) + s * slots;
    const float *vx5 = (B ? LB.v5 : LA.v5) + s * slots, *vy5 = (B ? LA.v5 : LB.v5) + s * slots;
    const ushort2 *atx = (B ? LB.at : LA.at) + s * slots, *aty = (B ? LA.at : LB.at) + s * slots;
    const int bx = RA.off[J.t] + J.x0, by = RA.off[J.u] + J.y0,
              nx = min(min(int((B ? LB.count : LA.count)[s * T + J.t]), RA.off[J.t + 1] - RA.off[J.t]) - J.x0, 256),
              ny = min(min(int((B ? LA.count : LB.count)[s * T + J.u]), RA.off[J.u + 1] - RA.off[J.u]) - J.y0, LEAN_Y);
    if (nx <= 0 || ny <= 0) return;
    __shared__ float4 a[256];
    __shared__ float a5[C > 4 ? 256 : 1];
    a[X] = X < nx ? vx[bx + X] : float4{1e12f, 1e12f, 1e12f, 1e12f};
    if (C > 4) a5[X] = X < nx ? vx5[bx + X] : 1e12f;
    __syncthreads();
    float m[5]; // (what is wanted, off the other cell's values; |view|: off their sum)
#pragma unroll
    for (int ch = 0; ch < 5; ch++) m[ch] = ch < C ? RA.c[ch] * RA.s[ch] : 0.f;
    Q += s;
    out += size_t(s) * ocap;
    const bool abs1 = RA.abs1;
    const int most = (nx + 7) & ~7;
    for (int y = X; y < ny; y += 256) {
        const float4 b = vy[by + y];
        const float b5 = C > 4 ? vy5[by + y] - m[4] : 0.f, b0 = b.x - (abs1 ? 0.f : m[0]), b1 = b.y - m[1], b2 = b.z - m[2],
                    b3 = b.w - m[3];
#pragma unroll 8
        for (int i = 0; i < most; i++) {
            const float4 e = a[i];
            float d = e.x + b0;
            if (abs1) d = fabsf(d) - m[0];
            float v = d * d;
            if (C > 1) {
                d = e.y + b1;
                v = fmaf(d, d, v);
            }
            if (C > 2) {
                d = e.z + b2;
                v = fmaf(d, d, v);
            }
            if (C > 3) {
                d = e.w + b3;
                v = fmaf(d, d, v);
            }
            if (C > 4) {
                d = a5[i] + b5;
                v = fmaf(d, d, v);
            }
            if (v > cut) continue;
            const ushort2 p = atx[bx + i], q = aty[by + y], ca = B ? q : p, cb = B ? p : q;
            const int *fx = first + int(ca.x) * nB + cb.x, *fz = first + int(ca.y) * nB + cb.y;
            for (int kx = fx[0]; kx < fx[1]; kx++)
                for (int kz = fz[0]; kz < fz[1]; kz++) {
                    const unsigned slot = atomicAdd(&Q->ncand, 1u);
                    if (slot < ocap) out[slot] = {v, copies[kx], copies[kz]};
                }
        }
    }
}
// Places' costs over all views, from the lattice itself. A block takes LEAN_M places at a time view by view, and only
// those still within their bound go on to the next view (the warps stay full). A lattice coordinate is a 64-bit
// integer, 8 bits of cell and 56 of fraction; a corner's gradient is made once for both its y corners (k_corners).
struct LeanOcts {
    uint32_t p[LEAN_U * 2 * 64];
    float4 G[LEAN_U * 2];
    uint64_t ox[LEAN_U * 2], oz[LEAN_U * 2];
    int iy[LEAN_U * 2];
};
// (LEAN_W: worlds a launch at most; LEAN_BLOCKS: more than a card runs at once)
constexpr int LEAN_M = 512, LEAN_W = 256, LEAN_BLOCKS = 256;
// The blurred shapes are polynomials here, eight coefficients for each corner's two parts, high to low in t = -1 .. 1
// across a lattice cell. (From tables in the card's memory every thread waited for its own dozens of entries: ten times
// as long as all the rest.) d: the slope a lattice cell
template <bool STEEP> __device__ __forceinline__ float horner(const float4 &a, const float4 &b, float t, float &d) {
    float v = a.x, w = 0;
    const float c[7] = {a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int k = 0; k < 7; k++) {
        if (STEEP) w = fmaf(w, t, v);
        v = fmaf(v, t, c[k]);
    }
    d = 2.f * w;
    return v;
}
// an octave's value, with STEEP its slopes along x and z too (they read the same corners). (T: a constant, or the
// corners' weights would live in the card's memory)
// (a table of the 16 gradients in the shared memory would keep the threads waiting for each other.) Adds zx X to sx,
// and zx Y + zz Z to sy
__device__ __forceinline__ void add_gradient(int h, int c, int cy, float zx, float zz, float &sx, float &sy) {
    const float3 g = gradient(h, c, cy);
    sx = fmaf(zx, g.x, sx);
    sy = fmaf(zx, g.y, fmaf(zz, g.z, sy));
}
template <int T, bool STEEP>
__device__ __forceinline__ float3 lean_octave(const LeanOcts &O, int g, const float4 *kx, const float4 *kz, uint64_t px,
                                              uint64_t pz) {
    const uint8_t *p = reinterpret_cast<const uint8_t *>(O.p + g * 64);
    const int ix = int(px >> 56) - T / 2 + 1, iz = int(pz >> 56) - T / 2 + 1, iy = O.iy[g];
    const float4 G = O.G[g];
    const int c0 = __float_as_int(G.x), c1 = __float_as_int(G.y), y0 = __float_as_int(G.z), y1 = __float_as_int(G.w);
    const float tx = float(uint32_t(px >> 24)) * 4.656612873077393e-10f - 1.f,
                tz = float(uint32_t(pz >> 24)) * 4.656612873077393e-10f - 1.f;
    float2 Z[T], S[STEEP ? T : 1];
    float3 sum = {0.f, 0.f, 0.f};
#pragma unroll
    for (int c = 0; c < T; c++) {
        float d0, d1;
        const float4 *k = kz + 4 * c;
        Z[c].x = horner<STEEP>(k[0], k[1], tz, d0);
        Z[c].y = horner<STEEP>(k[2], k[3], tz, d1);
        if (STEEP) S[c] = {d0, d1};
    }
    for (int q = 0; q < T; q++) {
        float2 a, b;
        const float4 *k = kx + 4 * q;
        a.x = horner<STEEP>(k[0], k[1], tx, b.x);
        a.y = horner<STEEP>(k[2], k[3], tx, b.y);
        const int h = p[(ix + q) & 255] + iy, w0 = p[h & 255] + iz, w1 = p[(h + 1) & 255] + iz;
        float gx = 0, gy = 0, hx = 0, hy = 0;
        uint32_t b0 = 0, b1 = 0;
        const uint32_t *pw = O.p + g * 64;
        const int s0 = (w0 & 3) * 8, s1 = (w1 & 3) * 8;
        uint32_t n0 = pw[(w0 >> 2) & 63], n1 = pw[(w1 >> 2) & 63];
#pragma unroll
        for (int c = 0; c < T; c++) { // (the hashes four at a time)
            if (c % 4 == 0) {
                const uint32_t m0 = pw[((w0 >> 2) + c / 4 + 1) & 63], m1 = pw[((w1 >> 2) + c / 4 + 1) & 63];
                b0 = __funnelshift_r(n0, m0, s0);
                b1 = __funnelshift_r(n1, m1, s1);
                n0 = m0;
                n1 = m1;
            }
            const int h0 = (b0 >> (c % 4 * 8)) & 15, h1 = (b1 >> (c % 4 * 8)) & 15;
            add_gradient(h0, c0, y0, Z[c].x, Z[c].y, gx, gy);
            add_gradient(h1, c1, y1, Z[c].x, Z[c].y, gx, gy);
            if (STEEP) {
                add_gradient(h0, c0, y0, S[c].x, S[c].y, hx, hy);
                add_gradient(h1, c1, y1, S[c].x, S[c].y, hx, hy);
            }
        }
        sum.x += a.y * gx + a.x * gy;
        if (STEEP) {
            sum.y += b.y * gx + b.x * gy;
            sum.z += a.y * hx + a.x * hy;
        }
    }
    return sum;
}
template <bool STEEP>
__device__ __forceinline__ float3 lean_view(const LeanOcts &O, const float4 *K, const LeanTerm *t, const LeanTerm *end, int x,
                                            int z) { // (all threads are at the same view)
    float3 v = {0.f, 0.f, 0.f};
    for (; t < end; t++)
        for (int side = 0; side < 2; side++) {
            const int g = t->u * 2 + side;
            const uint64_t f = t->f[side], px = uint64_t(int64_t(x)) * f + O.ox[g], pz = uint64_t(int64_t(z)) * f + O.oz[g];
            float3 s = {0.f, 0.f, 0.f};
            switch (t->r) {
#define R(r)                                                                                                                     \
    case r: s = lean_octave<2 * r, STEEP>(O, g, K + t->ax, K + t->az, px, pz); break;
                R(1) R(2) R(3) R(4) R(5) R(6)
#undef R
            }
            v.x += t->k * s.x;
            if (STEEP) {
                v.y += t->per[side] * s.y;
                v.z += t->per[side] * s.z;
            }
        }
    return v;
}
// near null: the pairs at their own place, those up to `bound` into the world's second list. The views not known from
// the tables come first (`lead` counts for the others until they are reached). Else each of these with the slopes of
// its views: one step to where the sum of their squares is least (as if they were linear, and no further than LEAN_STEP
// cells), and the cost there; the better of the two into `sites` if it is at most `bound`. Worlds differ a hundredfold
// in their number of places: a block takes the next LEAN_M of whichever world has some left (STIFF: the cost of a step
// of one cell, squared; LATE: how far a pair's cost may be under its cells'; HOPE: how far under the linear forecast)
constexpr float LEAN_STEP = .8f, LEAN_STIFF = 1.f, LEAN_LATE = 2.f, LEAN_HOPE = 4.f;
template <bool STEP>
__global__ __launch_bounds__(256, 4) void k_leanexact(const LeanViews views, const LeanTerm *termv, const float4 *coefs,
                                                      int nterms, int ncoefs, const GOct *octs, int nu, int np,
                                                      const CudaCand *ins, const LeanNear *nears, const unsigned *count,
                                                      int every, unsigned cap, float bound, float cell, LeanNear *outs,
                                                      unsigned *nout, unsigned ocap, int2 *moves, LeanSite *sites,
                                                      unsigned *next) {
    constexpr int M = LEAN_M, D = 256;
    __shared__ LeanOcts O;
    __shared__ float cost[M];
    __shared__ unsigned short id[2][M];
    __shared__ bool better[M];
    __shared__ unsigned live, pre[LEAN_W + 1];
    __shared__ LeanViews V;
    __shared__ LeanTerm terms[LEAN_T];
    __shared__ float4 K[LEAN_C];
    const int X = threadIdx.x;
    for (int k = X; k < ncoefs; k += D) K[k] = coefs[k];
    if (X < nterms) terms[X] = termv[X];
    if (X == 0) V = views;
    const unsigned below = (1u << (X & 31)) - 1;
    for (int w = X; w < np; w += D) pre[w + 1] = (min(count[w * every], cap) + M - 1) / M;
    __syncthreads();
    if (X == 0) {
        pre[0] = 0;
        for (int w = 0; w < np; w++) pre[w + 1] += pre[w];
    }
    __syncthreads();
    const unsigned total = pre[np];
    for (int s = -1;;) {
        __syncthreads();
        if (X == 0) live = atomicAdd(next, 1u);
        __syncthreads();
        const unsigned mine = live;
        if (mine >= total) break;
        // (the last world that begins at or before it: one with none begins where the next does)
        int w = 0;
        for (int h = LEAN_W / 2; h > 0; h /= 2)
            if (w + h < np && pre[w + h] <= mine) w += h;
        if (w != s) {
            s = w;
            const GOct *oct = octs + size_t(s) * nu * 2;
            __syncthreads();
            for (int w = X; w < V.nd * 128; w += D)
                O.p[w] = reinterpret_cast<const uint32_t *>(oct[V.use[w >> 7] * 2 + (w >> 6 & 1)].p)[w & 63];
            if (X < V.nd * 2) {
                const GOct &o = oct[V.use[X >> 1] * 2 + (X & 1)];
                O.ox[X] = uint64_t(o.ox * 72057594037927936.);
                O.oz[X] = uint64_t(o.oz * 72057594037927936.);
                O.iy[X] = o.iy;
                O.G[X] = {1.f - o.vyf, o.vyf, (1.f - o.vyf) * o.fyf, o.vyf * (o.fyf - 1.f)};
            }
        }
        const LeanNear *near = nears + size_t(s) * cap;
        const CudaCand *in = ins + size_t(s) * cap;
        LeanNear *out = outs + size_t(s) * ocap;
        int2 *move = moves + size_t(s) * cap;
        const unsigned from = (mine - pre[s]) * M;
        const int L0 = int(min(min(count[s * every], cap) - from, unsigned(M)));
        int L = L0, cur = 0;
        if (X == 0) live = 0;
        __syncthreads();
        if (!STEP)
            for (int k = X; k < L; k += D) {
                id[0][k] = (unsigned short)k;
                cost[k] = 0;
            }
        else {
            for (int k = X; k < L; k += D) {
                const LeanNear p = near[from + k];
                float hxx = LEAN_STIFF, hxz = 0, hzz = LEAN_STIFF, gx = 0, gz = 0;
                for (int c = 0; c < V.n; c++) {
                    const float3 v = lean_view<true>(O, K, terms + V.t0[c], terms + V.t1[c], p.x, p.z);
                    const float d = (V.ab[c] ? fabsf(v.x) : v.x) - V.c[c], w = V.iw[c], s = V.ab[c] && v.x < 0 ? -1.f : 1.f;
                    gx += w * d * s * v.y;
                    gz += w * d * s * v.z;
                    hxx += w * v.y * v.y;
                    hxz += w * v.y * v.z;
                    hzz += w * v.z * v.z;
                }
                const float det = 1.f / (hxx * hzz - hxz * hxz);
                float dx = (hxz * gz - hzz * gx) * det, dz = (hxz * gx - hxx * gz) * det;
                const float far = fmaxf(fabsf(dx), fabsf(dz));
                if (far > LEAN_STEP) {
                    dx *= LEAN_STEP / far;
                    dz *= LEAN_STEP / far;
                }
                const float hope = p.cost + 2.f * (gx * dx + gz * dz) + hxx * dx * dx + 2.f * hxz * dx * dz + hzz * dz * dz;
                move[from + k] = {p.x + int(rintf(dx * cell)), p.z + int(rintf(dz * cell))};
                cost[k] = 0;
                better[k] = false;
                if (hope <= fminf(bound, p.cost) + LEAN_HOPE) id[0][atomicAdd(&live, 1u)] = (unsigned short)k;
            }
            __syncthreads();
            L = int(live);
        }
        for (int c = 0; c < V.n && L > 0; c++, cur ^= 1) {
            __syncthreads();
            if (X == 0) live = 0;
            __syncthreads();
            for (int r = X & ~31; r < L; r += D) { // (a warp at a time)
                const int k = r + (X & 31);
                int i = 0;
                float cs = 0;
                bool ok = k < L;
                if (ok) {
                    i = id[cur][k];
                    int x, z;
                    float most = bound;
                    if (STEP) {
                        x = move[from + i].x;
                        z = move[from + i].y;
                        most = fminf(bound, near[from + i].cost);
                    } else {
                        const CudaCand &p = in[from + i];
                        x = p.x;
                        z = p.z;
                        if (c < V.late) most += LEAN_LATE - p.score;
                    }
                    const float v = lean_view<false>(O, K, terms + V.t0[c], terms + V.t1[c], x, z).x,
                                d = (V.ab[c] ? fabsf(v) : v) - V.c[c];
                    cs = cost[i] + V.iw[c] * d * d;
                    ok = cs <= most;
                }
                const unsigned m = __ballot_sync(~0u, ok);
                if (!m) continue;
                unsigned at = 0;
                if ((X & 31) == 0) at = atomicAdd(&live, unsigned(__popc(m)));
                at = __shfl_sync(~0u, at, 0);
                if (ok) {
                    id[cur ^ 1][at + __popc(m & below)] = (unsigned short)i;
                    cost[i] = cs;
                }
            }
            __syncthreads();
            L = int(live);
        }
        for (int k = X; k < L; k += D) {
            const int i = id[cur][k];
            if (STEP) {
                const LeanNear &p = near[from + i];
                better[i] = true;
                const unsigned slot = atomicAdd(nout, 1u);
                if (slot < ocap) sites[slot] = {cost[i], p.lead, move[from + i].x, move[from + i].y, s, p.cost, p.x, p.z};
            } else {
                const CudaCand &p = in[from + i];
                const unsigned slot = atomicAdd(&nout[s], 1u);
                if (slot < ocap) out[slot] = {cost[i], p.score, p.x, p.z};
            }
        }
        if (STEP) {
            __syncthreads();
            for (int k = X; k < L0; k += D) {
                const LeanNear &p = near[from + k];
                if (better[k] || p.cost > bound) continue;
                const unsigned slot = atomicAdd(nout, 1u);
                if (slot < ocap) sites[slot] = {p.cost, p.lead, p.x, p.z, s, p.cost, p.x, p.z};
            }
        }
    }
}
}
// (the log, OCTAVIAN_LEANLOG: P places near the origin of worlds under 1000000, H the others by both costs, L all their
// pairs by the lead views' cost, N worlds)
// the two parts of a shape (sigma lattice cells, derived `order` times) at the 2 r corners around a point, by least
// squares with less room at the ends; the largest miss into `off`
static int coefs_of(double sigma, int order, int r, std::vector<float4> &out, double &off) {
    const BlurShape &B = blur_shape(sigma);
    const int m = 2 * r, at = int(out.size()), skip = (B.r - r) * XPER;
    constexpr int N = 8;
    for (int k = 0; k < m; k++)
        for (int part = 0; part < 2; part++) {
            const auto &y = part ? B.second(order) : B.first(order);
            double A[N][N + 1] = {};
            auto value = [&](int i) { return double(y[size_t(skip + i + (m - 1 - k) * XPER)]); };
            for (int i = 0; i <= XPER; i++) {
                const double t = 2. * i / XPER - 1, w = 1 / std::sqrt(1.01 - t * t);
                double q[N];
                q[N - 1] = 1;
                for (int a = N - 2; a >= 0; a--) q[a] = q[a + 1] * t;
                for (int a = 0; a < N; a++) {
                    for (int b = 0; b < N; b++) A[a][b] += w * q[a] * q[b];
                    A[a][N] += w * q[a] * value(i);
                }
            }
            for (int a = 0; a < N; a++) {
                int best = a;
                for (int b = a; b < N; b++)
                    if (std::fabs(A[b][a]) > std::fabs(A[best][a])) best = b;
                std::swap(A[a], A[best]);
                for (int b = 0; b < N; b++)
                    if (b != a) {
                        const double f = A[b][a] / A[a][a];
                        for (int c = a; c <= N; c++) A[b][c] -= f * A[a][c];
                    }
            }
            float c[N];
            for (int a = 0; a < N; a++) c[a] = float(A[a][N] / A[a][a]);
            for (int i = 0; i <= XPER; i++) {
                const double t = 2. * i / XPER - 1;
                double v = 0;
                for (int a = 0; a < N; a++) v = v * t + c[a];
                off = std::max(off, std::fabs(v - value(i)));
            }
            out.push_back({c[0], c[1], c[2], c[3]});
            out.push_back({c[4], c[5], c[6], c[7]});
        }
    return at;
}
// the wide views' octaves of one stack for k_leanwide, the view that rules out most first; false: a shape it does not
// take (then the tables stay)
static bool wide_of(CudaLeanState &S, int side, LeanWide &W) {
    memset(&W, 0, sizeof W);
    const LeanRank &R = S.R[side];
    const int n = side ? S.nB : S.nA;
    W.half = n / 2;
    W.parts = 2;
    if (W.half < 128 || W.half > 512) return false;
    std::vector<int> wide;
    for (int c = 0; c < S.P.nch; c++)
        if (S.vn[side][S.order[c]] == n) wide.push_back(c);
        else W.small[W.nsmall++] = c;
    if (!W.nsmall || wide.empty() || wide.size() > size_t(WVIEWS)) return false;
    std::stable_sort(wide.begin(), wide.end(),
                     [&](int a, int b) { return R.iv[a] * R.c[a] * R.c[a] > R.iv[b] * R.c[b] * R.c[b]; });
    for (int c : wide) {
        const int o = S.order[c];
        std::vector<Group> gs;
        W.view[W.nw] = c;
        W.o0[W.nw] = W.no;
        if (!groups_of(S.T.st, S.P.c0[o], S.P.c1[o], n, double(side ? S.rb : S.ra), gs)) return false;
        for (const auto &g : gs)
            for (int t = g.t0; t < g.t1; t++) {
                if (!g.shape || 2 * g.r > WTAPS || g.K > 4 || W.no == WOCT) return false;
                W.o[W.no++] = {t, g.K, g.mult, 2 * g.r, g.r, g.n <= W.half, g.shape};
                W.parts = std::max(W.parts, g.K);
            }
        W.o1[W.nw++] = W.no;
    }
    return true;
}
bool CudaLean::init(const std::vector<CudaTerm> &terms, const std::vector<CudaIdealChannel> &ch, int lead, int64_t ra, int64_t rb,
                    int64_t radius, double fa, double cut1, double cut2, double slack, int bucket, int max_sites, int scheme,
                    double meet) {
    st = new CudaLeanState;
    CudaLeanState &S = *st;
    if (lead < 1 || lead > 5 || ch.size() > size_t(VTAB)) {
        fprintf(stderr, "lean scan: 1 to 5 lead views, %d views at most\n", VTAB);
        return false;
    }
    S.ra = double(ra);
    S.rb = double(rb);
    S.fa = fa;
    S.cut1 = float(cut1);
    S.cut2 = float(cut2);
    S.slack = float(slack);
    S.bucket = bucket;
    S.scheme = scheme;
    S.maxsites = unsigned(max_sites);
    // the octaves: the lead views' own terms first (their tables are made from them), then what the others need besides
    std::vector<CudaTerm> own;
    std::vector<int> use;
    std::map<std::array<uint64_t, 4>, int> at;
    auto place = [&](const CudaTerm &t, bool add) {
        const std::array<uint64_t, 4> k{t.na, t.nb, t.slo, t.shi};
        const bool had = at.count(k);
        if (add || !had) own.push_back(t);
        if (!had) {
            at[k] = int(use.size());
            use.push_back(int(own.size()) - 1);
        }
        return at[k];
    };
    S.P.nch = lead;
    double low = 1;
    for (int c = 0; c < lead; c++) {
        S.P.c0[c] = int(own.size());
        double v = 0;
        for (int t = ch[c].c0; t < ch[c].c1; t++) {
            place(terms[t], true);
            low = std::min(low, terms[t].frequency);
            if (terms[t].slope) {
                const double k = terms[t].coef * terms[t].weight;
                v += k * k * blur_variance(blur_shape(terms[t].blur * terms[t].frequency), terms[t].slope);
            }
        }
        // (unit: slopes, for the packed cells: five standard deviations)
        const float u = S.unit[c] = v > 0 ? float(1.5 / (5 * std::sqrt(v))) : 1.f;
        S.P.c1[c] = int(own.size());
        S.P.c[c] = float(ch[c].centre) * u;
        S.P.w[c] = float(ch[c].width) * u;
        S.P.ab[c] = ch[c].abs;
    }
    std::vector<LeanTerm> lt;
    std::vector<float4> co;
    std::map<std::pair<double, int>, int> had;
    double off[3] = {};
    S.V.n = int(ch.size());
    // the exact cost adds up what is not known yet first (temperature), then the lead views, then the others, and stops
    // once it is over the bound
    for (const auto &t : terms)
        if (t.slope == VIEW_ENERGY) {
            fprintf(stderr, "lean scan: no views of energy\n");
            return false;
        }
    // (all that the tables do not know goes first, the most telling for its work before the others: a slope's cost over
    // the world is many nats, and with it nine pairs in ten are done with)
    // (an octave under several blurs: as if they rose and fell together)
    S.V.late = int(ch.size()) - lead;
    std::vector<int> ord;
    std::vector<double> merit;
    for (const auto &q : ch) {
        std::map<std::array<uint64_t, 4>, double> sd;
        double v = q.centre * q.centre, work = 0;
        for (int t = q.c0; t < q.c1; t++) {
            const double sigma = terms[t].blur * terms[t].frequency,
                         r = std::min(blur_shape(sigma).r, BlurShape::reach(sigma, false));
            sd[{terms[t].na, terms[t].nb, terms[t].slo, terms[t].shi}] +=
                terms[t].coef * terms[t].weight * std::sqrt(blur_variance(blur_shape(sigma), terms[t].slope));
            work += 4 * r * r;
        }
        for (const auto &o : sd) v += o.second * o.second;
        merit.push_back(std::min(20., v / (2 * q.width * q.width)) / work);
    }
    for (int c = lead; c < int(ch.size()); c++) ord.push_back(c);
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return merit[a] > merit[b]; });
    for (int c = 0; c < lead; c++) ord.push_back(c);
    for (size_t k = 0; k < ch.size(); k++) {
        const auto &q = ch[ord[k]];
        const size_t c = k;
        S.V.t0[c] = int(lt.size());
        S.V.c[c] = float(q.centre);
        S.V.iw[c] = float(.5 / (q.width * q.width));
        S.V.ab[c] = q.abs;
        for (int t = q.c0; t < q.c1; t++) {
            const double sigma = terms[t].blur * terms[t].frequency;
            LeanTerm L{{uint64_t(std::llround(std::ldexp(terms[t].frequency, 56))),
                        uint64_t(std::llround(std::ldexp(terms[t].frequency, 56) / 331 * 337))},
                       float(terms[t].coef * terms[t].weight),
                       {},
                       place(terms[t], false),
                       std::min(blur_shape(sigma).r, BlurShape::reach(sigma, false)),
                       0,
                       0};
            if (L.r > LEAN_R) {
                fprintf(stderr, "lean scan: a view's blur is too wide for its octave\n");
                return false;
            }
            for (int side = 0; side < 2; side++)
                L.per[side] =
                    float(terms[t].coef * terms[t].weight * terms[t].frequency * (side ? 337. / 331. : 1.) * double(ra));
            for (int axis = 0; axis < 2; axis++) {
                const int o = slope_order(terms[t].slope, axis);
                if (!had.count({sigma, o})) had[{sigma, o}] = coefs_of(sigma, o, L.r, co, off[o]);
                (axis ? L.az : L.ax) = had[{sigma, o}];
            }
            lt.push_back(L);
        }
        S.V.t1[c] = int(lt.size());
    }
    S.nt = int(lt.size());
    S.nc = int(co.size());
    if (S.nt > LEAN_T || S.nc > LEAN_C) {
        fprintf(stderr, "lean scan: %d terms and %d coefficients, %d and %d at most\n", S.nt, S.nc, LEAN_T, LEAN_C);
        return false;
    }
    if (getenv("OCTAVIAN_SCAN_PROFILE")) {
        fprintf(stderr, "lean scan: the views in the order");
        for (int c : ord) fprintf(stderr, " %d%s", c + 1, c < lead ? " (lead)" : "");
        fprintf(stderr, "\n");
    }
    if (getenv("OCTAVIAN_SCAN_PROFILE"))
        fprintf(stderr, "lean scan: %d terms, %d coefficients, off by at most %.2g (values), %.2g (slopes), %.2g (curvatures)\n",
                S.nt, S.nc, off[0], off[1], off[2]);
    S.nu = int(own.size());
    S.V.nd = int(use.size());
    if (S.V.nd > LEAN_U) {
        fprintf(stderr, "lean scan: %d octaves, %d at most\n", S.V.nd, LEAN_U);
        return false;
    }
    std::copy(use.begin(), use.end(), S.V.use);
    const int64_t period = std::llround(256 / low);
    if (period % ra || period % rb) return false;
    S.nA = int(period / ra);
    S.nB = int(period / rb);
    if (S.nA > 2048 || S.nB > 2048 || (S.nB & (S.nB - 1)) || (S.nA & (S.nA - 1))) {
        fprintf(stderr, "lean scan: tables of %d and %d a side (2048 at most)\n", S.nA, S.nB);
        return false;
    }
    // (a table kernel takes a block or two a world: 32 worlds do not fill a card)
    {
        const char *e = getenv("OCTAVIAN_LEANBATCH");
        S.batch = e ? atoi(e)
                    : int(std::min<int64_t>(128, (int64_t(128) << 18) / (int64_t(std::max(S.nA, S.nB)) * std::max(S.nA, S.nB))));
        S.batch = std::min(LEAN_W, std::max(1, S.batch));
    }
    size_t room = 0;
    for (int side = 0; side < 2; side++) {
        size_t a = 0;
        for (int c = 0; c < lead; c++) {
            double f = 1;
            for (int t = S.P.c0[c]; t < S.P.c1[c]; t++) f = std::min(f, own[t].frequency);
            S.vn[side][c] = int(std::lround(256 / f / double(side ? rb : ra)));
            S.vat[side][c] = a;
            a += size_t(S.batch) * S.vn[side][c] * S.vn[side][c];
        }
        room = std::max(room, a);
    }
    bool quick = true;
    {
        CudaTablesState probe;
        probe.terms = own;
        bool all = true;
        for (int side = 0; side < 2; side++)
            for (int c = 0; c < lead; c++) {
                std::vector<Group> gs;
                all &= groups_of(&probe, S.P.c0[c], S.P.c1[c], S.vn[side][c], double(side ? rb : ra), gs);
                for (const auto &g : gs) quick &= g.corners != nullptr;
            }
        for (auto &kv : probe.shapes) cudaFree(kv.second.first);
        if (!all) {
            fprintf(stderr, "lean scan: a lead view needs a table finer or coarser than the scan's cells\n");
            return false;
        }
    }
    S.few = std::min(S.batch, LEAN_CAL);
    const size_t few = size_t(S.few);
    bool up = true;
    // both stacks' cells by tier, the pairs of tiers cut into jobs, and where a column of one stack meets one of the other
    {
        const double f0 = fa / LEAN_G;
        int n = 0;
        for (int c = 0; c < lead; c++)
            if (S.P.ab[c]) { S.order[n++] = c; }
        if (n > 1) {
            fprintf(stderr, "lean scan: one |view| at most among the lead views\n");
            return false;
        }
        for (int c = 0; c < lead; c++)
            if (!S.P.ab[c]) S.order[n++] = c;
        for (int side = 0; side < 2; side++) {
            LeanRank &R = S.R[side];
            memset(&R, 0, sizeof R);
            R.nt = LEAN_K + 1;
            for (int c = 0; c < lead; c++) {
                const int o = S.order[c];
                R.c[c] = S.P.c[o] / S.unit[o];
                R.s[c] = std::sqrt(.5f) * S.unit[o] / S.P.w[o];
                if (S.P.ab[o]) R.abs1 = 1;
            }
            S.pmom[side].assign(2 * VMAX, 0);
            S.phist[side].assign(QBINS, 0);
        }
        const double most = double(std::max(S.nA, S.nB)) * std::max(S.nA, S.nB);
        double had = 0, f = f0;
        int at = 0;
        for (int t = 0; t <= LEAN_K; t++, f *= LEAN_G) {
            const double w = std::min(f, .9) - had;
            had = std::min(f, .9);
            S.R[0].off[t] = S.R[1].off[t] = at;
            at += (int(w * most * (t < LEAN_K ? 4 : 2)) + 511) & ~255;
        }
        S.R[0].off[LEAN_K + 1] = S.R[1].off[LEAN_K + 1] = S.slots = at;
        std::vector<LeanJob> jobs;
        for (int side = 0; side < 2; side++)
            for (int i = 0; i <= LEAN_K; i++)
                for (int j = i + side; i + j <= LEAN_K; j++)
                    for (int x = 0; x < S.R[0].off[i + 1] - S.R[0].off[i]; x += 256)
                        for (int y = 0; y < S.R[0].off[j + 1] - S.R[0].off[j]; y += LEAN_Y) jobs.push_back({side, i, x, j, y});
        S.njobs = int(jobs.size());
        const double pA = double(period), rA = double(ra), rB = double(rb) * 331. / 337.;
        std::vector<std::vector<int>> met(size_t(S.nA) * S.nB);
        // (cells whose centres are up to `reach` of a cell apart along each axis meet, halfway: at half a cell every
        // place has one pair, at a whole one four)
        const double reach = meet * std::max(rA, rB);
        for (int c = 0; c < S.nA; c++)
            for (int64_t k = int64_t(std::ceil((-double(radius) - c * rA) / pA)); c * rA + double(k) * pA <= double(radius);
                 k++) {
                const double x = c * rA + double(k) * pA;
                for (int64_t m = int64_t(std::ceil((x - reach) / rB)); double(m) * rB <= x + reach; m++)
                    met[size_t(c) * S.nB + size_t(((m % S.nB) + S.nB) % S.nB)].push_back(
                        int(std::lround((x + double(m) * rB) / 2)));
            }
        std::vector<int> first{0}, copies;
        for (const auto &v : met) {
            copies.insert(copies.end(), v.begin(), v.end());
            first.push_back(int(copies.size()));
        }
        up = put(S.jobs, jobs) && put(S.first, first) && put(S.copies, copies) && give(S.Q, size_t(S.batch));
        for (auto &L : S.L) {
            const size_t m = size_t(S.batch) * S.slots;
            up = up && give(L.v, m) && give(L.at, m) && give(L.count, size_t(S.batch) * (LEAN_K + 1)) &&
                 (lead < 5 || give(L.v5, m));
        }
        for (int side = 0; side < 2; side++) {
            const size_t n1 = side ? S.nB : S.nA;
            up = up && give(S.side[side].score, few * n1 * n1) && give(S.side[side].hist, few * QBINS) &&
                 cudaMemset(S.side[side].hist, 0, few * QBINS * sizeof(unsigned)) == cudaSuccess;
        }
    }
    if (!up) return false;
    S.candcap = unsigned(std::min<size_t>(size_t(1) << 17, (size_t(1) << 23) / S.batch));
    S.sitecap = 1u << 20;
    S.host.resize(S.sitecap);
    const size_t a2 = size_t(S.nA) * S.nA, b2 = size_t(S.nB) * S.nB, k = size_t(S.batch);
    S.profile = getenv("OCTAVIAN_SCAN_PROFILE") ? std::max(1, atoi(getenv("OCTAVIAN_SCAN_PROFILE"))) : 0;
    if (const char *e = getenv("OCTAVIAN_LEANLOG")) S.log = fopen(e, "a");
    if (const char *e = getenv("OCTAVIAN_LEANRANK")) S.ranks = fopen(e, "a");
    const bool made = S.T.init(own, 0, period, ra, rb, 1, S.batch, scheme, false, quick ? (S.batch + 3) / 4 : S.batch);
    if (made) S.T.st->half = quick;
    return made && give(S.F, room) && give(S.A, few * a2) && give(S.B, few * b2) && give(S.mom[0], 2 * VMAX * k) &&
           give(S.mom[1], 2 * VMAX * k) && give(S.nout, 1) && give(S.cand, k * S.candcap) && put(S.terms, lt) &&
           put(S.coefs, co) && give(S.sites, S.sitecap) && give(S.near, k * LEAN_NEAR) && give(S.nnear, k) && give(S.next, 2) &&
           give(S.moves, k * LEAN_NEAR);
}
void CudaLean::run(const std::vector<uint64_t> &indices, std::vector<std::vector<CudaSite>> &out) {
    CudaLeanState &S = *st;
    CudaTablesState &T = *S.T.st;
    out.assign(indices.size(), {});
    const int C = S.P.nch;
    auto t = std::chrono::steady_clock::now();
    auto tick = [&](int ph) {
        if (!S.profile) return;
        cudaDeviceSynchronize();
        const auto u = std::chrono::steady_clock::now();
        if (ph >= 0) S.prof[ph] += std::chrono::duration<double>(u - t).count();
        t = u;
    };
    for (size_t from = 0; from < indices.size(); from += S.batch) {
        // twice the room for a full list of the last launch, if the card has it to spare (other buffers grow later)
        auto twice = [&](auto *&a, size_t n) {
            std::remove_reference_t<decltype(a)> b = nullptr;
            if (CudaTables::free_memory() < n * 2 * sizeof(*a) + (size_t(3) << 29) ||
                cudaMalloc(&b, n * 2 * sizeof(*a)) != cudaSuccess)
                return false;
            cudaFree(a);
            a = b;
            return true;
        };
        const size_t each = size_t(S.batch);
        if (S.grow[0] && S.candcap < (1u << 21) && twice(S.cand, each * S.candcap)) S.candcap *= 2;
        // (near alone doubled: too much room, no harm)
        if (S.grow[1] && S.nearcap < S.candcap && twice(S.near, each * S.nearcap) && twice(S.moves, each * S.nearcap))
            S.nearcap *= 2;
        S.grow[0] = S.grow[1] = false;
        const int np = int(std::min<size_t>(S.batch, indices.size() - from));
        cudaMemcpy(T.didx, indices.data() + from, size_t(np) * 8, cudaMemcpyHostToDevice);
        card_on(CARD_SCAN);
        tick(-1);
        for (float *m : S.mom) cudaMemsetAsync(m, 0, 2 * VMAX * sizeof(float) * np);
        cudaMemsetAsync(S.nout, 0, sizeof(unsigned));
        float *own = T.dsum;
        k_octaves<<<blocks(size_t(np) * S.nu * 2, 128), 128>>>(T.didx, np, T.dterms, S.nu, S.scheme, T.doct);
        tick(0);
        const auto pb = packb_of(C, std::make_integer_sequence<int, VTAB>());
        auto tables = [&](int side, ViewTabs &V, const int *order, int np, bool small = false) {
            V.half = T.half;
            for (int c = 0; c < C; c++) {
                const int o = order ? order[c] : c;
                if (small && S.vn[side][o] == (side ? S.nB : S.nA)) {
                    V.t[c] = nullptr;
                    V.n[c] = 1;
                    V.unit[c] = 1;
                    continue;
                }
                V.t[c] = T.dsum = S.F + S.vat[side][o];
                V.n[c] = S.vn[side][o];
                V.unit[c] = S.unit[o];
                build(&T, np, S.P.c0[o], S.P.c1[o], side, V.n[c], side ? S.rb : S.ra);
            }
            T.dsum = own;
        };
#define LF(F, N) (C <= 1 ? F<N 1> : C == 2 ? F<N 2> : C == 3 ? F<N 3> : C == 4 ? F<N 4> : F<N 5>)
        // the first worlds: how the other stack's values spread, and what a cell among a stack's best scores
        if (S.cal < 4 || S.ranks) {
            const int nc = std::min(np, S.few);
            for (int side = 1; side >= 0; side--) {
                ViewTabs V;
                tables(side, V, nullptr, nc);
                pb<<<dim3(16, nc), 256>>>(V, side ? S.nB : S.nA, side ? S.B : S.A, S.mom[side]);
            }
            std::vector<float> m(2 * VMAX * nc);
            std::vector<unsigned> h(size_t(QBINS) * nc);
            for (int side = 0; side < 2; side++) {
                const int n = side ? S.nB : S.nA, o = side ? S.nA : S.nB;
                const auto rank = LF(k_leanscore, );
                rank<<<dim3(16, nc), 256>>>(S.P, side ? S.B : S.A, n, S.mom[1 - side], float(o) * float(o), S.side[side].score,
                                            S.side[side].hist);
            }
            for (int side = 0; side < 2 && S.cal < 4; side++) {
                LeanRank &R = S.R[side];
                const double o = side ? S.nA : S.nB;
                cudaMemcpy(m.data(), S.mom[1 - side], m.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(h.data(), S.side[side].hist, h.size() * 4, cudaMemcpyDeviceToHost);
                auto &pm = S.pmom[side], &ph = S.phist[side];
                for (int k = 0; k < nc; k++) {
                    for (int c = 0; c < C; c++) {
                        const double mu = m[k * 2 * VMAX + 2 * c] / (o * o), sq = m[k * 2 * VMAX + 2 * c + 1] / (o * o);
                        pm[2 * c] += mu;
                        pm[2 * c + 1] += sq - mu * mu;
                    }
                    for (int b = 0; b < QBINS; b++) ph[b] += h[size_t(k) * QBINS + b];
                }
                double all = 0, over = 0, f = S.fa / LEAN_G;
                for (double v : ph) all += v;
                S.listed[side] += double(nc);
                for (int c = 0; c < C; c++) {
                    const int q = S.order[c];
                    const double u = S.unit[q];
                    R.mu[c] = float(pm[2 * q] / S.listed[side] / u);
                    R.iv[c] = float(.5 * u * u / (pm[2 * q + 1] / S.listed[side] + double(S.P.w[q]) * S.P.w[q]));
                }
                int b = QBINS - 1;
                for (int t = 0; t <= LEAN_K; t++, f *= LEAN_G) {
                    for (; b > 0 && over + ph[b] < std::min(f, .9) * all; b--) over += ph[b];
                    R.thr[t] = float(b) * (2.f * IDEAL_RANGE / QBINS) - IDEAL_RANGE;
                }
            }
            for (auto &L : S.side) cudaMemsetAsync(L.hist, 0, size_t(nc) * QBINS * sizeof(unsigned));
            S.cal++;
        }
        cudaMemsetAsync(S.Q, 0, sizeof(Quick) * np);
        tick(6);
        if (S.wide == 1 && S.cal >= 4 && !S.ranks) S.wide = wide_of(S, 0, S.W[0]) && wide_of(S, 1, S.W[1]) ? 2 : 0;
        for (int side = 0; side < 2; side++) {
            const int n = side ? S.nB : S.nA;
            ViewTabs V;
            tables(side, V, S.order, np, S.wide == 2);
            tick(1);
            cudaMemsetAsync(S.L[side].count, 0, sizeof(unsigned) * np * (LEAN_K + 1));
            if (S.wide == 2) {
                const auto cells = LF(k_leanwide, );
                cells<<<dim3(np, S.W[side].parts), 256>>>(S.W[side], V, S.R[side], T.dterms, S.nu, T.doct, side, S.L[side]);
            } else {
                const auto cells = LF(k_leancells, );
                cells<<<dim3(16, np), 256>>>(V, S.R[side], n, S.L[side]);
            }
            tick(3);
        }
        const auto join = LF(k_leanjoin, );
        join<<<dim3(S.njobs, np), 256>>>(S.R[0], S.L[0], S.L[1], S.jobs, S.first, S.copies, S.nB, S.cut1, S.Q, S.cand, S.candcap);
        tick(4);
#undef LF
        cudaMemsetAsync(S.nnear, 0, sizeof(unsigned) * np);
        cudaMemsetAsync(S.next, 0, 2 * sizeof(unsigned));
        k_leanexact<false><<<LEAN_BLOCKS, 256>>>(S.V, S.terms, S.coefs, S.nt, S.nc, T.doct, S.nu, np, S.cand, nullptr,
                                                 &S.Q->ncand, int(sizeof(Quick) / sizeof(unsigned)), S.candcap, S.cut2 + S.slack,
                                                 0.f, S.near, S.nnear, S.nearcap, nullptr, nullptr, S.next);
        tick(5);
        k_leanexact<true><<<LEAN_BLOCKS, 256>>>(S.V, S.terms, S.coefs, S.nt, S.nc, T.doct, S.nu, np, nullptr, S.near, S.nnear, 1,
                                                S.nearcap, S.cut2, float(S.ra), nullptr, S.nout, S.sitecap, S.moves, S.sites,
                                                S.next + 1);
        tick(6);
        unsigned n = 0;
        card_off();
        cudaMemcpy(&n, S.nout, sizeof n, cudaMemcpyDeviceToHost);
        S.seen[1] += n;
        if (n > S.sitecap) {
            S.full[2]++;
            n = S.sitecap;
        }
        if (n) cudaMemcpy(S.host.data(), S.sites, n * sizeof(LeanSite), cudaMemcpyDeviceToHost);
        S.worlds += np;
        // (always counted: what does not fit is left out, and the log is the only place that says so)
        {
            std::vector<Quick> h(np);
            cudaMemcpy(h.data(), S.Q, np * sizeof(Quick), cudaMemcpyDeviceToHost);
            std::vector<unsigned> m(np);
            cudaMemcpy(m.data(), S.nnear, np * sizeof(unsigned), cudaMemcpyDeviceToHost);
            for (unsigned q : m) {
                S.seen[3] += q;
                if (q > S.nearcap) {
                    S.full[1]++;
                    S.grow[1] = true;
                }
            }
            for (const Quick &q : h) {
                S.seen[0] += q.ncand;
                if (q.ncand > S.candcap) {
                    S.full[0]++;
                    S.grow[0] = true;
                }
            }
        }
        if (S.profile || S.log) {
            if (S.profile)
                for (int side = 0; side < 2; side++) {
                    std::vector<unsigned> c(size_t(np) * (LEAN_K + 1));
                    cudaMemcpy(c.data(), S.L[side].count, c.size() * 4, cudaMemcpyDeviceToHost);
                    for (size_t i = 0; i < c.size(); i++) {
                        const int t = int(i % (LEAN_K + 1));
                        const double got = double(c[i]) / double(S.R[0].off[t + 1] - S.R[0].off[t]);
                        S.over[t] += got > 1;
                        S.mean[t] += got;
                        S.fullest[t] = std::max(S.fullest[t], got);
                    }
                }
            std::vector<Quick> h(np);
            cudaMemcpy(h.data(), S.Q, np * sizeof(Quick), cudaMemcpyDeviceToHost);
            if (S.log) {
                std::vector<CudaCand> c;
                for (int k = 0; k < np; k++)
                    if (indices[from + k] >= 1000000) {
                        c.resize(std::min(h[k].ncand, S.candcap));
                        if (!c.empty())
                            cudaMemcpy(c.data(), S.cand + size_t(k) * S.candcap, c.size() * sizeof(CudaCand),
                                       cudaMemcpyDeviceToHost);
                        for (const auto &q : c) S.bins[{int(q.score), -1}]++;
                    }
            }
        }
        if (S.log)
            for (unsigned i = 0; i < n; i++) {
                const LeanSite &p = S.host[i];
                const uint64_t w = indices[from + p.world];
                if (w < 1000000) {
                    if (std::abs(p.x) < 4000 && std::abs(p.z) < 4000)
                        fprintf(S.log, "P,%llu,%.3f,%.3f,%d,%d\n", (unsigned long long)w, p.lead, p.cost, p.x, p.z);
                } else S.bins[{int(p.lead), int(p.cost)}]++;
            }
        // each place's two cells: how far apart their centres are, and the share of their stack's cells that score better
        if (S.ranks)
            for (int k = 0; k < std::min(np, S.few); k++) {
                std::vector<float> sc[2];
                std::vector<double> cum[2];
                for (unsigned i = 0; i < n; i++) {
                    const LeanSite &p = S.host[i];
                    if (p.world != k) continue;
                    double q[2], off[2] = {9, 9};
                    const double r[2] = {S.ra, S.rb * 331. / 337.};
                    int64_t at[2][2] = {};
                    for (int a = 0; a < 2; a++) {
                        const int m = a ? p.z0 : p.x0;
                        for (int64_t c = std::llround(m / r[0]) - 1; c <= std::llround(m / r[0]) + 1; c++) {
                            const double xb = 2. * m - double(c) * r[0];
                            const int64_t d = std::llround(xb / r[1]);
                            if (std::fabs(xb - double(d) * r[1]) <= 1.5 &&
                                std::fabs(xb - double(c) * r[0]) < std::fabs(off[a]) * std::max(r[0], r[1])) {
                                off[a] = (xb - double(c) * r[0]) / std::max(r[0], r[1]);
                                at[0][a] = c;
                                at[1][a] = d;
                            }
                        }
                    }
                    for (int side = 0; side < 2; side++) {
                        const int m = side ? S.nB : S.nA;
                        const size_t c2 = size_t(m) * m;
                        auto &v = sc[side];
                        auto &u = cum[side];
                        if (v.empty()) {
                            v.resize(c2);
                            u.assign(QBINS + 1, 0);
                            cudaMemcpy(v.data(), S.side[side].score + size_t(k) * c2, c2 * 4, cudaMemcpyDeviceToHost);
                            for (float x : v) u[qbin(x, IDEAL_RANGE)] += 1. / double(c2);
                            for (int b = QBINS - 1; b >= 0; b--) u[b] += u[b + 1];
                        }
                        const float mine = v[size_t(((at[side][1] % m) + m) % m) * m + size_t(((at[side][0] % m) + m) % m)];
                        q[side] = u[qbin(mine, IDEAL_RANGE) + 1];
                    }
                    fprintf(S.ranks, "%llu,%d,%d,%.2f,%.2f,%.2f,%.3g,%.3g,%.2f,%.2f\n", (unsigned long long)indices[from + k],
                            p.x, p.z, p.lead, p.own, p.cost, q[0], q[1], off[0], off[1]);
                }
                fflush(S.ranks);
            }
        std::sort(S.host.begin(), S.host.begin() + n,
                  [](const LeanSite &a, const LeanSite &b) { return a.cost < b.cost; }); // the best one a bucket
        std::set<std::array<int, 3>> had;
        for (unsigned i = 0; i < n; i++) {
            const LeanSite &p = S.host[i];
            auto &v = out[from + p.world];
            if (v.size() >= S.maxsites ||
                !had.insert({p.world, int(std::floor(double(p.x) / S.bucket)), int(std::floor(double(p.z) / S.bucket))}).second)
                continue;
            v.push_back({-p.cost, -p.cost, p.x, p.z, p.x, p.z});
            S.seen[2]++;
        }
        if (S.profile && S.worlds / S.batch % S.profile == 0) fprintf(stderr, "%s", (stats() + "\n").c_str());
    }
}
std::string CudaLean::stats() const {
    const CudaLeanState &S = *st;
    char l[1000];
    const double w = std::max<double>(1, double(S.worlds));
    int n = snprintf(l, sizeof l,
                     "lean scan: %s %d and %d a side, %d lead views of %d, %llu worlds: ", S.wide == 2 ? "cells" : "tables", S.nA,
                     S.nB, S.P.nch, S.V.n, (unsigned long long)S.worlds);
    n += snprintf(l + n, sizeof l - n, "%.0f pairs under cut1 a world, %.0f within the slack of cut2, ", S.seen[0] / w,
                  S.seen[3] / w);
    n += snprintf(
        l + n, sizeof l - n,
        "%.1f places under cut2, %.1f of their own bucket; %llu lists were full (pairs %llu, near the cut %llu, places of a launch %llu)",
        S.seen[1] / w, S.seen[2] / w, (unsigned long long)(S.full[0] + S.full[1] + S.full[2]), (unsigned long long)S.full[0],
        (unsigned long long)S.full[1], (unsigned long long)S.full[2]);
    if (S.profile) {
        n += snprintf(l + n, sizeof l - n, "; tiers' lists (full on average, at most, over):");
        for (int t = 0; t <= LEAN_K; t++)
            n += snprintf(l + n, sizeof l - n, " %.2f %.2f %.0f,", S.mean[t] / w / 2, S.fullest[t], S.over[t]);
    }
    if (S.profile)
        snprintf(l + n, sizeof l - n,
                 "; ms a world: octaves %.3f, tables %.3f, packed %.3f, best cells %.3f, pairs %.3f, exact %.3f, around %.3f",
                 1e3 * S.prof[0] / w, 1e3 * S.prof[1] / w, 1e3 * S.prof[2] / w, 1e3 * S.prof[3] / w, 1e3 * S.prof[4] / w,
                 1e3 * S.prof[5] / w, 1e3 * S.prof[6] / w);
    return l;
}
CudaLean::~CudaLean() {
    if (st) {
        if (st->log) {
            for (const auto &q : st->bins)
                fprintf(st->log, "%s,%d,%d,%llu\n", q.first.second < 0 ? "L" : "H", q.first.first, q.first.second,
                        (unsigned long long)q.second);
            fprintf(st->log, "N,%llu\n", (unsigned long long)st->worlds);
            fclose(st->log);
        }
        if (st->ranks) fclose(st->ranks);
        delete st;
    }
}
