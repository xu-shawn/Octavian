// core/gpu/rescan.cuh: the pairs the views keep, scored again by the area their coarse sums leave (profiles with a
// `rescan` line; included by cudatables.cu). A view is a quadratic cost of a blurred value, and a biome that is a
// narrow, ragged band (a beach, a shore, a river) has no such value: a patch and its neighbourhood look alike to it.
// What tells them apart is how many of the points around a place lie in the band. So: at up to 64 points half a cell of
// B apart around every cell of B, and around A's best cells at 4 x 4 places within the cell (a pair takes the one that
// fits where B's cell was rounded to), the sums of up to three channels' coarse octaves, in 5, 4 and 4 bits each with
// one to spare: 32 points in 64 bytes, one burst of the card's memory, whose random accesses are what a pair costs.
// A pair adds two such vectors, looks each sum's chance up (exp of minus half the squared distance from [lo, hi] in
// widths) and multiplies over the channels. New cost of the pair: the views' + weight x
// -log(mean over the points). First 32 points (a chessboard) for all pairs, then the rest for the `mid` best by those.
// (points and words a half's vector, places a cell and axis)
constexpr int RPT = 32, RW = 16, RLUT = 64 + 1024, RSUB = 4, RTERMS = 12;
// a stack's sum v: (v - lo) / st, 0 to 127; va, vb: a map's number to a vector's; dx, dz: in half cells of B
struct RescanParams {
    int npt, nt, nA, nB;
    int t0[3], t1[3];
    float lo[3], st[3], va[3], vb[3];
    short dx[2 * RPT], dz[2 * RPT];
    double ra, rb;
    long long phase;
    int shift;
    float weight;
};
struct RescanState {
    RescanParams P;
    CudaTerm *terms = nullptr;
    GOct *oct = nullptr, *moved = nullptr;
    float *tab = nullptr, *lut = nullptr;
    int side[RTERMS], sideA[RTERMS];
    size_t at[RTERMS], atA[RTERMS];
    float2 *smooth = nullptr;
    unsigned coarse = 0;
    unsigned *map = nullptr, *mapa = nullptr, *vb = nullptr, *va = nullptr, *slot = nullptr, *hist = nullptr, *list = nullptr;
    float *part = nullptr;
    Quick *Q = nullptr;
    CudaCand *out = nullptr;
    int nterms = 0, keep = 0, mid = 0;
    unsigned cap = 0;
};
struct RescanTabs {
    const float *t[RTERMS];
    int m[RTERMS];
};
// a stack's sums at every half cell, packed: 10, 11 and 11 bits
__global__ void k_rmap(const RescanParams P, const RescanTabs T, int n, unsigned *out) {
    const size_t g = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= size_t(n) * n) return;
    const int j = int(g / n), i = int(g % n);
    unsigned v = 0;
    float s[3] = {0, 0, 0};
#pragma unroll
    for (int t = 0; t < RTERMS; t++) {
        if (t >= P.nt) break;
        const int m = T.m[t];
        const float a = T.t[t][(j & (m - 1)) * m + (i & (m - 1))];
        if (t < P.t1[0]) s[0] += a;
        else if (t < P.t1[1]) s[1] += a;
        else s[2] += a;
    } // (constant indices)
#pragma unroll
    for (int c = 0; c < 3; c++) {
        if (P.t1[c] <= P.t0[c]) continue;
        const int most = c ? 2047 : 1023, q = int((s[c] - P.lo[c]) / P.st[c] * (most / 127.f) + .5f);
        v |= unsigned(q < 0 ? 0 : q > most ? most : q) << (c == 0 ? 0 : c == 1 ? 10 : 21);
    }
    out[g] = v;
}
// the points of a half around half cell (j, i)
__device__ __forceinline__ void rvector(const RescanParams &P, const unsigned *map, int n, int j, int i, int half, unsigned *to) {
    unsigned w[RW];
#pragma unroll
    for (int p = 0; p < RPT; p++) {
        const int q = half * RPT + p;
        unsigned o = 0;
        if (q < P.npt) {
            const unsigned v = __ldg(map + size_t((j + P.dz[q]) & (n - 1)) * n + ((i + P.dx[q]) & (n - 1)));
            const int c = int(float(v & 1023) * P.va[0] + P.vb[0]), e = int(float((v >> 10) & 2047) * P.va[1] + P.vb[1]),
                      g = int(float(v >> 21) * P.va[2] + P.vb[2]);
            o = unsigned(max(0, min(c, 31)) | max(0, min(e, 15)) << 6 | max(0, min(g, 15)) << 11);
        }
        if (p & 1) w[p >> 1] |= o << 16;
        else w[p >> 1] = o;
    }
#pragma unroll
    for (int k = 0; k < RW; k += 4) *reinterpret_cast<uint4 *>(to + k) = make_uint4(w[k], w[k + 1], w[k + 2], w[k + 3]);
}
__global__ void k_rvecb(const RescanParams P, const unsigned *map, unsigned *out) { // (cell of B, half)
    const size_t g = size_t(blockIdx.x) * blockDim.x + threadIdx.x, b2 = size_t(P.nB) * P.nB;
    if (g >= b2) return;
    rvector(P, map, 2 * P.nB, 2 * int(g / P.nB), 2 * int(g % P.nB), int(blockIdx.y), out + (blockIdx.y * b2 + g) * RW);
}
// The same maps moved by a part of a half cell: the octaves of 256 quarts and longer are smooth enough to be read off
// between the half cells (their sums, two channels, made once: k_rcoarse), only the others are made anew
__global__ void k_rcoarse(const RescanParams P, const RescanTabs T, unsigned coarse, int n, float2 *out) {
    const size_t g = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= size_t(n) * n) return;
    const int j = int(g / n), i = int(g % n);
    float2 s = make_float2(0, 0);
#pragma unroll
    for (int t = 0; t < RTERMS; t++) {
        if (t >= P.nt) break;
        if (!(coarse >> t & 1)) continue;
        const int m = T.m[t];
        const float a = T.t[t][(j & (m - 1)) * m + (i & (m - 1))];
        if (t < P.t1[0]) s.x += a;
        else s.y += a;
    }
    out[g] = s;
}
__global__ void k_rmoved(const RescanParams P, const RescanTabs T, unsigned coarse, const float2 *c, float fx, float fz, int n,
                         unsigned *out) {
    const size_t g = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= size_t(n) * n) return;
    const int j = int(g / n), i = int(g % n), i1 = (i + 1) & (n - 1);
    const float2 *r0 = c + size_t(j) * n, *r1 = c + size_t((j + 1) & (n - 1)) * n;
    const float2 a = r0[i], b = r0[i1], d = r1[i], e = r1[i1];
    const float w00 = (1 - fx) * (1 - fz), w01 = fx * (1 - fz), w10 = (1 - fx) * fz, w11 = fx * fz;
    float s[3] = {w00 * a.x + w01 * b.x + w10 * d.x + w11 * e.x, w00 * a.y + w01 * b.y + w10 * d.y + w11 * e.y, 0};
    unsigned v = 0;
#pragma unroll
    for (int t = 0; t < RTERMS; t++) {
        if (t >= P.nt) break;
        if (coarse >> t & 1) continue;
        const int m = T.m[t];
        const float x = T.t[t][(j & (m - 1)) * m + (i & (m - 1))];
        if (t < P.t1[0]) s[0] += x;
        else if (t < P.t1[1]) s[1] += x;
        else s[2] += x;
    }
#pragma unroll
    for (int k = 0; k < 3; k++) {
        if (P.t1[k] <= P.t0[k]) continue;
        const int most = k ? 2047 : 1023, q = int((s[k] - P.lo[k]) / P.st[k] * (most / 127.f) + .5f);
        v |= unsigned(q < 0 ? 0 : q > most ? most : q) << (k == 0 ? 0 : k == 1 ? 10 : 21);
    }
    out[g] = v;
}
// an octave as seen from (x, z) quarts further on
__global__ void k_rmove(const CudaTerm *terms, int nt, const GOct *in, double x, double z, GOct *out) {
    const int t = threadIdx.x;
    if (t >= 2 * nt) return;
    GOct o = in[t];
    const double f = terms[t / 2].frequency, ax = o.ox + x * f, az = o.oz + z * f;
    o.oxi = int(floor(ax));
    o.oxf = float(ax - floor(ax));
    o.ozi = int(floor(az));
    o.ozf = float(az - floor(az));
    out[t] = o;
}
// Stack A's around its chosen cells: (cell, place in it). The places lie at +-1/8 and +-3/8 of a cell along each axis:
// on the half cells moved by an eighth or by three eighths, four maps in all place (sz, sx) of cell (j, i): its map,
// and the half cell there. (sub 0: + 3/8, 1: + 1/8, 2: - 1/8, 3: - 3/8 of a cell)
__device__ __forceinline__ const unsigned *rplace(const unsigned *map, int n, int j, int i, unsigned sz, unsigned sx, int &z,
                                                  int &x) {
    // (map 0 is moved by 1/8, 1 by 3/8: 3/8 = 0 + 3/8, 1/8 = 0 + 1/8, -1/8 = -1/2 + 3/8, -3/8 = -1/2 + 1/8)
    const int mz = sz == 0 || sz == 2, mx = sx == 0 || sx == 2;
    z = 2 * j - (sz >= 2);
    x = 2 * i - (sx >= 2);
    return map + size_t(2 * mz + mx) * n * n;
}
__global__ void k_rveca(const RescanParams P, const unsigned *map, const int *cells, const unsigned *nc, unsigned cap,
                        unsigned *slot, unsigned *out) { // (.., half)
    const unsigned n = min(*nc, cap) * RSUB * RSUB;
    const int m = 2 * P.nA, half = blockIdx.y;
    out += half * size_t(cap) * RSUB * RSUB * RW;
    for (unsigned u = blockIdx.x * blockDim.x + threadIdx.x; u < n; u += gridDim.x * blockDim.x) {
        const unsigned c = u / (RSUB * RSUB), sub = u % (RSUB * RSUB);
        const int cell = cells[c];
        if (!sub && !half) slot[cell] = c;
        int z, x;
        const unsigned *t = rplace(map, m, cell / P.nA, cell % P.nA, sub / RSUB, sub % RSUB, z, x);
        rvector(P, t, m, z, x, half, out + size_t(u) * RW);
    }
}
// the pairs' new costs into the histogram: by the first half of the points for all of them (their sums into part), by
// all points for those in the list, in place a world quart: B's cell, and how far off its middle in fourths of a cell
__device__ __forceinline__ void rcell(const RescanParams &P, int x, unsigned &b, unsigned &s) {
    const unsigned ph = unsigned(((long long)(x)*P.phase) >> 12) + (1u << (P.shift - 1));
    b = ph >> P.shift;
    s = (ph >> (P.shift - 2)) & 3;
}
template <bool SECOND>
__global__ void k_rescan(const RescanParams P, CudaCand *cand, const unsigned *count, unsigned cap, const unsigned *list,
                         float *part, const unsigned *slot, const unsigned *va, const unsigned *vb, const float *lut,
                         unsigned *hist) {
    __shared__ float L[RLUT];
    const int X = threadIdx.x, D = blockDim.x;
    for (int i = X; i < RLUT; i += D) L[i] = lut[i];
    __syncthreads();
    const int m = SECOND ? P.npt - RPT : min(P.npt, RPT);
    const unsigned n = min(*count, cap);
    const float per = 1.f / (SECOND ? P.npt : m);
    const int res = int(P.ra);
    for (unsigned u = blockIdx.x * D + X; u < n; u += gridDim.x * D) {
        // (a place is a cell of A: x a whole number of ra; & on a negative number of cells wraps as it should)
        const unsigned i = SECOND ? list[u] : u;
        const CudaCand c = cand[i];
        unsigned bx, sx, bz, sz;
        rcell(P, c.x, bx, sx);
        rcell(P, c.z, bz, sz);
        const int ax = (c.x / res) & (P.nA - 1), az = (c.z / res) & (P.nA - 1);
        const unsigned *a = va + (size_t(slot[size_t(az) * P.nA + ax]) * (RSUB * RSUB) + sz * RSUB + sx) * RW,
                       *b = vb + (size_t(bz) * P.nB + bx) * RW;
        float sum = SECOND ? part[i] : 0.f;
        unsigned w[RW];
#pragma unroll
        for (int k = 0; k < RW; k += 4) {
            const uint4 e = __ldg(reinterpret_cast<const uint4 *>(a + k)), v = __ldg(reinterpret_cast<const uint4 *>(b + k));
            w[k] = e.x + v.x;
            w[k + 1] = e.y + v.y;
            w[k + 2] = e.z + v.z;
            w[k + 3] = e.w + v.w;
        } // (no sum runs over into its neighbour)
#pragma unroll
        for (int p = 0; p < RPT; p++) {
            if (p >= m) break;
            const unsigned v = w[p >> 1] >> (16 * (p & 1));
            sum += L[v & 63] * L[64 + ((v >> 6) & 1023)];
        }
        const float s = c.score + P.weight * logf(sum * per + 1e-5f);
        atomicAdd(&hist[qbin(s, IDEAL_RANGE)], 1u);
        if (SECOND) cand[i].score = s;
        else part[i] = sum;
    }
}
// (only: no second half: the first one's costs stand)
__global__ void k_rlist(const RescanParams P, CudaCand *cand, const Quick *Q, unsigned cap, const float *part, Quick *R,
                        unsigned *list, int only) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Q->ncand || i >= cap) return;
    const float s = cand[i].score + P.weight * logf(part[i] / min(P.npt, RPT) + 1e-5f);
    if (only) {
        cand[i].score = s;
        return;
    }
    if (s >= R->t0) list[atomicAdd(&R->ncand, 1u)] = i;
    else cand[i].score = -1e9f;
}
__global__ void k_rkeep(const CudaCand *cand, const Quick *Q, unsigned cap, Quick *R, CudaCand *out, unsigned ocap) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Q->ncand || i >= cap || cand[i].score < R->t0) return;
    const unsigned q = atomicAdd(&R->ncand, 1u);
    if (q < ocap) out[q] = cand[i];
}
