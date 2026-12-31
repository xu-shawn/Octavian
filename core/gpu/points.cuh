// core/gpu/points.cuh: the views of a scan made from points half a cell apart (profiles with `points` and `pview`
// lines; included by cudatables.cu). The coarse octaves' sums of up to three channels are made once a stack at every
// half cell and packed (10, 11 and 11 bits: the rescan's own points come from the same map); under a Gaussian window of
// 9 x 9 of them around a cell each channel has a mean, two slopes, three second moments and an energy (its mean square
// over a plane), and a view is any weighted sum of those: `s` of the means, the round second moments and the energies,
// `v` of the slopes (two views: along x and z), `q` of the two others (two views). So the views can be the directions
// in which patches differ most from the world, and all of them together cost less than one blurred table.
// M: a view by the moments (channel x 7: mean, x, z, round, xx - zz, xz, energy)
struct PointParams {
    int n, nf;
    float g[9], x[9], lo[3], st[3], iv, q0, nl, np, nq;
    float M[VMAX][21], off[VMAX], unit;
};
struct PointState {
    PointParams P[2];
    CudaTerm *terms = nullptr;
    GOct *oct = nullptr;
    float *tab = nullptr;
    unsigned *map[2] = {nullptr, nullptr};
    int side[2][RTERMS];
    size_t at[2][RTERMS];
    int nterms = 0;
    RescanParams B;
    float2 *smooth = nullptr;
    unsigned coarse = 0;
};
__device__ __forceinline__ float field(unsigned w, int c, const PointParams &P) {
    return P.lo[c] + P.st[c] * float(c == 0 ? w & 1023 : c == 1 ? (w >> 10) & 2047 : w >> 21);
}
template <int C>
__global__ void k_pfeat(const PointParams P, const unsigned *map, uint64_t *out) { // (tiles of 8 x 8 cells; 64 threads)
    constexpr int T = 8, S = 2 * T + 7;
    __shared__ unsigned f[S * S];
    __shared__ float a[12][S * T];
    const int X = threadIdx.x, D = blockDim.x, tiles = P.n / T, J0 = int(blockIdx.x) / tiles * T,
              I0 = int(blockIdx.x) % tiles * T, m = 2 * P.n - 1;
    if (J0 >= P.n) return;
    for (int p = X; p < S * S; p += D) f[p] = map[size_t((2 * J0 + p / S - 4) & m) * (m + 1) + ((2 * I0 + p % S - 4) & m)];
    __syncthreads();
    for (int p = X; p < S * T; p += D) {
        const unsigned *r = f + p / T * S + 2 * (p % T);
        float s[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int q = 0; q < 9; q++) {
            const unsigned w = r[q];
            const float g = P.g[q], x = P.x[q];
#pragma unroll
            for (int c = 0; c < 3; c++) {
                const float v = field(w, c, P), u = g * v, y = u * x;
                s[4 * c] += u;
                s[4 * c + 1] += y;
                s[4 * c + 2] += y * x;
                s[4 * c + 3] += u * v;
            }
        }
#pragma unroll
        for (int k = 0; k < 12; k++) a[k][p] = s[k];
    }
    __syncthreads();
    for (int p = X; p < T * T; p += D) {
        const int j = p / T, i = p % T;
        float b[21];
#pragma unroll
        for (int c = 0; c < 3; c++) {
            float m0 = 0, sx = 0, sz = 0, xx = 0, zz = 0, xz = 0, e = 0;
#pragma unroll
            for (int q = 0; q < 9; q++) {
                const int k = (2 * j + q) * T + i;
                const float g = P.g[q], x = P.x[q], a0 = a[4 * c][k], a1 = a[4 * c + 1][k], ga = g * a0, gx = ga * x;
                m0 += ga;
                sz += gx;
                zz += gx * x;
                sx += g * a1;
                xz += g * a1 * x;
                xx += g * a[4 * c + 2][k];
                e += g * a[4 * c + 3][k];
            }
            b[7 * c] = m0;
            b[7 * c + 1] = sx * P.iv;
            b[7 * c + 2] = sz * P.iv;
            b[7 * c + 3] = (xx + zz - P.q0 * m0) * P.nl;
            b[7 * c + 4] = (xx - zz) * P.np;
            b[7 * c + 5] = xz * P.nq;
            b[7 * c + 6] = e - m0 * m0 - (sx * sx + sz * sz) * P.iv;
        }
        uint64_t w[2] = {0, 0};
#pragma unroll
        for (int k = 0; k < C; k++) {
            float v = -P.off[k];
#pragma unroll
            for (int t = 0; t < 21; t++) v += P.M[k][t] * b[t];
            constexpr int per = C > VTAB ? 7 : 5, bits = C > VTAB ? 9 : 12, top = (1 << bits) - 1;
            const int q = int((v * P.unit + 1.5f) * (top / 3.f) + .5f);
            w[k / per] |= uint64_t(q < 0 ? 0 : q > top ? top : q) << (bits * (k % per));
        }
        const size_t at = size_t(J0 + j) * P.n + I0 + i;
        out[at] = w[0];
        if (C > 5) out[size_t(P.n) * P.n + at] = w[1];
    }
}
// (64, world), 256 threads: the packed views' sums and squares
template <int C> __global__ void k_pmom(const uint64_t *W, int n, float *mom) {
    __shared__ float acc[256];
    float a[2 * C];
    const int X = threadIdx.x, s = blockIdx.y;
#pragma unroll
    for (int k = 0; k < 2 * C; k++) a[k] = 0;
    W += size_t(s) * (C > 5 ? 2 : 1) * n * n;
    for (int j = blockIdx.x; j < n; j += gridDim.x)
        for (int i = X; i < n; i += 256) {
            const uint64_t w0 = W[size_t(j) * n + i], w1 = C > 5 ? W[(size_t(n) + j) * n + i] : 0;
#pragma unroll
            for (int ch = 0; ch < C; ch++) {
                const float y = unpackv(w0, w1, ch, C > VTAB);
                a[2 * ch] += y;
                a[2 * ch + 1] += y * y;
            }
        }
#pragma unroll
    for (int k = 0; k < 2 * C; k++) {
        __syncthreads();
        acc[X] = a[k];
        __syncthreads();
        for (int q = 128; q > 0; q /= 2) {
            if (X < q) acc[X] += acc[X + q];
            __syncthreads();
        }
        if (X == 0) atomicAdd(&mom[2 * VMAX * s + k], acc[0]);
    }
}
