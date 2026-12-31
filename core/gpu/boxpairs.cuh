// core/gpu/boxpairs.cuh: the pairs of a scan over views with a cheap test in front (profiles with a `viewbox` line;
// included by cudatables.cu after k_vpairs). A pair can only be one of the best if every view's sum lies near its
// centre, so a cell has a second, coarse packing: 5 to 6 bits a view, two words of 32 bits, laid out so that a sum of
// two cells within a view's window of 8 steps has the field's upper bits 1 0 .. 0. Two additions and a mask tell all
// the views of a pair at once; the few pairs that pass (3 of 100 with windows of +-1.4 widths) go into a list in shared
// memory, and full warps work out their costs from the exact packing, which stays in the card's memory. A pair then
// costs little more than the lookup of B's cell, and A's best cells may be many more.
// a view's value v of one stack: (v - half) x iu + mid, whole, 0 to 2 mid - 1, at bit sh (32 and more: the second word)
struct BoxTest {
    int n;
    unsigned mx, my, px, py;
    float iu[VMAX], half[VMAX];
    int sh[VMAX], mid[VMAX];
};
__global__ void k_boxes(const BoxTest T, const uint64_t *W, int words, size_t cells, int worlds, unsigned *out) {
    const size_t g = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= cells * worlds) return;
    const size_t s = g / cells, c = g % cells;
    const uint64_t w0 = W[s * words * cells + c], w1 = words > 1 ? W[(s * words + 1) * cells + c] : 0;
    unsigned o[2] = {0, 0};
#pragma unroll
    for (int k = 0; k < VMAX; k++) {
        if (k >= T.n) break;
        if (T.sh[k] < 0) continue;
        const float v = unpackv(w0, w1, k, T.n > VTAB);
        const int q = int(floorf((v - T.half[k]) * T.iu[k] + .5f)) + T.mid[k], m = 2 * T.mid[k] - 1;
        o[T.sh[k] >> 5] |= unsigned(q < 0 ? 0 : q > m ? m : q) << (T.sh[k] & 31);
    }
    *reinterpret_cast<uint2 *>(out + 2 * g) = make_uint2(o[0], o[1]);
}
template <int N, int C, bool AB>
__global__ void k_bpairs(const IdealParams P, const BoxTest T, const uint64_t *A, const uint64_t *B, const unsigned *bA,
                         const unsigned *bB, int nA, int nB, const unsigned short *rowtop, const int *rowcnt, const int *roff,
                         const int *rjz, const int *rwz, const int *coff, const int *cn, const int *cw, const unsigned *ph0,
                         unsigned dph, int shift, int maxcop, Quick *Q, int sample, unsigned *hist, CudaCand *out,
                         unsigned ocap) {
    constexpr int W = C > 5 ? 2 : 1, M = 512, QS = 64, L = 512;
    __shared__ uint2 row[N], Lb[M];
    __shared__ unsigned Lp[M], Lw[M], Si[L];
    __shared__ unsigned short Lx[M], Lq[M], Lc[M];
    __shared__ int at[QS + 1], nS;
    const int br = blockIdx.x, s = blockIdx.y, D = blockDim.x, X = threadIdx.x;
    if (br >= nB || nB > N) return;
    const size_t a2 = size_t(nA) * nA, b2 = size_t(nB) * nB;
    A += s * W * a2;
    B += s * W * b2 + size_t(br) * nB;
    bA += 2 * s * a2;
    bB += 2 * (s * b2 + size_t(br) * nB);
    rowtop += s * a2;
    rowcnt += s * nA;
    Q += s;
    hist += size_t(s) * QBINS;
    out += size_t(s) * ocap;
    const int step = sample ? VSAMPLE : 1, q00 = roff[br], q1 = roff[br + 1], part = (maxcop + 3) / 4;
    const float t0 = sample ? IDEAL_RANGE : -Q->t0;
    bool have_row = false;
    float iw[C];
    const unsigned mx = T.mx, my = T.my, px = T.px, py = T.py;
#pragma unroll
    for (int ch = 0; ch < C; ch++) iw[ch] = ch < P.nch ? .70710678f / P.w[ch] : 0.f;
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
            for (int i = X; i < nB; i += D) row[i] = reinterpret_cast<const uint2 *>(bB)[i];
        }
        auto full = [&](int i, int c) { // the pair's cost, from both cells' exact words
            const size_t a = Lw[i], b = (Lp[i] + unsigned(c) * dph) >> shift;
            const uint64_t a0 = A[a], b0 = B[b], a1 = W > 1 ? A[a2 + a] : 0, b1 = W > 1 ? B[b2 + b] : 0;
            float v = 0;
#pragma unroll
            for (int ch = 0; ch < C; ch++) {
                float d = unpackv(a0, a1, ch, C > VTAB) + unpackv(b0, b1, ch, C > VTAB);
                if (AB && P.ab[ch]) d = fabsf(d);
                d = (d - P.c[ch]) * iw[ch];
                v += d * d;
            }
            if (v > t0) return;
            if (sample) atomicAdd(&hist[qbin(-v, IDEAL_RANGE)], 1u);
            else {
                const unsigned slot = atomicAdd(&Q->ncand, 1u);
                if (slot < ocap) out[slot] = {-v, cw[coff[Lx[i]] + c], rwz[q0 + Lq[i] * step]};
            }
        };
        for (int w0 = 0; w0 < total; w0 += M) {
            const int n = min(M, total - w0);
            __syncthreads();
            for (int i = X; i < n; i += D) {
                const int g = w0 + i;
                int o = 0;
                for (int h = QS / 2; h; h /= 2)
                    if (at[o + h - 1] <= g) o += h;
                const unsigned line = unsigned(rjz[q0 + o * step]) * nA;
                const int ix = rowtop[line + (g - (o ? at[o - 1] : 0))];
                Lb[i] = reinterpret_cast<const uint2 *>(bA)[line + ix];
                Lw[i] = line + ix;
                Lp[i] = ph0[ix];
                Lx[i] = (unsigned short)ix;
                Lq[i] = (unsigned short)o;
                Lc[i] = (unsigned short)cn[ix];
            }
            const int rounds = (4 * n + D - 1) / D;
            for (int turn = 0; turn < rounds; turn++) {
                __syncthreads();
                if (X == 0) nS = 0;
                __syncthreads();
                const int p = turn * D + X;
                if (p < 4 * n) {
                    const int i = p >> 2, h = p & 3, c1 = min((h + 1) * part, int(Lc[i]));
                    const uint2 a = Lb[i];
                    unsigned ph = Lp[i] + unsigned(h * part) * dph;
                    for (int c = h * part; c < c1; c++, ph += dph) {
                        // (the first word alone, the second for the one of 17 that pass: slower, 7.7 ms against 5.3)
                        const uint2 b = row[ph >> shift];
                        if (((((a.x + b.x) ^ px) & mx) | (((a.y + b.y) ^ py) & my)) != 0u) continue;
                        const int k = atomicAdd(&nS, 1);
                        if (k < L) Si[k] = unsigned(i) << 16 | unsigned(c);
                        else full(i, c);
                    }
                }
                __syncthreads();
                const int m = min(nS, L);
                for (int k = X; k < m; k += D) full(Si[k] >> 16, Si[k] & 65535);
            }
        }
    }
}
