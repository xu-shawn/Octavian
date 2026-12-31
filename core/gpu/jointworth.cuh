// core/gpu/jointworth.cuh (part of cudaseq.cu): a stack's joint worth, ln mean exp of the SUM of its octaves over their
// common period, from the few cells that carry it.
//
// At the tilts of the world screen a few hundred cells of 65,536 make up most of that mean: those where the strongest
// octave (the lead) is far up. So the lead is walked everywhere, as worth_kernel walks an octave, S x S points a
// lattice cell; the points over a bar go into a list in the shared memory, are split into D x D finer ones where the
// blur is narrow, and only there the other octaves are looked up, each from its own two sequences: the points have S D
// fractions an axis in an octave as fine as the lead or finer, two or four times as many in one twice or four times as
// wide, whose period holds the lead's 4 or 16 times. A point that is not listed, or is dropped on the way, counts as if
// the octaves it has not met were worth their mean there (exp of their half variances): the bar costs spread, not the
// level. The bar is the world's own, a multiple of the lead's spread by its sequence: about as many points everywhere.
constexpr int JTAPS = 20, JFRAC = 8, JLIST = 3072, JLEFT = 1024;
constexpr float JVAL = 512.f;
// octaves; the first `fine` are no wider than the lead (0); wide: the copies an axis of the lead's period; bars: the
// bar over the lead's standard deviation
struct JointPar {
    int nq, fine, wide;
    float bars;
};
__device__ __forceinline__ void joint_shape(const JointOct &W, float u, float &a, float &b) {
    const float f = (u + W.reach) * W.per;
    const int j = min(max(int(f), 0), W.np - 2);
    const float q = f - j;
    a = W.p0[j] + q * (W.p0[j + 1] - W.p0[j]);
    b = W.p1[j] + q * (W.p1[j + 1] - W.p1[j]);
}
// TAPS: the lead's. A stack of a world a block of 256 threads
// H 2: with a wide blur (two cells and more) one point for 2 x 2 cells of the lead tells the same: the lead is walked
// on every second row and column (S 1, D 1), a fourth of the points and of the list
template <int TAPS, int S, int D, int H = 1>
__global__ __launch_bounds__(256, 2) void joint_kernel(const JointPar J, const JointOct *par, const SeqOct *oct, uint32_t stride,
                                                       uint32_t n, float4 *out) {
    constexpr int N = S * D, DD = D * D;
    __shared__ uint8_t p[256];
    __shared__ float2 ab[2][512];
    __shared__ uint16_t col[256];
    __shared__ float u0[JTAPS], u1[JTAPS], x0[JFRAC][JTAPS], x1[JFRAC][JTAPS], fz[JFRAC], part[8];
    __shared__ int cx[JFRAC], cz[JFRAC];
    __shared__ uint32_t list[JLIST], count[2];
    __shared__ uint32_t pos[JLEFT];
    __shared__ float val[JLEFT];
    const int t = threadIdx.x;
    const uint32_t below = (1u << (t & 31)) - 1;
    auto add_up = [&](float v) {
        for (int o = 16; o; o >>= 1) v += __shfl_down_sync(~0u, v, o);
        __syncthreads();
        if ((t & 31) == 0) part[t >> 5] = v;
        __syncthreads();
        float a = 0;
        for (int j = 0; j < 8; j++) a += part[j];
        return a;
    };
    auto put = [&](bool go) {
        const uint32_t m = __ballot_sync(~0u, go);
        uint32_t at = 0;
        if (m) {
            if ((t & 31) == 0) at = atomicAdd(&count[1], uint32_t(__popc(m)));
            at = __shfl_sync(~0u, at, 0) + __popc(m & below);
        }
        return at;
    };
    for (uint32_t i = blockIdx.x; i < n; i += gridDim.x) {
        const float qlead = oct[i].q;
        const float bar = J.bars * sqrtf(2.f * fmaxf(qlead, .01f));
        float rest = 0;
        for (int q = 1; q < J.nq; q++) rest += oct[size_t(q) * stride + i].q;
        const float half = qlead + rest;
        float loose = 0;
        // an octave: its permutation, its columns' shifts, the fractions its points have along x and z (PER cells of
        // the lead with NS points each), their cells, the taps along x
        auto open = [&](int q, const SeqOct &O, const JointOct &W, int per, int ns) {
            __syncthreads();
            if (t < 64) reinterpret_cast<uint32_t *>(p)[t] = O.p[t];
            const int nf = per * ns;
            if (t < nf) {
                const int s = t % ns, l = t / ns;
                const double w = W.rel < 0 ? 1. / (1 << -W.rel) : double(1 << W.rel), a = (s + .5) / ns;
                double x = a, z = a;
                if (q) {
                    x = (l + a - oct[i].fx) * w + O.fx;
                    z = (l + a - oct[i].fz) * w + O.fz;
                }
                const double bx = floor(x), bz = floor(z);
                cx[t] = int(bx);
                cz[t] = int(bz);
                fz[t] = float(z - bz);
                u0[t] = float(x - bx);
            }
            __syncthreads();
            if (t < nf * JTAPS) {
                const int f = t / JTAPS, m = t % JTAPS;
                if (m < W.taps) joint_shape(W, u0[f] - (m - W.taps / 2 + 1), x0[f][m], x1[f][m]);
            }
            const int a = p[t] + O.iy;
            col[t] = uint16_t(p[a & 255] | (p[(a + 1) & 255] << 8));
            __syncthreads();
        };
        // its two sequences for the points of the fraction f along z: entry e is the sum over the taps from row e on
        auto rows = [&](const SeqOct &O, const JointOct &W, int f) {
            __syncthreads();
            if (t < W.taps) joint_shape(W, fz[f] - (t - W.taps / 2 + 1), u0[t], u1[t]);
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
            const float v = fp_fade(O.y);
            for (int e = 0; e < 2; e++) {
                const float w = W.k * (e ? v : 1.f - v), d = O.y - e;
                ab[e][t] = ab[e][t + 256] = make_float2(w * A, w * (B + d * C));
            }
            __syncthreads();
        };
        // the octave at its lattice cell (X, Z), fraction f along x, the rows' along z
        auto at = [&](const JointOct &W, int f, int X, int Z) {
            const int R = W.taps / 2, c = X - R + 1, s = (Z - R + 1) & 255;
            float v = 0;
            for (int m = 0; m < W.taps; m++) {
                const uint32_t q = col[(c + m) & 255];
                const float2 g = ab[0][s + (q & 255)], h = ab[1][s + (q >> 8)];
                v += x1[f][m] * (g.x + h.x) + x0[f][m] * (g.y + h.y);
            }
            return v;
        };
        if (t < 2) count[t] = 0;
        { // the lead everywhere
            const SeqOct &O = oct[i];
            const JointOct W = par[0];
            constexpr int R = TAPS / 2;
            open(0, O, W, 1, S);
            float w0[S][TAPS], w1[S][TAPS];
#pragma unroll
            for (int f = 0; f < S; f++)
#pragma unroll
                for (int m = 0; m < TAPS; m++) {
                    w0[f][m] = x0[f][m];
                    w1[f][m] = x1[f][m];
                }
            // (two threads a row, half the columns each; a pair of columns a step, with half as many points on the way)
            if (H == 2) {
                const int row = t & ~1;
                const float2 *ab0 = ab[0] + row, *ab1 = ab[1] + row;
                const uint32_t z = uint32_t(row + R - 1) & 255;
                constexpr int M = TAPS / 2;
                rows(O, W, 0);
                float acc[M];
#pragma unroll
                for (int j = 0; j < M; j++) acc[j] = 0;
                for (int k = 0; k < 64 + M; k++) {
                    const int c = 2 * ((t & 1) * 64 + k);
                    const uint32_t q0 = col[(c + 255) & 255], q1 = col[c & 255];
                    const float2 g0 = ab0[q0 & 255], h0 = ab1[q0 >> 8], g1 = ab0[q1 & 255], h1 = ab1[q1 >> 8];
                    const float a0 = g0.x + h0.x, b0 = g0.y + h0.y, a1 = g1.x + h1.x, b1 = g1.y + h1.y;
#pragma unroll
                    for (int j = 0; j < M; j++)
                        acc[j] = (j + 1 < M ? acc[j + 1] : 0.f) + (w1[0][TAPS - 1 - 2 * j] * a1 + w0[0][TAPS - 1 - 2 * j] * b1) +
                                 (w1[0][TAPS - 2 - 2 * j] * a0 + w0[0][TAPS - 2 - 2 * j] * b0);
                    if (k < M) continue;
                    const float v = acc[0];
                    bool low = v < bar;
                    if (!low) {
                        const uint32_t to = atomicAdd(&count[0], 1u);
                        if (to < JLIST)
                            list[to] = z << 24 | (uint32_t(c - R) & 255) << 16 | uint32_t(min((v - bar) * JVAL, 16383.f));
                        else low = true;
                    }
                    if (low) loose += __expf(v - 30.f);
                }
            } else {
                const float2 *ab0 = ab[0] + t, *ab1 = ab[1] + t;
                const uint32_t z = uint32_t(t + R - 1) & 255;
                for (int fz1 = 0; fz1 < S; fz1++) {
                    rows(O, W, fz1);
                    float acc[S][TAPS];
#pragma unroll
                    for (int f = 0; f < S; f++)
#pragma unroll
                        for (int m = 0; m < TAPS; m++) acc[f][m] = 0;
                    for (int c = 0; c < 256 + TAPS; c++) {
                        const uint32_t q = col[c & 255];
                        const float2 g = ab0[q & 255], h = ab1[q >> 8];
                        const float a = g.x + h.x, b = g.y + h.y;
#pragma unroll
                        for (int f = 0; f < S; f++) {
#pragma unroll
                            for (int j = 0; j < TAPS; j++)
                                acc[f][j] =
                                    (j + 1 < TAPS ? acc[f][j + 1] : 0.f) + (w1[f][TAPS - 1 - j] * a + w0[f][TAPS - 1 - j] * b);
                            if (c < TAPS) continue;
                            const float v = acc[f][0];
                            bool low = v < bar;
                            if (!low) {
                                const uint32_t to = atomicAdd(&count[0], 1u);
                                if (to < JLIST)
                                    list[to] = z << 24 | (uint32_t(c - R) & 255) << 16 | uint32_t(fz1 << 15 | f << 14) |
                                               uint32_t(min((v - bar) * JVAL, 16383.f));
                                else low = true;
                            }
                            if (low) loose += __expf(v - 30.f);
                        }
                    }
                }
            }
            loose *= __expf(rest);
        }
        __syncthreads();
        const uint32_t m1 = min(count[0], uint32_t(JLIST)), listed = count[0];
        int q = 1;
        // octave q at the points of a list that this thread has, added to v[k][]: the coarse list's points are split (D
        // x D), the short list's are not
        auto fine = [&](int q, uint32_t many, const uint32_t *L, bool coarse, auto &v) {
            const SeqOct &O = oct[size_t(q) * stride + i];
            const JointOct W = par[q];
            open(q, O, W, 1, N);
            const int d = coarse ? D : 1;
            for (int f = 0; f < N; f++) {
                rows(O, W, f);
                int k = 0;
                for (uint32_t m = t; m < many; m += 256, k++) {
                    const uint32_t e = L[m];
                    const int gz = coarse ? int(e >> 15 & 1) * D : int(e >> 14 & 3),
                              gx = coarse ? int(e >> 14 & 1) * D : int(e >> 12 & 3);
                    if (f < gz || f >= gz + d) continue;
                    for (int b = 0; b < d; b++)
                        v[k][(f - gz) * d + b] +=
                            at(W, gx + b, (int(e >> 16 & 255) << W.rel) + cx[gx + b], (int(e >> 24) << W.rel) + cz[f]);
                }
            }
        };
        { // the next one at all that are listed; what then is far under the others leaves
            float v[JLIST / 256][DD];
            {
                int k = 0;
                for (uint32_t m = t; m < m1; m += 256, k++)
                    for (int b = 0; b < DD; b++) v[k][b] = D > 1 ? 0.f : bar + float(list[m] & 16383) / JVAL;
            }
            if (D > 1) fine(0, m1, list, true, v);
            if (J.fine > 1) {
                fine(1, m1, list, true, v);
                rest -= oct[stride + i].q;
                q = 2;
            }
            // (they count with the mean of the octaves to come, so only their own spread is lost)
            float sum = 0;
            {
                int k = 0;
                for (uint32_t m = t; m < m1; m += 256, k++)
                    for (int b = 0; b < DD; b++) sum += __expf(v[k][b] - 30.f);
            }
            const float least = .3f * add_up(sum) / float(max(m1, 1u) * DD), others = __expf(rest);
            for (int k = 0; k < JLIST / 256; k++) {
                const uint32_t m = t + 256 * k;
                const uint32_t e = m < m1 ? list[m] : 0u;
                for (int b = 0; b < DD; b++) {
                    const float x = m < m1 ? __expf(v[k][b] - 30.f) : 0.f;
                    const bool go = m < m1 && x > least;
                    const uint32_t to = put(go);
                    if (go && to < JLEFT) {
                        pos[to] = (e & 0xffff0000u) |
                                  uint32_t((int(e >> 15 & 1) * D + b / D) << 14 | (int(e >> 14 & 1) * D + b % D) << 12);
                        val[to] = v[k][b];
                    } else loose += x * others / float(DD);
                }
            }
        }
        __syncthreads();
        const uint32_t m2 = min(count[1], uint32_t(JLEFT));
        float sum = 0;
        // the others no wider than the lead, then the wider ones: every copy of the lead's period has a sum of its own
        {
            float v[JLEFT / 256][1];
            {
                int k = 0;
                for (uint32_t m = t; m < m2; m += 256, k++) v[k][0] = val[m];
            }
            for (; q < J.fine; q++) fine(q, m2, pos, false, v);
            if (J.wide == 1) {
                int k = 0;
                for (uint32_t m = t; m < m2; m += 256, k++) sum += __expf(v[k][0] - 30.f);
            } else {
                const int nc = J.wide;
                float c[JLEFT / 256][16]; // (copies: 2 or 4 an axis)
#pragma unroll
                for (int k = 0; k < JLEFT / 256; k++)
#pragma unroll
                    for (int a = 0; a < 16; a++) c[k][a] = t + 256u * k < m2 ? v[k][0] - 30.f : 0.f;
                for (int w = q; w < J.nq; w++) {
                    // (its own copies: per an axis, repeated where others are wider)
                    const SeqOct &O = oct[size_t(w) * stride + i];
                    const JointOct W = par[w];
                    const int per = 1 << -W.rel, side = 256 / per;
                    open(w, O, W, per, N);
                    for (int f = 0; f < per * N; f++) {
                        rows(O, W, f);
                        int k = 0;
                        for (uint32_t m = t; m < m2; m += 256, k++) {
                            const uint32_t e = pos[m];
                            const int X = e >> 16 & 255, Z = e >> 24;
                            if (f % N != int(e >> 14 & 3) || f / N != Z % per) continue;
                            const int gx = X % per * N + int(e >> 12 & 3);
                            for (int b = 0; b < per; b++)
                                for (int a = 0; a < per; a++) {
                                    const float y = at(W, gx, X / per + cx[gx] + a * side, Z / per + cz[f] + b * side);
                                    for (int B = b; B < nc; B += per)
                                        for (int A = a; A < nc; A += per) c[k][B * nc + A] += y;
                                }
                        }
                    }
                }
                int k = 0;
                for (uint32_t m = t; m < m2; m += 256, k++) {
                    float s = 0;
                    for (int a = 0; a < nc * nc; a++) s += __expf(c[k][a]);
                    sum += s / float(nc * nc);
                }
            }
        }
        const float all = add_up(sum), under = add_up(loose);
        // (half: the sum of the half variances, what the sequences said)
        if (t == 0)
            out[i] = {logf((all / float(DD) + under) / float(65536 * S * S / (H * H)) + 1e-30f) + 30.f, half, float(listed), 0.f};
        __syncthreads();
    }
}
