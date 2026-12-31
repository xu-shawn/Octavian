// core/gpu/costworth.cuh (part of cudaseq.cu): the joint COST score of a world over the lead climates of the scan
// (profile line jointcost; cudaseq.h, cost)
// ---- a world's joint cost score (cudaseq.h). 256 threads a block, a world a block, one stack after the other
union CostLists {
    struct {
        float v[GLIST], w[GLIST];
    } a;
    float c[4][GKEEP];
};
// oct: octave q of stack s at (2 q + s) * stride
template <int TAPS>
__global__ __launch_bounds__(256, 3) void cost_kernel(const CostPar *par, const SeqOct *oct, uint32_t stride, uint32_t n,
                                                      float *out, uint32_t *cells) {
    __shared__ uint8_t p[256];
    __shared__ float2 ab[2][256];
    __shared__ uint16_t col[256];
    __shared__ float u0[GTAPS], u1[GTAPS], part[8];
    __shared__ uint32_t n1, n2;
    __shared__ CostLists L;
    __shared__ uint16_t pos[GLIST], pos2[GKEEP];
    __shared__ float cost[GKEEP], x[GKEEP];
    const int t = threadIdx.x;
    const CostPar &P = *par;
    const int nq = P.nq, nv = P.nv;
    auto shape = [](const CostOct &W, float u, float &a, float &b) {
        const float f = (u + W.reach) * W.per;
        const int j = min(max(int(f), 0), W.np - 2);
        const float q = f - j;
        a = W.p0[j] + q * (W.p0[j + 1] - W.p0[j]);
        b = W.p1[j] + q * (W.p1[j + 1] - W.p1[j]);
    };
    for (uint32_t i = blockIdx.x; i < n; i += gridDim.x) {
        // each view's variance in either stack, the costs' factors for both, the Gaussians' own number
        float var[2][GVIEW], half[2][GVIEW], total = 0;
        for (int s = 0; s < 2; s++)
            for (int v = 0; v < nv; v++) var[s][v] = 0;
        for (int q = 0; q < nq; q++)
            for (int s = 0; s < 2; s++) var[s][P.o[q].view] += 2.f * oct[size_t(2 * q + s) * stride + i].q;
        for (int v = 0; v < nv; v++) {
            const float w2 = P.v[v].width * P.v[v].width, c = P.v[v].centre, all = w2 + var[0][v] + var[1][v];
            total += .5f * (c * c / all - logf(w2 / all));
            for (int s = 0; s < 2; s++) {
                const float o = w2 + var[1 - s][v];
                half[s][v] = .5f / o;
                total += .5f * logf(w2 / o);
            }
        }
        for (int s = 0; s < 2; s++) {
            // an octave's two sequences for rows of the fraction fz, its columns' shifts (all threads)
            auto rows = [&](const SeqOct &O, const CostOct &W, float fz) {
                const int R = W.taps / 2;
                __syncthreads();
                if (t < 64) reinterpret_cast<uint32_t *>(p)[t] = O.p[t];
                if (t < W.taps) shape(W, fz - (t - R + 1), u0[t], u1[t]);
                __syncthreads();
                float A = 0, B = 0, C = 0;
                for (int m = 0; m < W.taps; m++) {
                    const int h = p[(t + m) & 255] & 15;
                    const float g = h & 1 ? -1.f : 1.f, r = h & 2 ? -1.f : 1.f;
                    const float X = h < 8     ? g
                                    : h == 12 ? 1.f
                                    : h == 14 ? -1.f
                                              : 0.f,
                                Y = h < 4   ? r
                                    : h < 8 ? 0.f
                                            : g,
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
                    ab[e][t] = make_float2(w * A, w * (B + d * C));
                }
                const int a = p[t] + O.iy;
                col[t] = uint16_t(p[a & 255] | (p[(a + 1) & 255] << 8));
                __syncthreads();
            };
            float w0[2][GTAPS], w1[2][GTAPS];
            auto columns = [&](const CostOct &W, float fx, int h) {
                const int R = W.taps / 2;
                for (int m = 0; m < W.taps; m++) shape(W, fx - (m - R + 1), w0[h][m], w1[h][m]);
            };
            auto at = [&](const CostOct &W, int X, int Z, int h) {
                const int R = W.taps / 2, c = X - R + 1, r = (Z - R + 1) & 255;
                float v = 0; // the octave at its lattice cell (X, Z)
                for (int m = 0; m < W.taps; m++) {
                    const uint32_t q = col[(c + m) & 255];
                    const float2 f = ab[0][(r + q) & 255], g = ab[1][(r + (q >> 8)) & 255];
                    v += w1[h][m] * (f.x + g.x) + w0[h][m] * (f.y + g.y);
                }
                return v;
            };
            if (t == 0) n1 = n2 = 0;
            int q = 0;
            { // view 0's first octave everywhere, as worth_kernel walks it
                const SeqOct &O = oct[size_t(s) * stride + i];
                const CostOct &W = P.o[0];
                constexpr int R = TAPS / 2;
                rows(O, W, O.z);
                columns(W, O.x, 0);
                const float bar = P.bar1;
                float acc[TAPS];
                for (int m = 0; m < TAPS; m++) acc[m] = 0;
                const uint32_t gz = uint32_t(t + R - 1 - O.iz) & 255;
                for (int c = 0; c < 256 + TAPS; c++) {
                    const uint32_t k = col[c & 255];
                    const float2 f = ab[0][(t + k) & 255], g = ab[1][(t + (k >> 8)) & 255];
                    const float a = f.x + g.x, b = f.y + g.y;
#pragma unroll
                    for (int j = 0; j < TAPS; j++)
                        acc[j] = (j + 1 < TAPS ? acc[j + 1] : 0.f) + (w1[0][TAPS - 1 - j] * a + w0[0][TAPS - 1 - j] * b);
                    if (c >= TAPS && acc[0] >= bar) {
                        const uint32_t to = atomicAdd(&n1, 1u);
                        if (to < GLIST) {
                            pos[to] = uint16_t(gz << 8 | (uint32_t(c - TAPS + R - O.ix) & 255));
                            L.a.v[to] = acc[0];
                            L.a.w[to] = 0.f;
                        }
                    }
                }
                __syncthreads();
                q = 1;
            }
            const uint32_t m1 = min(n1, uint32_t(GLIST));
            for (; q < nq && P.o[q].view < 2; q++) { // views 0 and 1 where it is high
                const SeqOct &O = oct[size_t(2 * q + s) * stride + i];
                const CostOct &W = P.o[q];
                rows(O, W, O.z);
                columns(W, O.x, 0);
                float *to = W.view ? L.a.w : L.a.v;
                for (uint32_t m = t; m < m1; m += 256)
                    to[m] += at(W, ((pos[m] & 255) << W.shift) + O.ix, ((pos[m] >> 8) << W.shift) + O.iz, 0);
            }
            __syncthreads();
            for (uint32_t m = t; m < m1; m += 256) {
                const float a = L.a.v[m], b = L.a.w[m], d = (P.v[0].abs ? fabsf(a) : a) - P.v[0].centre,
                            e = (P.v[1].abs ? fabsf(b) : b) - P.v[1].centre, c = half[s][0] * d * d + half[s][1] * e * e;
                if (c <= P.bar2) {
                    const uint32_t to = atomicAdd(&n2, 1u);
                    if (to < GKEEP) {
                        pos2[to] = pos[m];
                        cost[to] = c;
                    }
                }
            }
            __syncthreads();
            const uint32_t m2 = min(n2, uint32_t(GKEEP));
            for (uint32_t m = t; m < m2; m += 256)
                for (int g = 0; g < 4; g++) L.c[g][m] = cost[m];
            // the other views: their octaves that repeat with the grid, then the wide one at the four copies
            for (int v = 2; v < nv; v++) {
                for (uint32_t m = t; m < m2; m += 256) x[m] = 0;
                bool wide = false;
                const float h = half[s][v];
                const CudaCostView V = P.v[v];
                auto add = [&](int g, uint32_t m, float y) {
                    const float d = (V.abs ? fabsf(y) : y) - V.centre;
                    L.c[g][m] += h * d * d;
                };
                for (; q < nq && P.o[q].view == v; q++) {
                    const SeqOct &O = oct[size_t(2 * q + s) * stride + i];
                    const CostOct &W = P.o[q];
                    if (W.shift >= 0) {
                        rows(O, W, O.z);
                        columns(W, O.x, 0);
                        for (uint32_t m = t; m < m2; m += 256)
                            x[m] += at(W, ((pos2[m] & 255) << W.shift) + O.ix, ((pos2[m] >> 8) << W.shift) + O.iz, 0);
                        continue;
                    }
                    // (every other point lies half a cell on)
                    wide = true;
                    const float hx = O.x + .5f, hz = O.z + .5f;
                    const int cx = hx >= 1.f, cz = hz >= 1.f;
                    columns(W, O.x, 0);
                    columns(W, hx - cx, 1);
                    for (int odd = 0; odd < 2; odd++) {
                        rows(O, W, odd ? hz - cz : O.z);
                        for (uint32_t m = t; m < m2; m += 256) {
                            const int gz = pos2[m] >> 8, gx = pos2[m] & 255;
                            if ((gz & 1) != odd) continue;
                            const int f = gx & 1, X = (gx >> 1) + O.ix + (f ? cx : 0), Z = (gz >> 1) + O.iz + (odd ? cz : 0);
                            for (int g = 0; g < 4; g++) add(g, m, x[m] + at(W, X + 128 * (g & 1), Z + 64 * (g & 2), f));
                        }
                    }
                }
                if (!wide)
                    for (uint32_t m = t; m < m2; m += 256)
                        for (int g = 0; g < 4; g++) add(g, m, x[m]);
            }
            float sum = 0;
            for (uint32_t m = t; m < m2; m += 256)
                for (int g = 0; g < 4; g++) sum += __expf(-L.c[g][m]);
            for (int o = 16; o; o >>= 1) sum += __shfl_down_sync(~0u, sum, o);
            __syncthreads();
            if ((t & 31) == 0) part[t >> 5] = sum;
            __syncthreads();
            if (t == 0) {
                float a = 0;
                for (int j = 0; j < 8; j++) a += part[j];
                total += logf(a / 262144.f + 1e-13f);
                atomicAdd(cells, n1);
                atomicAdd(cells + 1, n2);
                if (n1 > GLIST || n2 > GKEEP) atomicAdd(cells + 2, 1u);
            }
            __syncthreads();
        }
        if (t == 0) out[i] = total;
    }
}
