// core/gpu/contour.cuh: contour floods (a profile's `flood STEP contour=MASK [near=N] NEXT`), for a target that is a
// thin band of the weirdness around 0 (the rivers). Included by cudaflood.cu.
// A lattice flood of such a band needs a step under its width (4 quarts), and the game's shift noise, a jitter of a few
// quarts, still cuts it in pieces. A contour flood follows the line where the weirdness changes its sign: over the
// squares of a lattice of STEP quarts (16: half the shortest octave's cell), no shift, a square joined to the next
// where their common edge is crossed by the line or has an end in the band. The other channels (the rule with the
// weirdness 0) are made on a lattice of MASK quarts by the octaves of that period or more, and taken linearly between.
// It counts the lattice's points in the band: for rivers of 4-10 M blocks^2 1.2-1.4 times the exact size, sd of ln .15,
// where the flood at step 4 with the weirdness times 0.7 saw .2 to .9 of it.
// One block a flood (CWARPS warps; GSEEN: the squares reached and the queue in the card's memory, for more blocks at
// once); the squares go in tiles of 8 x 8, a tile a warp; the window is CTW tiles wide (28 at STEP 16, 56 at STEP 8:
// 1792 quarts each way). The lattice is the same for all places of a world.
// What the coarse mask leaves out is most of what parts a river: of the places at the origin with 4.3 M or more by STEP
// 16 MASK 64, .88 have an estimate as large as a real 3.6M+ river's (at 80% of these kept); by STEP 8 MASK 16 with the
// octaves up to -5 .09. So a second contour flood with the finer lattice before the exact count.
constexpr int COCTS = 28, CMASKS = 5;
// per block at work: every tile's five masks (kept: a tile is often reached again)
struct ContourRoom {
    uint32_t *lock;
    unsigned long long *masks, *seen;
    uint16_t *ring;
    uint8_t *cnt;
    int n, sms;
};
// N values of an octave along x, u quarts apart (X, Z, dX: fixed point, the octave's offsets added), added to acc: the
// lattice corners of the row are folded along z once each
template <int N>
__device__ __forceinline__ void contour_line(const uint8_t *p, const Oct &o, const Grad &G, uint64_t X, uint64_t dX, uint64_t Z,
                                             int *acc) {
    const int sh = o.sh;
    int iz, ix;
    float fz, fx;
    split(Z, sh, iz, fz);
    const float tz = ffade(fz), fz1 = fz - 1.f, fy = o.fy, fy1 = fy - 1.f, vy = o.vy;
    auto column = [&](int i, float &A, float &B) { // its part at x from the corner: A + B x
        const int a = p[i & 255] + o.iy, b0 = p[a & 255] + iz, b1 = p[(a + 1) & 255] + iz, g00 = p[b0 & 255] & 15,
                  g01 = p[(b0 + 1) & 255] & 15, g10 = p[b1 & 255] & 15, g11 = p[(b1 + 1) & 255] & 15;
        const float2 u0 = G.xz[g00], v0 = G.xz[g10], u1 = G.xz[g01], v1 = G.xz[g11];
        const float k0 = mix1(vy, fmaf(u0.y, fz, G.y[g00] * fy), fmaf(v0.y, fz, G.y[g10] * fy1)),
                    k1 = mix1(vy, fmaf(u1.y, fz1, G.y[g01] * fy), fmaf(v1.y, fz1, G.y[g11] * fy1));
        A = mix1(tz, k0, k1);
        B = mix1(tz, mix1(vy, u0.x, v0.x), mix1(vy, u1.x, v1.x));
    };
    float A0, B0, A1, B1;
    split(X, sh, ix, fx);
    column(ix, A0, B0);
    column(ix + 1, A1, B1);
    for (int c = 0;;) {
        const int at = ix;
        do {
            atomicAdd(&acc[c], fix(o.w * mix1(ffade(fx), fmaf(B0, fx, A0), fmaf(B1, fx - 1.f, A1))));
            X += dX;
            c++;
            if (c < N) split(X, sh, ix, fx);
        } while (c < N && ix == at);
        if (c >= N) break;
        if (ix == at + 1) {
            A0 = A1;
            B0 = B1;
        } else column(ix, A0, B0);
        column(ix + 1, A1, B1);
    }
}
// seeds: the jobs' worlds by the contour's own list of octaves (rs: that rule), or null: each block makes its own (a
// place a world); step: STEP; maskstep: MASK; near: the squares within so many of the place's own all start the flood
template <int CWARPS, bool GSEEN, int CTW = 28>
__global__ void k_contour(int rs, const uint8_t *table, const SeedNoise *seeds, const uint64_t *worlds, int scheme,
                          const SharePlace *places, int step, int maskstep, int near, ContourRoom S, FloodResult *out,
                          ContourMore *more) {
    constexpr int CTILES = CTW * CTW, CWORDS = (CTILES + 31) / 32;
    __shared__ uint32_t permw[COCTS * 64];
    __shared__ Oct oct[COCTS];
    __shared__ Grad grad;
    __shared__ unsigned long long seen_here[GSEEN ? 1 : CTILES];
    __shared__ uint8_t cnt_here[GSEEN ? 1 : CTILES];
    __shared__ uint16_t ring_here[GSEEN ? 1 : CTILES];
    __shared__ uint32_t queued[CWORDS], known[CWORDS], tail;
    __shared__ int acc[CWARPS][81], node[CWARPS][4][25];
    __shared__ __align__(8) uint8_t rows[CWARPS][CMASKS][8];
    __shared__ int cells, minx, maxx, minz, maxz, edge, slot, best, pick[5];
    __shared__ uint32_t least[4];
    const uint8_t *perm = reinterpret_cast<const uint8_t *>(permw);
    const int t = threadIdx.x, wp = t >> 5, l = t & 31;
    const SharePlace place = places[blockIdx.x];
    FloodResult &res = out[blockIdx.x];
    // (the weirdness is the last of the noises: its octaves end the list)
    const int no = R.octaves, wb = R.noise[5].base, wn = R.noise[5].noct, nw = 2 * wn, nm = no - nw;
    if (!seeds) {
        for (int q = t; q < no; q += 32 * CWARPS) make_octave(rs, worlds[place.seed], scheme, q, permw + q * 64, oct[q], 0);
    } else {
        const SeedNoise &s = seeds[place.seed];
        const uint32_t *src = reinterpret_cast<const uint32_t *>(s.p);
        for (int w = t; w < no * 64; w += 32 * CWARPS) permw[w] = src[w];
        if (t < no) oct[t] = s.o[t];
        if (32 * CWARPS < COCTS)
            for (int q = t + 32 * CWARPS; q < no; q += 32 * CWARPS) oct[q] = s.o[q];
    }
    if (t < 16) {
        grad.xz[t] = make_float2(GRAD[t][0], GRAD[t][2]);
        grad.y[t] = GRAD[t][1];
    }
    // the window's corner: on multiples of a tile
    const int tw = 8 * step, side = CTW / 2 * tw, bx = (place.x >= 0 ? place.x / tw : -((-place.x + tw - 1) / tw)) * tw - side,
              bz = (place.z >= 0 ? place.z / tw : -((-place.z + tw - 1) / tw)) * tw - side;
    const int c0 = (place.x - bx) / step, r0 = (place.z - bz) / step; // the place's own square
    // points between nodes of the coarse lattice (2, 4 or 8), nodes a side of a tile (5, 3 or 2)
    const int per = maskstep / step, nn = 8 / per + 1;
    if (t == 0) {
        tail = 0;
        cells = edge = 0;
        best = -1;
        minx = minz = 1 << 20;
        maxx = maxz = -1;
        slot = take_slot(S.lock, S.n, S.sms);
    }
    __syncthreads();
    // (the squares reached, a tile a word; how many of a tile's count; the tiles to do)
    unsigned long long *seen = GSEEN ? S.seen + size_t(slot) * CTILES : seen_here;
    uint8_t *cnt = GSEEN ? S.cnt + size_t(slot) * CTILES : cnt_here;
    uint16_t *ring = GSEEN ? S.ring + size_t(slot) * CTILES : ring_here;
    for (int i = t; i < CTILES; i += 32 * CWARPS) {
        seen[i] = 0;
        cnt[i] = 0;
    }
    for (int i = t; i < CWORDS; i += 32 * CWARPS) queued[i] = known[i] = 0;
    __syncthreads();
    // the squares it starts from (one that no line crosses reaches nothing)
    if (t == 0)
        for (int b = (r0 - near) >> 3; b <= (r0 + near) >> 3; b++)
            for (int a = (c0 - near) >> 3; a <= (c0 + near) >> 3; a++) {
                const int q = b * CTW + a;
                unsigned long long v = 0;
                for (int j = 0; j < 64; j++)
                    if (abs(a * 8 + (j & 7) - c0) <= near && abs(b * 8 + (j >> 3) - r0) <= near) v |= 1ULL << j;
                seen[q] = v;
                ring[tail++] = uint16_t(q);
                queued[q >> 5] |= 1u << (q & 31);
            }
    __syncthreads();
    // (the rule's place for a weirdness of 0)
    unsigned long long *masks = S.masks + size_t(slot) * CTILES * CMASKS;
    const RuleAxis &wa = R.axis[4];
    bool nowhere;
    const int still = classify_float(wa, 0.f, nowhere) * wa.stride;
    float eps = 1.f;
    for (int k = 0; k < wa.n; k++) {
        const float v = fabsf(float(wa.t[k]) * 1e-4f);
        if (v > .02f && v < eps) eps = v;
    } // the band's half width
    auto push = [&](int q, unsigned long long bits) {
        if (!bits) return;
        const unsigned long long old = atomicOr(&seen[q], bits);
        if (!(bits & ~old)) return;
        const uint32_t b = 1u << (q & 31);
        if (!(atomicOr(&queued[q >> 5], b) & b)) ring[atomicAdd(&tail, 1u) % CTILES] = uint16_t(q);
    };
    uint32_t h = 0;
    while (true) {
        __syncthreads();
        const int m = int(tail - h) < CWARPS ? int(tail - h) : CWARPS;
        __syncthreads();
        if (m <= 0) break;
        const bool on = wp < m;
        const int q = on ? ring[(h + wp) % CTILES] : 0, tx = q % CTW, tz = q / CTW;
        const bool fresh = on && !(known[q >> 5] >> (q & 31) & 1);
        h += m;
        const int px = bx + tx * tw, pz = bz + tz * tw;
        if (fresh)
            for (int i = l; i < 81; i += 32) acc[wp][i] = 0;
        if (fresh)
            for (int i = l; i < 100; i += 32) node[wp][i / 25][i % 25] = 0;
        __syncthreads();
        if (fresh) {
            // (the short octaves first: lines of one kind together)
            for (int it = l; it < nw * 9; it += 32) {
                const int g = it / 9, r = it - 9 * g, k = wb + (g & 1) * wn + (wn - 1 - (g >> 1)), s = oct[k].side;
                contour_line<9>(perm + k * 256, oct[k], grad, along(px, s, 0) + oct[k].x, along(step, s, 0),
                                along(pz + r * step, s, 0) + oct[k].z, &acc[wp][r * 9]);
            }
            for (int it = l; it < nm * nn; it += 32) {
                const int k = it / nn, r = it - nn * k, s = oct[k].side, a = oct[k].ax;
                if (a > 3) continue;
                if (nn == 5)
                    contour_line<5>(perm + k * 256, oct[k], grad, along(px, s, 0) + oct[k].x, along(maskstep, s, 0),
                                    along(pz + r * maskstep, s, 0) + oct[k].z, &node[wp][a][r * 5]);
                else if (nn == 3)
                    contour_line<3>(perm + k * 256, oct[k], grad, along(px, s, 0) + oct[k].x, along(maskstep, s, 0),
                                    along(pz + r * maskstep, s, 0) + oct[k].z, &node[wp][a][r * 5]);
                else
                    contour_line<2>(perm + k * 256, oct[k], grad, along(px, s, 0) + oct[k].x, along(maskstep, s, 0),
                                    along(pz + r * maskstep, s, 0) + oct[k].z, &node[wp][a][r * 5]);
            }
        }
        __syncthreads();
        if (fresh) {
            // 81 points a bit each: the weirdness under 0, in the band, the other channels let the target be
            uint32_t sg[3], bd[3], in[3];
            for (int j = 0; j < 3; j++) {
                const int p = l + 32 * j;
                bool s = false, b = false, i = false;
                if (p < 81) {
                    const float w = float(acc[wp][p]) * UNFIX;
                    s = w < 0.f;
                    b = fabsf(w) < eps;
                    const int r = p / 9, c = p - 9 * r, u = min(c / per, nn - 2), v = min(r / per, nn - 2);
                    const float fx = float(c - u * per) / float(per), fz = float(r - v * per) / float(per);
                    int k = still;
                    i = true;
                    for (int a = 0; a < 4; a++) {
                        const RuleAxis &ax = R.axis[a];
                        if (ax.n == 0) continue;
                        const int *g = &node[wp][a][v * 5 + u];
                        const float y = mix1(fz, mix1(fx, float(g[0]), float(g[1])), mix1(fx, float(g[5]), float(g[6]))) * UNFIX;
                        bool nr;
                        const int e = classify_float(ax, y, nr);
                        if (ax.dead >> e & 1) {
                            i = false;
                            break;
                        }
                        k += e * ax.stride;
                    }
                    if (i) i = __ldg(table + k) != 0;
                }
                sg[j] = __ballot_sync(0xffffffffu, s);
                bd[j] = __ballot_sync(0xffffffffu, b);
                in[j] = __ballot_sync(0xffffffffu, i);
            }
            // a row of squares: which of their edges carry the band (left, right, top, bottom), which points of theirs count
            if (l < 8) {
                auto row = [](const uint32_t *v, int r) {
                    const int b = 9 * r, w = b >> 5;
                    return int(__funnelshift_rc(v[w], w < 2 ? v[w + 1] : 0u, b & 31)) & 511;
                };
                const int s0 = row(sg, l), s1 = row(sg, l + 1), b0 = row(bd, l), b1 = row(bd, l + 1), i0 = row(in, l),
                          i1 = row(in, l + 1);
                const int down = ((s0 ^ s1) | b0 | b1) & i0 & i1,
                          top = ((s0 ^ (s0 >> 1)) | b0 | (b0 >> 1)) & i0 & (i0 >> 1) & 255,
                          bottom = ((s1 ^ (s1 >> 1)) | b1 | (b1 >> 1)) & i1 & (i1 >> 1) & 255;
                rows[wp][0][l] = uint8_t(down);
                rows[wp][1][l] = uint8_t(down >> 1);
                rows[wp][2][l] = uint8_t(top);
                rows[wp][3][l] = uint8_t(bottom);
                rows[wp][4][l] = uint8_t(b0 & i0);
            }
        }
        __syncthreads();
        if (on && l == 0) {
            unsigned long long M[CMASKS];
            if (fresh) {
                for (int i = 0; i < CMASKS; i++)
                    M[i] = masks[size_t(q) * CMASKS + i] = *reinterpret_cast<unsigned long long *>(rows[wp][i]);
                atomicOr(&known[q >> 5], 1u << (q & 31));
            } else
                for (int i = 0; i < CMASKS; i++) M[i] = masks[size_t(q) * CMASKS + i];
            const unsigned long long left = M[0], right = M[1], up = M[2], down = M[3];
            atomicAnd(&queued[q >> 5], ~(1u << (q & 31)));
            __threadfence_block();
            unsigned long long v = atomicOr(&seen[q], 0ULL) & (left | right | up | down);
            for (unsigned long long w = 0; w != v;) {
                w = v;
                v |= ((v & right & ~COL7) << 1) | ((v & left & ~COL0) >> 1) | ((v & down) << 8) | ((v & up) >> 8);
                v |= ((v & right & ~COL7) << 1) | ((v & left & ~COL0) >> 1);
            }
            if (v) {
                atomicOr(&seen[q], v);
                const unsigned long long c = v & M[4];
                const int n = __popcll(c), was = cnt[q];
                if (n != was) {
                    cnt[q] = uint8_t(n);
                    atomicAdd(&cells, n - was);
                    unsigned long long r = c | c >> 32;
                    r |= r >> 16;
                    r |= r >> 8;
                    const uint32_t cols = uint32_t(r) & 255;
                    atomicMin(&minx, tx * 8 + __ffs(cols) - 1);
                    atomicMax(&maxx, tx * 8 + 31 - __clz(cols));
                    atomicMin(&minz, tz * 8 + (__ffsll(c) - 1) / 8);
                    atomicMax(&maxz, tz * 8 + (63 - __clzll(c)) / 8);
                }
                const unsigned long long e = v & right & COL7, w = v & left & COL0, n0 = v & up & 255ULL,
                                         s0 = v & down & (255ULL << 56);
                if ((e && tx == CTW - 1) || (w && tx == 0) || (n0 && tz == 0) || (s0 && tz == CTW - 1)) edge = 1;
                if (tx < CTW - 1) push(q + 1, e >> 7);
                if (tx > 0) push(q - 1, w << 7);
                if (tz > 0) push(q - CTW, n0 << 56);
                if (tz < CTW - 1) push(q + CTW, s0 >> 56);
            }
        }
    }
    // Where the exact count can start: a point in the band with the most others beside it, in the tile that has the
    // most of them among 32 that were reached around half way (what lies near the start may be a scrap beside the
    // river), and the same around 3/4, 1/4, 5/8 and 3/8 of the way: with the shift noise one in four lies in a
    // fragment. And the component's name: the least of a hash over its tiles and what it holds of them, by four hashes:
    // two floods of one component, from other places of its world, have at least one in common, whatever their windows
    // leave out; two components never
    if (cells > 0) {
        const uint32_t all = tail < uint32_t(CTILES) ? tail : uint32_t(CTILES);
        const uint8_t eighth[5] = {4, 6, 2, 5, 3};
        for (int k = 0; k < 5; k++) {
            if (t == 0) best = -1;
            __syncthreads();
            const uint32_t mid = all * eighth[k] / 8, from = mid > 16 ? mid - 16 : 0;
            if (t < 32 && from + t < all) {
                const int q = ring[from + t];
                if (cnt[q]) atomicMax(&best, int(cnt[q]) << 16 | q);
            }
            __syncthreads();
            if (t == 0) pick[k] = best;
            __syncthreads();
        }
        if (t < 4) least[t] = 0xffffffffu;
        __syncthreads();
        for (int q = t; q < CTILES; q += 32 * CWARPS)
            if (cnt[q]) {
                const uint64_t c = mix64(seen[q] & masks[size_t(q) * CMASKS + 4] ^
                                         mix64(uint64_t(uint32_t(bx / tw + q % CTW)) << 32 | uint32_t(bz / tw + q / CTW)));
                atomicMin(&least[0], uint32_t(c));
                atomicMin(&least[1], uint32_t(c >> 32));
                const uint64_t d = mix64(c);
                atomicMin(&least[2], uint32_t(d));
                atomicMin(&least[3], uint32_t(d >> 32));
            }
        __syncthreads();
        if (t < 5) {
            int q = pick[t] & 0xffff;
            if (pick[t] < 0) {
                q = 0;
                while (!cnt[q]) q++;
            }
            const unsigned long long c = seen[q] & masks[size_t(q) * CMASKS + 4];
            int k = 0, top = -1;
            for (unsigned long long r = c; r; r &= r - 1) {
                const int i = __ffsll(r) - 1;
                unsigned long long b = 1ULL << i;
                b |= (b & ~COL7) << 1 | (b & ~COL0) >> 1;
                b |= b << 8 | b >> 8;
                const int n = __popcll(b & c);
                if (n > top) {
                    top = n;
                    k = i;
                }
            }
            more[blockIdx.x].x[t] = bx + ((q % CTW) * 8 + (k & 7)) * step;
            more[blockIdx.x].z[t] = bz + ((q / CTW) * 8 + (k >> 3)) * step;
        }
        if (t < 4) more[blockIdx.x].id[t] = least[t];
        __threadfence();
        __syncthreads();
    }
    if (t == 0) {
        for (int i = 0; i < 6; i++) res.cells[i] = 0;
        res.steps = 1;
        res.edge = edge;
        res.flags = 0;
        res.cells[0] = uint32_t(cells);
        res.cells[1] = tail;
        res.x = place.x;
        res.z = place.z;
        if (cells > 0) {
            res.x = more[blockIdx.x].x[0];
            res.z = more[blockIdx.x].z[0];
            res.minx = bx + minx * step;
            res.maxx = bx + maxx * step;
            res.minz = bz + minz * step;
            res.maxz = bz + maxz * step;
        } else {
            res.minx = res.maxx = place.x;
            res.minz = res.maxz = place.z;
        }
        __threadfence();
        atomicExch(&S.lock[slot], 0u);
    }
}
