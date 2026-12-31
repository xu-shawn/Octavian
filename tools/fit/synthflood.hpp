// tools/fit/synthflood.hpp: lattice floods of synthetic worlds (core/synth.hpp) on a CPU, 8 x 8 cells at a time: what
// the CPU build of tools/fit/cardsample.cpp measures patches with. Include after core/biome.hpp and core/synth.hpp,
// using namespace octavian.
#pragma once
#include <array>
#include <vector>
static OctavePlan PLAN[6] = {OctavePlan(CONFIGS[SB][0]), OctavePlan(CONFIGS[SB][1]), OctavePlan(CONFIGS[SB][2]),
                             OctavePlan(CONFIGS[SB][3]), OctavePlan(CONFIGS[SB][4]), OctavePlan(CONFIGS[SB][5])};
// ---- climates on a lattice, 8 x 8 cells at a time. On y = 0 an octave is a 2-D gradient noise whose corner (ix, iz)
// has the value A x + B z + C.
static const float GX[16] = {1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0, 1, 0, -1, 0},
                   GY[16] = {1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1},
                   GZ[16] = {0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1, 0, 1, 0, -1};
static inline float ffade(float t) { return t * t * t * (t * (t * 6.f - 15.f) + 10.f); }
static void add_octave(const SynthOct &o, double fs, float weight, int64_t x0, int64_t z0, int step, float *out) {
    const double d = step * fs;
    float fx[8], tx[8], fz[8], tz[8];
    int kx[8], kz[8], cols[16], rows[16], nx, nz;
    auto axis = [&](double at, float *f, float *t, int *k, int *list, int &n) {
        int cell[8];
        for (int i = 0; i < 8; i++) {
            const double v = at + i * d, b = std::floor(v);
            cell[i] = int(int64_t(b) & 0xffffff);
            f[i] = float(v - b);
            t[i] = ffade(f[i]);
        }
        if (d <= 1) {
            const int c0 = cell[0];
            for (int i = 0; i < 8; i++) k[i] = (cell[i] - c0) & 0xffffff;
            n = k[7] + 2;
            for (int i = 0; i < n; i++) list[i] = c0 + i;
        } else {
            n = 16;
            for (int i = 0; i < 8; i++) {
                k[i] = 2 * i;
                list[2 * i] = cell[i];
                list[2 * i + 1] = cell[i] + 1;
            }
        }
    };
    axis(x0 * fs + o.ox, fx, tx, kx, cols, nx);
    axis(z0 * fs + o.oz, fz, tz, kz, rows, nz);
    const int iy = int(o.oy) & 255;
    const float fy = float(o.oy - std::floor(o.oy)), ty = ffade(fy), e0 = 1 - ty, e1 = ty, c0 = e0 * fy, c1 = e1 * (fy - 1);
    alignas(32) float U[16][8], V[16][8];
    int h0[16], h1[16];
    for (int a = 0; a < nx; a++) {
        const int q = o.p[cols[a] & 255] + iy;
        h0[a] = o.p[q & 255];
        h1[a] = o.p[(q + 1) & 255];
    }
    for (int b = 0; b < nz; b++) {
        float A[16], B[16], C[16];
        for (int a = 0; a < nx; a++) {
            const int g = o.p[(h0[a] + rows[b]) & 255] & 15, h = o.p[(h1[a] + rows[b]) & 255] & 15;
            A[a] = e0 * GX[g] + e1 * GX[h];
            B[a] = e0 * GZ[g] + e1 * GZ[h];
            C[a] = c0 * GY[g] + c1 * GY[h];
        }
        for (int i = 0; i < 8; i++) {
            const int a = kx[i];
            const float u0 = A[a] * fx[i] + C[a], u1 = A[a + 1] * (fx[i] - 1) + C[a + 1];
            U[b][i] = u0 + tx[i] * (u1 - u0);
            V[b][i] = B[a] + tx[i] * (B[a + 1] - B[a]);
        }
    }
    for (int j = 0; j < 8; j++) {
        const float *u0 = U[kz[j]], *v0 = V[kz[j]], *u1 = U[kz[j] + 1], *v1 = V[kz[j] + 1], z = fz[j], t = tz[j];
        float *q = out + 8 * j;
        for (int i = 0; i < 8; i++) {
            const float lo = u0[i] + v0[i] * z, hi = u1[i] + v1[i] * (z - 1);
            q[i] += weight * (lo + t * (hi - lo));
        }
    }
}

// the entries of an octave's permutation that its values inside the box read
static int used_entries(const SynthOct &o, double fs, const int *box, bool *used) {
    const double x0 = std::floor(box[0] * fs + o.ox), x1 = std::floor(box[1] * fs + o.ox) + 1,
                 z0 = std::floor(box[2] * fs + o.oz), z1 = std::floor(box[3] * fs + o.oz) + 1;
    if (x1 - x0 > 100 || z1 - z0 > 200) {
        for (int i = 0; i < 256; i++) used[i] = true;
        return 256;
    }
    for (int i = 0; i < 256; i++) used[i] = false;
    const int ix = int(int64_t(x0) & 255), nx = int(x1 - x0) + 1, iz = int(int64_t(z0) & 255), nz = int(z1 - z0) + 1,
              iy = int(o.oy) & 255;
    for (int a = 0; a < nx; a++) {
        const int i = (ix + a) & 255;
        used[i] = true;
        for (int e = 0; e < 2; e++) {
            const int k = (o.p[i] + iy + e) & 255;
            used[k] = true;
            const int h = o.p[k];
            for (int b = 0; b < nz; b++) used[(h + iz + b) & 255] = true;
        }
    }
    int n = 0;
    for (int i = 0; i < 256; i++) n += used[i];
    return n;
}

struct Flooder {
    const Target &t;
    float wscale;
    static constexpr int M = 512; // tiles a side
    std::vector<int> slot = std::vector<int>(M * M, -1);
    std::vector<int> used;
    std::vector<std::array<uint8_t, 64>> tiles;
    std::vector<uint32_t> stack;
    // the cells that count (i, j packed), for the choice of a new origin
    std::vector<uint32_t> counted;
    int order[5] = {0, 1, 3, 2, 5};
    Flooder(const Target &t_, float w) : t(t_), wscale(w) {}
    void channel(const SynthWorld &w, int c, int64_t x0, int64_t z0, int step, float *v) const {
        for (int i = 0; i < 64; i++) v[i] = 0;
        for (int side = 0; side < 2; side++)
            for (int j = 0; j < SYNTH_N[c]; j++) {
                if (PLAN[c].frequency[j] * step > 0.51 && j > 0) break; // (cells shorter than two steps)
                add_octave(w.o[synth_index(c, side, j)], PLAN[c].frequency[j] * (side ? 337. / 331. : 1.),
                           float(PLAN[c].weight[j] * PLAN[c].factor), x0, z0, step, v);
            }
    }
    void make(const SynthWorld &w, int64_t x0, int64_t z0, int step, std::array<uint8_t, 64> &out) const {
        alignas(32) float v[6][64];
        bool in[64];
        for (bool &b : in) b = true;
        for (int c : order) {
            channel(w, c, x0, z0, step, v[c]);
            const float s = c == 5 ? wscale : 1.f;
            int any = 0;
            const float lo = float(std::max<int64_t>(t.lo[c], -100000)) - 1, hi = float(std::min<int64_t>(t.hi[c], 100000)) + 1;
            for (int i = 0; i < 64; i++) {
                v[c][i] *= s;
                const float q = 10000.f * v[c][i];
                in[i] = in[i] & (q > lo) & (q < hi);
                any += in[i];
            }
            if (!any) {
                out.fill(0);
                return;
            }
        }
        for (int i = 0; i < 64; i++) {
            if (!in[i]) {
                out[i] = 0;
                continue;
            }
            const float q[5] = {v[0][i], v[1][i], v[2][i], v[3][i], v[5][i]};
            out[i] = uint8_t(t.state_of(q));
        }
    }
    // cells counted from the origin on (step quarts a cell); state 0..2, bit 4: visited
    double flood(const SynthWorld &w, int step, bool conn8, uint64_t cap) {
        for (int s : used) slot[s] = -1;
        used.clear();
        tiles.clear();
        stack.clear();
        counted.clear();
        auto touch = [&](int i, int j) {
            if (i < 0 || j < 0 || i >= 8 * M || j >= 8 * M) return;
            int &s = slot[(j >> 3) * M + (i >> 3)];
            if (s < 0) {
                s = int(tiles.size());
                used.push_back((j >> 3) * M + (i >> 3));
                tiles.emplace_back();
                make(w, (int64_t((i & ~7)) - 4 * M) * step, (int64_t(j & ~7) - 4 * M) * step, step, tiles.back());
            }
            uint8_t &c = tiles[s][(j & 7) * 8 + (i & 7)];
            if (c == 0 || c & 4) return;
            if (c == 2) counted.push_back(uint32_t(j) << 16 | i);
            c |= 4;
            stack.push_back(uint32_t(j) << 16 | i);
        };
        touch(4 * M, 4 * M);
        while (!stack.empty() && counted.size() < cap) {
            const int i = stack.back() & 0xffff, j = stack.back() >> 16;
            stack.pop_back();
            touch(i - 1, j);
            touch(i + 1, j);
            touch(i, j - 1);
            touch(i, j + 1);
            if (conn8) {
                touch(i - 1, j - 1);
                touch(i + 1, j - 1);
                touch(i - 1, j + 1);
                touch(i + 1, j + 1);
            }
        }
        return double(counted.size()) * step * step * 16e-6; // M blocks^2
    }
    void box(int step, int *b) const { // what the last flood looked at
        int x0 = M, x1 = 0, z0 = M, z1 = 0;
        for (int u : used) {
            x0 = std::min(x0, u % M);
            x1 = std::max(x1, u % M);
            z0 = std::min(z0, u / M);
            z1 = std::max(z1, u / M);
        }
        b[0] = (x0 * 8 - 4 * M) * step;
        b[1] = (x1 * 8 + 7 - 4 * M) * step;
        b[2] = (z0 * 8 - 4 * M) * step;
        b[3] = (z1 * 8 + 7 - 4 * M) * step;
    }
};
