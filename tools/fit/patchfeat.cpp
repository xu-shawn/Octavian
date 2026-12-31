// tools/fit/patchfeat.cpp: the climate over real patches, for the whole-world scan's views (tools/fit/patchviews.py):
// every wide octave of the five channels, blurred by several widths, its value and its slope at the CENTROID of each
// patch (not at some cell of it) and at random places of the same worlds.
// patchfeat BIOME Y STEP HALF RANDOM BLUR1,BLUR2,.. (quarts) OUT < lines "seed x z" (quarts)
// OUT: a line of column names (CHANNEL OCTAVE @ BLUR v|x|z), then rows of 16-bit floats: kind (1 patch, 0 random
// place), patch, cells / 1000 on the lattice of STEP, ln of the spread, values; slopes in climate a BLUR
#include "measure.hpp"
#include "flood.hpp"
#include <cstdio>
#include <memory>
using namespace octavian;
static uint16_t half16(float f) { // (nearest, small ones to 0)
    uint32_t b;
    memcpy(&b, &f, 4);
    const uint32_t s = b >> 16 & 0x8000;
    int e = int(b >> 23 & 255) - 112;
    uint32_t m = b & 0x7fffff;
    if (e <= 0) {
        if (e < -10) return uint16_t(s);
        m |= 0x800000;
        const int k = 14 - e;
        return uint16_t(s | ((m + (1u << (k - 1))) >> k));
    }
    if (e >= 31) return uint16_t(s | 0x7c00);
    return uint16_t(s + (((uint32_t(e) << 23 | m) + 0x1000) >> 13));
}
int main(int argc, char **argv) {
    if (argc < 8) {
        fprintf(stderr, "patchfeat BIOME Y STEP HALF RANDOM BLURS OUT < lines \"seed x z\"\n");
        return 2;
    }
    const Target T(biome_id(argv[1]), atoi(argv[2]));
    const int step = atoi(argv[3]), half = atoi(argv[4]), K = atoi(argv[5]);
    std::vector<double> W;
    for (const char *q = argv[6]; *q;) {
        char *e;
        W.push_back(strtod(q, &e));
        q = *e ? e + 1 : e;
    }
    FILE *f = fopen(argv[7], "wb");
    if (!f || !biome_id(argv[1])) return 2;
    const Channel ch[5] = {Temperature, Humidity, Continentalness, Erosion, Weirdness};
    const char *cn = "thcew";
    struct O {
        int c, j;
        double cell;
    };
    std::vector<O> oc;
    std::string head = "kind id cells spread";
    for (int c = 0; c < 5; c++) {
        const OctavePlan p(CONFIGS[SB][ch[c]]);
        for (int j = 0; j < p.n; j++)
            if (p.number[j] <= -7 || (c == 4 && p.number[j] == -6)) {
                oc.push_back({c, j, std::ldexp(1., -p.number[j])});
                for (double w : W)
                    for (const char *s : {"v", "x", "z"}) {
                        char b[64];
                        snprintf(b, 64, " %c%d@%g%s", cn[c], p.number[j], w, s);
                        head += b;
                    }
            }
    }
    head += "\n";
    fwrite(head.data(), 1, head.size(), f);
    auto s = std::make_unique<Sampler>();
    std::vector<uint8_t> st;
    std::vector<int> stack;
    Random rng(12345);
    int id = 0;
    long long seed;
    int x, z;
    for (; scanf("%lld %d %d", &seed, &x, &z) == 3; id++) {
        s->reset(uint64_t(seed), SB);
        s->build_all();
        const Area ar = lattice_flood([&](int a, int c) { return T.state(*s, a, c); }, x, z, step, half, st, stack, true);
        if (ar.cells < 20) {
            fprintf(stderr, "patch %d: %d cells\n", id, int(ar.cells));
            continue;
        }
        const int n = 2 * half + 1;
        double cx = 0, cz = 0, m = 0, q2 = 0;
        for (int j = 0; j < n; j++)
            for (int i = 0; i < n; i++)
                if (st[size_t(j) * n + i] == 3) {
                    const double a = (i - half) * step, c = (j - half) * step;
                    cx += a;
                    cz += c;
                    q2 += a * a + c * c;
                    m++;
                }
        cx /= m;
        cz /= m;
        const double spread = std::sqrt(std::max(q2 / m - cx * cx - cz * cz, 1.) / 2);
        auto out = [&](int kind, double px, double pz) {
            std::vector<uint16_t> r{half16(float(kind)), half16(float(id)), half16(float(m / 1000)),
                                    half16(float(std::log(spread)))};
            for (auto &o : oc) {
                const NormalNoise &N = s->get(ch[o.c]);
                for (double w : W) {
                    double v = 0, vx = 0, vz = 0, sum = 0;
                    const double D = std::min(.5, .4 * o.cell / w);
                    if (w > 2.8 * o.cell) {
                        for (int i = 0; i < 3; i++) r.push_back(0);
                        continue;
                    } // (the card's tables do not take it)
                    const int R = int(std::ceil(3.4 / D));
                    for (int j = -R; j <= R; j++)
                        for (int i = -R; i <= R; i++) {
                            const double u = i * D, t = j * D, g = std::exp(-.5 * (u * u + t * t)),
                                         q = g * N.sample_part(px + u * w, pz + t * w, o.j, o.j + 1);
                            sum += g;
                            v += q;
                            vx += q * u;
                            vz += q * t;
                        }
                    for (double y : {v, vx, vz}) r.push_back(half16(float(y / sum)));
                }
            }
            fwrite(r.data(), 2, r.size(), f);
        };
        out(1, x + cx, z + cz);
        for (int k = 0; k < K; k++) out(0, int(rng.bounded(14000000)) - 7000000, int(rng.bounded(14000000)) - 7000000);
    }
    fclose(f);
    fprintf(stderr, "%d patches\n", id);
    return 0;
}
