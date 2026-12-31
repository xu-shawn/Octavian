// tools/fit/patchfit.cpp: what the climate looks like inside large patches, against the same worlds anywhere else: the data for
// an anywhere scan's score (tools/fit/blurfit.py fits it). Per patch (a line "seed x z", quarts, on stdin): the patch is
// flooded on a lattice; every octave (both stacks, times the noise's factor) is averaged over its cells; then K random
// places of the same world, the octaves averaged over a disc of the same area. One CSV line each: kind (1 patch, 0
// random), seed, cells, centre x, z, then the octaves. With widths (quarts): every octave again as a Gaussian of that
// width centred on the place sees it (a column t-10@512), what a blurred table of the scan holds there (tools/fit/blurfit.py).
// usage: patchfit BIOME STEP HALF K [WIDTH,WIDTH,...] < places      build: g++ -O3 -march=native -ffp-contract=off
//                                                                   -std=c++20 -Icore
#include "measure.hpp"
#include "flood.hpp"
#include "tables.hpp"
#include <cstdio>
using namespace octavian;
int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: patchfit BIOME[:Y] STEP HALF K [WIDTH,...] < places\n");
        return 2;
    }
    std::vector<double> widths;
    if (argc > 5)
        for (const char *q = argv[5]; *q;) {
            char *e;
            widths.push_back(strtod(q, &e));
            q = *e ? e + 1 : e;
        }
    std::string b = argv[1];
    int y = 256;
    if (const auto c = b.find(':'); c != std::string::npos) {
        y = std::stoi(b.substr(c + 1));
        b = b.substr(0, c);
    }
    const Target T(biome_id(b), y);
    const int step = atoi(argv[2]), half = atoi(argv[3]), K = atoi(argv[4]);
    const Channel ch[5] = {Temperature, Humidity, Continentalness, Erosion, Weirdness};
    const char *cn = "thcew";
    std::vector<std::pair<int, int>> oc;
    printf("kind,seed,cells,x,z");
    for (int c = 0; c < 5; c++) {
        const OctavePlan p(CONFIGS[SB][ch[c]]);
        for (int j = 0; j < p.n; j++)
            if (p.number[j] <= -5) {
                oc.push_back({c, j});
                printf(",%c%d", cn[c], p.number[j]);
            }
    }
    for (double w : widths)
        for (const auto &o : oc) printf(",%c%d@%.0f", cn[o.first], OctavePlan(CONFIGS[SB][ch[o.first]]).number[o.second], w);
    puts("");
    Sampler s;
    std::vector<uint8_t> st;
    std::vector<int> stack;
    long long seed;
    int x, z;
    Random rng(12345);
    while (scanf("%lld %d %d", &seed, &x, &z) == 3) {
        s.reset(uint64_t(seed), SB);
        s.build_all();
        auto pred = [&](int a, int c) { return T.state(s, a, c); };
        const Area ar = lattice_flood(pred, x, z, step, half, st, stack, true);
        if (ar.cells < 20) continue;
        const int n = 2 * half + 1;
        std::vector<std::pair<int, int>> pts;
        double cx = 0, cz = 0;
        for (int j = 0; j < n; j++)
            for (int i = 0; i < n; i++)
                if (st[size_t(j) * n + i] == 3) {
                    pts.push_back({x + (i - half) * step, z + (j - half) * step});
                    cx += pts.back().first;
                    cz += pts.back().second;
                }
        cx /= pts.size();
        cz /= pts.size();
        auto out = [&](int kind, double px, double pz, const std::vector<std::pair<int, int>> &P) {
            printf("%d,%lld,%zu,%.0f,%.0f", kind, seed, P.size(), px, pz);
            for (const auto &o : oc) {
                const NormalNoise &N = s.get(ch[o.first]);
                double v = 0;
                for (const auto &p : P) v += N.sample_part(p.first, p.second, o.second, o.second + 1);
                printf(",%.4f", v / P.size());
            }
            for (double w : widths) { // 19 x 19 points, a third of the width apart
                std::vector<double> v(oc.size(), 0.);
                double sum = 0;
                for (int j = -9; j <= 9; j++)
                    for (int i = -9; i <= 9; i++) {
                        const double g = std::exp(-(i * i + j * j) / 18.);
                        sum += g;
                        const int qx = int(std::lround(px + i * w / 3)), qz = int(std::lround(pz + j * w / 3));
                        for (size_t o = 0; o < oc.size(); o++)
                            v[o] += g * s.get(ch[oc[o].first]).sample_part(qx, qz, oc[o].second, oc[o].second + 1);
                    }
                for (double a : v) printf(",%.5f", a / sum);
            }
            puts("");
        };
        out(1, cx, cz, pts);
        const double r = std::sqrt(pts.size() / 3.14159265) * step;
        for (int k = 0; k < K; k++) {
            const int qx = int(rng.bounded(14000000)) - 7000000, qz = int(rng.bounded(14000000)) - 7000000;
            std::vector<std::pair<int, int>> P;
            for (int j = 0; j < 40; j++) {
                const double a = j * 2.399963, d = r * std::sqrt((j + .5) / 40);
                P.push_back({qx + int(d * std::cos(a)), qz + int(d * std::sin(a))});
            }
            out(0, qx, qz, P);
        }
    }
}
