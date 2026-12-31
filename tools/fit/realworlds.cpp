// tools/fit/realworlds.cpp: real seeds in core/synth.hpp's format, so that what is made for synthetic worlds
// (originfeat synth, countfeat synth, bin/origin_synth) works on patches that a search found: for biomes whose large
// patches the sampler does not give, or to hold its worlds against real ones.
//   cells=K [step=S rng=R threads=N]: patches from anywhere in the world as (0, 0) sees them. Each line's place is
//   flooded on a lattice of S quarts (8), and K random cells of its patch are printed as "seed,x,z,M blocks2,line"
//   instead of the worlds: with such a cell at the origin the patch is what a (0, 0) search meets, as an octave's place
//   in x and z is even over the seeds (a patch of n cells counts n times in a (0, 0) search: here K times, so keep the
//   sizes close)
// usage: realworlds BIOME Y OUT.bin [cells=K ..] < lines "seed[,x,z]" (quarts from the origin, 0 0 if left out; other
// columns after a further comma are not read; lines that do not begin with a number are passed over)
#include "biome.hpp"
#include "climate.hpp"
#include "flood.hpp"
#include "gate.hpp"
#include "synth.hpp"
#include <atomic>
#include <cmath>
#include <memory>
#include <random>
#include <string>
#include <thread>
using namespace octavian;
int main(int argc, char **argv) {
    if (argc < 4 || biome_id(argv[1]) < 0) {
        fprintf(stderr, "usage: realworlds BIOME Y OUT.bin < seeds\n");
        return 2;
    }
    int cells = 0, step = 8, nt = 4;
    uint64_t rng = 1;
    for (int i = 4; i < argc; i++) {
        const std::string a = argv[i];
        const size_t e = a.find('=');
        const std::string k = a.substr(0, e);
        const double v = e == std::string::npos ? 0 : atof(a.c_str() + e + 1);
        if (k == "cells") cells = int(v);
        else if (k == "step") step = int(v);
        else if (k == "threads") nt = int(v);
        else if (k == "rng") rng = uint64_t(v);
        else {
            fprintf(stderr, "unknown %s\n", a.c_str());
            return 2;
        }
    }
    if (cells > 0) {
        struct Place {
            long long seed;
            int x, z;
        };
        std::vector<Place> P;
        char l[512];
        while (fgets(l, sizeof l, stdin)) {
            long long s;
            double x = 0, z = 0;
            if (sscanf(l, "%lld,%lf,%lf", &s, &x, &z) >= 1) P.push_back({s, int(x), int(z)});
        }
        const Target T(biome_id(argv[1]), atoi(argv[2]));
        std::vector<std::string> out(P.size());
        std::atomic<size_t> next{0};
        std::vector<std::thread> th;
        const int half = 8800 / step, n = 2 * half + 1;
        for (int t = 0; t < nt; t++)
            th.emplace_back([&] {
                auto s = std::make_unique<Sampler>();
                std::vector<uint8_t> st;
                std::vector<int> stack;
                for (size_t i; (i = next++) < P.size();) {
                    s->reset(uint64_t(P[i].seed), SB);
                    s->build_all();
                    const Area a = lattice_flood([&](int x, int z) { return T.state(*s, x, z); }, P[i].x, P[i].z, step, half, st,
                                                 stack, true, false);
                    std::vector<int> c;
                    for (size_t k = 0; k < st.size(); k++)
                        if (st[k] == 3) c.push_back(int(k));
                    std::mt19937_64 g(rng * 1000003 + uint64_t(P[i].seed));
                    char b[160];
                    for (int k = 0; k < cells && !c.empty(); k++) {
                        const int q = c[g() % c.size()];
                        snprintf(b, sizeof b, "%lld,%d,%d,%.6g,%zu\n", P[i].seed, P[i].x + (q % n - half) * step,
                                 P[i].z + (q / n - half) * step, a.cells * step * step * 16e-6, i);
                        out[i] += b;
                    }
                }
            });
        for (auto &t : th) t.join();
        for (auto &o : out) fputs(o.c_str(), stdout);
        return 0;
    }
    std::vector<SynthWorld> W;
    char line[512];
    auto wrap = [](double v) { return v - 256 * std::floor(v / 256); };
    while (fgets(line, sizeof line, stdin)) {
        long long seed;
        double x = 0, z = 0;
        if (sscanf(line, "%lld,%lf,%lf", &seed, &x, &z) < 1) continue;
        uint64_t lo, hi;
        world_halves(uint64_t(seed), lo, hi);
        W.emplace_back();
        SynthWorld &w = W.back();
        for (int c = 0; c < 6; c++) {
            const NoiseRoots r = noise_roots(lo, hi, CONFIGS[SB][c]);
            const OctavePlan plan(CONFIGS[SB][c]);
            for (int side = 0; side < 2; side++)
                for (int j = 0; j < SYNTH_N[c]; j++) {
                    Perlin p;
                    p.init(octave_random(r, side, plan.number[j]), 1, 1);
                    SynthOct &o = w.o[synth_index(c, side, j)];
                    const double f = plan.frequency[j] * (side ? 337. / 331. : 1.);
                    for (int e = 0; e < 256; e++) o.p[e] = uint8_t(p.permutation[e]);
                    o.ox = x == 0 ? p.ox : wrap(p.ox + x * f);
                    o.oy = p.oy;
                    o.oz = z == 0 ? p.oz : wrap(p.oz + z * f);
                }
        }
    }
    if (!synth_save(argv[3], biome_id(argv[1]), atoi(argv[2]), W)) {
        fprintf(stderr, "cannot write %s\n", argv[3]);
        return 1;
    }
    fprintf(stderr, "%zu worlds\n", W.size());
}
