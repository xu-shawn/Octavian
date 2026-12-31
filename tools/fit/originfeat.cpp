// tools/fit/originfeat.cpp: what the stages of a (0, 0) profile can see of a world, before any of its thresholds: for
// synthetic worlds that hold a patch of a wanted size at the origin (tools/fit/cardsample.cpp), or for random seeds
// that pass a gate (the background they must be told from). tools/fit/origin_fit.py reads it.
// usage: originfeat OUT RADIUS synth FILE.bin                                  RADIUS: quarts
//        originfeat OUT RADIUS gate PROFILE N [FIRST=6000000000000000]
//        originfeat OUT RADIUS random N                                        N random seeds, no gate
// OUT: one line of column names, then float32 rows. state: 1 if the shifted origin is the target. Per octave of 32
// quarts and longer (CHANNEL_OCTAVE) and stack k: p k (y-phase), x k, z k (the other two offsets' fractions), and m k r
// (r = 0 .. 5): its part of the noise averaged over the origin or 8 points on the circle of .25 .5 .75 1 1.5 RADIUS
// around it, r = 6 .. 10: weighed by a Gaussian of .4 .6 .9 1.3 1.8 RADIUS (a disc line's R:g; 0 where that is over 4.4
// of its cells); then, for a channel's first three octaves, q k d (d = 0 .. 7): its part at each point of the .75
// RADIUS circle.
#include "biome.hpp"
#include "climate.hpp"
#include "gate.hpp"
#include "look.hpp"
#include "profile.hpp"
#include "synth.hpp"
#include <cstring>
#include <memory>
#include <thread>
using namespace octavian;
int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: originfeat OUT RADIUS synth FILE | gate PROFILE N [FIRST] | random N\n");
        return 2;
    }
    const double radius = std::stod(argv[2]);
    const bool synth = !strcmp(argv[3], "synth");
    FILE *f = fopen(argv[1], "wb");
    if (!f) return 1;
    const double ring[6] = {0, .25, .5, .75, 1., 1.5}, wide[5] = {.4, .6, .9, 1.3, 1.8};
    const Channel CH[5] = {Temperature, Humidity, Continentalness, Erosion, Weirdness};
    const char *NAME = "thcew";
    std::string head = "state,";
    size_t cols = 1;
    for (int c = 0; c < 5; c++) {
        const OctavePlan plan(CONFIGS[SB][CH[c]]);
        for (int j = 0; j < plan.n && plan.number[j] <= -5; j++)
            for (int k = 0; k < 2; k++) {
                const std::string o = std::string(1, NAME[c]) + std::to_string(plan.number[j]) + "_", s = std::to_string(k);
                head += o + "p" + s + "," + o + "x" + s + "," + o + "z" + s + ",";
                cols += 3;
                for (int r = 0; r < 11; r++) {
                    head += o + "m" + s + std::to_string(r) + ",";
                    cols++;
                }
                if (j < 3)
                    for (int d = 0; d < 8; d++) {
                        head += o + "q" + s + std::to_string(d) + ",";
                        cols++;
                    }
            }
    }
    head.back() = '\n';
    fwrite(head.data(), 1, head.size(), f);
    auto fill = [&](Sampler &s, const Target &T, float *row) {
        *row++ = T.state(s, 0, 0) == 2;
        for (int c = 0; c < 5; c++) {
            const OctavePlan plan(CONFIGS[SB][CH[c]]);
            const NormalNoise &N = s.get(CH[c]);
            for (int j = 0; j < plan.n && plan.number[j] <= -5; j++)
                for (int k = 0; k < 2; k++) {
                    const Perlin &o = N.octave[k][j];
                    const double w = plan.weight[j] * plan.factor, g = plan.frequency[j] * (k ? 337. / 331. : 1.);
                    *row++ = float(o.fy);
                    *row++ = float(o.ox - std::floor(o.ox));
                    *row++ = float(o.oz - std::floor(o.oz));
                    for (int r = 0; r < 6; r++) {
                        const int n = r ? 8 : 1;
                        double v = 0;
                        for (int d = 0; d < n; d++)
                            v += o.sample(ring[r] * radius * std::cos(2 * M_PI * d / n) * g, 0,
                                          ring[r] * radius * std::sin(2 * M_PI * d / n) * g);
                        *row++ = float(w * v / n);
                    }
                    for (int r = 0; r < 5; r++)
                        *row++ = wide[r] * radius * plan.frequency[j] > 4.4
                                     ? 0.f
                                     : float(w * gauss_octave(o, wide[r] * radius, plan.frequency[j]));
                    if (j < 3)
                        for (int d = 0; d < 8; d++)
                            *row++ = float(w * o.sample(.75 * radius * std::cos(2 * M_PI * d / 8) * g, 0,
                                                        .75 * radius * std::sin(2 * M_PI * d / 8) * g));
                }
        }
    };
    if (synth) {
        const SynthFile S = synth_load(argv[4]);
        const Target T(S.biome, S.y);
        auto s = std::make_unique<Sampler>();
        std::vector<float> row(cols);
        for (const auto &w : S.worlds) {
            synth_fill(*s, w);
            fill(*s, T, row.data());
            fwrite(row.data(), 4, cols, f);
        }
    } else {
        const bool any = !strcmp(argv[3], "random");
        Profile P;
        if (any) P.biome = biome_id("plains");
        else P = Profile::load(argv[4]);
        const Target T(P.biome, P.y);
        const size_t want = std::stoul(argv[any ? 4 : 5]);
        const uint64_t first = !any && argc > 6 ? std::stoull(argv[6]) : 6000000000000000ull;
        uint64_t i = first;
        std::vector<uint64_t> seeds, pass, work;
        if (any)
            for (; seeds.size() < want; i++) seeds.push_back(seed_of(Scheme::AP, i));
        while (seeds.size() < want) {
            pass.clear();
            P.gate.run(P.scheme, i, 1 << 16, pass, &work);
            i += 1 << 16;
            for (const uint64_t k : pass) {
                const uint64_t seed = seed_of(P.scheme, k);
                if (P.phasesum_pass(seed)) seeds.push_back(seed);
            }
        }
        std::vector<float> all(seeds.size() * cols);
        std::vector<std::thread> pool;
        const int nt = getenv("THREADS") ? atoi(getenv("THREADS")) : 2;
        for (int t = 0; t < nt; t++)
            pool.emplace_back([&, t] {
                auto s = std::make_unique<Sampler>();
                for (size_t q = t; q < seeds.size(); q += nt) {
                    s->reset(seeds[q], SB);
                    fill(*s, T, &all[q * cols]);
                }
            });
        for (auto &t : pool) t.join();
        fwrite(all.data(), 4, all.size(), f);
        printf("%zu of %llu seeds pass the gate\n", seeds.size(), (unsigned long long)(i - first));
    }
    return fclose(f) ? 1 : 0;
}
