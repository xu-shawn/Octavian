// tools/fit/gridfeat.cpp: a world's climate on a grid around the origin, octave by octave, for asking what a stage of a
// (0, 0) profile could see with other points than circles around the origin (a patch that holds the origin is mostly
// not centred on it). Synthetic worlds with a patch of X there (tools/fit/cardsample.cpp), or random seeds.
// usage: gridfeat OUT RADIUS synth FILE.bin [FILE.bin ..]
//        gridfeat OUT RADIUS gate PROFILE N [FIRST]     N random seeds that pass the profile's gate and phase cost
//        gridfeat OUT RADIUS random N [FIRST]           N random seeds
// OUT: int32 rows, floats a row; then float16 rows: the y-phases (channel t h c e w, octave of 32 quarts and longer,
// stack), then for each channel's first two octaves (w: three) and either stack its part of the noise at 15 x 15 points
// .3 RADIUS apart (x first). With BLURS=S:B[,S:B..] in the environment, in units of RADIUS, instead of those points and
// for c too with three octaves: per pair the octave blurred over B at 3 x 3 centres S apart (S 0: nine times the
// origin), as an areablur profile sees it (0 where B is over 4.4 of its cells). OUT.amps: the octaves' amplitudes.
#include "biome.hpp"
#include "climate.hpp"
#include "gate.hpp"
#include "look.hpp"
#include "profile.hpp"
#include "synth.hpp"
#include <cstring>
#include <immintrin.h>
#include <memory>
#include <thread>
using namespace octavian;
int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: gridfeat OUT RADIUS synth FILE.. | gate PROFILE N [FIRST] | random N [FIRST]\n");
        return 2;
    }
    const double step = .3 * std::stod(argv[2]);
    const Channel CH[5] = {Temperature, Humidity, Continentalness, Erosion, Weirdness};
    const int G = 15, nt = getenv("THREADS") ? atoi(getenv("THREADS")) : 2;
    const double R = std::stod(argv[2]);
    std::vector<std::pair<double, double>> blurs;
    if (const char *e = getenv("BLURS")) {
        std::stringstream in(e);
        std::string q;
        while (std::getline(in, q, ',')) blurs.push_back({std::stod(q), std::stod(q.substr(q.find(':') + 1))});
    }
    auto fill = [&](Sampler &s, std::vector<uint16_t> &row) {
        row.clear();
        auto put = [&](double v) { row.push_back(_cvtss_sh(float(v), 0)); };
        for (int c = 0; c < 5; c++) {
            const OctavePlan plan(CONFIGS[SB][CH[c]]);
            const NormalNoise &N = s.get(CH[c]);
            for (int j = 0; j < plan.n && plan.number[j] <= -5; j++)
                for (int k = 0; k < 2; k++) put(N.octave[k][j].fy);
        }
        if (!blurs.empty()) {
            for (int c = 0; c < 5; c++) {
                const OctavePlan plan(CONFIGS[SB][CH[c]]);
                const NormalNoise &N = s.get(CH[c]);
                for (int j = 0; j < std::min(c == 4 || c == 2 ? 3 : 2, plan.n); j++)
                    for (int k = 0; k < 2; k++)
                        for (const auto &b : blurs) {
                            const double f = plan.frequency[j], s2 = area_blur_s2(b.second * R, f);
                            const bool far = b.second * R * f > 4.4;
                            for (int z = -1; z <= 1; z++)
                                for (int x = -1; x <= 1; x++)
                                    put(far ? 0.
                                            : area_blurred(N.octave[k][j], b.first * R * f, s2, x, z, b.first > 0) *
                                                  plan.weight[j] * plan.factor);
                        }
            }
            return;
        }
        for (int c = 0; c < 5; c++) {
            const OctavePlan plan(CONFIGS[SB][CH[c]]);
            const NormalNoise &N = s.get(CH[c]);
            for (int j = 0; j < std::min(c == 4 ? 3 : 2, plan.n); j++)
                for (int k = 0; k < 2; k++)
                    for (int z = 0; z < G; z++)
                        for (int x = 0; x < G; x++) {
                            const double g = plan.frequency[j] * (k ? 337. / 331. : 1.) * step;
                            put(N.octave[k][j].sample((x - G / 2) * g, 0, (z - G / 2) * g) * plan.weight[j] * plan.factor);
                        }
        }
    };
    std::vector<std::vector<uint16_t>> rows;
    SynthFile S;
    std::vector<uint64_t> seeds;
    if (!strcmp(argv[3], "synth"))
        for (int i = 4; i < argc; i++) {
            SynthFile q = synth_load(argv[i]);
            S.worlds.insert(S.worlds.end(), q.worlds.begin(), q.worlds.end());
        }
    else if (!strcmp(argv[3], "random")) {
        const uint64_t first = argc > 5 ? std::stoull(argv[5]) : 7000000000000000ull;
        for (size_t i = 0; i < std::stoul(argv[4]); i++) seeds.push_back(seed_of(Scheme::AP, first + i));
    } else {
        Profile P = Profile::load(argv[4]);
        const size_t want = std::stoul(argv[5]);
        uint64_t i = argc > 6 ? std::stoull(argv[6]) : 7000000000000000ull;
        const uint64_t first = i;
        std::vector<uint64_t> pass, work;
        while (seeds.size() < want) {
            pass.clear();
            P.gate.run(P.scheme, i, 1 << 16, pass, &work);
            i += 1 << 16;
            for (const uint64_t k : pass) {
                const uint64_t seed = seed_of(P.scheme, k);
                if ((P.phasecost.empty() && P.areas.empty()) || P.phase_cost(seed) <= P.phasecost_limit) seeds.push_back(seed);
            }
        }
        printf("%zu of %llu seeds pass\n", seeds.size(), (unsigned long long)(i - first));
    }
    rows.resize(S.worlds.size() + seeds.size());
    std::vector<std::thread> pool;
    for (int t = 0; t < nt; t++)
        pool.emplace_back([&, t] {
            auto s = std::make_unique<Sampler>();
            for (size_t i = t; i < rows.size(); i += nt) {
                if (i < S.worlds.size()) synth_fill(*s, S.worlds[i]);
                else s->reset(seeds[i - S.worlds.size()], SB);
                fill(*s, rows[i]);
            }
        });
    for (auto &t : pool) t.join();
    FILE *f = fopen(argv[1], "wb");
    if (!f || rows.empty()) return 1;
    const int32_t h[2] = {int32_t(rows.size()), int32_t(rows[0].size())};
    fwrite(h, 4, 2, f);
    for (const auto &r : rows) fwrite(r.data(), 2, r.size(), f);
    if (fclose(f)) return 1;
    // OUT.amps: each octave's weight times its noise's factor (CHANNEL OCTAVE AMP), and the grid's step
    FILE *g = fopen((std::string(argv[1]) + ".amps").c_str(), "w");
    if (!g) return 1;
    fprintf(g, "step %.6f\n", step);
    for (const auto &b : blurs) fprintf(g, "blur %g %g\n", b.first, b.second);
    for (int c = 0; c < 5; c++) {
        const OctavePlan plan(CONFIGS[SB][CH[c]]);
        for (int j = 0; j < plan.n; j++) fprintf(g, "%c %d %.9f\n", "thcew"[c], plan.number[j], plan.weight[j] * plan.factor);
    }
    return fclose(g) ? 1 : 0;
}
