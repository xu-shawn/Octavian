// tools/gatecheck.cpp: Gate::run (AVX2, packed survivors) against Gate::pass (scalar) on random layer sets, every
// seed scheme, small and large biomes; then the AVX2 gate's speed on the snowy slopes layers.
// usage: gatecheck [INDICES=4000000]     exit 1 on any difference
#include "gate.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>

using namespace octavian;

int main(int argc, char **argv) {
    const uint64_t n = argc > 1 ? strtoull(argv[1], nullptr, 10) : 4000000;
    std::mt19937_64 rng(7);
    long bad = 0, passed = 0;
    for (int trial = 0; trial < 12; trial++) {
        Gate g;
        g.world = World(trial % 2);
        const int layers = 1 + int(rng() % 4);
        for (int i = 0; i < layers; i++) {
            const Channel c = Channel(rng() % 6);
            const NoiseConfig &cf = CONFIGS[g.world][c];
            const OctavePlan plan(cf);
            g.add(c, plan.number[rng() % plan.n], (rng() % 1000) / 1000.0, 0.15 + (rng() % 300) / 1000.0);
        }
        const Scheme s = Scheme(trial % 3);
        const uint64_t first = rng() >> 8;
        std::vector<uint64_t> got, want;
        for (uint64_t k = first; k < first + n; k += 65536) g.run(s, k, int(std::min<uint64_t>(65536, first + n - k)) & ~7, got);
        for (uint64_t k = first; k < first + n; k += 65536) {
            const uint64_t e = std::min<uint64_t>(k + 65536, first + n);
            for (uint64_t i = k; i < k + ((e - k) & ~7ULL); i++)
                if (g.pass(seed_of(s, i))) want.push_back(i);
        }
        passed += long(want.size());
        if (got != want) {
            bad++;
            printf("trial %d (%s, %s, %d layers): AVX2 %zu, scalar %zu passing\n", trial, g.world == LB ? "LB" : "SB",
                   scheme_name(s), layers, got.size(), want.size());
        }
    }
    printf("12 random gates over %llu indices each: %ld differ (%ld passing seeds compared)\n", (unsigned long long)n, bad,
           passed);
    Gate g;
    g.add(Erosion, -9, 0.5, 0.22);
    g.add(Humidity, -8, 0.5, 0.22);
    g.add(Temperature, -10, 0.5, 0.24);
    std::vector<uint64_t> out, work;
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t m = 200000000;
    for (uint64_t k = 0; k < m; k += 65536) {
        out.clear();
        g.run(Scheme::AP, k, 65536, out, &work);
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("snowy slopes gate, one thread: %.3e seeds/s\n", m / s);
    return bad ? 1 : 0;
}
