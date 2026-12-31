// core/gpu/synthcard.h: the host's side of core/gpu/synthrng.cuh ('make synth': -DOCT_SYNTH). synth=FILE among an
// engine's arguments: START and COUNT become 0 and the file's worlds, the seed scheme direct, and seed k is synthetic
// world k, on the card and in every Sampler.
#pragma once
#include "../synth.hpp"
#include "synthrng_host.h"
#include <cuda_runtime.h>
#include <cstring>

namespace octavian {
void synth_card_gate(const GSynthTab &);
void synth_card_cuts(const GSynthTab &);
void synth_card_tables(const GSynthTab &);
void synth_card_flood(const GSynthTab &);
void synth_card_seq(const GSynthTab &);
inline SynthFile SYNTH;
// own: synth_card_cuts or synth_card_tables, whichever the engine links
inline void synth_open(const std::string &path, void (*own)(const GSynthTab &)) {
    SYNTH = synth_load(path);
    const size_t n = SYNTH.worlds.size();
    if (n == 0) {
        fprintf(stderr, "%s: no worlds\n", path.c_str());
        std::exit(2);
    }
    sampler_hook = [](Sampler &s, uint64_t seed) {
        if (seed < SYNTH.worlds.size()) synth_put(s, SYNTH.worlds[seed]);
    };
    uint32_t size = 1;
    while (size < 3 * n * SYNTH_OCTAVES) size *= 2;
    std::vector<uint64_t> keys(size_t(size) * 3, 0);
    for (size_t i = 0; i < n; i++) {
        uint64_t lo, hi;
        world_halves(i, lo, hi);
        for (int c = 0; c < 6; c++) {
            const OctavePlan plan(CONFIGS[SB][c]);
            const NoiseRoots r = noise_roots(lo, hi, CONFIGS[SB][c]);
            for (int side = 0; side < 2; side++)
                for (int j = 0; j < plan.n; j++) {
                    const Random o = octave_random(r, side, plan.number[j]);
                    uint32_t h = uint32_t((o.a ^ (o.b >> 9)) * 0x9e3779b97f4a7c15ULL >> 32) & (size - 1);
                    while (keys[3 * size_t(h) + 2]) h = (h + 1) & (size - 1);
                    uint64_t *k = &keys[3 * size_t(h)];
                    k[0] = o.a;
                    k[1] = o.b;
                    k[2] = i * SYNTH_OCTAVES + synth_index(c, side, j) + 1;
                }
        }
    }
    static_assert(sizeof(SynthOct) == 280 && sizeof(SynthWorld) == 280 * SYNTH_OCTAVES);
    void *dk = nullptr, *dn = nullptr;
    if (cudaMalloc(&dk, keys.size() * 8) != cudaSuccess || cudaMalloc(&dn, n * sizeof(SynthWorld)) != cudaSuccess ||
        cudaMemcpy(dk, keys.data(), keys.size() * 8, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(dn, SYNTH.worlds.data(), n * sizeof(SynthWorld), cudaMemcpyHostToDevice) != cudaSuccess) {
        fprintf(stderr, "synth: no card or no room\n");
        std::exit(3);
    }
    const GSynthTab t{static_cast<const uint64_t *>(dk), static_cast<const GSynthOct *>(dn), size - 1};
    synth_card_gate(t);
    synth_card_flood(t);
    own(t);
    fprintf(stderr, "%zu synthetic worlds from %s\n", n, path.c_str());
}
inline void synth_args(int &argc, char **&argv, void (*own)(const GSynthTab &)) {
    static std::vector<std::string> keep;
    static std::vector<char *> out;
    std::string file;
    for (int i = 0; i < argc; i++) {
        const std::string a = argv[i];
        if (a.rfind("synth=", 0) == 0) file = a.substr(6);
        else keep.push_back(a);
    }
    if (file.empty() || keep.size() < 6) return;
    synth_open(file, own);
    keep[2] = "0";
    keep[3] = std::to_string(SYNTH.worlds.size());
    keep.push_back("seeds=direct");
    for (auto &k : keep) out.push_back(k.data());
    out.push_back(nullptr);
    argc = int(keep.size());
    argv = out.data();
}
}
