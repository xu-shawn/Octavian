// core/synth.hpp: synthetic worlds: the six climate noises given octave by octave (permutation and offsets) instead of
// by a world seed.
// tools/fit/cardsample.cpp draws worlds whose patch at the origin has at least a wanted size and writes them in this
// format, so that any stage of a searcher can be judged on patches of a size that real searches meet once in hours.
//   file: "OCTSYN1\0", int32 worlds, int32 biome id, int32 y, int32 record size; then per world 46 octaves in the order
//   of synth_index
#pragma once
#include "climate.hpp"
#include <cstdio>
#include <string>
#include <vector>

namespace octavian {
struct SynthOct {
    uint8_t p[256];
    double ox, oy, oz;
};
// octaves a stack, by channel; first index
constexpr int SYNTH_N[6] = {2, 2, 9, 4, 3, 3}, SYNTH_FIRST[6] = {0, 4, 8, 26, 34, 40}, SYNTH_OCTAVES = 46;
constexpr int synth_index(int channel, int side, int j) { return SYNTH_FIRST[channel] + side * SYNTH_N[channel] + j; }
struct SynthWorld {
    SynthOct o[SYNTH_OCTAVES];
};
struct SynthFile {
    int biome = -1, y = 256;
    std::vector<SynthWorld> worlds;
};

inline bool synth_save(const std::string &path, int biome, int y, const std::vector<SynthWorld> &w) {
    FILE *f = fopen(path.c_str(), "wb");
    if (!f) return false;
    const char magic[8] = "OCTSYN1";
    const int32_t h[4] = {int32_t(w.size()), biome, y, int32_t(sizeof(SynthWorld))};
    bool ok = fwrite(magic, 8, 1, f) == 1 && fwrite(h, sizeof h, 1, f) == 1 &&
              fwrite(w.data(), sizeof(SynthWorld), w.size(), f) == w.size();
    return fclose(f) == 0 && ok;
}
inline SynthFile synth_load(const std::string &path) {
    SynthFile s;
    FILE *f = fopen(path.c_str(), "rb");
    char magic[8];
    int32_t h[4];
    if (!f || fread(magic, 8, 1, f) != 1 || std::string(magic) != "OCTSYN1" || fread(h, sizeof h, 1, f) != 1 ||
        h[3] != int32_t(sizeof(SynthWorld))) {
        fprintf(stderr, "%s: not a file of synthetic worlds\n", path.c_str());
        std::exit(2);
    }
    s.worlds.resize(h[0]);
    s.biome = h[1];
    s.y = h[2];
    if (fread(s.worlds.data(), sizeof(SynthWorld), s.worlds.size(), f) != s.worlds.size()) {
        fprintf(stderr, "%s: cut short\n", path.c_str());
        std::exit(2);
    }
    fclose(f);
    return s;
}
inline void synth_put(Sampler &s, const SynthWorld &w) {
    for (int c = 0; c < 6; c++) {
        const OctavePlan plan(CONFIGS[SB][c]);
        NormalNoise &N = s.noise[c];
        for (int side = 0; side < 2; side++)
            for (int j = 0; j < plan.n; j++) {
                const SynthOct &o = w.o[synth_index(c, side, j)];
                Perlin &p = N.octave[side][j];
                for (int i = 0; i < 256; i++) p.permutation[i] = o.p[i];
                p.ox = o.ox;
                p.oy = o.oy;
                p.oz = o.oz;
                p.frequency = plan.frequency[j];
                p.weight = plan.weight[j];
                p.finish();
            }
        s.mark(Channel(c), 0x3ffff);
    }
}
// a Sampler of the default world type that holds the synthetic world (do not reset it: that goes back to a seed)
inline void synth_fill(Sampler &s, const SynthWorld &w) {
    s.reset(0, SB);
    synth_put(s, w);
}
}
