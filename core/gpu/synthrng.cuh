// core/gpu/synthrng.cuh: only in a build with -DOCT_SYNTH ('make synth'): seed k (scheme direct, k under the number of
// worlds of the file given as synth=FILE, core/synth.hpp) is synthetic world k. Every kernel makes an octave from its
// generator's first state; that state is looked up here, and for a synthetic world the three offsets and the
// permutation come from the file. Each .cu file has a table pointer of its own.
#pragma once
#include "synthrng_host.h"
#include <cuda_runtime.h>
#include <cstdint>

namespace octavian {
static __device__ GSynthTab gSynth;
static __device__ __noinline__ const GSynthOct *synth_find(uint64_t a, uint64_t b) {
    if (!gSynth.keys) return nullptr;
    for (uint32_t h = uint32_t((a ^ (b >> 9)) * 0x9e3779b97f4a7c15ULL >> 32) & gSynth.mask;; h = (h + 1) & gSynth.mask) {
        const uint64_t *k = gSynth.keys + 3 * size_t(h);
        if (!k[2]) return nullptr;
        if (k[0] == a && k[1] == b) return gSynth.oct + (k[2] - 1);
    }
}
// the draw whose uniform() * 256 is the offset
static __device__ __forceinline__ uint64_t synth_draw(const GSynthOct *s, int at) {
    return uint64_t((at == 0 ? s->ox : at == 1 ? s->oy : s->oz) * 0x1p45) << 11;
}
inline void synth_set(const GSynthTab &t) { cudaMemcpyToSymbol(gSynth, &t, sizeof t); }
}
