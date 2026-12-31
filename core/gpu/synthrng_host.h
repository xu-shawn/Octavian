// core/gpu/synthrng_host.h: what the host and the card share of core/gpu/synthrng.cuh
#pragma once
#include <cstdint>
namespace octavian {
struct GSynthOct {
    uint8_t p[256];
    double ox, oy, oz;
}; // as SynthOct
// keys: a, b, octave + 1 (0: free) a place
struct GSynthTab {
    const uint64_t *keys;
    const GSynthOct *oct;
    uint32_t mask;
};
}
