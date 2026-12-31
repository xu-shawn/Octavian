// core/gpu/cudacuts.h: the origin engine's cuts (engines/origin.cpp, cut_batch) on an NVIDIA card, for the gated seeds
// the card has just found: per cut, the stack with the larger predicted spread first, its octaves made (the permutation
// shuffled in the thread) and sampled at (0, 0, 0), the other stack skipped when it cannot (or, with skip, is unlikely
// to) bring the sum back, then the sum against the cut. Built into build/cudacuts.o (make cuda); engines use it with
// -DOCTAVIAN_CUDA.
// With an origin spec, the seeds that pass the cuts also get the origin test (engines/origin.cpp, origin_cell): the
// shift at (0, 0, 0), then each climate channel at the shifted origin against the target's bounds and the origin
// conditions, and with a rule the target's own rule.
// With looks: each look's octaves are summed at its 8 points and their mean, least or largest value is tested, either
// right after the cuts (cascade: the octaves a cut makes are then sampled for the looks while they are there) or after
// the origin test.
// The card works in float and does without the last word: at a cut's edge a seed may fall on the other side than on the
// CPU (about 1 in 100,000), and what passes near a bound of the target is decided by the floods.
#pragma once
#include <cstdint>
#include <vector>
#include "cudaflood.h"

namespace octavian {
struct CudaCutSpec {     // one cut, flattened for the card
    uint64_t na, nb;     // the noise's hash
    int noct;            // octaves in the cut (<= 4)
    uint64_t salt[4][2]; // their salts
    double weight[4];    // their weights (amplitude times the octave weight)
    double factor;       // the noise's factor
    double value, skip;  // the cut's value; skip (0: the exact bound only)
    int le;              // 1: <=, 0: >=
    // a cut with a ring: its points and their weights, the first stack's own value, the octave's frequency
    int nring;
    float first, rx[16], rz[16], rw[16];
    double frequency;
};
struct CudaNoiseSpec { // one noise, flattened: both stacks' octaves in the game's order
    uint64_t na, nb;
    int noct;
    uint64_t salt[9][2];
    double frequency[9], weight[9];
    double factor;
    // the octaves by weight, largest first (the card makes them in this order)
    int order[9];
};
// a profile's 'look': ch as below, its first noct octaves; stat 0 mean, 1 min, 2 max; the points
struct CudaLookSpec {
    int ch, noct, stat, le;
    float value, x[8], z[8];
};
// an octave of a profile's 'phasecost' (centre: in 2^-32), terms of one noise side by side
struct CudaPhaseTerm {
    uint64_t na, nb, s0, s1;
    uint32_t centre;
    float weight;
};
// a profile's 'disc': ch as below, its octaves' indices there; rho: the variance of the octave's mean over the points
// against its variance at one
struct CudaDiscSpec {
    int ch, noct, j[4];
    float rho[4];
    int reach[4];
    float s2[4], tau[4], va[4], vb[4];
    int abs, n;
    float centre, width, limit, z, var, x[32], z_[32];
};
struct CudaAreaChannel {
    int ch, abs;
    float centre, width, base;
}; // a profile's 'areachannel'
// its 'area' lines: the channel (index in areachannel lines), the octave's index in the noise
struct CudaAreaStep {
    int c, j;
    float limit[2];
};
constexpr int MOST_AREA_POINTS = 128;
struct CudaOriginSpec {
    // ch in the CPU's order: temperature, humidity, erosion, continentalness, weirdness
    CudaNoiseSpec shift, ch[5];
    int axis[5];          // each ch's place in the rule's order (T, H, E, C, W)
    int64_t lo[5], hi[5]; // the target's bounds (x 10000) per ch
    // origin conditions (<= 4): ch index, <= or >=, the bound (x 10000, as the CPU rounds it)
    int ncond;
    int cond_ch[4], cond_le[4];
    int64_t cond_v[4];
    // the running cost: first the phases, before everything else
    int nphase;
    float phase_limit;
    CudaPhaseTerm phase[16];
    int ndisc;
    CudaDiscSpec disc[8]; // then, after the cuts, the discs
    // or the soft area (core/profile.hpp); by its steps: the variance's two factors and, with area_grid (areablur; 3 or
    // 5 points a side), the corners' shape: its variance, the points' distance in cells, the corners beyond the
    // outermost point
    int narea, nareach, narea_points;
    CudaAreaChannel areach[5];
    CudaAreaStep area[10];
    float area_step, area_va[10], area_vb[10];
    int area_grid;
    float area_s2[10], area_cells[10];
    int area_reach[10];
    float area_tau2;
    signed char area_x[MOST_AREA_POINTS], area_z[MOST_AREA_POINTS];
    // 1: the running cost and the cuts only, no looks, no origin test: what is left goes to other targets' own stages
    int front = 0;
    // after the origin test, in the profile's order; a seed too near a value to say passes (the CPU looks again)
    int nlook;
    CudaLookSpec look[6];
};
struct CudaCutsState;
struct CudaCuts {
    // (since the caller set them to 0: seeds that passed the origin test; seeds the cascade's looks turned down, before
    // the origin test; octaves made)
    CudaCutsState *st = nullptr;
    uint64_t origin_ok = 0, look_out = 0, turns = 0;
    bool looks_first = false; // (set by set(): the looks run right after the cuts)
    // 1: the looks right after the cuts, before the shift and the origin test; 0: after them (the engine sets it from
    // the profile's 'cascade on')
    int cascade = 1;
    bool init(uint32_t capacity);
    void set(const std::vector<CudaCutSpec> &cuts, int scheme, const CudaOriginSpec *origin = nullptr,
             const FloodRule *rule = nullptr, const std::vector<uint8_t> *table = nullptr);
    // (rule, with origin: also turn down the seeds whose origin surely is not the target; the rule must stay where it
    // is while in use)
    // the indices that pass every cut (and the origin box test, when set), in place, in ascending order; passed_cuts:
    // how many passed the cuts (the rest of those the origin test turned down)
    void run(std::vector<uint64_t> &indices, size_t *passed_cuts = nullptr);
    // the same for n indices already on the card (CudaGate::run_card), the passing ones appended to out in no order: the gated
    // seeds, tens of MB a block under a loose gate, never cross to the host
    // cost: the seeds' phase cost, made and tested by the gate already (CudaGate::cost): the first stage only takes it over
    void run_card(const uint64_t *idx, uint32_t n, std::vector<uint64_t> &out, size_t *passed_cuts = nullptr,
                  const float *cost = nullptr);
    ~CudaCuts();
};
}
