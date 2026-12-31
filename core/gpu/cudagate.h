// core/gpu/cudagate.h: core/gate.hpp's phase gate on an NVIDIA card (core/gpu/cudagate.cu, built by nvcc into
// build/cudagate.o; engines link it with -DOCTAVIAN_CUDA). Same 45-bit arithmetic as the CPU gate: the same seeds pass.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace octavian {
struct CudaGateState;
// an octave of the phase cost (the noise's hash, the octave's salt), the phase it wants, its weight
struct CudaStepTerm {
    uint64_t q[4];
    double centre, weight;
};
struct CudaGate {
    CudaGateState *st = nullptr;
    std::string name;
    // false (and a reason in name) if there is no usable card
    bool init(int device, uint32_t capacity);
    // per layer six words: the noise's hash (lo, hi), the octave's salt (lo, hi), centre and half (2^-45 units); then
    // the phase sum (profile.hpp phasesum, up to 8 terms): per term four words (hash, salt) and its weight, and the limit
    // mode: 0: WEIGHT d; 1: WEIGHT s(2 d) (phasecost); 2: WEIGHT d^2 (phasesum2)
    void set(const uint64_t *layers, int nlayers, int scheme, const uint64_t *sums = nullptr, const double *weights = nullptr,
             int nsums = 0, double limit = 0, int mode = 0);
    // after set(): the phase cost as the gate, in steps (a profile's `gatesteps` line, core/profile.hpp): the first
    // stack's phase of the first term within `half` of its centre, the running cost at most l1 after both stacks of it,
    // l2 after the second term (another noise), l3 after all. `cost`: the passing seeds' costs, on the card, beside
    // run_card's list (nullptr: this gate makes none). False: not for these seeds (the windows of set() then do)
    bool set_steps(const std::vector<CudaStepTerm> &terms, double half, double l1, double l2, double l3);
    const float *cost = nullptr;
    // indices [base, base + count): the passing ones appended to out (unsorted); false if the buffer overflowed
    bool run(uint64_t base, uint64_t count, std::vector<uint64_t> &out);
    // the same, the passing ones left on the card (valid until this gate's next run): `found` of them; nullptr if they overflowed
    const uint64_t *run_card(uint64_t base, uint64_t count, uint32_t &found);
    // this thread's card calls: one has failed (a card that is gone fails them all from then on)
    static bool failed();
    static const char *error();
    ~CudaGate();
};
// Several (0, 0) targets that want the same octave loud share one gate, on that octave alone (engines/origin.cpp,
// family=1). This splits its seeds: every y-phase that any of them asks about is made once and held against each
// target's own windows and its own sum, and a seed goes on the list of every target it suits, for the target's own
// stages.
// an octave (the noise's hash, the octave's salt), the window (half .5: none), the weight in the sum
struct CudaFamilyTerm {
    uint64_t q[4];
    double centre, half, weight;
};
// the sum at most limit; mode as in CudaGate::set, the distances taken from the term's centre
struct CudaFamilyTarget {
    std::vector<CudaFamilyTerm> terms;
    double limit = 1e30;
    int mode = 0;
};
struct CudaFamilyState;
struct CudaFamily {
    CudaFamilyState *st = nullptr;
    std::vector<uint32_t> n; // n: the seeds on each target's list
    static constexpr int MOST = 16;
    // capacity: of each list; false: no room on the card, or more targets, octaves or terms than it takes
    bool init(const std::vector<CudaFamilyTarget> &targets, uint32_t capacity);
    // adds the seeds of a list on the card; false: a list was full, nothing is added
    bool run(const uint64_t *in, uint32_t count);
    const uint64_t *list(int t) const;
    ~CudaFamily();
};
}
