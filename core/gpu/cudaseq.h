// core/gpu/cudaseq.h: the gradient-sequence screen of the whole-world engine (core/seqstat.hpp says what it computes),
// between the gate and the first tables. A step is one octave of one stack: one permutation and the correlations of its
// gradients at a few lags. The steps' values are summed; after each step a world under that step's level is dropped.
#pragma once
#include <cstdint>
#include <vector>

namespace octavian {
// a quadratic form of the correlations: k2 = weight / 512, a blur's shape integrals
struct CudaSeqForm {
    float k2;
    int lags;
    float i00[16], i11[16], i01[16];
};
// the forms are summed; lags: the most of theirs
// an octave for worth(): the step whose value (minus) its number stands for, k, and the blur's shapes p0, p1 at PER
// points a lattice cell from -reach (core/blurshape.hpp)
struct CudaSeqStep {
    uint64_t na, nb, slo, shi;
    int side, forms, lags;
    CudaSeqForm f[4];
};
struct CudaSeqWorth {
    CudaSeqStep part;
    float k;
    int taps, reach, per;
    const float *p0, *p1;
    int np;
};
// an octave for joint(): 2^rel of its lattice cells lie on one of the stack's first octave, the lead (rel -2 to 4)
struct CudaJoint {
    CudaSeqWorth w;
    int rel;
};
// an octave for cost(): as above with k its plain amplitude, how many of its lattice cells a step of the grid is
// (2^shift, shift -1 to 3) and the view it belongs to
struct CudaCostOct {
    CudaSeqWorth w;
    int shift, view;
};
struct CudaCostView {
    float centre, width;
    int abs;
};
// an octave for CudaPairs: as above, and how many of its lattice cells a step of the grid (256 quarts) is: 2^shift (-1:
// half a cell)
struct CudaPairOct {
    CudaSeqWorth w;
    int shift;
};
struct CudaSeqState;
struct CudaPairState;
// the joint worth of worlds from the few cells that carry it, for a channel that may take either sign (weirdness) with
// its two largest octaves in the terms. Of a stack: that channel alone on the grid of 256 quarts (its period is 128
// steps), the cells of either sign from bar1 on; the widest other octave at their 16 copies within 512 steps; all other
// octaves where the sum reaches bar2.
// value: ln(A+ B+ + A- B-), A+ the mean of exp over the kept cells of stack A with the channel's sign as it is, A- turned round
struct CudaPairs {
    CudaPairState *st = nullptr;
    // octaves of a stack: the two of the either channel (shift 2, then 1), the widest other (shift -1), the rest (shift 0 or -1)
    bool init(const std::vector<CudaPairOct> stack[2], float bar1, float bar2, int scheme);
    bool worth(const std::vector<uint64_t> &indices, std::vector<float> &value);
    ~CudaPairs();
};
struct CudaSeq {
    CudaSeqState *st = nullptr;
    bool init(const std::vector<CudaSeqStep> &steps, int scheme, uint32_t capacity);
    // the partial sums after every step of n worlds (value[s * n + i]), no level applied, the y fractions given (fy[s *
    // n + i]) in place of the worlds' own:
    // worlds of any gate without looking for them
    bool sample(uint64_t base, uint32_t n, const std::vector<float> &fy, std::vector<float> &value);
    void levels(const std::vector<float> &level);
    // n indices on the card: those that reach every level appended to out, with their sums; in: how many entered each
    // step (added)
    bool run(const uint64_t *card, uint32_t n, std::vector<uint64_t> &out, std::vector<float> &sum, std::vector<uint64_t> &in);
    // the steps for worth(), then for each index ln mean exp(k v) of one of them over its own blurred table, one point
    // a lattice cell (256 x 256), minus the step's value in run(): added to a world's sum it puts the exact number in
    // place of the second-order one. About 0.5 us. every: 2 or 4: only every second or fourth row and column
    bool worth_init(const std::vector<CudaSeqWorth> &w);
    bool worth(int which, const std::vector<uint64_t> &indices, std::vector<float> &value, int every = 1);
    // the joint worth of one stack: for each index ln mean exp of the SUM of the stack's octaves, from the cells where
    // its first octave (the lead: rel 0, then those no wider than it, then the wider ones) is over BARS of its own
    // standard deviations; side: points a lead cell and axis (1, 2 or 4: 2, and those over the bar split); half: the
    // sum of the octaves' half variances, the sequences' number; listed: how many such cells (core/gpu/jointworth.cuh)
    // (every 2: with side 1, the lead on every second row and column; 4 stacks: 2 and 3 are the first two again with
    // the either-sign channel turned round)
    bool joint_init(const std::vector<CudaJoint> *stack, int side, float bars, int stacks = 2, int every = 1);
    bool joint(int stack, const std::vector<uint64_t> &indices, std::vector<float> &value, std::vector<float> &half,
               std::vector<float> *listed = nullptr);
    // the JOINT score of a world: for each stack, ln mean over its cells of exp(-sum over the views of (stack's part -
    // centre)^2 / (2 (width^2 + the other stack's variance))), both added, less the same number of two Gaussians: how
    // much better the stacks' own extremes fit the views than their variances say. Made from the few cells that carry
    // it: view 0's first octave (it sets the grid:
    // one point a lattice cell, 65536) is walked everywhere, cells of BAR1 or more are listed, those of cost BAR2 or
    // less over views 0 and 1 are kept, the other views are added at the grid's four copies (octaves of twice the
    // grid's cell, shift -1, repeat only after two). Octaves come in the views' order, a view's wide octave last
    bool cost_init(const std::vector<CudaCostOct> &oct, const std::vector<CudaCostView> &views, float bar1, float bar2);
    // (cells: listed, kept, lists that were full, all added)
    bool cost(const std::vector<uint64_t> &indices, std::vector<float> &value, uint64_t *cells = nullptr);
    // the sum of all steps of each index, no level applied
    bool total(const std::vector<uint64_t> &indices, std::vector<float> &value);
    ~CudaSeq();
};
}
