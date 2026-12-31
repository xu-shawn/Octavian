// core/gpu/cudatables.h: the anywhere engine's period tables on an NVIDIA card (engines/anywhere.cpp with
// -DOCTAVIAN_CUDA). For a batch of gated seeds the card makes each coarse term's octave (both stacks) from the seed
// alone, tabulates the screened terms at the screen's resolution, blurs and takes the maxima (the amplitude screen),
// and for the seeds that pass, the full tables at the scan's resolutions, blurred per term. The values are
// Perlin::sample's in float (~1e-6 off the CPU's double; fp64: ~1e-7), so the scan picks the same places up to near-ties.
#pragma once
#include <cstdint>
#include <string>
#include <functional>
#include <vector>

namespace octavian {
constexpr int VIEW_ENERGY = 9; // (a term's slope: its view is the local energy of its terms' sum)
// blur in quarts; exact: in closed form; slope: blurshape.hpp, in lattice cells: exact ones only
struct CudaTerm {
    uint64_t na, nb, slo, shi;
    double frequency, weight;
    double coef;
    double blur;
    bool exact = false;
    int slope = 0;
};
// a place the scan found: A + B there, its world quart
struct CudaCand {
    float score;
    int x, z;
};
// a place after the fine score: its scan score and quart, its best fine score and where
// what a scan does with its places while they are on the card, if it is set, in place of bringing them all to the host:
// world i's n[i] places from at + i * stride, those to keep into out + i
struct CudaSite {
    float score, fine;
    int x, z, fx, fz;
};
using CardPlaces = std::function<bool(const std::vector<uint64_t> &worlds, CudaSite *at, size_t stride,
                                      const std::vector<unsigned> &n, std::vector<CudaSite> *out)>;
struct CudaTablesState;
struct CudaTables {
    CudaTablesState *st = nullptr;
    CardPlaces places; // (band_batch, quick_batch)
    // terms: the coarse terms; amp_terms: how many of the first are screened; period, ra/rb: table resolutions;
    // sub: the screen's coarsening; batch: seeds a call; fp64: the Perlin arithmetic in double (within the CPU's rounding,
    // but most cards run double at 1/32-1/64 speed) instead of float (~1e-6 off, the integer parts kept exact)
    // full: how many worlds' whole tables fit the buffers
    // the screen's max(A) + max(B) for each seed (indices numbered by the scheme), the screened terms at the screen's
    // coarsening (sub 0) or another (sub 1: the full resolution, the check `tables` makes first)
    bool init(const std::vector<CudaTerm> &terms, int amp_terms, int64_t period, int64_t ra, int64_t rb, int sub, int batch,
              int scheme, bool fp64 = false, int full = 16);
    void screen(const std::vector<uint64_t> &indices, std::vector<float> &value, int sub = 0);
    // the world's worth (core/tables.hpp, world_worth) of each seed, all terms, on tables sub times coarser
    // worth and first by k_seqtab where it takes the terms (`worth ... seq`): the same values, several times faster; 2:
    // compare the two on every call
    void by_sequences(int mode);
    void worth(const std::vector<uint64_t> &indices, std::vector<float> &value, float tilt, int sub);
    // whether the fast table builder takes all terms at that step (else worth() is some 20 times slower, and samples
    // octaves before it blurs them)
    bool quick(int sub) const;
    // the same by the first NTERMS coarse terms alone, meant for coarser tables: a cheap first cut before worth().
    // false: shapes the fast kernels do not take (exact blurs of 1 to 10 cells' reach, the table's step a dyadic part
    // of the lattice cells or up to 4 of them)
    bool first(const std::vector<uint64_t> &indices, std::vector<float> &value, float tilt, int sub, int nterms = 1);
    // the full tables of one seed (A: (period/ra)^2, B: (period/rb)^2), row-major; false (no tables) when the screened
    // terms' max(A) + max(B) at full resolution is under amp
    bool tables(uint64_t index, float amp, std::vector<float> &A, std::vector<float> &B);
    // the full tables of many seeds (already screened), as many a pass as the card's buffer holds (up to batch): for
    // a thread of its own that keeps tables ready for the CPU threads
    void tables_batch(const std::vector<uint64_t> &indices, std::vector<std::vector<float>> &A,
                      std::vector<std::vector<float>> &B);
    // the scan on the card too (engines/anywhere.cpp's scan, inside the border): A's top fa (every stride-th cell), each
    // at its world copies (copies: per A cell index, (world quart, B index)), B looked up there. scan_init once, then
    // scan_batch for screened seeds: their tables made here and scanned here; per seed every place scoring at least a
    // bound that is under the keep-th best (so the keep best by any order are among them; the CPU sorts and cuts),
    // and max(A) + max(B). ok[i] 0: too many places for the buffer: that seed's tables are in A[i], B[i] instead.
    bool scan_init(double fa, int stride, int keep, const std::vector<std::vector<std::pair<int, int>>> &copies);
    void scan_batch(const std::vector<uint64_t> &indices, std::vector<std::vector<CudaCand>> &cand, std::vector<float> &amax,
                    std::vector<uint8_t> &ok, std::vector<std::vector<float>> &A, std::vector<std::vector<float>> &B);
    // the band scan on the card (engines/anywhere.cpp, band profiles): per band (at most 2) its terms [first, last) of
    // the coarse terms, centre, half; the slope cost R; A's flattest fa of cells (every stride-th), each at every copy;
    // the keep places of least cost (ties kept). band_init after scan_init's copies are known (it calls scan_init).
    bool band_init(const std::vector<std::pair<int, int>> &terms, const std::vector<double> &centre,
                   const std::vector<double> &half, double R, double fa, int stride, int keep,
                   const std::vector<std::vector<std::pair<int, int>>> &copies);
    // per seed its places (score: minus the cost); ok 0: too many candidates (the CPU scans that seed)
    void band_batch(const std::vector<uint64_t> &indices, std::vector<std::vector<CudaCand>> &cand, std::vector<uint8_t> &ok);
    // the fine score on the card: after a scan its places are thinned to the best one a bucket (bucket^2 quarts; a hash of
    // 2^20 slots: two buckets in one slot leave the better), scored with the fine terms (both stacks, all exact to float)
    // on a (2 half + 1)^2 grid of step quarts, and the best nsites by fine score come back. bands: per band its fine terms
    // [first, last), centre, half; the score is then minus the summed distance. After fine_init, scan_batch and band_batch
    // fill `sites` instead of the candidate lists.
    bool fine_init(const std::vector<CudaTerm> &terms, int bucket, int step, int half, int nsites,
                   const std::vector<std::pair<int, int>> &bands = {}, const std::vector<double> &centre = {},
                   const std::vector<double> &bhalf = {});
    std::vector<std::vector<CudaSite>> sites; // per seed of the last batch, best fine score first
    // (false: in any order, unless there are more than the most to keep; a sort of 80,000 places costs more than their scan)
    bool sorted = true;
    // the scan with no step waiting for the host: the thresholds (A's top fa, the bound of the keep best places) from
    // histograms on the card, so within a bin of what scan_batch takes; every place kept (about places * 16 before the
    // buckets) comes back in `sites` with its fine score, in no order, at most max_sites. After scan_init and
    // fine_init; not for band profiles
    bool quick_init(int max_sites);
    void quick_batch(const std::vector<uint64_t> &indices, std::vector<float> &amax);
    // the card has reported an error (kept until error() reads it): its results are not to be trusted
    static bool failed();
    static size_t free_memory(); // bytes free on the card now
    static const char *error();  // the card's last error, as text
    ~CudaTables();
};
// The scan for a biome's own ideal climate (engines/anywhere.cpp, profiles with `ideal` lines): up to five channels, each
// with a centre and a width; a place costs half the sum of ((value - centre) / width)^2 over them, and the least cost is
// sought. Per seed both stacks' channels are tabulated and packed (12 bits a channel, one 64-bit fetch a cell); stack A's cells
// are ranked by how likely stack B completes them (its own spread, measured per seed), the best fa of them are taken at every
// world copy, the keep places of least cost (the bound from a 32nd of them) are thinned to one a bucket and scored again with
// the fine terms. No step waits for the host before a batch is done.
// The scan of a world for the few places that can hold a very large patch (profiles with a `lean` line;
// core/gpu/leanscan.cuh): the first `lead` channels, plain values, on tables of their own period; what costs at most
// cut1 over them is scored exactly over all channels, and cut2 is the bound there, for all worlds alike.
struct CudaIdealChannel;
struct CudaLeanState;
struct CudaLean {
    CudaLeanState *st = nullptr;
    bool init(const std::vector<CudaTerm> &terms, const std::vector<CudaIdealChannel> &ch, int lead, int64_t ra, int64_t rb,
              int64_t radius, double fa, double cut1, double cut2, double slack, int bucket, int max_sites, int scheme,
              double meet);
    // best first; score and fine: minus the costs
    void run(const std::vector<uint64_t> &indices, std::vector<std::vector<CudaSite>> &sites);
    std::string stats() const;
    ~CudaLean();
};
// the pairs the views keep, scored again by an area (core/gpu/rescan.cuh): pairs: how many; bands: a channel's terms
// [t0, t1), where its sum should lie and how softly
struct CudaRescan {
    int pairs = 0, mid = 0;
    double weight = 0, radius = 0;
    std::vector<CudaTerm> terms;
    struct Band {
        int t0, t1;
        double lo, hi, width;
    };
    std::vector<Band> bands;
    // the scan's views from the same points (core/gpu/points.cuh)
    double sigma = 0;
    struct View {
        char kind;
        double centre, width, off;
        std::vector<double> a;
    };
    std::vector<View> views;
};
struct CudaIdealState;
// move (views.hpp puts them there): 1 the value, 2 3 its slopes, 4 5 6 the curves (half the difference, the mixed one,
// the mean), all as fd counts them fd: 1 the slope along x, 2 along z, 3 half the second slope along x less that along
// z, 4 the mixed one, 5 half the sum of the second slopes, from differences between cells; fdvar: about its variance in
// a stack its coarse terms [c0, c1), its fine terms [f0, f1); abs: |value|
struct CudaIdealChannel {
    int c0, c1, f0, f1;
    double centre, width;
    int abs = 0, fd = 0;
    double fdvar = 0;
    int move = 0;
};
struct CudaIdeal {
    CardPlaces places;
    CudaIdealState *st = nullptr;
    CudaLean *lean = nullptr; // (lean: run() is its)
    bool init(const std::vector<CudaTerm> &coarse, const std::vector<CudaTerm> &fine, const std::vector<CudaIdealChannel> &ch,
              int64_t period, int64_t ra, int64_t rb, double fa, int keep,
              const std::vector<std::vector<std::pair<int, int>>> &copies, int bucket, int step, int half, int max_sites,
              int batch, int scheme);
    // the same scan over views (profiles with `view` lines): a channel is then any sum of blurred terms, its tables
    // made as the coarse score's; no fine score
    bool init_views(const std::vector<CudaTerm> &terms, const std::vector<CudaIdealChannel> &ch, int64_t period, int64_t ra,
                    int64_t rb, double fa, int keep,
                    // box: a cheap test of the pairs first (core/gpu/boxpairs.cuh)   // stacks 2: B's best `fa` of cells lead too
                    const std::vector<std::vector<std::pair<int, int>>> &copies, int bucket, int max_sites, int batch, int scheme,
                    int stacks = 1, const CudaRescan *rescan = nullptr, double box = 0, double below = 0, double pair_move = 1);
    void run(const std::vector<uint64_t> &indices, std::vector<std::vector<CudaSite>> &sites); // score and fine: minus the costs
    ~CudaIdeal();
};
}
