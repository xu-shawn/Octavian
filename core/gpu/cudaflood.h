// core/gpu/cudaflood.h: a target's own rule (core/biome.hpp, Target::state) and its lattice floods (core/flood.hpp) on an
// NVIDIA card, many seeds at a time. One block of threads a job (a seed and a start): it makes the seed's octaves in shared
// memory, then floods the lattice from the start, up to 64 cells a round. A cell's channels are summed in float with
// the coordinates kept in fixed point (44 bits under the quart), each against the target's thresholds; a value within
// AMBIGUOUS of a threshold is made again as the game makes it (core/noise.hpp: floats in its order, from coordinates in
// double), so every cell's state, and so every flood's count, is the CPU's and the game's. The rule itself is a table
// made on the host from Target (floodrule.hpp): per channel the thresholds where the target's answer can change, then
// one byte a combination.
// A cave biome's rule needs the depth too: past the channel bounds, the terrain offset's spline and the nearest of the
// surface box and the cave leaves (Biomes::at_depth), first from the fast sums with the room their rounding leaves, then,
// where that does not decide, from the game's; a tie with the surface goes to the leaf the tree would meet first.
#pragma once
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>
#ifdef __CUDACC__
#define OCT_HD __host__ __device__
#else
#define OCT_HD
#endif

namespace octavian {
struct RuleNoise { // one noise, flattened
    uint64_t na, nb;
    float weight[9]; // OctavePlan::amplitude
    // the octave's period is 2^log2p quarts (its frequency 2^-log2p); its salt: rule_salt[log2p]
    int8_t log2p[9];
    // octaves a stack; the noise's first octave in the block's list (stack A's, then stack B's)
    int noct, base;
};
// the octaves' salts by log2p, the same in every noise (flood_rule fills them in)
inline uint64_t rule_salt[16][2];
constexpr int BUCKETS = 100; // of 256 each, from -12800 on
// idx = how many t are <= q; dead: the idx where the target never counts; low: per bucket of q, thresholds that lie
// below it for certain
struct RuleAxis {
    int n;
    short t[30];
    uint32_t dead;
    int stride;
    uint8_t low[BUCKETS];
};
// q order T, H, C, E, depth, W; hi: the last value inside; order: its place in the tree's own order (the first of
// equally near leaves wins)
struct CaveLeaf {
    int lo[6], hi[6], order, target;
};
// every leaf of the tree in its own order (after the table's entries: exact ties of a cave leaf with a surface leaf)
struct RuleLeaf {
    short lo[6], hi[6];
};
struct CaveRule { // leaf[0]: the target's
    // the box the surface leaves fill (its depth entries unused)
    int on, qy, n, leaves_at;
    int slo[6], shi[6];
    CaveLeaf leaf[6];
    // how far q lies outside a leaf's box (squared), and how much that can move when each of q's entries is 1 off
    OCT_HD static long long far(const CaveLeaf &l, const int q[6], int &room) {
        long long s = 0;
        int w = 0;
        for (int i = 0; i < 6; i++) {
            const int d = q[i] > l.hi[i] ? q[i] - l.hi[i] : q[i] < l.lo[i] ? l.lo[i] - q[i] : 0;
            s += (long long)d * d;
            w += d ? 2 * d + 1 : (l.hi[i] - q[i] <= 1 || q[i] - l.lo[i] <= 1);
        }
        room = w;
        return s;
    }
    // 2: the target (leaf 0) is nearest at q, 0: it is not, -1: not decided here (slack: q's entries may each be 1 off, and the
    // answer could change; without slack: an exact tie with the surface). Every rival is held against the target on its own
    OCT_HD int decide(const int q[6], bool slack) const {
        int room, w;
        const long long own = far(leaf[0], q, room);
        int answer = 2;
        { // the surface: at the depths 0 and 1
            const long long a = q[4] + (q[4] >= 0), b = q[4] - 10000 + (q[4] >= 10000),
                            m = (a < 0 ? -a : a) < (b < 0 ? -b : b) ? (a < 0 ? -a : a) : (b < 0 ? -b : b);
            long long s = m * m;
            w = int(2 * m + 1);
            for (int i = 0; i < 6; i++)
                if (i != 4) {
                    const int d = q[i] > shi[i] ? q[i] - shi[i] : q[i] < slo[i] ? slo[i] - q[i] : 0;
                    s += (long long)d * d;
                    w += d ? 2 * d + 1 : (shi[i] - q[i] <= 1 || q[i] - slo[i] <= 1);
                }
            const long long more = s - own;
            const int off = slack ? w + room : 0;
            if (more < -off) return 0;
            if (more <= off) answer = -1;
        }
        for (int l = 1; l < n; l++) {
            const long long more = far(leaf[l], q, w) - own;
            const int off = slack ? w + room : 0;
            if (more < -off) return 0;
            if (more > off) continue;
            // (an exact tie: the first in the tree's order)
            if (off) answer = -1;
            else if (leaf[l].order < leaf[0].order) return 0;
        }
        return answer;
    }
};
struct FloodRule {
    // by Channel: temperature, humidity, continentalness, erosion, shift, weirdness
    RuleNoise noise[6];
    // in the order tested: temperature, humidity, erosion, continentalness, weirdness
    RuleAxis axis[5];
    int channel[5];
    int octaves; // of all six noises, both stacks
    int bounded; // a cell past the world border is outside
    CaveRule cave;
};
// mean: this flood's bar is for the mean of its estimate and those of the floods just before it that say `mean` too
// (flood_passes); contour: 1: k_flood's contour floods (rivers): see there; more: a contour flood by tiles
// (core/gpu/contour.cuh), its other channels on a lattice of so many quarts;  near: the flood starts from the target
// cells of (2 near + 1)^2 around its start, not from the start alone; lowpass: 1: noct octaves a channel, no shift; the
// next step runs from min_cells; wscale: the weirdness times this before the rule (not a cave target's)
struct FloodStep {
    int step, half, conn8, lowpass;
    uint32_t min_cells;
    int noct[6];
    float wscale;
    int near, contour, mean;
};
struct CountStep {
    int step, checks, n[10], least[10], noct[6];
    float wscale;
}; // core/profile.hpp's CountSpec
// flood k is done: does the next one start?
OCT_HD inline bool flood_passes(const FloodStep *steps, int k, const uint32_t *cells) {
    if (!steps[k].mean) return cells[k] >= steps[k].min_cells;
    double sum = 0;
    int n = 0;
    for (int i = k; i >= 0 && steps[i].mean; i--, n++) sum += double(cells[i]) * steps[i].step * steps[i].step;
    return sum >= double(n) * steps[k].min_cells * steps[k].step * steps[k].step;
}
struct FloodJob {
    uint64_t index;
    int x, z;
};
enum : uint32_t { FLOOD_NO_START = 1, FLOOD_OVERFLOW = 2 };
struct FloodResult {
    int x, z; // the start (the first target cell of the probe)
    // FLOOD_NO_START: the probe met no target cell; FLOOD_OVERFLOW: a step's front outgrew its room (steps: those done before it)
    uint32_t flags;
    int steps;                  // floods done
    uint32_t edge;              // bit k: flood k met its window's edge
    uint32_t cells[6];          // per flood: the cells that count
    int minx, maxx, minz, maxz; // the first flood's bounds (quarts)
};
// a contour flood's possible starts of the exact count (the first is its result's), and its component's name: floods of
// one world with one of the four in common are of one component
struct ContourMore {
    int x[5], z[5];
    uint32_t id[4];
};
struct CudaSite; // (cudatables.h)
struct SharePlace {
    int seed, x, z;
}; // seed: its position in the seeds given
// the target cells among the lattice's (group: those of the largest group that touch by sides or corners), their mean
// offset (quarts) from the place; the offset of a cell well inside the largest group of them that touch (a flood's
// start)
struct ShareResult {
    int count;
    float dx, dz;
    int sx, sz, group;
};

// a place's coarse flood: its largest group's cells (sx, sz: a cell well inside it, quarts from the place), all it met,
// the target cells among the first 3 x 3, whether it met its window's edge
struct SpreadResult {
    int cells, total, first, sx, sz, edge;
};
struct CudaFloodState;
// (contour floods: 1, 2, 4 or 8 warps a block; -4: 4 with everything in the block's shared memory, fewer blocks at
// once. The option cwarps)
inline int contour_block = 4;
struct CudaFlood {
    // (CARD_FLOODS or CARD_FINE: whose busy time the floods count as, cardbusy.h)
    CudaFloodState *st = nullptr;
    int stage = 2;
    // of a block of the lowpass first floods and of the count (96 at least; 128: 5-20% faster than 96, 192-384 slower)
    int low_threads = 128;
    // (more: of the last run whose first step was a contour flood, a job each, where it reached anything)
    int contour_warps = contour_block < 0 ? -contour_block : contour_block;
    bool contour_seen = contour_block > 0;
    std::vector<ContourMore> more;
    bool many_low = true; // (lowpass first floods several seeds a block)
    // (tiles) the most tiles of 8 x 8 cells a flood may hold, and what all the floods in work may take: small rooms,
    // more floods at once. Before the first run
    uint32_t room = 1u << 18;
    size_t tile_bytes = size_t(3) << 27;
    // another one, run by the same thread and with the same max_half, whose rooms this one floods in; set before init()
    CudaFlood *lender = nullptr;
    // so many floods or fewer in a pass go on tiles, many blocks a patch (0: never), and more if they were large last
    // time; else those past `large` cells; how long a block without work waits (1000 cycles); blocks a job capacity:
    // jobs a pass; max_half: the largest half window of any step given to run (a step of 1 quart in the profile's
    // window is the exact count, when it meets no edge); max_bytes: the most the floods' own room may take (fewer run
    // at once); queue: the most cells a flood's front may hold. false: no room on the card
    int tiles = 64, large = 2000, patience = 1500, most = 64, mean = 1000, cave_mean = 300;
    bool init(const FloodRule &rule, const std::vector<uint8_t> &table, int scheme, int capacity, int max_half,
              size_t max_bytes = size_t(1) << 29, uint32_t queue = 1u << 15);
    // per job: the start is the first (dx, dz) of `probe` whose cell counts (an empty probe: the job's own place,
    // whatever it is), then the steps in turn while each reaches its min_cells. With a probe of one place and a lowpass
    // first step, that flood runs first (a job it turns down says nothing of its start)
    bool run(const std::vector<FloodJob> &jobs, const std::vector<FloodStep> &steps,
             const std::vector<std::pair<int, int>> &probe, std::vector<FloodResult> &out);
    // A contour flood can only be the first step. It starts from every square near the job's place; the steps after it,
    // and the start given back, from the first target cell of `probe` around a point it reached (a probe of one place:
    // around the job's own place)
    // per job: the target cells among the points (dx, dz in steps) around its place, or -1 where one of the checks turned it down
    bool count(const std::vector<FloodJob> &jobs, const CountStep &step, const std::vector<std::pair<int, int>> &points,
               std::vector<int> &out);
    // per place, the target cells of a (2 half + 1)^2 lattice of `step` quarts around it (float only: a screen); shift:
    // with the game's shift noise.
    // Places of one seed should be next to each other. A look is a sample: look_min leaves out the octaves with a
    // shorter period (quarts; 1: none)
    int look_min = 1;
    bool share(const std::vector<uint64_t> &seeds, const std::vector<SharePlace> &places, int step, int half, bool shift,
               std::vector<ShareResult> &out);
    // per place the soft area around it: the mean, over the points of a disc of `rad` steps of `step` quarts, of the
    // chance that the point is the target given its octaves of number `cut` or less, the finer ones taken as
    // independent normal values (times 65536). Few octaves, and no point near a threshold is worth all or nothing: what
    // is large stays large. Surface targets only slot 0 to 3: four settings (cut, step, rad) can be in use, each keeps
    // those of its first call; rad = N + 256 M: all points within N steps, every second one from there to M the soft
    // area of all the places a scan left on the card (world i's n[i] places from sites + i * stride, the work that made
    // them done), and each world's `keep` best of them to the host in no order, with what ties the last (at most a
    // quarter more). A world's tens of thousands of places never leave the card
    bool soft(const std::vector<uint64_t> &seeds, const std::vector<SharePlace> &places, int cut, int step, int rad,
              std::vector<int> &out, int slot = 0);
    // shift: how far each place moves along the centre of its points' mass, in the list on the card and in out
    // per place a coarse flood (float only, no shift, look_min as above) on the lattice of `step` quarts through it, 32
    // x 32 cells at most, corners join: from the target cells among 3 x 3 cells mul * step apart, where at least
    // `least` of them are; wscale: the weirdness times this
    bool soft_best(const std::vector<uint64_t> &seeds, CudaSite *sites, size_t stride, const std::vector<unsigned> &n, int cut,
                   int step, int rad, int keep, std::vector<std::vector<CudaSite>> &out, int slot = 0, float shift = 0);
    bool spread(const std::vector<uint64_t> &seeds, const std::vector<SharePlace> &places, int step, int mul, int least,
                float wscale, std::vector<SpreadResult> &out);
    // a test of the float sums: per place the largest |float - double| of the five channels, times 10000
    bool float_error(const std::vector<FloodJob> &places, std::vector<float> &worst);
    // prints what the kernels take of a processor (tools/bench/softbench.cpp)
    static void registers();
    ~CudaFlood();
};
}
