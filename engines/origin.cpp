// engines/origin.cpp: the largest patch containing the world origin, for one target or many in one session.
//
// Per seed index (numbered by the profile's scheme, see core/gate.hpp), for each target, cheapest first:
//   1. gate      the target's phase layers (RNG only; AVX2, packed survivors)
//   2. cuts      partial octave sums at (0, 0, 0), both stacks, in batches of 16 seeds whose octaves are made together
//                in vector lanes; per cut the stack with the larger predicted spread first, the other skipped when it
//                cannot (or, with skip=Z, is unlikely to) bring the sum back
//   3. origin    the exact climate at the origin cell, noise by noise against the target's channel bounds and the
//                profile's origin conditions; before a noise is finished, the octaves made so far plus the exact bound
//                of the rest are tested (RNG only); then the cell must be the target
//   4. zoom      the block (0, y, 0) must take the target through the block-level zoom (MC-Measure starts there)
//   5. floods    the profile's lattice floods, each run only if the one before reached its NEXT, then the exact count
// With several profiles the seeds are numbered once and every target applies its own gate and stages: the
// "every biome at (0, 0) in one session" search. The profiles must share the world type and the seed scheme.
//
// usage: origin PROFILE[,PROFILE...] START COUNT RUN_DIR THREADS [key=value ...]
//   COUNT 0: no end. Writes RUN_DIR/{run.json, progress.jsonl, hits.csv, candidates.txt}; CANDIDATE lines on stderr.
//   Ctrl-C or SIGTERM takes no new seeds, finishes the queued floods and counts and prints the next index to start from:
//   all before it is done.
//
// Several targets (CUDA)
//   FRONT:A:B:C in the place of a profile (or FRONT,A,B,C with front=1): the first profile only chooses the seeds. Its
//     gate, phase cost, cuts and discs run once a block, and what they leave goes through the stages of A, B and C but
//     for their gates. For targets that want the same octaves until late, as the three kinds of peaks, which differ in
//     the temperature and the sign of the weirdness.
//   family=1: the profiles share one gate, on the octaves that all of them want loud at the same centre (the widest window
//     of each); then every y-phase that any of them asks about is made once and held against each profile's own windows and
//     phase cost (or sum). The seeds wait on a list for each profile, familypart=N (1000) thousand of them, before they go
//     through its stages. A profile finds what it finds alone. At most 12 profiles; a front can stand among them.
//
// Options; any other key=value changes every profile (docs/PROFILES.md).
//   hitfloor=F        log only patches of F times the candidate size and more. Every search wants it, 0.3 say: without it
//                     each seed that reaches the floods gets a row, for which a CPU thread makes the origin's climate again
//                     (deep ocean then read a quarter of the seeds a second)
//   drain=SECONDS     how long a stop may take (default 30)
//   cost=DOLLARS      an hour, for run.json
//   gpu=0             leave the card alone
//   gper, ggroups     a block of the gate: ggroups x 64 x gper indices; gqueue: how many seeds may wait
//   gfeed=N           threads that feed the card
//  On an NVIDIA card (make cuda)
//   gqueues=N         the card's hardware queues
//   gorigin=0|1|2     the origin's box test on the card too; 2 (default): whichever is faster here, from 4 phases of 8 s at
//                     the start
//   gflood=N          N threads that run the target's rule at the origin and the floods down to step gfmin on the card
//                     (default 2; 0: on the CPU)
//   gfdeep=0|1        the finer floods and the exact count there too (default 1). The counts are the same either way
//   ghelp=N           an idle CPU thread takes seeds that wait for the card's floods when more than N do (default 4096)
#include "look.hpp"
#include "measure.hpp"
#include "profile.hpp"
#include "runlog.hpp"
#include "gpugate.hpp"
#include "stop.hpp"
#ifdef OCTAVIAN_CUDA
#include "gpu/cudacuts.h"
#include "gpu/originspec.hpp"
#include "gpu/floodrule.hpp"
#include "gpu/cardbusy.h"
#endif
#include <atomic>
#include <deque>
#include <functional>
#include <csignal>
#include <memory>
#include <thread>
#include <x86intrin.h>

#ifdef OCT_SYNTH
#include "gpu/synthcard.h"
#endif
using namespace octavian;
using Clock = std::chrono::steady_clock;
static volatile sig_atomic_t stop_ = 0;
// stopped, and what is queued is given up (a stop first finishes it: the next index it prints says that all before it is done)
static std::atomic<bool> abandon_{false};
static std::atomic<bool> failed_{false}; // (the card: exit code 3)

constexpr int MAXS = 24, BATCH = 16;
constexpr uint64_t CHUNK = 1 << 16;

struct Counter {
    std::atomic<uint64_t> in{0}, out{0}, cyc{0};
};

struct TargetRun {
    Profile P;
    Target T;
    // stage names: gate, cut..., origin, zoom, flood steps..., exact
    std::vector<std::string> names;
    Counter c[MAXS];
    std::atomic<uint64_t> hits{0}, gpu_cyc{0};
    std::mutex mu;
    double best = 0;
    std::vector<std::pair<int, int>> points; // (points: the count's)
    int s_origin = 0, s_look = -1, s_zoom = 0, s_ring = -1, s_count = -1, s_flood = 0, s_exact = 0;
    // the unshifted pre-check, kept while it pays
    std::atomic<uint64_t> pre_n{0}, pre_rej{0};
    std::atomic<bool> pre_on{true};
    explicit TargetRun(const Profile &p) : P(p), T(p.biome, p.y) {
        names.push_back("gate");
        for (const auto &cs : P.cuts) {
            std::string n = std::string("cut ") + CHANNEL_NAMES[cs.channel];
            for (int o : cs.octaves) n += " " + std::to_string(o);
            names.push_back(n);
        }
        s_origin = int(names.size());
        names.push_back("origin");
        if (!P.looks.empty()) {
            s_look = int(names.size());
            names.push_back("looks");
        }
        s_zoom = int(names.size());
        names.push_back("zoom");
        if (P.ring_k > 0) {
            s_ring = int(names.size());
            names.push_back("ring " + std::to_string(P.ring_r) + " " + std::to_string(P.ring_m) + "/" + std::to_string(P.ring_k));
        }
        if (P.count.step) {
            s_count = int(names.size());
            names.push_back("count " + std::to_string(P.count.step));
            points = P.count.points();
        }
        s_flood = int(names.size());
        for (const auto &f : P.floods)
            names.push_back("lattice " + std::to_string(f.step) + (f.conn8 ? " conn8" : "") + (f.lowpass < 99 ? " lowpass" : ""));
        s_exact = int(names.size());
        names.push_back("exact");
    }
};

// One octave's offsets: its exact bound (perlin_bound) and its variance at (0, 0, 0) (perlin_var at the offsets'
// fractions), RNG only.
static void octave_stats(Random r, double &bound, double &var) {
    Random q = r;
    bound = perlin_bound(r);
    const double ox = q.uniform() * 256, oy = q.uniform() * 256, oz = q.uniform() * 256;
    var = perlin_var(ox - std::floor(ox), oy - std::floor(oy), oz - std::floor(oz));
}

// Octaves of several samplers made together in vector lanes.
struct Builder {
    Perlin *ps[64];
    Random rs[64];
    double fs[64], ws[64];
    Sampler *who[64];
    Channel ch[64];
    uint32_t bit[64];
    int m = 0;
    void add(Sampler &s, Channel c, int side, int j, const OctavePlan &plan, const NoiseRoots &roots) {
        const uint32_t b = 1u << (side * 9 + j);
        if (s.built[c] & b) return;
        for (int i = 0; i < m; i++)
            if (who[i] == &s && ch[i] == c && bit[i] == b) return;
        ps[m] = &s.noise[c].octave[side][j];
        rs[m] = octave_random(roots, side, plan.number[j]);
        fs[m] = plan.frequency[j];
        ws[m] = plan.weight[j];
        who[m] = &s;
        ch[m] = c;
        bit[m] = b;
        m++;
        if (m == 64) flush();
    }
    void flush() {
        if (!m) return;
        fastinit::init_many(ps, rs, fs, ws, m);
        for (int i = 0; i < m; i++) who[i]->mark(ch[i], bit[i]);
        m = 0;
    }
};

struct Item {
    uint64_t index, seed;
    Sampler *s;
    double v1 = 0;
    int first = 0;
    double rest = 0;
    bool alive = true;
};

struct Engine {
    // (groups: a target, or several behind a front that chooses their seeds)
    std::vector<std::unique_ptr<TargetRun>> targets;
    struct Group {
        std::unique_ptr<TargetRun> front;
        std::vector<size_t> members;
    };
    std::vector<Group> groups;
    bool fronts = false;
    TargetRun &head(const Group &g) const { return g.front ? *g.front : *targets[g.members[0]]; }
    World world = SB;
    Scheme scheme = Scheme::AP;
    uint64_t start = 0, count = 0;
    int threads = 1;
    bool cpugate = true;
    std::atomic<uint64_t> next{0};
    RunLog *log = nullptr;

    // ---- stage 2: the cuts, on a batch
    static void cut_batch(TargetRun &tr, size_t ci, std::vector<Item *> &items) {
        const CutSpec &cs = tr.P.cuts[ci];
        const OctavePlan plan(CONFIGS[tr.P.world][cs.channel]);
        std::vector<int> js;
        for (int o : cs.octaves) {
            const int j = plan.index_of(o);
            if (j >= 0) js.push_back(j);
        }
        Builder B;
        // (with a ring: one octave, the stack of the larger variance by its y-phase first)
        if (!cs.ring.empty()) {
            for (auto *ip : items)
                for (int side = 0; side < 2; side++)
                    for (int j : js)
                        B.add(*ip->s, cs.channel, side, j, plan,
                              noise_roots(ip->s->a, ip->s->b, CONFIGS[tr.P.world][cs.channel]));
            B.flush();
            for (auto *ip : items)
                for (int j : js) {
                    const auto &N = ip->s->noise[cs.channel];
                    auto value = [&](int side) {
                        const Perlin &o = N.octave[side][j];
                        const double f = o.frequency * (side ? 337. / 331. : 1.);
                        double v = o.sample(0, 0, 0);
                        for (const auto &q : cs.ring) v += q[2] * o.sample(q[0] * f, 0, q[1] * f);
                        return v * o.weight * plan.factor;
                    };
                    ip->first = area_var(N.octave[0][j].fy) >= area_var(N.octave[1][j].fy) ? 0 : 1;
                    ip->v1 = value(ip->first);
                    const double v = ip->v1 + value(1 - ip->first);
                    if (cs.le ? ip->v1 > cs.first || v > cs.value : ip->v1 < cs.first || v < cs.value) ip->alive = false;
                }
            return;
        }
        std::vector<NoiseRoots> roots(items.size());
        std::vector<double> sd2(items.size()), bd2(items.size());
        for (size_t i = 0; i < items.size(); i++) {
            Item &it = *items[i];
            roots[i] = noise_roots(it.s->a, it.s->b, CONFIGS[tr.P.world][cs.channel]);
            double sd[2] = {0, 0}, bd[2] = {0, 0};
            for (int side = 0; side < 2; side++)
                for (int j : js) {
                    double b, v;
                    octave_stats(octave_random(roots[i], side, plan.number[j]), b, v);
                    sd[side] += plan.weight[j] * plan.weight[j] * v;
                    bd[side] += plan.weight[j] * b;
                }
            it.first = std::sqrt(sd[0]) >= std::sqrt(sd[1]) ? 0 : 1;
            sd2[i] = plan.factor * std::sqrt(sd[1 - it.first]);
            bd2[i] = plan.factor * bd[1 - it.first] * (1 + 1e-9);
            for (int j : js) B.add(*it.s, cs.channel, it.first, j, plan, roots[i]);
        }
        B.flush();
        auto part = [&](Item &it, int side) {
            double v = 0;
            for (int j : js) {
                const Perlin &o = it.s->noise[cs.channel].octave[side][j];
                v += o.weight * o.sample(0, 0, 0);
            }
            return v * plan.factor;
        };
        for (size_t i = 0; i < items.size(); i++) {
            Item &it = *items[i];
            it.v1 = part(it, it.first);
            const double slack = cs.skip > 0 ? std::min(bd2[i], cs.skip * sd2[i]) : bd2[i];
            if (cs.le ? it.v1 - slack > cs.value : it.v1 + slack < cs.value) {
                it.alive = false;
                continue;
            }
            for (int j : js) B.add(*it.s, cs.channel, 1 - it.first, j, plan, roots[i]);
        }
        B.flush();
        for (auto *ip : items) {
            Item &it = *ip;
            if (!it.alive) continue;
            const double v = it.v1 + part(it, 1 - it.first);
            if (cs.le ? v > cs.value : v < cs.value) it.alive = false;
        }
    }

    // ---- stage 3: the origin cell's exact climate, noise by noise. (Building a noise's octaves largest first with
    // a bound check after each group was tried: the bounds cost about what the vectorised build does, no faster.)
    static bool origin_cell(TargetRun &tr, Sampler &s, float v[5]) {
        static constexpr Channel order[5] = {Temperature, Humidity, Erosion, Continentalness, Weirdness};
        static constexpr int vi[6] = {0, 1, 2, 3, -1, 4}, qi[6] = {0, 1, 2, 3, -1, 5}; // channel -> v index, q index
        // before the shift noise is made: each channel at the unshifted origin, widened by the most the shift can move
        // it. At (0, 0) the shift moves both coordinates by 4 shift(0, 0, 0), at most `reach` quarts (its octaves'
        // exact bounds at (0, 0, 0), RNG only); an octave changes by at most 8.5 frequency |dx + dz| (the improved
        // noise's slope: fade' <= 1.875 times corner values <= 2, both ways, plus the gradient itself). A channel
        // whose whole interval misses the target's box rejects the seed; one whose interval lies inside lets the
        // next channel be tried; anything else goes to the exact test below.
        if (tr.pre_on.load(std::memory_order_relaxed)) {
            const NoiseConfig &shc = CONFIGS[tr.P.world][Shift];
            const OctavePlan shp(shc);
            const NoiseRoots shr = noise_roots(s.a, s.b, shc);
            double sb = 0;
            for (int side = 0; side < 2; side++)
                for (int j = 0; j < shp.n; j++) sb += shp.weight[j] * perlin_bound(octave_random(shr, side, shp.number[j]));
            const double reach = 4 * std::fabs(shp.factor) * sb * (1 + 1e-9);
            const uint64_t n = tr.pre_n.fetch_add(1, std::memory_order_relaxed) + 1;
            // (it rejects too few for this target: off)
            if (n == 200000 && tr.pre_rej.load() < n / 4) tr.pre_on = false;
            for (Channel c : order) {
                const int64_t lo = tr.T.lo[qi[c]], hi = tr.T.hi[qi[c]];
                const OctavePlan plan(CONFIGS[tr.P.world][c]);
                double slope = 0;
                for (int side = 0; side < 2; side++)
                    for (int j = 0; j < plan.n; j++) slope += plan.weight[j] * plan.frequency[j] * (side ? 337. / 331. : 1.);
                const double eps = std::fabs(plan.factor) * slope * 8.5 * 2 * reach * (1 + 1e-9) + 1e-12;
                const double v0 = s.get(c).sample(0, 0, 0);
                const double vlo = (v0 - eps) * 1e4, vhi = (v0 + eps) * 1e4;
                if (vhi < double(lo) - 2 || vlo > double(hi) + 2) {
                    tr.pre_rej.fetch_add(1, std::memory_order_relaxed);
                    return false;
                }
                bool inside = vlo >= double(lo) + 2 && vhi <= double(hi) - 2;
                for (const auto &oc : tr.P.conds)
                    if (oc.channel == c) {
                        if (oc.le ? vlo > oc.value * 1e4 + 2 : vhi < oc.value * 1e4 - 2) {
                            tr.pre_rej.fetch_add(1, std::memory_order_relaxed);
                            return false;
                        }
                        if (oc.le ? vhi > oc.value * 1e4 - 2 : vlo < oc.value * 1e4 + 2) inside = false;
                    }
                if (!inside) break;
            }
        }
        double px, pz;
        s.shifted(0, 0, px, pz);
        for (Channel c : order) {
            const int64_t lo = tr.T.lo[qi[c]], hi = tr.T.hi[qi[c]];
            const OctavePlan plan(CONFIGS[tr.P.world][c]);
            const uint32_t all = ((1u << plan.n) - 1) | (((1u << plan.n) - 1) << 9);
            // made so far, plus the exact bound of the rest
            if (s.built[c] & all && (s.built[c] & all) != all) {
                const NoiseRoots roots = noise_roots(s.a, s.b, CONFIGS[tr.P.world][c]);
                double part = 0, rest = 0;
                for (int side = 0; side < 2; side++) {
                    const double scale = side ? 337. / 331. : 1.;
                    for (int j = 0; j < plan.n; j++) {
                        if (s.built[c] >> (side * 9 + j) & 1) {
                            const Perlin &o = s.noise[c].octave[side][j];
                            part += o.weight * o.sample(px * scale * o.frequency, 0, pz * scale * o.frequency);
                        }
                        // (at the octave's own input, the shifted origin)
                        else
                            rest +=
                                plan.weight[j] * perlin_bound_at(octave_random(roots, side, plan.number[j]),
                                                                 px * scale * plan.frequency[j], pz * scale * plan.frequency[j]);
                    }
                }
                const double vlo = (part - rest * (1 + 1e-9)) * plan.factor * 1e4,
                             vhi = (part + rest * (1 + 1e-9)) * plan.factor * 1e4;
                if (vhi < double(lo) - 2 || vlo > double(hi) + 2) return false;
                for (const auto &oc : tr.P.conds)
                    if (oc.channel == c && (oc.le ? vlo > oc.value * 1e4 + 2 : vhi < oc.value * 1e4 - 2)) return false;
            }
            const float val = float(s.get(c).sample(px, 0, pz));
            const int64_t f = fixed(val);
            if (f < lo || f > hi) return false;
            for (const auto &oc : tr.P.conds)
                if (oc.channel == c && (oc.le ? f > int64_t(oc.value * 1e4) : f < int64_t(oc.value * 1e4))) return false;
            v[vi[c]] = val;
        }
        return tr.T.state_of(v) == 2;
    }

    // what the card already did for a seed: the origin's rule (passed) and the first `steps` floods; out: the last of
    // them turned it down
    struct CardFloods {
        int steps = -1;
        bool out = false;
        uint64_t blocks2[6] = {}, exact = 0;
    };
    void finish_seed(TargetRun &tr, Item &it, std::vector<uint8_t> &st, std::vector<int> &stack,
                     const CardFloods *card = nullptr) {
        Sampler &s = *it.s;
        uint64_t t0 = __rdtsc();
        auto lap = [&](int stage) {
            const uint64_t t = __rdtsc();
            tr.c[stage].cyc += t - t0;
            t0 = t;
        };
        float v[5];
        if (card) s.values(0, 0, v);
        else {
            tr.c[tr.s_origin].in++;
            if (!origin_cell(tr, s, v)) {
                lap(tr.s_origin);
                return;
            }
            tr.c[tr.s_origin].out++;
        }
        lap(tr.s_origin);
        // (after the card's looks too: a seed at a value's edge passes there)
        if (tr.s_look >= 0) {
            if (!card) tr.c[tr.s_look].in++;
            const bool ok = looks_pass(tr.P, s);
            lap(tr.s_look);
            if (!ok) return;
            if (!card) tr.c[tr.s_look].out++;
        }
        tr.c[tr.s_zoom].in++;
        if (tr.P.zoom && block_biome(s, voronoi_sha(it.seed), 0, tr.P.y, 0) != tr.P.biome) {
            lap(tr.s_zoom);
            return;
        }
        tr.c[tr.s_zoom].out++;
        lap(tr.s_zoom);
        // the target at M of K points R quarts around: a patch that reaches that far
        if (tr.s_ring >= 0) {
            tr.c[tr.s_ring].in++;
            int n = 0;
            for (int k = 0; k < tr.P.ring_k && n + (tr.P.ring_k - k) >= tr.P.ring_m; k++) {
                const double a = 6.283185307179586 * k / tr.P.ring_k;
                n += tr.T.state(s, int(std::lround(tr.P.ring_r * std::cos(a))), int(std::lround(tr.P.ring_r * std::sin(a)))) == 2;
            }
            if (n < tr.P.ring_m) {
                lap(tr.s_ring);
                return;
            }
            tr.c[tr.s_ring].out++;
            lap(tr.s_ring);
        }
        auto pred = [&](int x, int z) { return tr.T.state(s, x, z); };
        // a lowpass flood (flood STEP lowpass=OCT): the biome rule on each noise's octaves up to OCT only, no shift; a
        // cheap first estimate of the patch (its size goes in the hits' s64 column)
        auto lowpass_pred = [&](int lp, float wscale) {
            int j1[6] = {};
            for (int c = 0; c < 6; c++) {
                const OctavePlan plan(s.config(Channel(c)));
                while (j1[c] < plan.n && plan.number[j1[c]] <= lp) j1[c]++;
                if (!j1[c]) j1[c] = 1;
            }
            return [&s, &tr, j1, wscale](int x, int z) {
                float v[5];
                v[0] = float(s.get(Temperature).sample_part(x, z, 0, j1[Temperature]));
                v[1] = float(s.get(Humidity).sample_part(x, z, 0, j1[Humidity]));
                v[2] = float(s.get(Continentalness).sample_part(x, z, 0, j1[Continentalness]));
                v[3] = float(s.get(Erosion).sample_part(x, z, 0, j1[Erosion]));
                v[4] = float(s.get(Weirdness).sample_part(x, z, 0, j1[Weirdness])) * wscale;
                return tr.T.state_of(v);
            };
        };
        if (tr.s_count >= 0 && !card) { // (on the card: before its floods)
            tr.c[tr.s_count].in++;
            const auto low = lowpass_pred(tr.P.count.lowpass, tr.P.count.wscale);
            int at = 0, n = 0;
            bool ok = true;
            for (const auto &c : tr.P.count.checks) {
                for (; at < c.first; at++)
                    n += low(tr.points[at].first * tr.P.count.step, tr.points[at].second * tr.P.count.step) == 2;
                if (n < c.second) {
                    ok = false;
                    break;
                }
            }
            lap(tr.s_count);
            if (!ok) return;
            tr.c[tr.s_count].out++;
        }
        uint64_t est[5] = {0, 0, 0, 0, 0}, exact = 0, lp = 0;
        bool go = true;
        for (size_t i = 0; i < tr.P.floods.size(); i++) {
            const FloodSpec &f = tr.P.floods[i];
            const int stage = tr.s_flood + int(i);
            const bool done = card && int(i) < card->steps; // (on the card: counted there)
            if (!done && f.contour) continue;               // (the card only)
            if (!done) tr.c[stage].in++;
            const uint64_t a =
                done ? card->blocks2[i]
                : f.contour
                    ? uint64_t(f.next * 1e6) + 1
                    : (f.lowpass < 99 ? /* (a contour flood is the card's: here it lets the seed pass) */ lattice_flood(
                                            lowpass_pred(f.lowpass, f.wscale), 0, 0, f.step, std::max(1, tr.P.window / f.step),
                                            st, stack, f.conn8, true, f.near)
                                      : lattice_flood([&](int x, int z) { return tr.T.state(s, x, z, f.wscale); }, 0, 0, f.step,
                                                      std::max(1, tr.P.window / f.step), st, stack, f.conn8, true, f.near))
                              .cells *
                          uint64_t(f.step) * f.step * 16;
            const int col = f.step >= 64 ? 0 : f.step >= 32 ? 1 : f.step >= 16 ? 2 : f.step >= 8 ? 3 : 4;
            // (a lowpass flood's estimate: the hits' lowpass column)
            if (f.lowpass < 99 || f.wscale != 1) lp = a;
            else est[col] = a;
            lap(stage);
            if (double(a) < f.next * 1e6) {
                go = false;
                break;
            }
            if (!done) tr.c[stage].out++;
        }
        if (go) {
            // (else counted when the card counted it)
            if (!card || !card->exact) tr.c[tr.s_exact].in++;
            exact = card && card->exact ? card->exact : exact_flood(pred, 0, 0).cells * 16;
            lap(tr.s_exact);
            if (double(exact) >= tr.P.candidate * 1e6) {
                tr.c[tr.s_exact].out++;
                log->candidate(it.seed, 0, 0, tr.P.y, tr.P.biome, exact, tr.P.world == LB ? "LB" : "SB");
                fprintf(stderr, "CANDIDATE %lld 0 0 %s%d %s %llu\n", (long long)it.seed, tr.P.world == LB ? "LB " : "", tr.P.y,
                        biome_key(tr.P.biome), (unsigned long long)exact);
            }
            std::lock_guard<std::mutex> l(tr.mu);
            tr.best = std::max(tr.best, double(exact));
        }
        tr.hits++;
        if (hitfloor <= 0 || double(std::max<uint64_t>(exact, *std::max_element(est, est + 5))) >=
                                 hitfloor * tr.P.candidate *
                                     1e6) { // the lowpass estimate and the origin's exact climate (T, H, C, E, W): for the climbs
            char extra[128];
            snprintf(extra, sizeof extra, ",%llu,%.4f,%.4f,%.4f,%.4f,%.4f", (unsigned long long)lp, v[0], v[1], v[2], v[3], v[4]);
            // (hitfloor: the small patches are not logged)
            log->hit(it.index, it.seed, 0, 0, tr.P.biome, est, exact, extra);
        }
    }

    // the cuts and the rest for gated indices of one target
    void process(TargetRun &tr, const std::vector<uint64_t> &surv, std::vector<Sampler> &samplers, std::vector<Item> &items,
                 std::vector<uint8_t> &st, std::vector<int> &stack, bool cut_done = false) {
        for (size_t b = 0; b < surv.size(); b += BATCH) {
            items.clear();
            for (size_t i = b; i < std::min(surv.size(), b + BATCH); i++) {
                Sampler &s = samplers[i - b];
                const uint64_t seed = seed_of(scheme, surv[i]);
                s.reset(seed, tr.P.world);
                items.push_back(Item{surv[i], seed, &s});
            }
            std::vector<Item *> live;
            for (auto &it : items) live.push_back(&it);
            for (size_t ci = 0; ci < tr.P.cuts.size() && !live.empty() && !cut_done; ci++) {
                const uint64_t t1 = __rdtsc();
                tr.c[1 + ci].in += live.size();
                cut_batch(tr, ci, live);
                std::vector<Item *> keep;
                for (auto *ip : live)
                    if (ip->alive) keep.push_back(ip);
                live.swap(keep);
                tr.c[1 + ci].out += live.size();
                tr.c[1 + ci].cyc += __rdtsc() - t1;
            }
            for (auto *ip : live)
                if (cut_done || (tr.P.gatecost.empty() && tr.P.phasecost.empty() && tr.P.discs.empty() && tr.P.areas.empty()) ||
                    costs_pass(tr.P, *ip->s, ip->seed))
                    finish_seed(tr, *ip, st, stack);
        }
    }

    // GPU gate (built with -DOCTAVIAN_VULKAN or -DOCTAVIAN_CUDA, gpu=1): a feeder thread takes blocks of indices from
    // the same counter as the CPU chunks, gates them for every target and queues the passing (target, index) pairs; the
    // CPU threads work on the queue first and gate a chunk themselves only when it is empty (gqueue: no new dispatch
    // while it is that long).
    struct Queued {
        int target;
        uint64_t index;
        bool cut;
        CardFloods card;
    };
    std::mutex qmu;
    std::deque<Queued> gq;
    std::atomic<bool> feeding{false};
    std::atomic<int> nfeed{0}, nflood{0};
    bool gpucuts = true;
    int gorigin = 2, gcascade = 1;
    std::atomic<bool> gorigin_on{true};
    uint32_t gper = 256, ggroups = 4096;
    size_t gqueue = 200000;
    double hitfloor = 0, drain = 30;
    int gfeed = 3;
#ifdef OCTAVIAN_GPU
    // gfeed feeder threads, each with its own card buffers: one's host work (copies, compaction, the queue) overlaps
    // another's kernels, so the card keeps the CPU threads fed on cheap targets
    std::vector<std::unique_ptr<GpuGate>> vks;
#ifdef OCTAVIAN_CUDA
    // (fams: the shared gate's lists, a feeder each)
    std::vector<std::unique_ptr<CudaCuts>> ccs;
    bool cc_ok = false;
    std::vector<std::unique_ptr<CudaFamily>> fams;
    int family = 0;
    uint32_t family_part = 1000000;
    // (the seeds a front has chosen go on to its targets that many at a time: a launch costs the same for a few)
    static constexpr size_t FRONT_PART = 1u << 18;
    static std::vector<CudaCutSpec> cut_specs(const Profile &P) {
        std::vector<CudaCutSpec> out;
        for (const auto &c : P.cuts) {
            const NoiseConfig &cf = CONFIGS[P.world][c.channel];
            const OctavePlan plan(cf);
            CudaCutSpec s{};
            s.na = cf.a;
            s.nb = cf.b;
            s.factor = plan.factor;
            s.value = c.value;
            s.skip = c.skip;
            s.le = c.le ? 1 : 0;
            s.first = c.first;
            s.nring = int(c.ring.size());
            for (int i = 0; i < s.nring; i++) {
                s.rx[i] = float(c.ring[i][0]);
                s.rz[i] = float(c.ring[i][1]);
                s.rw[i] = float(c.ring[i][2]);
            }
            if (s.nring) {
                const int j = plan.index_of(c.octaves[0]);
                if (j < 0) continue;
                s.frequency = plan.frequency[j];
            }
            for (int o : c.octaves) {
                const int j = plan.index_of(o);
                if (j < 0 || s.noct == 4) continue;
                const uint64_t *salt = octave_salt(o);
                s.salt[s.noct][0] = salt[0];
                s.salt[s.noct][1] = salt[1];
                s.weight[s.noct] = plan.weight[j];
                s.noct++;
            }
            out.push_back(s);
        }
        return out;
    }
#endif
    bool stepped() const { // whether the card's gate runs in steps (a `gatesteps` line)
#ifdef OCTAVIAN_CUDA
        return !family && (fronts ? groups[0].front->P : targets[0]->P).step_half > 0;
#else
        return false;
#endif
    }
#ifdef OCTAVIAN_CUDA
    // the card's floods: the feeders put the seeds that pass the card's origin test here, per target; gflood threads
    // take them a batch at a time, and what is still in after the floods goes to the CPU threads' queue
    // (ghelp: a CPU thread with nothing else to do takes seeds when more than so many wait)
    int gflood = 2, gfmin = 8, gfbatch = 4096, ghelp = 4096;
    // The gate's and the cuts' small kernels can keep a flood pass waiting for room on the card for as long as they come (seen: a
    // pass that did not end in a whole run; a higher stream priority did not help). So the feeders hold back while a pass has
    // been out for far longer than any should: 5 s for the shallow floods, 20 s for the finer ones (large caves take several
    // seconds; limits of 1 and 3 s cost dripstone caves 15%).
    struct Out {
        std::atomic<int64_t> since{0};
        double most = 5;
    };
    std::deque<Out> outs;
    std::atomic<uint64_t> held{0};
    static int64_t now_us() {
        return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now().time_since_epoch()).count();
    }
    bool overdue() {
        const int64_t t = now_us();
        for (const auto &o : outs) {
            const int64_t s = o.since.load();
            if (s && double(t - s) > 1e6 * o.most) return true;
        }
        return false;
    }
    std::atomic<bool> gflood_on{false};
    std::mutex fmu;
    std::vector<std::deque<uint64_t>> fq;
    std::atomic<uint64_t> rows_only{0}, flood_us{0}, deep_us{0}, deep_long{0}, deep_over{0}, deep_edge{0}, deep_n{0};
    // waiting for the finer floods: from here on the feeders pause
    static constexpr size_t DEEP_MOST = 8192;
    // (1: the gate takes the phasecost line's sum too, before its own stage: no gain where the windows are as narrow as
    // today's, taiga x.96, deep ocean x.98)
    int gphase = 0;
    // (dsteps: the rest of the floods, then a step of 1 quart: the exact count)
    int gfdeep = 1;
    struct Deep {
        uint64_t index;
        CardFloods c;
    };
    std::vector<std::deque<Deep>> dq;
    std::vector<std::unique_ptr<CudaFlood>> cdeep;
    std::vector<std::vector<FloodStep>> dsteps;
    std::atomic<int> nshallow{0};
    std::vector<std::vector<std::unique_ptr<CudaFlood>>> cfs;
    std::vector<std::vector<FloodStep>> fsteps; // [thread][target]; [target]
    std::vector<FloodRule> rules;
    std::vector<std::vector<uint8_t>> tables; // [target]
    // the profile's count: the seeds that wait for it (under fmu), its thread's cards
    std::vector<std::deque<uint64_t>> cq;
    std::vector<std::unique_ptr<CudaFlood>> ccount;
    std::vector<CountStep> csteps;
    std::atomic<bool> counting{false};
    std::atomic<uint64_t> count_us{0};
    int gcbatch = 16384;
    bool flood_init() {
        if (gflood <= 0 || targets.size() > 12) return false;
        rules.resize(targets.size());
        tables.resize(targets.size());
        std::vector<int> half(targets.size(), 1);
        for (size_t t = 0; t < targets.size(); t++) {
            const Profile &P = targets[t]->P;
            fsteps.emplace_back();
            if (P.ring_k > 0 || P.conds.size() > 4 || !flood_rule(targets[t]->T, world, false, rules[t], tables[t])) return false;
            for (const auto &fl : P.floods) {
                if ((fl.step < gfmin && !fsteps[t].empty()) || fsteps[t].size() == 6) break;
                fsteps[t].push_back(flood_step(fl, P.window, world));
                half[t] = std::max(half[t], fl.contour == 1 ? fsteps[t].back().half * 9 / 4 + 8 : fsteps[t].back().half);
            } // (a contour flood keeps five bitmaps)
        }
        for (size_t t = 0; t < targets.size(); t++) {
            const Profile &P = targets[t]->P;
            ccount.emplace_back();
            csteps.push_back(count_step(P.count, world));
            if (!P.count.step) continue;
            ccount[t] = std::make_unique<CudaFlood>();
            if (!ccount[t]->init(rules[t], tables[t],
                                 scheme == Scheme::AP         ? 0
                                 : scheme == Scheme::SPLITMIX ? 1
                                                              : 2,
                                 gcbatch, 1, size_t(1) << 20, 1024))
                return false;
            ccount[t]->stage = CARD_SHARE;
            counting = true;
        }
        // many targets behind one gate: a thread's floods of all of them share its rooms, made for the widest window
        // (12 targets of their own took more than a card's 8 GB)
        auto deep_half = [&](const Profile &P) {
            int h = P.window;
            for (const auto &fl : P.floods)
                if (fl.contour == 1 && fl.step < gfmin) h = std::max(h, P.window / fl.step * 9 / 4 + 8);
            return h;
        };
        int wide_deep = 1;
        for (const auto &tp : targets) wide_deep = std::max(wide_deep, deep_half(tp->P));
        const int wide = *std::max_element(half.begin(), half.end());
        if (gfdeep)
            for (size_t t = 0; t < targets.size(); t++) {
                const Profile &P = targets[t]->P;
                dsteps.emplace_back();
                const int dhalf = deep_half(P);
                if (P.floods.size() > 6 || P.floods.size() - fsteps[t].size() > 5) {
                    gfdeep = 0;
                    break;
                }
                for (size_t i = fsteps[t].size(); i < P.floods.size(); i++)
                    dsteps[t].push_back(flood_step(P.floods[i], P.window, world));
                FloodSpec one;
                one.step = 1;
                one.next = 0;
                dsteps[t].push_back(flood_step(one, P.window, world));
                cdeep.push_back(std::make_unique<CudaFlood>());
                if (family && t) cdeep.back()->lender = cdeep[0].get();
                // (on tiles for caves too now their blocks wait for work: dripstone x1.03, lush x1.01, deep dark level;
                // the first floods below lose 3% on them)
                cdeep.back()->stage = CARD_FINE;
                if (!cdeep[t]->init(rules[t], tables[t],
                                    scheme == Scheme::AP         ? 0
                                    : scheme == Scheme::SPLITMIX ? 1
                                                                 : 2,
                                    512, family ? wide_deep : dhalf, (size_t(3) << 29) / (family ? 1 : targets.size()),
                                    1u << 17)) {
                    gfdeep = 0;
                    break;
                }
            }
        if (!gfdeep) cdeep.clear();
        for (int k = 0; k < gflood; k++) {
            cfs.emplace_back();
            for (size_t t = 0; t < targets.size(); t++) {
                cfs[k].push_back(std::make_unique<CudaFlood>());
                if (family && t) cfs[k].back()->lender = cfs[k][0].get();
                if (rules[t].cave.on) cfs[k][t]->tiles = 0;
                if (!cfs[k][t]->init(rules[t], tables[t],
                                     scheme == Scheme::AP         ? 0
                                     : scheme == Scheme::SPLITMIX ? 1
                                                                  : 2,
                                     gfbatch, family ? wide : half[t])) {
                    cfs.pop_back();
                    return !cfs.empty();
                }
            }
        }
        return true;
    }
    // a card that failed answers nothing or nonsense: better no run than an empty one
    static void card_failed(const char *where) {
        if (!stop_) fprintf(stderr, "CARD FAILED in %s (%s): stopping; the seeds under way are lost\n", where, CudaGate::error());
        failed_ = true;
        stop_ = 1;
        abandon_ = true;
    }
    void deep_flooder() {
        std::vector<Deep> jobs;
        std::vector<FloodJob> fj;
        std::vector<FloodResult> res;
        std::vector<Queued> back;
        // (sized to about a second a pass: caves of millions of cells and thin beaches differ 1000-fold, and a stop
        // waits for the pass)
        size_t batch = 256;
        while (!abandon_) {
            const bool last = nshallow == 0;
            size_t t = 0, most = 0;
            jobs.clear();
            fj.clear();
            back.clear();
            {
                std::lock_guard<std::mutex> l(fmu);
                for (size_t i = 0; i < dq.size(); i++)
                    if (dq[i].size() > most) {
                        most = dq[i].size();
                        t = i;
                    }
                while (!dq[t].empty() && jobs.size() < batch) {
                    jobs.push_back(dq[t].front());
                    fj.push_back({dq[t].front().index, 0, 0});
                    dq[t].pop_front();
                }
            }
            if (jobs.empty()) {
                if (last && !most) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                continue;
            }
            TargetRun &tr = *targets[t];
            const auto w0 = Clock::now();
            const size_t first = fsteps[t].size(), n = dsteps[t].size();
            outs[0].since = now_us();
            const bool ran = cdeep[t]->run(fj, dsteps[t], {}, res);
            outs[0].since = 0;
            if (!ran) {
                card_failed("the finer floods");
                break;
            }
            for (size_t i = 0; i < jobs.size(); i++) {
                CardFloods c = jobs[i].c;
                {
                    const FloodResult &r = res[i];
                    for (int j = 0; j < r.steps && j + 1 < int(n); j++) {
                        const FloodStep &fs = dsteps[t][j];
                        c.blocks2[first + j] = r.cells[j] * uint64_t(fs.step) * fs.step * 16;
                        c.steps++;
                        tr.c[tr.s_flood + first + j].in++;
                        if (r.cells[j] >= fs.min_cells) tr.c[tr.s_flood + first + j].out++;
                        else c.out = true;
                    }
                    deep_n++;
                    if (r.flags & FLOOD_OVERFLOW) deep_over++;
                    else if (r.steps == int(n) && (r.edge >> (n - 1) & 1)) deep_edge++; // (left to the CPU's count)
                    if (r.steps == int(n) && !(r.edge >> (n - 1) & 1)) {
                        c.exact = uint64_t(r.cells[n - 1]) * 16;
                        tr.c[tr.s_exact].in++;
                    }
                }
                uint64_t best = c.exact;
                for (int j = 0; j < c.steps; j++)
                    if (tr.P.floods[j].lowpass >= 99 && tr.P.floods[j].wscale == 1) best = std::max(best, c.blocks2[j]);
                if ((c.out || (c.exact && double(c.exact) < tr.P.candidate * 1e6)) && hitfloor > 0 &&
                    double(best) < hitfloor * tr.P.candidate * 1e6)
                    continue;
                back.push_back({int(t), jobs[i].index, true, c});
            }
            const double took = std::chrono::duration<double>(Clock::now() - w0).count();
            deep_us += uint64_t(1e6 * took);
            deep_long = std::max<uint64_t>(deep_long, uint64_t(1e6 * took));
            if (took > 1) batch = std::max<size_t>(64, batch / 2);
            else if (took < 0.4 && jobs.size() == batch) batch = std::min<size_t>(4096, batch * 2);
            std::lock_guard<std::mutex> l(qmu);
            for (const auto &q : back) gq.push_back(q);
        }
        nflood--;
    }
    // the count of the target's cells around the origin, for the seeds that passed the card's origin test: what is left
    // goes on to the flood threads
    void counter() {
        std::vector<FloodJob> jobs;
        std::vector<int> res;
        auto waited = Clock::now();
        while (!abandon_) {
            const bool last = !feeding.load();
            size_t t = 0, most = 0;
            jobs.clear();
            {
                std::lock_guard<std::mutex> l(fmu);
                for (size_t i = 0; i < cq.size(); i++)
                    if (cq[i].size() > most) {
                        most = cq[i].size();
                        t = i;
                    }
                if (most >= size_t(gcbatch) / 2 ||
                    (most && (last || std::chrono::duration<double>(Clock::now() - waited).count() > 0.3)))
                    while (!cq[t].empty() && jobs.size() < size_t(gcbatch)) {
                        jobs.push_back({cq[t].front(), 0, 0});
                        cq[t].pop_front();
                    }
            }
            if (jobs.empty()) {
                if (last && !most) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }
            TargetRun &tr = *targets[t];
            const auto w0 = Clock::now();
            if (!ccount[t]->count(jobs, csteps[t], tr.points, res)) {
                card_failed("the count");
                break;
            }
            uint64_t in = 0;
            {
                std::lock_guard<std::mutex> l(fmu);
                for (size_t i = 0; i < jobs.size(); i++)
                    if (res[i] >= 0) {
                        fq[t].push_back(jobs[i].index);
                        in++;
                    }
            }
            tr.c[tr.s_count].in += jobs.size();
            tr.c[tr.s_count].out += in;
            count_us += uint64_t(std::chrono::duration<double, std::micro>(Clock::now() - w0).count());
            waited = Clock::now();
        }
        counting = false;
    }
    void flooder(int k) {
        std::vector<FloodJob> jobs;
        std::vector<FloodResult> res;
        const std::vector<std::pair<int, int>> origin{{0, 0}};
        std::vector<Queued> back;
        auto waited = Clock::now();
        while (!abandon_) {
            const bool last = !feeding.load() && !counting.load();
            size_t t = 0, most = 0;
            jobs.clear();
            {
                std::lock_guard<std::mutex> l(fmu);
                for (size_t i = 0; i < fq.size(); i++)
                    if (fq[i].size() > most) {
                        most = fq[i].size();
                        t = i;
                    }
                if (most >= size_t(gfbatch) / 2 ||
                    (most &&
                     (last || std::chrono::duration<double>(Clock::now() - waited).count() > (ghelp < gfbatch / 2 ? 0.5 : 0.05))))
                    while (!fq[t].empty() && jobs.size() < size_t(gfbatch)) {
                        jobs.push_back({fq[t].front(), 0, 0});
                        fq[t].pop_front();
                    }
            }
            if (jobs.empty()) {
                if (last && !most) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }
            TargetRun &tr = *targets[t];
            const auto w0 = Clock::now();
            back.clear();
            tr.c[tr.s_origin].in += jobs.size();
            bool cpu_free;
            {
                std::lock_guard<std::mutex> l(qmu);
                cpu_free = gq.size() < 256;
            }
            outs[k + 1].since = now_us();
            const bool ran = cfs[k][t]->run(jobs, fsteps[t], origin, res);
            outs[k + 1].since = 0;
            if (!ran) {
                card_failed("the floods");
                break;
            }
            for (size_t i = 0; i < jobs.size(); i++) {
                const FloodResult &r = res[i];
                if (r.flags & FLOOD_NO_START) continue;
                tr.c[tr.s_origin].out++;
                CardFloods c;
                c.steps = r.steps;
                uint64_t best = 0;
                for (int j = 0; j < r.steps; j++) {
                    const FloodStep &fs = fsteps[t][j];
                    c.blocks2[j] = r.cells[j] * uint64_t(fs.step) * fs.step * 16;
                    if (!fs.lowpass && fs.wscale == 1) best = std::max(best, c.blocks2[j]);
                    tr.c[tr.s_flood + j].in++;
                    if (r.cells[j] >= fs.min_cells) tr.c[tr.s_flood + j].out++;
                    else c.out = true;
                }
                if (c.out && hitfloor > 0 && double(best) < hitfloor * tr.P.candidate * 1e6)
                    continue; // (turned down and too small to log)
                // (else the CPU's: the card is behind and a thread is free)
                if (gfdeep && !c.out && !(r.flags & FLOOD_OVERFLOW)) {
                    std::lock_guard<std::mutex> l(fmu);
                    if (dq[t].size() < DEEP_MOST || !cpu_free) {
                        dq[t].push_back({jobs[i].index, c});
                        continue;
                    }
                }
                rows_only += c.out;
                back.push_back({int(t), jobs[i].index, true, c});
            }
            flood_us += uint64_t(std::chrono::duration<double, std::micro>(Clock::now() - w0).count());
            waited = Clock::now();
            std::lock_guard<std::mutex> l(qmu);
            for (const auto &q : back) gq.push_back(q);
        }
        nshallow--;
        nflood--;
    }
#endif
#ifdef OCTAVIAN_CUDA
    // family=1: the octaves that every target's gate asks for at the same centre, each with the widest of their windows
    Gate family_gate() const {
        Gate g;
        g.world = world;
        for (const auto &l : head(groups[0]).P.gate.layers) {
            double half = l.half;
            bool all = true;
            for (const auto &u : groups) {
                bool has = false;
                for (const auto &m : head(u).P.gate.layers)
                    if (m.channel == l.channel && m.octave == l.octave && m.c45 == l.c45) {
                        has = true;
                        half = std::max(half, m.half);
                    }
                all &= has;
            }
            if (all && half < .5) g.add(l.channel, l.octave, l.centre, half);
        }
        return g;
    }
    static CudaFamilyTarget family_target(const Profile &P) {
        struct Sum {
            Channel channel;
            int octave;
            double centre, weight;
        };
        std::vector<Sum> s;
        double limit = 1e30;
        int mode = 1;
        if (!P.phasesum.empty()) {
            mode = P.phasesum_sq ? 2 : 0;
            limit = P.phasesum_room();
            for (const auto &l : P.phasesum) s.push_back({l.channel, l.octave, l.weight > 0 ? .5 : 0., std::fabs(l.weight)});
        } else if (!P.gatecost.empty()) {
            limit = P.gatecost_limit;
            for (const auto &l : P.gatecost) s.push_back({l.channel, l.octave, l.centre, l.weight});
        }
        // (the target's own first stage asks again, for the running cost)
        else if (!P.phasecost.empty() && P.areas.empty()) {
            limit = P.phasecost_limit * 1.00001 + 1e-4;
            for (const auto &l : P.phasecost)
                if (l.weight > 0) s.push_back({l.channel, l.octave, l.centre, l.weight});
            for (const auto &l : P.phasecost)
                if (l.weight < 0) {
                    s.clear();
                    limit = 1e30;
                    break;
                }
        }
        return GpuGate::family_target(P.gate, s, limit, mode);
    }
#endif
    void feeder(int f) {
        GpuGate &vk = *vks[f];
#ifdef OCTAVIAN_CUDA
        CudaCuts *cc = cc_ok ? ccs[f].get() : nullptr;
#endif
        const uint64_t blk0 = uint64_t(ggroups) * 64 * gper;
        uint64_t blk = blk0;
        std::vector<uint64_t> got;
#ifdef OCTAVIAN_CUDA
        const int sch = scheme == Scheme::AP ? 0 : scheme == Scheme::SPLITMIX ? 1 : 2;
        auto set_gate = [&](const TargetRun &tr) {
            if (!tr.P.gatecost.empty()) vk.set(tr.P.gate, scheme, tr.P.gatecost_sums(), tr.P.gatecost_limit, 1);
            else
                // (the phase cost's own stage then has only the seeds that pass, for the discs' running cost)
                if (const auto sums = tr.P.phasecost_in_gate(); gphase && !sums.empty() && tr.P.phasesum.empty())
                    vk.set(tr.P.gate, scheme, sums, tr.P.phasecost_limit * 1.00001 + 1e-4, 1);
                else
                    vk.set(tr.P.gate, scheme, tr.P.phasesum, tr.P.phasesum_limit,
                           tr.P.phasesum_sq ? 2 : 0); // (the phase sum in the gate itself)
            vk.set_steps(tr.P);
        };
        // target t's waiting seeds through its stages, and on to its count or its floods
        auto cuts_of = [&](size_t t, const std::function<void(CudaCuts &, uint64_t &, uint64_t &)> &run) {
            TargetRun &tr = *targets[t];
            const CudaOriginSpec os = origin_spec(tr.P, tr.T, RULE_FIRST);
            uint64_t gated = 0, passed = 0;
            got.clear();
            cc->cascade = tr.P.cascade && gcascade;
            cc->set(cut_specs(tr.P), sch, &os, &rules[t], &tables[t]);
            cc->origin_ok = 0;
            cc->look_out = 0;
            run(*cc, gated, passed);
            tr.c[0].out += gated;
            if (!tr.P.cuts.empty()) {
                tr.c[1].in += gated;
                tr.c[tr.P.cuts.size()].out += passed;
            }
            tr.c[tr.s_origin].in += passed - std::min<uint64_t>(passed, got.size() + cc->look_out);
            if (tr.s_look >= 0 && cc->looks_first) {
                tr.c[tr.s_look].in += passed;
                tr.c[tr.s_look].out += passed - std::min<uint64_t>(passed, cc->look_out);
            } else if (tr.s_look >= 0) {
                const uint64_t ok = cc->origin_ok - std::min<uint64_t>(cc->origin_ok, got.size());
                tr.c[tr.s_origin].out += ok;
                tr.c[tr.s_look].in += ok + got.size();
                tr.c[tr.s_look].out += got.size();
            }
            std::lock_guard<std::mutex> l(fmu);
            auto &to = tr.s_count >= 0 ? cq[t] : fq[t];
            to.insert(to.end(), got.begin(), got.end());
        };
        // a group's front: its seeds wait in chosen, then go through every member's stages
        std::vector<std::vector<uint64_t>> chosen(groups.size());
        auto to_members = [&](size_t g, size_t least) {
            if (chosen[g].size() < std::max<size_t>(least, 1)) return;
            for (const size_t t : groups[g].members)
                if (!CudaGate::failed())
                    cuts_of(t, [&](CudaCuts &c, uint64_t &gated, uint64_t &passed) {
                        got = chosen[g];
                        size_t p = 0;
                        gated = got.size();
                        c.run(got, &p);
                        passed = p;
                    });
            chosen[g].clear();
        };
        auto front_of = [&](size_t g, const std::function<void(CudaCuts &, uint64_t &, uint64_t &)> &run) {
            TargetRun &F = *groups[g].front;
            CudaOriginSpec os = origin_spec(F.P, F.T);
            os.front = 1;
            uint64_t gated = 0, passed = 0;
            cc->cascade = 0;
            cc->set(cut_specs(F.P), sch, &os);
            run(*cc, gated, passed);
            F.c[0].out += gated;
            F.c[F.s_origin].in += gated;
            F.c[F.s_origin].out += passed;
            if (!CudaGate::failed()) to_members(g, FRONT_PART);
            return gated;
        };
        CudaFamily *fam = family ? fams[f].get() : nullptr;
        auto family_out = [&](uint32_t least) { // the lists of `least` seeds or more
            for (size_t g = 0; g < groups.size() && !CudaGate::failed(); g++)
                if (fam->n[g] >= least) {
                    std::vector<uint64_t> &to = groups[g].front ? chosen[g] : got;
                    auto run = [&](CudaCuts &c, uint64_t &gated, uint64_t &passed) {
                        size_t p = 0;
                        gated = fam->n[g];
                        c.run_card(fam->list(int(g)), fam->n[g], to, &p);
                        passed = p;
                        fam->n[g] = 0;
                    };
                    if (groups[g].front) front_of(g, run);
                    else cuts_of(groups[g].members[0], run);
                }
        };
        // (halves where the gate's list overflows; the seeds past the shared gate)
        std::function<uint64_t(uint64_t, uint64_t)> family_block = [&](uint64_t base, uint64_t n) -> uint64_t {
            uint32_t found = 0, part = 0;
            const uint64_t *on_card = vk.g.run_card(base, n, found);
            if (CudaGate::failed()) return 0;
            if (!on_card) {
                if (n < 2) return 0;
                const uint64_t a = family_block(base, n / 2);
                return a + family_block(base + n / 2, n - n / 2);
            }
            part = found;
            for (uint32_t at = 0; at < found && !CudaGate::failed();) {
                const uint32_t m = std::min(part, found - at);
                if (fam->run(on_card + at, m)) {
                    at += m;
                    continue;
                }
                bool waits = false;
                for (const uint32_t w : fam->n) waits |= w > 0;
                if (waits) family_out(1);
                else part = std::max(1u, m / 2); // (a list was full)
            }
            return found;
        };
        if (family) vk.set(family_gate(), scheme);
#endif
        while (!stop_) {
            size_t qs;
            {
                std::lock_guard<std::mutex> l(qmu);
                qs = gq.size();
            }
#ifdef OCTAVIAN_CUDA
            if (gflood_on) {
                std::lock_guard<std::mutex> l(fmu);
                for (const auto &q : fq)
                    if (q.size() > size_t(gfbatch) * 16) qs = gqueue;
                for (const auto &q : cq)
                    if (q.size() > size_t(gcbatch) * 8) qs = gqueue;
                for (const auto &q : dq)
                    if (q.size() >= DEEP_MOST) qs = gqueue;
            }
#endif
            if (qs >= gqueue) {
                nap(2, feed_us);
                continue;
            }
#ifdef OCTAVIAN_CUDA
            if (gflood_on && overdue()) {
                held++;
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                continue;
            }
#endif
            // (most: the seeds its gate lets through, of the target with the widest)
            const uint64_t base = next.fetch_add(blk), size = blk;
            uint64_t most = 1;
            if (count && base >= start + count) break;
#ifdef OCTAVIAN_CUDA
            if (family) {
                const uint64_t n = count ? std::min<uint64_t>(size, start + count - base) : size;
                most = std::max(most, family_block(base, n));
                if (!CudaGate::failed()) family_out(family_part);
                if (CudaGate::failed()) {
                    card_failed("the shared gate or a target's cuts");
                    break;
                }
                for (auto &tp : targets) tp->c[0].in += n;
                for (auto &u : groups)
                    if (u.front) u.front->c[0].in += n;
            } else if (fronts) {
                const uint64_t n = count ? std::min<uint64_t>(size, start + count - base) : size;
                set_gate(*groups[0].front);
                most = std::max(most, front_of(0, [&](CudaCuts &c, uint64_t &gated, uint64_t &passed) {
                                    vk.run_cuts(c, base, n, chosen[0], gated, passed);
                                }));
                if (CudaGate::failed()) {
                    card_failed("the front or a target's cuts");
                    break;
                }
                groups[0].front->c[0].in += n;
                for (auto &tp : targets) tp->c[0].in += n;
            } else
#endif
                for (size_t t = 0; t < targets.size(); t++) {
                    TargetRun &tr = *targets[t];
                    const uint64_t t0 = __rdtsc();
#ifdef OCTAVIAN_CUDA
                    set_gate(tr);
#else
                vk.set(tr.P.gate, scheme);
#endif
                    got.clear();
                    bool cut = false;
                    const uint64_t n = count ? std::min<uint64_t>(size, start + count - base) : size;
                    tr.c[0].in += n;
#ifdef OCTAVIAN_CUDA
                    const bool card_origin = gorigin_on.load(std::memory_order_relaxed) && tr.P.conds.size() <= 4;
                    // the cuts on the card too, and the origin box test, on the gate's seeds where they are
                    if (cc && gpucuts && (!tr.P.cuts.empty() || card_origin)) {
                        const CudaOriginSpec os =
                            card_origin ? origin_spec(tr.P, tr.T, gflood_on ? RULE_FIRST : nullptr) : CudaOriginSpec{};
                        cc->cascade = tr.P.cascade && gcascade;
                        cc->set(cut_specs(tr.P),
                                scheme == Scheme::AP         ? 0
                                : scheme == Scheme::SPLITMIX ? 1
                                                             : 2,
                                card_origin ? &os : nullptr, card_origin && gflood_on ? &rules[t] : nullptr,
                                card_origin && gflood_on ? &tables[t] : nullptr);
                        uint64_t gated = 0, passed = 0;
                        cc->origin_ok = 0;
                        cc->look_out = 0;
                        vk.run_cuts(*cc, base, n, got, gated, passed);
                        if (CudaGate::failed()) {
                            card_failed("the gate or the cuts");
                            break;
                        }
                        most = std::max(most, gated);
                        tr.c[0].out += gated;
                        if (!tr.P.cuts.empty()) {
                            tr.c[1].in += gated;
                            tr.c[tr.P.cuts.size()].out += passed;
                        }
                        // (seeds the card's origin test turned down: they entered the origin stage)
                        tr.c[tr.s_origin].in += passed - std::min<uint64_t>(passed, got.size() + cc->look_out);
                        if (tr.s_look >= 0 && card_origin && gflood_on && cc->looks_first) {
                            tr.c[tr.s_look].in += passed;
                            tr.c[tr.s_look].out += passed - std::min<uint64_t>(passed, cc->look_out);
                        } // (the cascade: the looks came first)
                        else if (tr.s_look >= 0 && card_origin) {
                            const uint64_t ok = cc->origin_ok - std::min<uint64_t>(cc->origin_ok, got.size());
                            tr.c[tr.s_origin].out += ok;
                            tr.c[tr.s_look].in += ok + (gflood_on ? got.size() : 0);
                            if (gflood_on) tr.c[tr.s_look].out += got.size();
                        }
                        cut = true;
                        if (gflood_on) {
                            std::lock_guard<std::mutex> l(fmu);
                            auto &to = tr.s_count >= 0 ? cq[t] : fq[t];
                            to.insert(to.end(), got.begin(), got.end());
                            got.clear();
                        }
                    }
#endif
                    if (!cut) {
                        // (in no order: the queue's order does not matter)
                        gate_all(vk, base, ggroups, gper, got);
#ifdef OCTAVIAN_CUDA
                        if (CudaGate::failed()) {
                            card_failed("the gate");
                            break;
                        }
#endif
                        if (count)
                            got.erase(std::remove_if(got.begin(), got.end(), [&](uint64_t k) { return k >= start + count; }),
                                      got.end());
#ifndef OCTAVIAN_CUDA
                        if (!tr.P.phasesum.empty())
                            got.erase(std::remove_if(got.begin(), got.end(),
                                                     [&](uint64_t k) { return !tr.P.phasesum_pass(seed_of(scheme, k)); }),
                                      got.end());
#endif
                        tr.c[0].out += got.size();
                    }
                    {
                        std::lock_guard<std::mutex> l(qmu);
                        for (const uint64_t k : got) gq.push_back({int(t), k, cut, {}});
                    }
                    tr.gpu_cyc += __rdtsc() - t0;
                }
            // blocks of about 2 million gated seeds: each launch on the card takes some 20 us whatever its size (the
            // narrowest gates let 100,000 of the first block's 2^26 through)
            // (behind a gate in steps the first stage is a permutation, no phases: as many seeds as fit the cuts' room,
            // 2^22, for that is most of what the stages behind it get)
            const uint64_t few = stepped() ? 1900000 : 1000000, many = stepped() ? 4100000 : 3500000;
            if (most > 1 && size == blk) {
                if (most < few && blk < blk0 * 32 && blk < (1ull << 31)) blk *= 2;
                else if (most > many && blk > blk0) blk /= 2;
            }
        }
#ifdef OCTAVIAN_CUDA
        if (family && !failed_) family_out(1);
        for (size_t g = 0; g < groups.size() && !failed_; g++)
            if (groups[g].front) to_members(g, 1);
#endif
        if (--nfeed == 0) feeding = false;
    }
#endif
    // the feeders' waits for a full queue, the CPU threads' for work
    std::atomic<uint64_t> feed_us{0}, idle_us{0};
    static void nap(int ms, std::atomic<uint64_t> &us) {
        const auto t = Clock::now();
        std::this_thread::sleep_for(std::chrono::milliseconds(ms));
        us += uint64_t(std::chrono::duration<double, std::micro>(Clock::now() - t).count());
    }
    void worker() {
        std::vector<uint64_t> surv, work;
        std::vector<uint8_t> st;
        std::vector<int> stack;
        std::vector<Sampler> samplers(BATCH);
        std::vector<Item> items;
        items.reserve(BATCH);
        std::vector<Queued> taken;
        while (!abandon_) {
            taken.clear();
            {
                std::lock_guard<std::mutex> l(qmu);
                const size_t most = gq.empty() || gq.front().card.steps < 0 ? 256 : 4;
                while (!gq.empty() && taken.size() < most) {
                    taken.push_back(gq.front());
                    gq.pop_front();
                }
            }
            if (!taken.empty()) { // gated on the GPU: group by target, in queue order
                for (size_t t = 0; t < targets.size(); t++)
                    for (int cut = 0; cut < 2; cut++) {
                        surv.clear();
                        for (const auto &q : taken)
                            if (q.card.steps < 0 && q.target == int(t) && q.cut == bool(cut)) surv.push_back(q.index);
                        if (!surv.empty()) process(*targets[t], surv, samplers, items, st, stack, cut);
                    }
                for (const auto &q : taken)
                    if (q.card.steps >= 0) { // from the card's floods
                        if (abandon_) break;
                        Sampler &s = samplers[0];
                        const uint64_t seed = seed_of(scheme, q.index);
                        s.reset(seed, world);
                        Item it{q.index, seed, &s};
                        finish_seed(*targets[q.target], it, st, stack, &q.card);
                    }
                continue;
            }
#ifdef OCTAVIAN_CUDA
            // nothing back from the card: help with the seeds waiting for its floods
            if (gflood_on && !cpugate) {
                size_t t = 0;
                surv.clear();
                {
                    std::lock_guard<std::mutex> l(fmu);
                    for (size_t i = 0; i < fq.size(); i++)
                        if (fq[i].size() > fq[t].size()) t = i;
                    if (!fq.empty() && fq[t].size() > size_t(ghelp))
                        for (int i = 0; i < 32 && !fq[t].empty(); i++) {
                            surv.push_back(fq[t].back());
                            fq[t].pop_back();
                        }
                }
                if (!surv.empty()) {
                    process(*targets[t], surv, samplers, items, st, stack, true);
                    continue;
                }
            }
#endif
            if (!cpugate && (feeding || nflood > 0)) {
                nap(1, idle_us);
                continue;
            }
            // (no new seeds; the queues are finished)
            if (stop_) {
                if (feeding || nflood > 0) {
                    nap(1, idle_us);
                    continue;
                }
                std::lock_guard<std::mutex> l(qmu);
                if (gq.empty()) break;
                continue;
            }
            const uint64_t k0 = next.fetch_add(CHUNK);
            if (count && k0 >= start + count) {
                if (feeding || nflood > 0) {
                    nap(1, idle_us);
                    continue;
                }
                std::lock_guard<std::mutex> l(qmu);
                if (gq.empty()) break;
                continue;
            }
            const uint64_t n = count ? std::min<uint64_t>(CHUNK, start + count - k0) : CHUNK;
            for (auto &tp : targets) {
                TargetRun &tr = *tp;
                surv.clear();
                uint64_t t0 = __rdtsc();
                const uint64_t n8 = n & ~7ULL;
                tr.P.gate.run(scheme, k0, int(n8), surv, &work);
                for (uint64_t k = k0 + n8; k < k0 + n; k++)
                    if (tr.P.gate.pass(seed_of(scheme, k))) surv.push_back(k);
                if (!tr.P.phasesum.empty()) {
                    size_t q = 0;
                    for (const uint64_t k : surv)
                        if (tr.P.phasesum_pass(seed_of(scheme, k))) surv[q++] = k;
                    surv.resize(q);
                }
                tr.c[0].in += n;
                tr.c[0].out += surv.size();
                tr.c[0].cyc += __rdtsc() - t0;
                process(tr, surv, samplers, items, st, stack);
            }
        }
    }

    std::vector<Stage> stages() {
        std::vector<Stage> out;
        double total = 0;
        for (auto &tp : targets)
            for (size_t i = 0; i < tp->names.size(); i++) total += double(tp->c[i].cyc.load());
        for (const auto &u : groups)
            if (u.front)
                for (const int i : {0, u.front->s_origin}) {
                    Stage s;
                    s.name = "front of " + std::to_string(u.members.size()) + (i ? ": cost, cuts and discs" : ": gate");
                    s.in = double(u.front->c[i].in.load());
                    s.out = double(u.front->c[i].out.load());
                    s.share = 0;
                    out.push_back(s);
                }
        for (auto &tp : targets)
            for (size_t i = 0; i < tp->names.size(); i++) {
                Stage s;
                s.name = (targets.size() > 1 ? tp->P.key + " " : "") + tp->names[i];
                s.in = double(tp->c[i].in.load());
                s.out = double(tp->c[i].out.load());
                s.share = total > 0 ? double(tp->c[i].cyc.load()) / total : 0;
                out.push_back(s);
            }
        return out;
    }
};

int main(int argc, char **argv) {
#ifdef OCT_SYNTH
    synth_args(argc, argv, synth_card_cuts); // (synth=FILE)
#endif
    // set, not left to the driver: unset, some cards ran flood-bound profiles at 0.5-0.9 of their speed (why is not
    // known; 32 was 2-4% slower than 8)
    setenv("CUDA_DEVICE_MAX_CONNECTIONS", "8", 0);
    if (argc < 6) {
        fprintf(stderr, "usage: origin PROFILE[,PROFILE...] START COUNT RUN_DIR THREADS [key=value ...]\n");
        return 2;
    }
    Engine E;
    std::vector<std::string> paths;
    std::vector<int> group_of;
    std::vector<char> is_front; // (PROFILE, or FRONT:PROFILE:PROFILE..)
    E.start = std::stoull(argv[2]);
    E.count = std::stoull(argv[3]);
    const std::string dir = argv[4];
    E.threads = std::stoi(argv[5]);
    std::string cost = "null";
    std::vector<std::string> overrides;
    int gpu = 1;
    [[maybe_unused]] int gqueues = 0;
    bool with_front = false, with_family = false;
    double family_part = 1e6;
    [[maybe_unused]] bool cpugate_set = false;
    for (int i = 6; i < argc; i++) {
        const std::string kv = argv[i];
        const auto e = kv.find('=');
        const std::string k = kv.substr(0, e), v = e == std::string::npos ? "" : kv.substr(e + 1);
        if (k == "cost") cost = v;
        else if (k == "front") with_front = v != "0";
        else if (k == "family") with_family = v != "0";
        else if (k == "familypart") family_part = std::stod(v) * 1e3;
        else if (k == "hitfloor") E.hitfloor = std::stod(v);
        else if (k == "drain") E.drain = std::stod(v);
        else if (k == "gfeed") E.gfeed = std::stoi(v);
        else if (k == "gpu") gpu = std::stoi(v);
        else if (k == "gper") E.gper = uint32_t(std::stoul(v));
        else if (k == "ggroups") E.ggroups = uint32_t(std::stoul(v));
        else if (k == "gqueue") E.gqueue = std::stoul(v);
        else if (k == "cpugate") {
            E.cpugate = std::stoi(v) != 0;
            cpugate_set = true;
        } else if (k == "gpucuts") E.gpucuts = std::stoi(v) != 0;
        else if (k == "gorigin") E.gorigin = std::stoi(v);
#ifdef OCTAVIAN_CUDA
        else if (k == "gcascade") E.gcascade = std::stoi(v);
        else if (k == "gphase") E.gphase = std::stoi(v);
        else if (k == "cwarps") contour_block = std::stoi(v);
        else if (k == "gflood") E.gflood = std::stoi(v);
        else if (k == "gfdeep") E.gfdeep = std::stoi(v);
        else if (k == "gfmin") E.gfmin = std::max(4, std::stoi(v));
        else if (k == "gfbatch") E.gfbatch = std::max(64, std::stoi(v));
        else if (k == "ghelp") E.ghelp = std::max(0, std::stoi(v));
        else if (k == "gqueues") gqueues = std::clamp(std::stoi(v), 0, 32);
#else
        else if (k == "cwarps" || k == "gqueues" || k == "gcascade" || k == "gphase" || k == "gflood" || k == "gfmin" ||
                 k == "gfdeep" || k == "gfbatch" || k == "ghelp") {
        }
#endif
        else overrides.push_back(kv);
    }
    {
        std::string all = argv[1];
        if (with_front) std::replace(all.begin(), all.end(), ',', ':');
        std::stringstream ss(all);
        std::string q;
        int g = 0;
        while (std::getline(ss, q, ',')) {
            std::stringstream one(q);
            std::string p;
            const bool front = q.find(':') != std::string::npos;
            for (bool first = true; std::getline(one, p, ':'); first = false) {
                paths.push_back(p);
                group_of.push_back(g);
                is_front.push_back(front && first);
            }
            g++;
        }
        E.groups.resize(g);
        for (const char f : is_front) E.fronts |= f != 0;
        if (E.fronts && g > 1 && !with_family) {
            fprintf(stderr, "a front beside other profiles needs family=1\n");
            return 2;
        }
    }
    for (size_t i = 0; i < paths.size(); i++) {
        Profile p = Profile::load(paths[i]);
        if (!is_front[i])
            for (const auto &kv : overrides)
                if (!p.set(kv)) {
                    fprintf(stderr, "unknown override %s\n", kv.c_str());
                    return 2;
                }
        if (p.region != "origin") {
            fprintf(stderr, "%s: region %s (origin takes origin profiles)\n", paths[i].c_str(), p.region.c_str());
            return 2;
        }
        for (const auto &f : p.floods)
            if (f.mean) {
                fprintf(stderr, "%s: flood .. mean is the whole-world engine's\n", paths[i].c_str());
                return 2;
            }
        if (i == 0) {
            E.world = p.world;
            E.scheme = p.scheme;
        } else if (p.world != E.world || p.scheme != E.scheme) {
            fprintf(stderr, "%s: every profile of a session needs the same world and seed scheme\n", paths[i].c_str());
            return 2;
        }
        Engine::Group &G = E.groups[group_of[i]];
        if (is_front[i]) {
            if (i + 1 >= paths.size() || group_of[i + 1] != group_of[i] ||
                (p.cuts.empty() && p.discs.empty() && p.phasecost.empty() && p.areas.empty())) {
                fprintf(
                    stderr,
                    "%s: a front chooses the seeds for the profiles behind it: it needs a phasecost, cut or disc line, and at least one profile\n",
                    paths[i].c_str());
                return 2;
            }
            G.front = std::make_unique<TargetRun>(p);
            fprintf(stderr, "front %s: gate %zu layers (%.3g of the seeds), %zu cuts, %zu discs\n", paths[i].c_str(),
                    p.gate.layers.size(), p.gate.share(), p.cuts.size(), p.discs.size());
            continue;
        }
        G.members.push_back(E.targets.size());
        E.targets.push_back(std::make_unique<TargetRun>(p));
        fprintf(stderr, "%s: gate %zu layers (%.3g of the seeds), %zu cuts, %zu floods, candidates from %.3gM\n", p.key.c_str(),
                p.gate.layers.size(), p.gate.share(), p.cuts.size(), p.floods.size(), p.candidate);
    }
    RunLog log(dir, ",lowpass,oT,oH,oC,oE,oW");
    E.log = &log;
    {
        std::string profiles = "[", keys = "[";
        for (const auto &u : E.groups)
            if (u.front) profiles += RunLog::str(u.front->P.text) + ", "; // (the fronts first)
        for (size_t i = 0; i < E.targets.size(); i++) {
            profiles += (i ? ", " : "") + RunLog::str(E.targets[i]->P.text);
            keys += (i ? ", " : "") + RunLog::str(E.targets[i]->P.key);
        }
        profiles += "]";
        keys += "]";
        std::string args;
        for (int i = 1; i < argc; i++) args += (i > 1 ? " " : "") + std::string(argv[i]);
        double exact_from = 1e18;
        for (auto &t : E.targets)
            if (!t->P.floods.empty()) exact_from = std::min(exact_from, t->P.floods.back().next * 1e6);
        log.meta({{"engine", "\"origin\""},
                  {"version", "\"0.1\""},
                  {"targets", keys},
                  {"profiles", profiles},
                  {"args", RunLog::str(args)},
                  {"threads", std::to_string(E.threads)},
                  {"first", std::to_string(E.start)},
                  {"scheme", RunLog::str(scheme_name(E.scheme))},
                  {"world", E.world == LB ? "\"lb\"" : "\"sb\""},
                  {"cost_per_hour", cost},
                  {"exact_from", std::to_string(exact_from)},
                  {"started", RunLog::str(now_iso())}});
    }
#ifdef OCTAVIAN_CUDA
    // (behind a gate in steps the card is quicker, by 2%, where the feeders' kernels take turns than where they share
    // it: two queues, one of them open to the floods. Before the first CUDA call, which reads it)
    if (!gqueues && !with_family && E.stepped()) gqueues = 2;
    if (gqueues) setenv("CUDA_DEVICE_MAX_CONNECTIONS", std::to_string(gqueues).c_str(), 1);
#endif
    catch_stop(stop_);
    E.next = E.start;
    const auto t0 = Clock::now();
    auto last = t0;
    std::vector<std::thread> feeders;
#ifdef OCTAVIAN_GPU
    if (gpu) {
        try {
            for (int f = 0; f < std::clamp(E.gfeed, 1, 12); f++) {
                E.vks.push_back(std::make_unique<GpuGate>());
                E.vks.back()->init(std::string(argv[0]).substr(0, std::string(argv[0]).rfind('/') + 1) + "gate.spv", 1u << 23);
            }
            E.feeding = true;
            fprintf(stderr, "GPU gate on %s (%zu feeders)\n", E.vks[0]->name.c_str(), E.vks.size());
        } catch (const std::exception &ex) {
            fprintf(stderr, "no GPU gate (%s): CPU only\n", ex.what());
            E.vks.clear();
        }
        if (E.fronts && (E.vks.empty() || !E.gpucuts)) {
            fprintf(stderr, "a front runs on a card only\n");
            return 3;
        }
#ifdef OCTAVIAN_CUDA
        if (E.feeding && E.gpucuts) {
            E.cc_ok = true;
            for (size_t f = 0; f < E.vks.size() && E.cc_ok; f++) {
                E.ccs.push_back(std::make_unique<CudaCuts>());
                E.cc_ok = E.ccs.back()->init(1u << 22);
            }
            E.family = with_family;
            if (E.cc_ok && E.gorigin != 0 && E.flood_init()) {
                E.fq.resize(E.targets.size());
                E.cq.resize(E.targets.size());
                E.dq.resize(E.targets.size());
                E.gflood_on = true;
                E.gorigin = 1;
                if (!cpugate_set) E.cpugate = false;
                fprintf(stderr, "floods down to step %d on the card too (%zu threads)%s\n", E.gfmin, E.cfs.size(),
                        E.gfdeep ? ", the finer ones and the exact count too" : "");
            } else {
                E.cfs.clear();
                E.counting = false;
            }
            // (the card tests these lines with the origin only)
            for (const auto &t : E.targets)
                if (!t->P.discs.empty() || !t->P.phasecost.empty() || !t->P.areas.empty()) E.gorigin = 1;
            E.gorigin_on = E.gorigin != 0;
            if (E.fronts && !E.gflood_on) {
                fprintf(
                    stderr,
                    "a front wants the origin test and the floods on the card: no room for %zu targets, or a profile that cannot run there\n",
                    E.targets.size());
                return 3;
            }
            if (with_family) {
                std::vector<CudaFamilyTarget> T;
                for (const auto &u : E.groups) T.push_back(Engine::family_target(E.head(u).P));
                const Gate shared = E.family_gate();
                E.family_part = uint32_t(family_part);
                if (!E.gflood_on || E.scheme != Scheme::AP || shared.layers.empty()) {
                    fprintf(
                        stderr,
                        "family=1 needs profiles that gate an octave at the same centre, seeds of scheme ap, and the floods on the card\n");
                    return 3;
                }
                for (size_t f = 0; f < E.vks.size(); f++) {
                    E.fams.push_back(std::make_unique<CudaFamily>());
                    if (!E.fams.back()->init(T, uint32_t(std::min(4.1e6, family_part + 1.5e6)))) {
                        fprintf(stderr, "family=1: no room on the card, or too many octaves or terms\n");
                        return 3;
                    }
                }
                std::string g;
                for (const auto &l : shared.layers) {
                    char q[64];
                    snprintf(q, sizeof q, " %s %d %.4f %.4f", CHANNEL_NAMES[l.channel], l.octave, l.centre, l.half);
                    g += q;
                }
                fprintf(stderr, "one gate for %zu profiles or fronts:%s (%.3g of the seeds)\n", E.groups.size(), g.c_str(),
                        shared.share());
            }
            fprintf(stderr, "%s\n",
                    E.cc_ok ? (E.gorigin == 2 ? "cuts on the card too, the origin box test too if it pays (gorigin=2)"
                               : E.gorigin    ? "cuts and the origin box test on the card too"
                                              : "cuts on the card too")
                            : "cuts on the CPU (no room on the card)");
        }
#endif
#ifdef OCTAVIAN_CUDA
        if (E.feeding && E.gflood_on) {
            E.outs.resize(1 + E.cfs.size());
            E.outs[0].most = 20;
            E.nshallow = int(E.cfs.size());
            E.nflood = int(E.cfs.size()) + (E.gfdeep ? 1 : 0);
            if (E.gfdeep) feeders.emplace_back([&E] { E.deep_flooder(); });
            if (E.counting) feeders.emplace_back([&E] { E.counter(); });
            for (size_t k = 0; k < E.cfs.size(); k++) feeders.emplace_back([&E, k] { E.flooder(int(k)); });
        }
#endif
        if (E.feeding) {
            E.nfeed = int(E.vks.size());
            for (size_t f = 0; f < E.vks.size(); f++) feeders.emplace_back([&E, f] { E.feeder(int(f)); });
        }
    }
#else
    if (gpu) fprintf(stderr, "built without a GPU gate: CPU gate only\n");
#endif
    std::vector<std::thread> pool;
    for (int t = 0; t < E.threads; t++) pool.emplace_back([&] { E.worker(); });
    std::atomic<bool> done{false};
    std::thread reporter([&] {
        double stopped = -1;
#ifdef OCTAVIAN_CUDA
        CardBusy busy;
        // gorigin=2: the origin box test on the card or not, whichever scans faster here: 4 phases of 8 s (on, off,
        // on, off), each measured over its last 5 s by the seeds reaching the origin stage (on the card or the CPU: a
        // steady count, where the index counter moves in whole card blocks), then the faster one stays
        auto origin_in = [&] {
            uint64_t n = 0;
            for (auto &t : E.targets) n += t->c[t->s_origin].in.load();
            return n;
        };
        int phase = E.gorigin == 2 && E.feeding && E.cc_ok ? 0 : -1;
        double ph_t = 0, m_t = -1, rate[2] = {0, 0};
        uint64_t m_n = 0;
#endif
        while (!done) {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            if (stop_ && stopped < 0) stopped = std::chrono::duration<double>(Clock::now() - t0).count();
            if (stop_ && !abandon_ && std::chrono::duration<double>(Clock::now() - t0).count() - stopped > E.drain) {
                abandon_ = true;
                fprintf(stderr,
                        "stopped with work still queued after %.0f s: those seeds are lost (drain=SECONDS waits longer)\n",
                        E.drain);
            }
#ifdef OCTAVIAN_CUDA
            if (phase >= 0) {
                const double now = std::chrono::duration<double>(Clock::now() - t0).count();
                if (m_t < 0 && now - ph_t >= 3) {
                    m_t = now;
                    m_n = origin_in();
                }
                if (now - ph_t >= 8) {
                    rate[phase % 2 == 0] += double(origin_in() - m_n) / (now - m_t);
                    ph_t = now;
                    m_t = -1;
                    phase++;
                    if (phase == 4) {
                        E.gorigin_on = rate[1] >= rate[0];
                        phase = -1;
                        fprintf(stderr,
                                "gorigin=2: origin box test on the card %.3e seeds a second reaching it, on the CPU %.3e: %s\n",
                                rate[1] / 2, rate[0] / 2, E.gorigin_on ? "on the card" : "on the CPU");
                    } else E.gorigin_on = phase % 2 == 0;
                }
            }
#endif
            if (std::chrono::duration<double>(Clock::now() - last).count() < 60) continue;
            last = Clock::now();
            const double s = std::chrono::duration<double>(last - t0).count(), seeds = double(E.targets[0]->c[0].in.load());
            double best = 0;
            for (auto &t : E.targets) best = std::max(best, t->best);
            log.tick(s, seeds, E.next.load(), E.stages(), best);
            fprintf(stderr, "%.0f s: %.3e seeds (%.3e/s), best %.0f; next index %llu\n", s, seeds, seeds / s, best,
                    (unsigned long long)E.next.load());
#ifdef OCTAVIAN_CUDA
            if (E.vks.size()) {
                const CardBusy b = card_busy();
                fprintf(stderr, "  the last minute: %s\n", card_line(b, busy).c_str());
                busy = b;
            }
#endif
        }
    });
    for (auto &t : pool) t.join();
    for (auto &f : feeders) f.join();
    done = true;
    reporter.join();
    const double s = std::chrono::duration<double>(Clock::now() - t0).count(), seeds = double(E.targets[0]->c[0].in.load());
    double best = 0;
    for (auto &t : E.targets) best = std::max(best, t->best);
    const uint64_t resume = std::min<uint64_t>(E.next.load(), E.count ? E.start + E.count : UINT64_MAX);
    log.tick(s, seeds, resume, E.stages(), best);
#ifdef OCTAVIAN_CUDA
    if (E.gflood_on) {
        double cyc = 0;
        for (auto &t : E.targets)
            for (size_t i = 0; i < t->names.size(); i++) cyc += double(t->c[i].cyc.load());
        fprintf(stderr, "  card floods: %.1f thread-seconds of %zu threads, the finer ones %.1f; CPU stages: %.3g cycles\n",
                E.flood_us.load() / 1e6, E.cfs.size(), E.deep_us.load() / 1e6, cyc);
        if (E.deep_n)
            fprintf(
                stderr,
                "  the finer ones: %llu floods, the longest pass %.2f s; left to the CPU: %llu too large for the card's room, %llu at the window's edge\n",
                (unsigned long long)E.deep_n, E.deep_long / 1e6, (unsigned long long)E.deep_over,
                (unsigned long long)E.deep_edge);
        if (E.rows_only > 100000 && E.hitfloor <= 0)
            fprintf(
                stderr,
                "  %.3g seeds that the card's floods had turned down went to the CPU threads only for their row of hits.csv, each with the origin's climate made again: a search wants hitfloor=0.3 (no hitfloor: every seed is logged, for fits)\n",
                double(E.rows_only.load()));
        if (E.held)
            fprintf(stderr, "  feeders held back for late flood passes: %.1f thread-seconds of %zu threads\n",
                    2e-3 * double(E.held.load()), E.vks.size());
    }
#endif
    for (const auto &st : E.stages())
        fprintf(stderr, "  %-40s in %.4g out %.4g time %.1f%%\n", st.name.c_str(), st.in, st.out, 100 * st.share);
    std::string card;
#ifdef OCTAVIAN_CUDA
    // the waits tell what a card short of work waits for: feeders at a full queue: the CPU threads or the floods
    // behind; idle CPU threads: the card
    if (!E.vks.empty()) {
        const CardBusy b = card_busy(true);
        fprintf(stderr, "  %s; feeders waiting at full queues %.0f%%, CPU threads without work %.0f%%\n",
                card_line(b, {}, s).c_str(), 100 * E.feed_us.load() / 1e6 / s / double(E.vks.size()),
                100 * E.idle_us.load() / 1e6 / s / E.threads);
        char t[40];
        snprintf(t, sizeof t, "; card busy %.1f%%", 100 * b.busy / s);
        card = t;
    }
#endif
    fprintf(stderr, "done: %.4g seeds in %.1f s (%.4g/s), best %.0f; next index %llu%s\n", seeds, s, seeds / s, best,
            (unsigned long long)resume, card.c_str());
    return failed_ ? 3 : 0;
}
