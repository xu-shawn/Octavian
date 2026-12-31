// tools/fit/cardsample.cpp: worlds whose patch at the origin has at least a wanted size, however rare, by multilevel
// splitting, and how rare they are.
//
// A patch is a function of 46 independent octaves (permutation + offsets), so instead of waiting for seeds, thousands
// of synthetic worlds are moved about side by side:
// random worlds first, then level by level the worst are dropped, the rest copied and changed at random, each change
// kept only if the patch stays over the level. That is a Markov chain whose law is "a random world, given a patch over
// the level", so the worlds it ends with stand for all worlds with such a patch, not only for those that an existing
// profile finds; the product of the kept shares is the chance of one random seed. Runs on a card, one flood of every
// chain's proposal a launch;
// bin/cardsample_cpu is the same program without one (tools/fit/cpucard).
//
// The moves: an octave drawn again, entries of its permutation swapped, its offsets moved, a stack's
// y-phases drawn again (from a real 128-bit stack state, so their ties are those of seeds), the stacks of a noise
// exchanged, a stack moved, the origin moved; a move stays if the patch at the origin stays over the level. First the
// patch by the octaves of two lattice steps and longer, without the shift (`coarse` quarts), then by the whole rule
// (`fine`).
// usage: cardsample BIOME Y SEED OUT X[,X2..] (M blocks^2, rising) [n=4096] [coarse=16] [fine=8] [keep=0.3] [sweeps=40]
// [last=120] [cut=0.7] [save=2000] [threads=4] [gate=PROFILE: only worlds that pass its gate; ln P is then given the
// gate] [start=FILE: from known patches, of from=.75 of X or more]
//   w=W grow=G (rivers: thin and torn on a lattice): the lattices see the weirdness times W and a patch there counts as
//   its size / G (4 quarts, w=.5: 3.3 times the exact size, give or take a fifth)
//   whole=F: the lattices bring the chains to F of X only, from there they climb by the exact size (the origin the
//   target, every cell counted): for biomes whose lattice sizes say little of the exact ones (rivers: .15)
//   writes OUT_X.bin (core/synth.hpp: `save` worlds), OUT_X.few.bin (some 120 of them), OUT_X.csv (each world's
//   ancestor, exact size, and what every step a ladder may have makes of it) and, on stderr, the levels, the chance ln
//   P of a random seed and how many ancestors the worlds have.
#include "biome.hpp"
#include "gpu/floodrule.hpp"
#include "profile.hpp"
#include "synth.hpp"
#include "gpu/synthrng_host.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <memory>
#include <set>
#include <thread>
using namespace octavian;
namespace octavian {
void synth_card_gate(const GSynthTab &);
void synth_card_cuts(const GSynthTab &);
void synth_card_flood(const GSynthTab &);
}
struct Rng {
    uint64_t a, b;
    Rng(uint64_t s = 0) {
        a = mix(s);
        b = mix(s + GOLDEN);
    }
    uint64_t next() {
        const uint64_t r = std::rotl(a + b, 17) + a;
        b ^= a;
        a = std::rotl(a, 49) ^ b ^ (b << 21);
        b = std::rotl(b, 28);
        return r;
    }
    double uni() { return double(next() >> 11) * 0x1p-53; }
    uint32_t below(uint32_t n) { return uint32_t((unsigned __int128)(next())*n >> 64); }
    double normal() { return std::sqrt(-2 * std::log(1 - uni())) * std::cos(2 * M_PI * uni()); }
};
struct Stacks {
    uint64_t ra[6][2], rb[6][2];
};
static OctavePlan PLAN[6] = {OctavePlan(CONFIGS[SB][0]), OctavePlan(CONFIGS[SB][1]), OctavePlan(CONFIGS[SB][2]),
                             OctavePlan(CONFIGS[SB][3]), OctavePlan(CONFIGS[SB][4]), OctavePlan(CONFIGS[SB][5])};
static double wrap(double v) { return v - 256 * std::floor(v / 256); }
static void shuffle(uint8_t *p, Rng &r) {
    for (int i = 0; i < 256; i++) p[i] = uint8_t(i);
    for (int i = 0; i < 255; i++) std::swap(p[i], p[i + r.below(256 - i)]);
}
static double phase_of(uint64_t ra, uint64_t rb, int octave) {
    const uint64_t *s = octave_salt(octave);
    Random r(ra ^ s[0], rb ^ s[1]);
    r.next();
    const double u = r.uniform() * 256;
    return u - std::floor(u);
}
static void set_phases(SynthWorld &w, const Stacks &s, int c, int side) {
    for (int j = 0; j < SYNTH_N[c]; j++) {
        double &y = w.o[synth_index(c, side, j)].oy;
        y = std::floor(y) + phase_of(s.ra[c][side], s.rb[c][side], PLAN[c].number[j]);
    }
}
// gate=PROFILE: only worlds that pass its gate and phase sum
static std::unique_ptr<Profile> GATED;
static bool stack_ok(const Stacks &s, int c, int side) {
    if (GATED)
        for (const auto &l : GATED->gate.layers)
            if (l.channel == c) {
                double d = std::fabs(phase_of(s.ra[c][side], s.rb[c][side], l.octave) - l.centre);
                d -= std::floor(d);
                if (std::min(d, 1 - d) > l.half) return false;
            }
    return true;
}
static bool sum_ok(const Stacks &s) {
    if (!GATED || GATED->phasesum.empty()) return true;
    double v = 0;
    for (const auto &l : GATED->phasesum)
        for (int side = 0; side < 2; side++)
            v += l.weight * std::fabs(phase_of(s.ra[l.channel][side], s.rb[l.channel][side], l.octave) - .5);
    return v <= GATED->phasesum_limit;
}
static void draw_world(SynthWorld &w, Stacks &s, Rng &r) {
    do
        for (int c = 0; c < 6; c++)
            for (int side = 0; side < 2; side++) do {
                    s.ra[c][side] = r.next();
                    s.rb[c][side] = r.next();
                } while (!stack_ok(s, c, side));
    while (!sum_ok(s));
    for (int c = 0; c < 6; c++)
        for (int side = 0; side < 2; side++) {
            for (int j = 0; j < SYNTH_N[c]; j++) {
                SynthOct &o = w.o[synth_index(c, side, j)];
                shuffle(o.p, r);
                o.ox = r.uni() * 256;
                o.oz = r.uni() * 256;
                o.oy = r.below(256);
            }
            set_phases(w, s, c, side);
        }
}
static void where(int k, int &c, int &side, int &j) {
    for (c = 5; k < SYNTH_FIRST[c]; c--) {}
    k -= SYNTH_FIRST[c];
    side = k / SYNTH_N[c];
    j = k % SYNTH_N[c];
}

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: cardsample BIOME Y SEED OUT X[,X2..] [key=value ...]\n");
        return 2;
    }
    const int biome = biome_id(argv[1]), y = atoi(argv[2]);
    const uint64_t seed = strtoull(argv[3], nullptr, 10) * 1000003 + biome;
    const std::string out = argv[4];
    std::vector<double> X;
    for (const char *q = argv[5]; *q;) {
        char *e;
        X.push_back(strtod(q, &e));
        q = *e ? e + 1 : e;
    }
    std::string start;
    double from = .75;
    int n = 4096, coarse = 16, fine = 8, sweeps = 40, last = 120, save = 2000, nt = 4;
    double keep = .3, cut = .7, wide = 1, grow = 1;
    bool byexact = false;
    double upto_ = 1;
    for (int i = 6; i < argc; i++) {
        const std::string a = argv[i];
        const auto e = a.find('=');
        const std::string k = a.substr(0, e);
        const double v = atof(a.c_str() + e + 1);
        if (k == "gate") GATED = std::make_unique<Profile>(Profile::load(a.substr(e + 1)));
        else if (k == "start") start = a.substr(e + 1);
        else if (k == "from") from = v;
        else if (k == "n") n = int(v);
        else if (k == "coarse") coarse = int(v);
        else if (k == "fine") fine = int(v);
        else if (k == "sweeps") sweeps = int(v);
        else if (k == "last") last = int(v);
        else if (k == "keep") keep = v;
        else if (k == "cut") cut = v;
        else if (k == "save") save = int(v);
        else if (k == "threads") nt = int(v);
        else if (k == "w") wide = v;
        else if (k == "grow") grow = v;
        else if (k == "whole") byexact = v > 0, upto_ = v;
        else {
            fprintf(stderr, "unknown %s\n", a.c_str());
            return 2;
        }
    }
    setenv("FLOOD_BIOME", argv[1], 1);
    setenv("FLOOD_Y", argv[2], 1); // (for tools/fit/cpucard)
    const Target T(biome, y);
    FloodRule R;
    std::vector<uint8_t> table;
    if (biome < 0 || !flood_rule(T, SB, false, R, table)) {
        fprintf(stderr, "no rule for %s\n", argv[1]);
        return 2;
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    // ---- the worlds, on the host and on the card: seed k (scheme direct) is world k, its octaves found by their
    // generators' states
    SynthWorld *W = nullptr, *dev = nullptr;
    if (cudaMallocHost(&W, size_t(n) * sizeof(SynthWorld)) != cudaSuccess ||
        cudaMalloc(&dev, size_t(n) * sizeof(SynthWorld)) != cudaSuccess) {
        fprintf(stderr, "no card or no room\n");
        return 3;
    }
    {
        uint32_t size = 1;
        while (size < 3u * uint32_t(n) * SYNTH_OCTAVES) size *= 2;
        std::vector<uint64_t> keys(size_t(size) * 3, 0);
        uint64_t *dk = nullptr;
        for (int i = 0; i < n; i++) {
            uint64_t lo, hi;
            world_halves(uint64_t(i), lo, hi);
            for (int c = 0; c < 6; c++) {
                const NoiseRoots r = noise_roots(lo, hi, CONFIGS[SB][c]);
                for (int side = 0; side < 2; side++)
                    for (int j = 0; j < SYNTH_N[c]; j++) {
                        const Random o = octave_random(r, side, PLAN[c].number[j]);
                        uint32_t h = uint32_t((o.a ^ (o.b >> 9)) * 0x9e3779b97f4a7c15ULL >> 32) & (size - 1);
                        while (keys[3 * size_t(h) + 2]) h = (h + 1) & (size - 1);
                        uint64_t *k = &keys[3 * size_t(h)];
                        k[0] = o.a;
                        k[1] = o.b;
                        k[2] = uint64_t(i) * SYNTH_OCTAVES + synth_index(c, side, j) + 1;
                    }
            }
        }
        if (cudaMalloc(&dk, keys.size() * 8) != cudaSuccess ||
            cudaMemcpy(dk, keys.data(), keys.size() * 8, cudaMemcpyHostToDevice) != cudaSuccess) {
            fprintf(stderr, "no room on the card\n");
            return 3;
        }
        synth_card_flood(GSynthTab{dk, reinterpret_cast<const GSynthOct *>(dev), size - 1});
    }
    std::vector<Stacks> S(n);
    std::vector<double> size(n, 0);
    std::vector<int> root(n);
    std::vector<Rng> G;
    for (int t = 0; t < nt; t++) G.emplace_back(seed * 64 + t);
    auto each = [&](auto &&f) {
        std::vector<std::thread> pool;
        for (int t = 0; t < nt; t++)
            pool.emplace_back([&, t] {
                for (int i = int(int64_t(n) * t / nt); i < int(int64_t(n) * (t + 1) / nt); i++) f(i, G[t]);
            });
        for (auto &q : pool) q.join();
    };
    // ---- the floods: every world's patch at the origin, M blocks^2 (0: the origin is not the target)
    const int reach = int(8 * std::sqrt(X.back() * 1e6 / M_PI) / 4);
    std::vector<FloodJob> jobs(n);
    for (int i = 0; i < n; i++) jobs[i] = {uint64_t(i), 0, 0};
    // (the octaves whose cells are two steps or longer)
    CudaFlood fast, slow;
    int lp = -12;
    while (std::ldexp(1., lp + 1) * coarse <= .51) lp++;
    FloodSpec a;
    a.step = coarse;
    a.conn8 = true;
    a.lowpass = lp;
    FloodSpec b;
    b.step = fine;
    b.conn8 = true;
    a.wscale = b.wscale = float(wide);
    const FloodStep quick = flood_step(a, reach, SB), whole = flood_step(b, reach, SB);
    FloodSpec c1;
    c1.step = 1;
    const FloodStep exact = flood_step(c1, reach, SB);
    if (!fast.init(R, table, 2, n, std::max(quick.half, whole.half), size_t(3) << 29, 1u << 15)) {
        fprintf(stderr, "no room on the card\n");
        return 3;
    }
    if (R.cave.on) fast.tiles = slow.tiles = 0; // (as the engine sets it)
    // what a ladder can be made of: each one's size of every world that is written
    std::vector<FloodSpec> MENU;
    for (const char *q : {"128 8 8 1", "128 8 8 2", "128 8 7 1", "64 8 8 1", "64 8 7 1", "32 8 6 1", "64 8 99 0", "32 8 99 0",
                          "16 8 99 0", "8 8 99 0", "4 8 99 0", "2 8 99 0", "16 4 99 0", "8 4 99 0", "4 4 99 0"}) {
        FloodSpec f;
        int c, l;
        sscanf(q, "%d %d %d %d", &f.step, &c, &l, &f.near);
        f.conn8 = c == 8;
        f.lowpass = l == 99 ? 99 : -l;
        MENU.push_back(f);
    }
    if (!R.cave.on) {
        FloodSpec f;
        f.step = 4;
        f.conn8 = true;
        f.wscale = .7f;
        MENU.push_back(f);
    }
    std::vector<FloodResult> res;
    std::vector<double> got(n);
    long floods = 0;
    double tflood = 0;
    auto measure = [&](const FloodStep &st) {
        const double t = secs();
        if (cudaMemcpy(dev, W, size_t(n) * sizeof(SynthWorld), cudaMemcpyHostToDevice) != cudaSuccess ||
            !fast.run(jobs, {st}, wide == 1 ? std::vector<std::pair<int, int>>{} : std::vector<std::pair<int, int>>{{0, 0}},
                      res)) {
            fprintf(stderr, "the card failed\n");
            std::exit(3);
        }
        for (int i = 0; i < n; i++)
            got[i] = res[i].flags & FLOOD_NO_START || res[i].steps < 1
                         ? 0.
                         : double(res[i].cells[0]) * st.step * st.step * 16e-6 / grow;
        floods += n;
        tflood += secs() - t;
    };
    // (by exact: what the fine lattice must make of a world, in exact sizes, before its cells are counted)
    const FloodStep *by = nullptr;
    double need = 0;
    auto count_all = [&] {
        const double t = secs();
        FloodStep first = *by;
        first.min_cells = uint32_t(need * grow * 1e6 / (16. * first.step * first.step));
        if (!slow.st && !slow.init(R, table, 2, 256, reach, size_t(3) << 29, 1u << 17)) {
            fprintf(stderr, "no room for the exact counts\n");
            std::exit(3);
        }
        if (cudaMemcpy(dev, W, size_t(n) * sizeof(SynthWorld), cudaMemcpyHostToDevice) != cudaSuccess ||
            !slow.run(jobs, {first, exact}, {{0, 0}}, res)) {
            fprintf(stderr, "the card failed\n");
            std::exit(3);
        }
        for (int i = 0; i < n; i++)
            got[i] = res[i].flags & FLOOD_NO_START || res[i].steps < 2 ? 0. : double(res[i].cells[1]) * 16e-6;
        floods += n;
        tflood += secs() - t;
    };
    // ---- where the chains begin: at known large patches of real seeds (start=FILE), or at random worlds whose origin
    // is the target
    double logp = 0;
    std::string known = start;
    // (one a line: size,exact,seed,x,z in quarts; ln P then starts at 0. The chains forget how these patches were
    // found, their gate's windows for one, by their moves)
    if (!known.empty()) {
        FILE *f = fopen(known.c_str(), "r");
        if (!f) {
            fprintf(stderr, "cannot read %s\n", known.c_str());
            return 2;
        }
        std::vector<std::array<long long, 3>> at;
        char l[512];
        double sz;
        int ex, outside = 0;
        long long sd, px, pz;
        while (int(at.size()) < n && fgets(l, sizeof l, f))
            if (sscanf(l, "%lf,%d,%lld,%lld,%lld", &sz, &ex, &sd, &px, &pz) == 5 && sz >= from * X[0] * 1e6) {
                uint64_t lo, hi;
                world_halves(uint64_t(sd), lo, hi);
                Stacks s;
                bool in = true;
                for (int c = 0; c < 6; c++) {
                    const NoiseRoots r = noise_roots(lo, hi, CONFIGS[SB][c]);
                    for (int side = 0; side < 2; side++) {
                        s.ra[c][side] = r.ra[side];
                        s.rb[c][side] = r.rb[side];
                        in = in && stack_ok(s, c, side);
                    }
                }
                // (a chain that begins outside the gate would mostly stay there)
                if (in && sum_ok(s)) at.push_back({sd, px, pz});
                else outside++;
            }
        fclose(f);
        if (at.empty()) {
            fprintf(stderr, "no patch in %s is large enough\n", known.c_str());
            return 1;
        }
        each([&](int i, Rng &) {
            const auto &q = at[size_t(i) % at.size()];
            uint64_t lo, hi;
            world_halves(uint64_t(q[0]), lo, hi);
            root[i] = int(size_t(i) % at.size());
            for (int c = 0; c < 6; c++) {
                const NoiseRoots r = noise_roots(lo, hi, CONFIGS[SB][c]);
                for (int side = 0; side < 2; side++) {
                    S[i].ra[c][side] = r.ra[side];
                    S[i].rb[c][side] = r.rb[side];
                    for (int j = 0; j < SYNTH_N[c]; j++) {
                        Perlin p;
                        p.init(octave_random(r, side, PLAN[c].number[j]), 1, 1);
                        SynthOct &o = W[i].o[synth_index(c, side, j)];
                        for (int e = 0; e < 256; e++) o.p[e] = uint8_t(p.permutation[e]);
                        const double fr = PLAN[c].frequency[j] * (side ? 337. / 331. : 1.);
                        o.ox = wrap(p.ox + double(q[1]) * fr);
                        o.oy = p.oy;
                        o.oz = wrap(p.oz + double(q[2]) * fr);
                    }
                }
            }
        });
        measure(quick);
        size = got;
        long in = std::count_if(size.begin(), size.end(), [&](double v) { return v > 0; });
        fprintf(stderr,
                "%zu known patches of %.3gM and more inside the gate (%d outside); %ld of %d chains begin on one, %.0f s\n",
                at.size(), from * X[0], outside, in, n, secs());
    } else {
        std::vector<SynthWorld> K;
        std::vector<Stacks> KS;
        std::vector<double> kz;
        uint64_t draws = 0;
        while (int(K.size()) < n && (secs() < 40 || K.size() < 64) && secs() < 400) {
            each([&](int i, Rng &r) { draw_world(W[i], S[i], r); });
            measure(quick);
            draws += n;
            for (int i = 0; i < n; i++)
                if (got[i] > 0 && int(K.size()) < n) {
                    K.push_back(W[i]);
                    KS.push_back(S[i]);
                    kz.push_back(got[i]);
                }
        }
        if (K.empty()) {
            fprintf(stderr, "biome too rare\n");
            return 1;
        }
        // (the last round's surplus was dropped: the share is counted over all draws but that is a matter of a round)
        logp = std::log(double(K.size()) / double(draws));
        for (int i = 0; i < n; i++) {
            const int q = i < int(K.size()) ? i : int(G[0].below(uint32_t(K.size())));
            W[i] = K[q];
            S[i] = KS[q];
            size[i] = kz[q];
            root[i] = q;
        }
        fprintf(stderr, "origin is the target: %zu of %llu worlds, ln P %.2f, %.0f s\n", K.size(), (unsigned long long)draws,
                logp, secs());
    }
    // ---- the moves
    std::vector<int> live;
    std::vector<double> upto;
    long tried[7] = {}, taken[7] = {};
    auto octaves_of = [&](int step) {
        live.clear();
        upto.clear();
        for (int c : {0, 1, 2, 3, 5})
            for (int side = 0; side < 2; side++)
                for (int j = 0; j < SYNTH_N[c]; j++)
                    if (j == 0 || PLAN[c].frequency[j] * step <= .51) {
                        live.push_back(synth_index(c, side, j));
                        upto.push_back((upto.empty() ? 0 : upto.back()) + std::sqrt(PLAN[c].weight[j]));
                    }
    };
    struct Undo {
        int kind = -1, first = 0, count = 0;
        SynthOct o[2 * 9];
        Stacks s;
    };
    std::vector<Undo> undo(n);
    auto propose = [&](int i, Rng &r) {
        SynthWorld &w = W[i];
        Undo &u = undo[i];
        const double p = r.uni();
        const int kind = p < .04 ? 0 : p < .46 ? 1 : p < .62 ? 2 : p < .80 ? 3 : p < .87 ? 4 : p < .94 ? 5 : 6;
        const double v = r.uni() * upto.back();
        const int k = live[std::min(live.size() - 1, size_t(std::upper_bound(upto.begin(), upto.end(), v) - upto.begin()))];
        int c, side, j;
        where(k, c, side, j);
        u.kind = kind;
        u.s = S[i];
        if (kind <= 2) {
            u.first = k;
            u.count = 1;
        } else if (kind == 4) {
            u.first = SYNTH_FIRST[c];
            u.count = 2 * SYNTH_N[c];
        } else if (kind == 6) {
            u.first = 0;
            u.count = 0;
        } else {
            u.first = synth_index(c, side, 0);
            u.count = SYNTH_N[c];
        }
        for (int q = 0; q < u.count; q++) u.o[q] = w.o[u.first + q];
        SynthOct &o = w.o[k];
        if (kind == 0) shuffle(o.p, r);
        // (a broad octave's patch reads a dozen entries: most of a few swaps touch none)
        else if (kind == 1) {
            const int m = 1 << r.below(j == 0 ? 7 : 8);
            for (int q = 0; q < m; q++) std::swap(o.p[r.below(256)], o.p[r.below(256)]);
        } else if (kind == 2) {
            const double sd = std::exp(std::log(.01) + r.uni() * std::log(100.));
            o.ox = wrap(o.ox + sd * r.normal());
            o.oz = wrap(o.oz + sd * r.normal());
        } else if (kind == 3) {
            const double d = .5 * std::pow(.5, double(r.below(5)));
            double old[2];
            for (int q = 0; q < 2; q++) old[q] = phase_of(S[i].ra[c][side], S[i].rb[c][side], PLAN[c].number[q]);
            auto near = [&](int q) {
                const double e = std::fabs(phase_of(S[i].ra[c][side], S[i].rb[c][side], PLAN[c].number[q]) - old[q]);
                return std::min(e, 1 - e) <= d;
            };
            do {
                S[i].ra[c][side] = r.next();
                S[i].rb[c][side] = r.next();
            } while (!near(0) || !near(1));
            // (outside the gate: the world stays as it is)
            if (!stack_ok(S[i], c, side) || !sum_ok(S[i])) S[i] = u.s;
            set_phases(w, S[i], c, side);
        } else if (kind == 4) {
            for (int q = 0; q < SYNTH_N[c]; q++) std::swap(w.o[synth_index(c, 0, q)], w.o[synth_index(c, 1, q)]);
            std::swap(S[i].ra[c][0], S[i].ra[c][1]);
            std::swap(S[i].rb[c][0], S[i].rb[c][1]);
        } else if (kind == 5) {
            const double sd = std::exp(std::log(8.) + r.uni() * std::log(100.)), dx = sd * r.normal(), dz = sd * r.normal();
            for (int q = 0; q < SYNTH_N[c]; q++) {
                SynthOct &e = w.o[synth_index(c, side, q)];
                const double f = PLAN[c].frequency[q] * (side ? 337. / 331. : 1.);
                e.ox = wrap(e.ox + dx * f);
                e.oz = wrap(e.oz + dz * f);
            }
        } else { // the origin elsewhere: every octave moves; undone by moving back
            const double sd = std::sqrt(std::max(size[i], 1e-3) * 1e6 / M_PI) / 4 *
                              std::exp(std::log(.05) + r.uni() * std::log(20.)),
                         dx = sd * r.normal(), dz = sd * r.normal();
            u.o[0].ox = dx;
            u.o[0].oz = dz;
            for (int cc = 0; cc < 6; cc++)
                for (int ss = 0; ss < 2; ss++)
                    for (int q = 0; q < SYNTH_N[cc]; q++) {
                        SynthOct &e = w.o[synth_index(cc, ss, q)];
                        const double f = PLAN[cc].frequency[q] * (ss ? 337. / 331. : 1.);
                        e.ox = wrap(e.ox + dx * f);
                        e.oz = wrap(e.oz + dz * f);
                    }
        }
    };
    auto settle = [&](int i, double level) { // keep the move or take it back
        Undo &u = undo[i];
        if (got[i] >= level && got[i] > 0) {
            size[i] = got[i];
            return true;
        }
        SynthWorld &w = W[i];
        S[i] = u.s;
        for (int q = 0; q < u.count; q++) w.o[u.first + q] = u.o[q];
        if (u.kind == 6)
            for (int cc = 0; cc < 6; cc++)
                for (int ss = 0; ss < 2; ss++)
                    for (int q = 0; q < SYNTH_N[cc]; q++) {
                        SynthOct &e = w.o[synth_index(cc, ss, q)];
                        const double f = PLAN[cc].frequency[q] * (ss ? 337. / 331. : 1.);
                        e.ox = wrap(e.ox - u.o[0].ox * f);
                        e.oz = wrap(e.oz - u.o[0].oz * f);
                    }
        return false;
    };
    // chains from known patches climb on their own: the least size of each is what it has reached, taken again every
    // few moves, until it is at x; so every patch keeps its descendant
    auto climb = [&](double x, const FloodStep &st, int rounds, int m) {
        std::vector<double> lev(size);
        long left = n;
        for (int q = 0; q < rounds && left > n / 50; q++) {
            for (int i = 0; i < n; i++) lev[i] = std::min(x, size[i]);
            for (int k = 0; k < m; k++) {
                each(propose);
                measure(st);
                std::vector<uint8_t> ok(n);
                each([&](int i, Rng &) { ok[i] = settle(i, lev[i]); });
                for (int i = 0; i < n; i++) {
                    tried[undo[i].kind]++;
                    taken[undo[i].kind] += ok[i];
                }
            }
            left = std::count_if(size.begin(), size.end(), [&](double v) { return v < x; });
        }
        std::vector<int> good;
        for (int i = 0; i < n; i++)
            if (size[i] >= x) good.push_back(i);
        if (good.empty()) return false;
        std::vector<int> from_(n, -1);
        for (int i = 0; i < n; i++)
            if (size[i] < x) from_[i] = good[G[0].below(uint32_t(good.size()))];
        each([&](int i, Rng &) {
            if (from_[i] >= 0) {
                W[i] = W[from_[i]];
                S[i] = S[from_[i]];
                size[i] = size[from_[i]];
                root[i] = root[from_[i]];
            }
        });
        fprintf(stderr, "%ld of %d chains stayed under %gM and were replaced\n", left, n, x);
        return true;
    };
    auto run = [&](int m, const FloodStep &st, double level) {
        for (int q = 0; q < m; q++) {
            each(propose);
            measure(st);
            std::vector<uint8_t> ok(n);
            each([&](int i, Rng &) { ok[i] = settle(i, level); });
            for (int i = 0; i < n; i++) {
                tried[undo[i].kind]++;
                taken[undo[i].kind] += ok[i];
            }
        }
    };
    auto level_up = [&](double goal) {
        std::vector<double> v = size;
        std::sort(v.begin(), v.end());
        double level = std::min(goal, v[size_t((1 - keep) * n)]);
        if (level <= v[0]) level = std::min(goal, std::nextafter(v[0], 1e9));
        std::vector<int> good, bad;
        for (int i = 0; i < n; i++) (size[i] >= level ? good : bad).push_back(i);
        if (good.empty()) return -1.;
        logp += std::log(double(good.size()) / n);
        for (size_t i = good.size() - 1; i > 0; i--) std::swap(good[i], good[G[0].below(uint32_t(i + 1))]);
        std::vector<int> from(n, -1);
        for (size_t q = 0; q < bad.size(); q++) from[bad[q]] = good[q % good.size()];
        each([&](int i, Rng &) {
            if (from[i] >= 0) {
                W[i] = W[from[i]];
                S[i] = S[from[i]];
                size[i] = size[from[i]];
                root[i] = root[from[i]];
            }
        });
        return level;
    };
    auto report = [&](const char *what, double level) {
        std::vector<int> c(n);
        for (int q : root) c[q]++;
        double s2 = 0;
        int k = 0;
        for (int q : c) {
            s2 += double(q) * q;
            k += q > 0;
        }
        fprintf(stderr,
                "%s %8.3fM  ln P %7.2f  %6.0f s (floods %.0f s, %.1f us each)  first worlds left %d, as good as %.0f; moves kept",
                what, level, logp, secs(), tflood, 1e6 * tflood / double(floods), k, double(n) * n / s2);
        for (int q = 0; q < 7; q++) fprintf(stderr, " %.2f", tried[q] ? double(taken[q]) / double(tried[q]) : 0.);
        fputc('\n', stderr);
        for (int q = 0; q < 7; q++) tried[q] = taken[q] = 0;
    };
    const std::vector<SynthWorld> *none = nullptr;
    (void)none;
    std::vector<SynthWorld> KW(size_t(n), SynthWorld{});
    std::vector<Stacks> KS;
    std::vector<double> kz;
    std::vector<int> kr;
    double klogp = 0, level = 0;
    for (double x : X) {
        const double xl = byexact ? upto_ * x : x;
        octaves_of(coarse);
        if (start.empty())
            while (level < cut * xl) {
                level = level_up(cut * xl);
                if (level < 0) return 1;
                run(sweeps, quick, level);
                report("coarse", level);
            }
        each([&](int i, Rng &) { KW[i] = W[i]; });
        KS = S;
        kz = size;
        kr = root;
        klogp = logp; // (the next size goes on from here)
        measure(whole);
        for (int i = 0; i < n; i++) size[i] = got[i];
        octaves_of(fine);
        double at = 0;
        if (!start.empty()) {
            if (!climb(x, whole, 100, 10)) {
                fprintf(stderr, "no chain got there\n");
                return 1;
            }
            run(last, whole, x);
            report("climbed", x);
            at = x;
        }
        while (at < xl) {
            at = level_up(xl);
            if (at < 0) {
                fprintf(stderr, "no copy is over the level\n");
                return 1;
            }
            run(at >= xl && !byexact ? last : sweeps, whole, at);
            report("  fine", at);
        }
        if (byexact) {
            by = &whole;
            need = 0;
            count_all();
            size = got;
            octaves_of(1);
            double was = 0;
            while (was < x) {
                was = level_up(x);
                if (was < 0) {
                    fprintf(stderr, "no copy is over the level\n");
                    return 1;
                }
                need = .35 * was;
                for (int q = 0; q < (was >= x ? last : sweeps); q++) {
                    each(propose);
                    count_all();
                    std::vector<uint8_t> ok(n);
                    each([&](int i, Rng &) { ok[i] = settle(i, was); });
                    for (int i = 0; i < n; i++) {
                        tried[undo[i].kind]++;
                        taken[undo[i].kind] += ok[i];
                    }
                }
                report(" exact", was);
            }
        }
        // whole worlds: exact sizes, by the cells of one quart
        std::vector<int> pick;
        const int m = std::min(save, n);
        for (int i = 0; i < m; i++) pick.push_back(int(int64_t(i) * n / m));
        if (!slow.st && !slow.init(R, table, 2, 256, reach, size_t(3) << 29, 1u << 17)) {
            fprintf(stderr, "no room for the exact counts\n");
            return 3;
        }
        cudaMemcpy(dev, W, size_t(n) * sizeof(SynthWorld), cudaMemcpyHostToDevice);
        std::vector<SynthWorld> V;
        std::vector<std::string> rows;
        long ok = 0;
        double sum = 0;
        std::vector<double> es;
        for (size_t at2 = 0; at2 < pick.size(); at2 += 256) {
            std::vector<FloodJob> js;
            for (size_t q = at2; q < std::min(pick.size(), at2 + 256); q++) js.push_back({uint64_t(pick[q]), 0, 0});
            std::vector<FloodResult> rs;
            if (!slow.run(js, {exact}, {}, rs)) {
                fprintf(stderr, "the exact counts failed\n");
                return 3;
            }
            {
                std::vector<std::vector<FloodResult>> all(MENU.size());
                for (size_t f = 0; f < MENU.size(); f++)
                    if (!slow.run(js, {flood_step(MENU[f], reach, SB)}, {}, all[f])) {
                        fprintf(stderr, "the ladder's floods failed\n");
                        return 3;
                    }
                for (size_t q = 0; q < js.size(); q++) {
                    char l[64];
                    snprintf(l, sizeof l, "%d,%.6f", root[js[q].index], rs[q].steps ? rs[q].cells[0] * 16e-6 : 0.);
                    std::string row = l;
                    for (size_t f = 0; f < MENU.size(); f++) {
                        snprintf(l, sizeof l, ",%.5f",
                                 all[f][q].steps ? all[f][q].cells[0] * MENU[f].step * MENU[f].step * 16e-6 : 0.);
                        row += l;
                    }
                    rows.push_back(row);
                }
            }
            for (size_t q = 0; q < js.size(); q++) {
                const double e = rs[q].steps ? rs[q].cells[0] * 16e-6 : 0;
                ok += e >= x;
                sum += e / size[js[q].index];
                es.push_back(e);
                V.push_back(W[js[q].index]);
            }
        }
        char name[512];
        snprintf(name, sizeof name, "%s_%g", out.c_str(), x);
        synth_save(std::string(name) + ".bin", biome, y, V);
        {
            std::vector<SynthWorld> few;
            for (size_t q = 0; q < V.size(); q += std::max<size_t>(1, V.size() / 120)) few.push_back(V[q]);
            synth_save(std::string(name) + ".few.bin", biome, y, few);
        }
        if (FILE *f = fopen((std::string(name) + ".csv").c_str(), "w")) {
            fprintf(f, "root,exact");
            for (const auto &q : MENU)
                fprintf(f, ",%d%s%s%s%s", q.step, q.conn8 ? "c8" : "c4",
                        q.lowpass < 99 ? ("lp" + std::to_string(-q.lowpass)).c_str() : "",
                        q.near ? ("n" + std::to_string(q.near)).c_str() : "", q.wscale != 1 ? "w7" : "");
            fputc('\n', f);
            for (const auto &r : rows) fprintf(f, "%s\n", r.c_str());
            fclose(f);
        }
        std::sort(es.begin(), es.end());
        fprintf(
            stderr,
            "%s: ln P %.2f, exact size over X in %ld of %zu (exact / lattice %.3f; exact 5%% 50%% 95%%: %.3f %.3f %.3f), %.0f s\n",
            name, logp, ok, V.size(), sum / double(V.size()), es[es.size() / 20], es[es.size() / 2], es[es.size() * 19 / 20],
            secs());
        // (chains that climb go on from where they are)
        if (start.empty()) {
            each([&](int i, Rng &) { W[i] = KW[i]; });
            S = KS;
            size = kz;
            root = kr;
            logp = klogp;
        }
    }
}
