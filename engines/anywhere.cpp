// engines/anywhere.cpp: the largest patch of a target anywhere in a world (region bounded: inside the world border;
// unbounded: a larger radius), from a profile (core/profile.hpp).
//
// Per seed index (the profile's seed scheme), cheapest first:
//   1. gate     the profile's phase layers (RNG only)
//   2. tables   the coarse score (a linear sum of broad octaves) over one period of each noise stack; seed screen
//               max(A) + max(B) >= amp
//   3. scan     stack A's best cells (top FA) at each of their world copies, stack B looked up there (core/tables.hpp);
//               the best PLACES, one per BUCKET^2 quarts
//   4. fine     the exact fine score on a grid around each place; the best SITES go on
//   5. site     optional density screen; the first target cell on rings around the site (probe)
//   6. floods   the profile's lattice floods from that cell (a patch already flooded in this world is skipped), then
//               the exact count
//
// usage: anywhere PROFILE START COUNT RUN_DIR THREADS [key=value ...]
//   COUNT 0: no end. Writes RUN_DIR/{run.json, progress.jsonl, candidates.txt}, hits.csv (every flooded place, with its
//   coarse and fine score) and worlds.csv (per scanned world: seed, best coarse, best fine, best first flood, best exact,
//   and max(A) + max(B) or the worth, what the choice of worlds went by); CANDIDATE lines (block coordinates) on stderr.
//
// Options; any other key=value changes the profile (docs/PROFILES.md).
//   What is logged
//     hitfloor=F      only patches of F times the candidate size and more
//     hitfine=M       only patches whose finest estimate past the first flood, or exact count, is M million blocks^2 or more
//     worldlog=0      no worlds.csv
//     placelog=K      for replays of the looks, not for speed: every flooded place of the worlds whose index K divides (and
//                     of those that a hit is logged of), each row with the place's counts and ranks at the looks
//     cost=DOLLARS    an hour, for run.json
//   Which worlds
//     seedlist=FILE   the worlds of the seeds in FILE, one a line, and no others; what the gate and the screens say of them
//                     goes to seeds.csv
//   On an NVIDIA card (make cuda)
//     gpu=0           leave the card alone
//     gper, ggroups   a block of the gate: ggroups x 64 x gper indices; gqueue: how many gated seeds may wait
//     gtables=0|1|2   the tables of the scan on the card; 2 (default): whichever is faster here, from 4 phases of 10 s at
//                     the start. They are in float, 1e-6 off the CPU's: the same places up to near-ties
//     gtablers=N      threads that feed the tables and scans, each with its own buffers (default 3, fewer without room)
//     gscan=0|1       the scan on the card too (default 1; inside the border only)
//     gfine=0|1       the fine score there too (default: only with a `share` line)
//     gquick=0|1      with a `share` line: the scan that never waits for the CPU (default 1)
//     gfp64=1         the tables in double, slow on most cards
//     gather=N        so many last floods and exact counts wait for each other (default the `hold` line's, else 256)
//     dtiles=MB       their room on the card (default 768)
//     cpugate=0       the CPU threads do not gate seeds of their own while the queue is empty
//     lookmin=Q       looks leave out octaves of a period under Q quarts (default 32); lookshift=1: with the shift noise
//     inner=0         floods start from the middle of all target cells a look saw, not from inside their largest group
//     bygroup=1       a look counts its largest group of target cells only
//     softcheck=1     count how many of a world's best places the cheap pass of the soft area would have kept
#include "measure.hpp"
#include "profile.hpp"
#include "runlog.hpp"
#include "tables.hpp"
#include "stop.hpp"
#ifdef OCTAVIAN_CUDA
#include "gpugate.hpp"
#include "gpu/cudatables.h"
#include "gpu/views.hpp"
#include "gpu/seqscreen.hpp"
#include "gpu/floodrule.hpp"
#include "gpu/cardbusy.h"
#endif
#include <cstring>
#include <deque>
#include <memory>
#include <functional>
#include <atomic>
#include <csignal>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <x86intrin.h>

#ifdef OCT_SYNTH
#include "gpu/synthcard.h"
// (trace=QUARTS: how many worlds still have a place that near the origin, where their patch is, after each stage)
static double trace_r = 0;
static std::atomic<long> TRACE[5];
#endif
using namespace octavian;
using Clock = std::chrono::steady_clock;
static volatile sig_atomic_t stop_ = 0;

struct Counter {
    std::atomic<uint64_t> in{0}, out{0}, cyc{0};
};
struct Site {
    float score;
    int x, z;
    float fine;
    int fx, fz;
};
// the finest estimate of a patch that went past its first flood: the exact count, else the last lattice's (hitfine: log
// only what a comparison can count; the coarse first floods overestimate, so hitfloor on the largest estimate logs most
// sites)
static double finest(const uint64_t *est, uint64_t exact) {
    if (exact) return double(exact);
    int n = 0;
    for (int k = 0; k < 5; k++) n += est[k] > 0;
    if (n < 2) return 0;
    for (int k = 4; k >= 0; k--)
        if (est[k]) return double(est[k]);
    return 0;
}
static float fmax(const std::vector<float> &v) {
    float m = -3e38f;
    for (const float x : v) m = x > m ? x : m;
    return m;
}

// the views' scan: worlds a call (its tables are built for as many at once as the card has room for)
static constexpr int VIEW_WORLDS = 64;
#ifdef OCTAVIAN_CUDA
#include "../tools/contourcheck.hpp"
#endif
int main(int argc, char **argv) {
#ifdef OCTAVIAN_CUDA
    if (argc > 3 && std::string(argv[1]) == "contourcheck") return contour_check(argc, argv);
#endif
#ifdef OCT_SYNTH
    synth_args(argc, argv, [](const GSynthTab &t) {
        synth_card_tables(t);
        synth_card_seq(t);
    }); // (synth=FILE)
#endif
    if (argc < 6) {
        fprintf(stderr, "usage: anywhere PROFILE START COUNT RUN_DIR THREADS [key=value ...]\n");
        return 2;
    }
    Profile P = Profile::load(argv[1]);
    const uint64_t start = std::stoull(argv[2]), count = std::stoull(argv[3]);
    const std::string dir = argv[4];
    const int threads = std::stoi(argv[5]);
    std::string cost = "null";
    int inner = 1, bygroup = 0;
    int gpu = 1, gtables = 2, gscan = 1, gfine = -1, gquick = 1, lookmin = 32, lookshift = 0, gtablers = 0, gather = 0,
        dtiles = 768, gfp64 = 0;
    bool cpugate = true;
    double hitfloor = 0, hitfine = 0;
    bool worldlog = true;
    int placelog = 0;
    bool softcheck = false;
    std::mutex softm;
    uint64_t softin[2][6] = {}, softn[2] = {}, softsites = 0, softworlds = 0;
    std::vector<uint64_t> seedlist;
    uint32_t gper = 256, ggroups = 4096;
    size_t gqueue = 2000;
    for (int i = 6; i < argc; i++) {
        const std::string kv = argv[i];
        const auto e = kv.find('=');
        const std::string k = kv.substr(0, e), v = e == std::string::npos ? "" : kv.substr(e + 1);
        if (k == "cost") cost = v;
        else if (k == "cwarps") {
#ifdef OCTAVIAN_CUDA
            contour_block = std::stoi(v);
#endif
        } else if (k == "worldlog") worldlog = v != "0";
        else if (k == "gather") gather = std::stoi(v);
        else if (k == "dtiles") dtiles = std::stoi(v);
        else if (k == "inner") inner = std::stoi(v);
        else if (k == "bygroup") bygroup = std::stoi(v);
        else if (k == "softcheck") softcheck = std::stoi(v) != 0;
        else if (k == "gpu") gpu = std::stoi(v);
        else if (k == "gtables") gtables = std::stoi(v);
        else if (k == "gscan") gscan = std::stoi(v);
        else if (k == "gfine") gfine = std::stoi(v);
        else if (k == "gquick") gquick = std::stoi(v);
        else if (k == "lookmin") lookmin = std::stoi(v);
        else if (k == "lookshift") lookshift = std::stoi(v);
        else if (k == "gtablers") gtablers = std::stoi(v);
        else if (k == "hitfloor") hitfloor = std::stod(v);
        else if (k == "hitfine") hitfine = std::stod(v);
        else if (k == "placelog") placelog = std::stoi(v);
        else if (k == "gfp64") gfp64 = std::stoi(v);
        else if (k == "seedlist") {
            FILE *f = fopen(v.c_str(), "r");
            long long q;
            if (!f) {
                fprintf(stderr, "cannot read %s\n", v.c_str());
                return 2;
            }
            while (fscanf(f, "%lld%*[^\n]", &q) == 1) seedlist.push_back(uint64_t(q));
            fclose(f);
        } else if (k == "cpugate") cpugate = std::stoi(v) != 0;
        else if (k == "gper") gper = uint32_t(std::stoul(v));
#ifdef OCT_SYNTH
        else if (k == "trace") trace_r = std::stod(v);
#endif
        else if (k == "ggroups") ggroups = uint32_t(std::stoul(v));
        else if (k == "gqueue") gqueue = std::stoul(v);
        else if (!P.set(kv)) {
            fprintf(stderr, "unknown override %s\n", kv.c_str());
            return 2;
        }
    }
    if (P.region == "origin") {
        fprintf(stderr, "%s is an origin profile (use bin/origin)\n", argv[1]);
        return 2;
    }
    if (P.coarse.empty() || P.fine.empty()) {
        fprintf(stderr, "%s: needs coarse and fine terms\n", argv[1]);
        return 2;
    }
    if (!seedlist.empty()) {
        P.scheme = Scheme::DIRECT;
        cpugate = false;
        hitfine = std::max(hitfine, 0.0);
    } // (an index is the seed itself)
    const Target T(P.biome, P.y);
    // the scan over views looks at theirs alone: a coarse line of temperature -10 (for the worth, which has a period of
    // its own) would only make its tables four times as large, each place in them four times
    int64_t period = P.views.empty() || !gpu || !gtables || !gscan ? period_of(P.coarse) : 0;
    for (const auto &v : P.views) period = std::max(period, period_of(v.terms));
    if (period % P.table_r || period % P.table_rb) {
        fprintf(stderr, "table resolutions must divide the period %lld\n", (long long)period);
        return 2;
    }
    const int nA = int(period / P.table_r), nB = int(period / P.table_rb);
    // past the border with 331+ copies per axis the scan works on residue classes instead of copies (docs/DESIGN.md 2a)
    const bool residue = P.region == "unbounded" && 2 * P.radius / period >= 331;
    const auto copies =
        residue ? std::vector<std::vector<std::pair<int, int>>>(nA) : world_copies(period, P.table_r, P.table_rb, P.radius);
    const double Lr = double(period) / 331.0;
    const int NC = std::max(4, int(std::lround(4 * Lr / P.table_rb)));
    constexpr int KTOP = 4;
    // the B columns (rows) of class c, for m = 0 .. 330
    std::vector<std::vector<int>> cls(NC, std::vector<int>(331));
    // the class of A column (row) i; its lattice index (u mod P) / L
    std::vector<int> aclass(nA), alat(nA);
    if (residue) {
        for (int c = 0; c < NC; c++)
            for (int m = 0; m < 331; m++) {
                const int64_t col = std::llround((c * Lr / NC + m * Lr) / P.table_rb);
                cls[c][m] = int(((col % nB) + nB) % nB);
            }
        for (int i = 0; i < nA; i++) {
            const double u = double(i) * P.table_r * STACK_B, o = std::fmod(u, Lr);
            aclass[i] = int(o / Lr * NC) % NC;
            alat[i] = int(int64_t(std::floor(u / Lr)) % 331);
        }
    }
    struct TopB {
        float v;
        int mx, mz;
    };
    fprintf(
        stderr,
        "%s: gate %zu layers (%.3g of the seeds); period %lld quarts, tables %d^2 and %d^2, %s; %d places, %d sites a world\n",
        P.key.c_str(), P.gate.layers.size(), P.gate.share(), (long long)period, nA, nB,
        residue ? ("residue classes (" + std::to_string(NC) + " a axis)").c_str()
                : (std::to_string(copies[0].size()) + " world copies a cell per axis").c_str(),
        P.places, P.sites);

    const int S_GATE = 0, S_TABLES = 1, S_SCAN = 2, S_FINE = 3, S_SITE = 4, S_SUB = 5, S_FLOOD = 6;
    const int S_EXACT = S_FLOOD + int(P.floods.size());
    std::vector<std::string> stage_names = {"gate", "tables", "scan", "fine", "site", "seed screen"};
    for (const auto &f : P.floods) stage_names.push_back("lattice " + std::to_string(f.step) + (f.conn8 ? " conn8" : ""));
    stage_names.push_back("exact");
    const int S_SEQ = int(stage_names.size());
    stage_names.push_back("sequences");
    const int S_OCT = int(stage_names.size());
    stage_names.push_back("exact octaves");
    std::vector<Counter> C(stage_names.size());

    RunLog log(dir, placelog ? ",score,fine,first,share,rank,frank,srank,nsites" : ",score,fine");
    FILE *wout = fopen(worldlog ? (dir + "/worlds.csv").c_str() : "/dev/null", "a");
    {
        std::string args;
        for (int i = 1; i < argc; i++) args += (i > 1 ? " " : "") + std::string(argv[i]);
        log.meta({{"engine", "\"anywhere\""},
                  {"version", "\"0.1\""},
                  {"targets", "[" + RunLog::str(P.key) + "]"},
                  {"profiles", "[" + RunLog::str(P.text) + "]"},
                  {"args", RunLog::str(args)},
                  {"threads", std::to_string(threads)},
                  {"first", std::to_string(start)},
                  {"scheme", RunLog::str(scheme_name(P.scheme))},
                  {"world", P.world == LB ? "\"lb\"" : "\"sb\""},
                  {"cost_per_hour", cost},
                  {"exact_from", std::to_string(P.floods.empty() ? 0.0 : P.floods.back().next * 1e6)},
                  {"started", RunLog::str(now_iso())}});
    }
    catch_stop(stop_);
    constexpr uint64_t CHUNK = 1 << 16;
    std::atomic<uint64_t> next(start), worlds(0);
    std::mutex mu;
    double best = 0;
    const auto t0 = Clock::now();

    // per thread: buffers and a sampler
    struct Work {
        std::vector<uint64_t> surv, work;
        std::vector<uint8_t> st;
        std::vector<int> stack;
        std::vector<float> TA, TB, tmp, browmax;
        std::vector<Site> cand;
        std::vector<int> top;
        std::vector<std::vector<TopB>> topk;
        Sampler s;
        int tid = 0;
        float amax3 = 0;
        // (band profiles: each band's tables, the slope costs)
        std::vector<std::vector<float>> bA, bB;
        std::vector<float> SA, SB;
        bool fined = false;
        std::vector<Site> fsites;
    };
    auto make_work = [&] {
        Work w;
        w.browmax.resize(nB);
        w.topk.resize(size_t(NC) * NC);
        return w;
    };
    // mode 0: all on the CPU; 1: screened on the card; 2: its tables from the card too (in the Work's TA, TB);
    std::function<void(Work &, uint64_t, int)> seed_work;
    // 3: its scan on the card too (the places in the Work's cand, max(A) + max(B) in amax3)
    // GPU (built with -DOCTAVIAN_CUDA, gpu=1): a feeder thread gates blocks of indices on the card, screens them there
    // (the amplitude estimate) and queues the survivors; CPU threads take the queue first, and the card makes their
    // tables too. cpugate=0: the CPU threads wait for the card instead of gating chunks themselves.
    double alone[3] = {}; // (SeqScreen::prices)
    // waits: CPU threads for work, the feeder at a full queue, the tablers at a full one and without seeds
    std::atomic<uint64_t> idle_us{0}, feed_us{0}, full_us{0}, empty_us{0};
    std::atomic<bool> card_failed{false};
    auto nap = [](int ms, std::atomic<uint64_t> &us) {
        const auto t = Clock::now();
        std::this_thread::sleep_for(std::chrono::milliseconds(ms));
        us += uint64_t(std::chrono::duration<double, std::micro>(Clock::now() - t).count());
    };
    // (the screens' values of the worlds under way: gradient sequences, worth)
    std::mutex wmu;
    std::unordered_map<uint64_t, std::pair<float, float>> winfo;
    std::mutex qmu;
    std::deque<uint64_t> gq;
    std::atomic<bool> feeding{false};
#ifdef OCTAVIAN_CUDA
    std::mutex gmu;
    CudaTables ct;
    WorldWorth ww;
    std::vector<std::unique_ptr<CudaTables>> cts;
    std::vector<std::unique_ptr<CudaFlood>> cfs, cds;
    std::vector<FloodStep> dsteps;
    std::vector<std::unique_ptr<CudaIdeal>> cis;
    std::vector<FloodStep> fsteps;
    std::vector<std::pair<int, int>> fprobe;
    GpuGate gg; // (cts: each tabler's own buffers)
#endif
    struct RCand {
        float score;
        int x, z;
    }; // (core/gpu/cudatables.h's CudaCand)
    struct RSite {
        float score, fine;
        int x, z, fx, fz;
    }; // (CudaSite)
    // a site the card flooded: its start, the floods done and their estimates (steps < all: turned down there)
    struct RFlood {
        float score, fine;
        int x, z, steps;
        uint32_t flags;
        uint64_t est[5], exact;
        int first = -1, share = 0, rank = 0, frank = 0, srank = 0, nsites = 0;
    };
    // a screened seed with its tables (or its scan) made on the card
    struct Ready {
        std::vector<RSite> sites;
        bool fined = false, flooded = false;
        std::vector<RFlood> floods;
        float bcoarse = 0, bfine = 0;
        uint64_t index;
        std::vector<float> A, B;
        std::vector<RCand> cand;
        float amax = 0;
        bool scanned = false;
    };
    // (tab_on: gtables=2 switches the tablers off when they do not pay)
    std::mutex rmu;
    std::deque<Ready> rq;
    std::atomic<int> tabling{0};
    std::array<std::atomic<uint64_t>, 5> card_us{};
    std::atomic<uint64_t> card_done{0}, card_back{0}, card_taken{0};
    std::atomic<bool> tab_on{true};
    // a watchdog: what each worker is on (index, stage, since when), so the reporter can name a seed that takes too long
    struct Busy {
        std::atomic<uint64_t> index{0};
        std::atomic<int64_t> since{0};
        std::atomic<int> stage{0};
    };
    std::vector<Busy> busy(threads);
    auto now_ms = [&] { return int64_t(std::chrono::duration<double, std::milli>(Clock::now() - t0).count()) + 1; };
    // (the card does everything but the exact counts: the CPU threads only take its answers)
    bool quick = false;
    std::atomic<bool> card_all{false};
    // a seed whose sites the card flooded: the exact counts and the log lines
    std::function<void(Work &, const Ready &)> finish;
    auto worker = [&](int tid) {
        Work w = make_work();
        w.tid = tid;
        auto one_seed = [&](uint64_t index, int mode) {
            busy[tid].index = index;
            busy[tid].stage = -1;
            busy[tid].since = now_ms();
            seed_work(w, index, mode);
            busy[tid].since = 0;
        };
        // a seed whose tables (or places) the card made: true if there was one
        auto serve_ready = [&]() -> bool {
            Ready r;
            bool have = false;
            {
                std::lock_guard<std::mutex> l(rmu);
                if (!rq.empty()) {
                    r = std::move(rq.front());
                    rq.pop_front();
                    have = true;
                }
            }
            if (!have) return false;
            if (r.flooded) {
                card_taken++;
                busy[tid].index = r.index;
                busy[tid].stage = -1;
                busy[tid].since = now_ms();
                finish(w, r);
                busy[tid].since = 0;
            } else if (card_all) {
            } // (too many places for the card's buffers, very rare: left out)
            // (the card gave it back: the CPU's way)
            else if (!r.scanned && r.A.empty())
                one_seed(r.index, 1);
            else if (r.scanned) {
                card_taken++;
                w.cand.clear();
                for (const auto &c : r.cand) w.cand.push_back({c.score, c.x, c.z, 0, 0, 0});
                w.amax3 = r.amax;
                w.fined = r.fined;
                w.fsites.clear();
                for (const auto &c : r.sites) w.fsites.push_back({c.score, c.x, c.z, c.fine, c.fx, c.fz});
                one_seed(r.index, 3);
            } else {
                w.TA.swap(r.A);
                w.TB.swap(r.B);
                one_seed(r.index, 2);
            }
            return true;
        };
        while (!stop_) {
            if (serve_ready()) continue; // (the card's seeds first)
            if (card_all && (feeding || tabling)) {
                nap(1, idle_us);
                continue;
            }
            std::vector<uint64_t> taken;
            // (one at a time: a CPU scan is long, and the card's seeds come first)
            {
                std::lock_guard<std::mutex> l(qmu);
                if (!gq.empty()) {
                    taken.push_back(gq.front());
                    gq.pop_front();
                }
            }
            if (!taken.empty()) {
                for (const uint64_t k : taken) {
                    if (stop_) break;
                    one_seed(k, 1);
                }
                continue;
            }
            if (feeding && !cpugate) {
                nap(1, idle_us);
                continue;
            }
            if (!seedlist.empty()) {
                if (feeding || tabling) {
                    nap(1, idle_us);
                    continue;
                }
                if (serve_ready()) continue;
                break;
            }
            std::vector<uint64_t> &surv = w.surv;
            const uint64_t k0 = next.fetch_add(CHUNK);
            if (count && k0 >= start + count) {
                if (feeding || tabling) {
                    nap(1, idle_us);
                    continue;
                }
                break;
            }
            const uint64_t n = count ? std::min<uint64_t>(CHUNK, start + count - k0) : CHUNK;
            surv.clear();
            uint64_t ta = __rdtsc();
            const uint64_t n8 = n & ~7ULL;
            P.gate.run(P.scheme, k0, int(n8), surv, &w.work);
            for (uint64_t k = k0 + n8; k < k0 + n; k++)
                if (P.gate.pass(seed_of(P.scheme, k))) surv.push_back(k);
            if (!P.phasesum.empty() || !P.phasecost.empty()) {
                size_t q = 0;
                for (const uint64_t k : surv)
                    if (P.phasesum_pass(seed_of(P.scheme, k))) surv[q++] = k;
                surv.resize(q);
            }
            C[S_GATE].in += n;
            C[S_GATE].out += surv.size();
            {
                const uint64_t u = __rdtsc();
                C[S_GATE].cyc += u - ta;
            }
            std::vector<uint64_t> mine(surv);
            // (a chunk of a loose gate is long: the card's seeds in between)
            for (const uint64_t index : mine) {
                if (stop_) break;
                while (!stop_ && serve_ready()) {}
                one_seed(index, 0);
            }
        }
    };
    finish = [&](Work &w, const Ready &r) {
        const uint64_t seed = seed_of(P.scheme, r.index);
        double wfirst = 0, wbest = 0;
        bool made = false;
        uint64_t ta = __rdtsc();
        auto pred = [&](int x, int z) { return T.state(w.s, x, z); };
        auto lap = [&](int stage) {
            const uint64_t u = __rdtsc();
            C[stage].cyc += u - ta;
            ta = u;
            busy[w.tid].stage = stage;
        };
        // the exact patches of this world: the count and the box
        std::vector<std::array<int64_t, 5>> boxes;
        // (placelog: a world's rows wait until it is known whether it is logged whole)
        struct Row {
            int x, z;
            std::array<uint64_t, 5> est;
            uint64_t exact;
            std::string extra;
        };
        std::vector<Row> rows;
        bool whole = placelog && r.index % uint64_t(std::max(1, placelog)) == 0;
        for (const RFlood &f : r.floods) {
            if (f.flags & 16) continue;
            uint64_t est[5] = {f.est[0], f.est[1], f.est[2], f.est[3], f.est[4]}, exact = f.exact;
            bool go = f.steps == int(P.floods.size()) && !(f.flags & 8);
            if (!P.floods.empty()) {
                const int st0 = P.floods[0].step;
                wfirst = std::max(wfirst, double(est[st0 >= 64 || P.floods[0].wscale != 1 ? 0
                                                     : st0 >= 32                          ? 1
                                                     : st0 >= 16                          ? 2
                                                     : st0 >= 8                           ? 3
                                                                                          : 4]));
            }
            if (f.flags & (2 | 8)) { // (the card could not finish it: the floods here)
                if (!made) {
                    w.s.reset(seed, P.world);
                    made = true;
                }
                go = true;
                double chain = 0;
                int links = 0; // (`mean`: flood_passes)
                for (size_t i = 0; i < P.floods.size() && go; i++) {
                    const FloodSpec &fl = P.floods[i];
                    if (fl.lowpass < 99) continue;
                    const Area ar =
                        lattice_flood([&](int x, int z) { return T.state(w.s, x, z, fl.wscale); }, f.x, f.z, fl.step,
                                      std::max(1, P.window / fl.step), w.st, w.stack, fl.conn8, P.region == "bounded");
                    const uint64_t a = ar.cells * uint64_t(fl.step) * fl.step * 16;
                    est[fl.step >= 64 || fl.wscale != 1 ? 0 : fl.step >= 32 ? 1 : fl.step >= 16 ? 2 : fl.step >= 8 ? 3 : 4] = a;
                    chain = fl.mean ? chain + double(a) : 0;
                    links = fl.mean ? links + 1 : 0;
                    go = (fl.mean ? chain / links : double(a)) >= fl.next * 1e6;
                    lap(S_FLOOD + int(i));
                }
            }
            if (go) {
                // (the same patch from another site: the same lattice, the same estimate)
                const int64_t own = int64_t(est[4] ? est[4] : est[3] ? est[3] : est[2]);
                bool seen = false;
                for (const auto &b : boxes) seen |= own == b[4] && b[4] > 0;
                if (seen) continue;
                // (the card's count is the same; it leaves the ones that meet the window's edge)
                if (!exact) {
                    if (!made) {
                        w.s.reset(seed, P.world);
                        made = true;
                    }
                    C[S_EXACT].in++;
                    exact = exact_flood(pred, f.x, f.z).cells * 16;
                    lap(S_EXACT);
                }
                boxes.push_back({0, 0, 0, 0, own});
                wbest = std::max(wbest, double(exact));
                if (double(exact) >= P.candidate * 1e6) {
                    // (+ 2: the middle of the 4-block cell, where the game's zoom keeps its biome; at the corner 3%
                    // showed the neighbour's)
                    C[S_EXACT].out++;
                    log.candidate(seed, 4 * f.x + 2, 4 * f.z + 2, P.y, P.biome, exact, P.world == LB ? "LB" : "SB");
                    fprintf(stderr, "CANDIDATE %lld %d %d %s%d %s %llu\n", (long long)seed, 4 * f.x + 2, 4 * f.z + 2,
                            P.world == LB ? "LB " : "", P.y, biome_key(P.biome), (unsigned long long)exact);
                }
            }
            char extra[128];
            int en = snprintf(extra, sizeof extra, ",%.3f,%.3f", f.score, f.fine);
            if (placelog)
                snprintf(extra + en, sizeof extra - en, ",%d,%d,%d,%d,%d,%d", f.first, f.share, f.rank, f.frank, f.srank,
                         f.nsites);
            const bool row = ((hitfloor <= 0 || double(std::max<uint64_t>(exact, *std::max_element(est, est + 5))) >=
                                                    hitfloor * P.candidate * 1e6) &&
                              (hitfine <= 0 || finest(est, exact) >= hitfine * 1e6));
            if (row && !placelog) log.hit(r.index, seed, f.x, f.z, P.biome, est, exact, extra);
            if (placelog) {
                rows.push_back({f.x, f.z, {est[0], est[1], est[2], est[3], est[4]}, exact, extra});
                whole |= row;
            }
        }
        if (whole)
            for (const Row &q : rows) log.hit(r.index, seed, q.x, q.z, P.biome, q.est.data(), q.exact, q.extra);
        worlds++;
        std::lock_guard<std::mutex> l(mu);
        best = std::max(best, wbest);
        std::pair<float, float> wi{0, 0};
        {
            std::lock_guard<std::mutex> lw(wmu);
            if (const auto it = winfo.find(r.index); it != winfo.end()) {
                wi = it->second;
                winfo.erase(it);
            }
        }
        fprintf(wout, "%lld,%.3f,%.3f,%.0f,%.0f,%.4f,%.3f,%.3f\n", (long long)seed, r.bcoarse, r.bfine, wfirst, wbest, r.amax,
                wi.first, wi.second);
    };
    seed_work = [&](Work &w, uint64_t index, int mode) {
        std::vector<uint8_t> &st = w.st;
        std::vector<int> &stack = w.stack;
        std::vector<float> &TA = w.TA, &TB = w.TB, &tmp = w.tmp, &browmax = w.browmax;
        std::vector<Site> &cand = w.cand;
        std::vector<int> &top = w.top;
        auto &topk = w.topk;
        Sampler &s = w.s;
        uint64_t ta = __rdtsc();
        auto lap = [&](int stage) {
            const uint64_t u = __rdtsc();
            C[stage].cyc += u - ta;
            ta = u;
            busy[w.tid].stage = stage;
        };
        const uint64_t seed = seed_of(P.scheme, index);
        s.reset(seed, P.world);
        s.build_all();
        // ---- tables and the seed screen
        float amax = 0;
        const size_t keep = size_t(P.places) * 16;
        // (tables and scan made on the card: cand holds the places that scored over its bound)
        if (mode == 3) {
            amax = w.amax3;
            C[S_SCAN].in++;
        }
        // a band biome: per band, its channel's coarse tables, and the cost of a place: its
        // distance from the band's centre plus bandslope R times each table's slope there, in the band's halves; the least first
        else if (!P.bands.empty()) {
            // (the feeder screens nothing for a band profile: every seed counts here)
            C[S_TABLES].in++;
            const int nb = int(P.bands.size());
            w.bA.resize(nb);
            w.bB.resize(nb);
            w.SA.assign(size_t(nA) * nA, 0.f);
            w.SB.assign(size_t(nB) * nB, 0.f);
            auto slope_cost = [&](const std::vector<float> &t, int n, double res, double half, std::vector<float> &out) {
                const double k = P.band_r / (res * half * 2);
                for (int z = 0; z < n; z++)
                    for (int x = 0; x < n; x++) {
                        const float *r = &t[size_t(z) * n];
                        const double gx = std::fabs(r[(x + 1) % n] - r[(x + n - 1) % n]),
                                     gz = std::fabs(t[size_t((z + 1) % n) * n + x] - t[size_t((z + n - 1) % n) * n + x]);
                        out[size_t(z) * n + x] += float(k * (gx + gz));
                    }
            };
            for (int b = 0; b < nb; b++) {
                Terms tk;
                for (const auto &t : P.coarse)
                    if (t.channel == P.bands[b].channel) tk.push_back(t);
                build_table(s, tk, 0, period, P.table_r, w.bA[b]);
                build_table(s, tk, 1, period, P.table_rb, w.bB[b]);
                if (P.blur > 0) {
                    blur_table(w.bA[b], nA, P.blur);
                    blur_table(w.bB[b], nB, P.blur);
                }
                if (P.band_r > 0) {
                    slope_cost(w.bA[b], nA, double(P.table_r), P.bands[b].half, w.SA);
                    slope_cost(w.bB[b], nB, double(P.table_rb), P.bands[b].half, w.SB);
                }
            }
            C[S_TABLES].out++;
            lap(S_TABLES);
            C[S_SCAN].in++;
            // A's flattest FA of cells (every stride-th), each at every world copy
            tmp.clear();
            for (int jz = 0; jz < nA; jz += P.scan_stride)
                for (int ix = 0; ix < nA; ix += P.scan_stride) tmp.push_back(w.SA[size_t(jz) * nA + ix]);
            const size_t q = std::min(tmp.size() - 1, size_t(P.scan_fa * tmp.size()));
            std::nth_element(tmp.begin(), tmp.begin() + q, tmp.end());
            const float qa = tmp[q];
            cand.clear();
            float worst = 1e30f; // (the keep-th least cost so far)
            float av[2] = {0, 0};
            for (int jz = 0; jz < nA; jz += P.scan_stride)
                for (int ix = 0; ix < nA; ix += P.scan_stride) {
                    const float sa = w.SA[size_t(jz) * nA + ix];
                    if (sa > qa || sa >= worst) continue;
                    for (int b = 0; b < nb; b++) av[b] = w.bA[b][size_t(jz) * nA + ix];
                    for (const auto &cz : copies[jz])
                        for (const auto &cx : copies[ix]) {
                            const size_t bi = size_t(cz.second) * nB + cx.second;
                            float c = sa + w.SB[bi];
                            if (c >= worst) continue;
                            for (int b = 0; b < nb; b++)
                                c += float(std::fabs(av[b] + w.bB[b][bi] - P.bands[b].centre) / P.bands[b].half);
                            if (c >= worst) continue;
                            cand.push_back({-c, cx.first, cz.first, 0, 0, 0});
                            if (cand.size() >= 2 * keep) {
                                std::nth_element(cand.begin(), cand.begin() + keep, cand.end(),
                                                 [](const Site &a, const Site &b) { return a.score > b.score; });
                                cand.resize(keep);
                                worst = -std::min_element(cand.begin(), cand.end(), [](const Site &a, const Site &b) {
                                             return a.score < b.score;
                                         })->score;
                            }
                        }
                }
        } else {
            // (modes 1 and 2: counted by the feeder's screen)
            if (mode == 0) C[S_TABLES].in++;
#ifdef OCTAVIAN_CUDA
            // the card made them (the tabler thread; the feeder screened the seed)
            if (mode == 2) {
            } else
#endif
            {
                // a first estimate on coarser tables of the screened terms (mode 1: done on the card)
                if (P.amp > -1e29 && P.amp_sub > 1 && mode == 0) {
                    const Terms head(P.coarse.begin(), P.coarse.begin() + (P.amp_terms > 0 ? P.amp_terms : int(P.coarse.size())));
                    const int64_t ra = P.table_r * P.amp_sub, rb = P.table_rb * P.amp_sub;
                    if (period % ra == 0 && period % rb == 0) {
                        C[S_SUB].in++;
                        build_table(s, head, 0, period, ra, TA);
                        build_table(s, head, 1, period, rb, TB);
                        if (P.blur > 0) {
                            blur_table(TA, int(period / ra), P.blur / P.amp_sub);
                            blur_table(TB, int(period / rb), P.blur / P.amp_sub);
                        }
                        if (fmax(TA) + fmax(TB) < P.amp - P.amp_margin) {
                            lap(S_SUB);
                            return;
                        }
                        C[S_SUB].out++;
                        lap(S_SUB);
                    }
                }
                // what the world's places are worth together (mode 1: done on the card)
                if (P.worth_tilt != 0 && mode == 0) {
                    C[S_SUB].in++;
                    const bool low = world_worth(s, P, period, TA) < P.worth_min;
                    lap(S_SUB);
                    if (low) return;
                    C[S_SUB].out++;
                }
                // the screen on the first terms, then the rest added
                if (P.amp > -1e29 && P.amp_terms > 0 && P.amp_terms < int(P.coarse.size())) {
                    const Terms head(P.coarse.begin(), P.coarse.begin() + P.amp_terms),
                        rest(P.coarse.begin() + P.amp_terms, P.coarse.end());
                    build_table(s, head, 0, period, P.table_r, TA);
                    build_table(s, head, 1, period, P.table_rb, TB);
                    blur_table(TA, nA, P.blur);
                    blur_table(TB, nB, P.blur);
                    if (*std::max_element(TA.begin(), TA.end()) + *std::max_element(TB.begin(), TB.end()) < P.amp) {
                        lap(S_TABLES);
                        return;
                    }
                    build_table(s, rest, 0, period, P.table_r, TA, true);
                    build_table(s, rest, 1, period, P.table_rb, TB, true);
                } else {
                    build_table(s, P.coarse, 0, period, P.table_r, TA);
                    build_table(s, P.coarse, 1, period, P.table_rb, TB);
                    blur_table(TA, nA, P.blur);
                    blur_table(TB, nB, P.blur);
                    if (P.amp > -1e29 &&
                        *std::max_element(TA.begin(), TA.end()) + *std::max_element(TB.begin(), TB.end()) < P.amp) {
                        lap(S_TABLES);
                        return;
                    }
                }
            }
            const float bmax = *std::max_element(TB.begin(), TB.end());
            amax = fmax(TA) + bmax; // (amax: the amp screen's statistic)
            if (mode == 0) C[S_TABLES].out++;
            lap(S_TABLES);
            // ---- scan
            C[S_SCAN].in++;
            tmp.assign(TA.begin(), TA.end());
            const size_t q = size_t((1 - P.scan_fa) * tmp.size());
            std::nth_element(tmp.begin(), tmp.begin() + q, tmp.end());
            const float qa = tmp[q];
            cand.clear();
            float bar = -1e30f;
            auto push = [&](float sc, int x, int z) {
                cand.push_back({sc, x, z, 0, 0, 0});
                if (cand.size() >= 2 * keep) {
                    std::nth_element(cand.begin(), cand.begin() + keep, cand.end(),
                                     [](const Site &a, const Site &b) { return a.score > b.score; });
                    cand.resize(keep);
                    bar = std::min_element(cand.begin(), cand.end(), [](const Site &a, const Site &b) {
                              return a.score < b.score;
                          })->score;
                }
            };
            // past the border: every A cell meets every B value of its residue class (docs/DESIGN.md 2a)
            if (residue) {
                for (int rc = 0; rc < NC; rc++)
                    for (int cc = 0; cc < NC; cc++) {
                        auto &tk = topk[size_t(rc) * NC + cc];
                        tk.assign(KTOP, {-1e30f, 0, 0});
                        for (int mz = 0; mz < 331; mz++) {
                            const float *brow = &TB[size_t(cls[rc][mz]) * nB];
                            for (int mx = 0; mx < 331; mx++) {
                                const float v = brow[cls[cc][mx]];
                                if (v > tk[KTOP - 1].v) {
                                    int q = KTOP - 1;
                                    while (q > 0 && tk[q - 1].v < v) {
                                        tk[q] = tk[q - 1];
                                        q--;
                                    }
                                    tk[q] = {v, mx, mz};
                                }
                            }
                        }
                    }
                // copy k of the cell: 6k = m (mod 331), m the B lattice index past the cell's own (6^-1 = 276 mod 331);
                // the copy nearest 0
                auto place = [&](int a, int lat, int m) {
                    int64_t k = (int64_t(((m - lat) % 331 + 331) % 331) * 276) % 331;
                    if (std::llabs(a + k * period) > std::llabs(a + (k - 331) * period)) k -= 331;
                    return int64_t(a) + k * period;
                };
                for (int jz = 0; jz < nA; jz++) {
                    const float *arow = &TA[size_t(jz) * nA];
                    const int rc = aclass[jz];
                    for (int ix = 0; ix < nA; ix++) {
                        const float a = arow[ix];
                        if (a < qa) continue;
                        for (const auto &t : topk[size_t(rc) * NC + aclass[ix]]) {
                            const float sc = a + t.v;
                            if (sc <= bar) break;
                            const int64_t x = place(ix * int(P.table_r), alat[ix], t.mx),
                                          z = place(jz * int(P.table_r), alat[jz], t.mz);
                            if (std::llabs(x) <= P.radius && std::llabs(z) <= P.radius) push(sc, int(x), int(z));
                        }
                    }
                }
            } else
                for (int j = 0; j < nB; j++) {
                    const float *r = &TB[size_t(j) * nB];
                    float m = r[0];
                    for (int i = 1; i < nB; i++) m = std::max(m, r[i]);
                    browmax[j] = m;
                }
            for (int jz = 0; jz < nA; jz += P.scan_stride) {
                top.clear();
                const float *arow = &TA[size_t(jz) * nA];
                for (int ix = 0; ix < nA; ix += P.scan_stride)
                    if (arow[ix] >= qa) top.push_back(ix);
                if (top.empty()) continue;
                std::sort(top.begin(), top.end(),
                          [&](int a, int b) { return arow[a] > arow[b] || (arow[a] == arow[b] && a < b); });
                const float rowmax = arow[top[0]];
                if (rowmax + bmax <= bar) continue;
                for (const auto &cz : copies[jz]) {
                    const float bm = browmax[cz.second];
                    // (this B row cannot lift any of the row's cells over the bar)
                    if (rowmax + bm <= bar) continue;
                    const float *brow = &TB[size_t(cz.second) * nB];
                    for (const int ix : top) {
                        const float a = arow[ix];
                        if (a + bm <= bar) break; // (the rest of the row is lower still)
                        for (const auto &cx : copies[ix]) {
                            const float sc = a + brow[cx.second];
                            if (sc > bar) push(sc, cx.first, cz.first);
                        }
                    }
                }
            }
        }
        // the best `keep` by a strict order (score, then place), so the places do not depend on the order the scan met them
        auto before = [](const Site &a, const Site &b) {
            return a.score != b.score ? a.score > b.score : a.x != b.x ? a.x < b.x : a.z < b.z;
        };
        // (the card scored the places too: fsites holds the best sites)
        const bool fined = mode == 3 && w.fined;
        std::vector<Site> places;
        std::unordered_map<int64_t, int> used;
        if (fined) {
            places = w.fsites;
            cand.clear();
            for (const Site &c : places)
                if (cand.empty() || c.score > cand[0].score) {
                    cand.resize(1);
                    cand[0] = c;
                }
        } else {
            std::sort(cand.begin(), cand.end(), before);
            if (cand.size() > keep) cand.resize(keep);
        }
        if (!fined)
            for (const Site &c : cand) {
                if (int(places.size()) >= P.places) break;
                const int64_t key = (int64_t(floordiv(c.x, P.bucket)) << 32) ^ uint32_t(floordiv(c.z, P.bucket));
                if (used.count(key)) continue;
                used[key] = 1;
                places.push_back(c);
            }
        C[S_SCAN].out++;
        lap(S_SCAN);
        // ---- fine score
        C[S_FINE].in += places.size();
        const auto fa = score_octaves(s, P.fine, 0), fb = score_octaves(s, P.fine, 1);
        std::vector<std::pair<std::vector<ScoreOct>, std::vector<ScoreOct>>> bandf; // (band biomes: each band's fine terms)
        for (const auto &b : P.bands) {
            Terms tk;
            for (const auto &t : P.fine)
                if (t.channel == b.channel) tk.push_back(t);
            bandf.push_back({score_octaves(s, tk, 0), score_octaves(s, tk, 1)});
        }
        auto fine_at = [&](int x, int z) -> float {
            if (P.bands.empty()) return float(point_score(fa, fb, x, z));
            double c = 0;
            for (size_t b = 0; b < P.bands.size(); b++)
                c += std::fabs(point_score(bandf[b].first, bandf[b].second, x, z) - P.bands[b].centre) / P.bands[b].half;
            return float(-c);
        };
        if (!fined)
            for (Site &c : places) {
                c.fine = -1e30f;
                for (int dz = -P.fine_half; dz <= P.fine_half; dz++)
                    for (int dx = -P.fine_half; dx <= P.fine_half; dx++) {
                        const int x = c.x + P.fine_step * dx, z = c.z + P.fine_step * dz;
                        const float v = fine_at(x, z);
                        if (v > c.fine) {
                            c.fine = v;
                            c.fx = x;
                            c.fz = z;
                        }
                    }
            }
        std::sort(places.begin(), places.end(), [](const Site &a, const Site &b) { return a.fine > b.fine; });
        if (int(places.size()) > P.sites) places.resize(P.sites);
        C[S_FINE].out += places.size();
        lap(S_FINE);
        // ---- sites
        auto pred = [&](int x, int z) { return T.state(s, x, z); };
        double wfirst = 0, wbest = 0;
        std::vector<std::pair<int64_t, uint64_t>> done;
        // zone samples seen this world; first-flood samples
        std::unordered_set<int64_t> zcovered, flooded;
        for (const Site &c : places) {
            C[S_SITE].in++;
            // the share of N samples in the square of radius R (and R2) that count, summed over the radii
            if (P.density_n > 0) {
                Random rng(mix(seed ^ (uint64_t(uint32_t(c.fx)) << 32 | uint32_t(c.fz))));
                double dens = 0;
                for (int rad : {P.density_r, P.density_r2}) {
                    if (rad <= 0) continue;
                    int hit = 0;
                    for (int i = 0; i < P.density_n; i++) {
                        const int dx = int(rng.bounded(2 * rad + 1)) - rad, dz = int(rng.bounded(2 * rad + 1)) - rad;
                        hit += pred(c.fx + dx, c.fz + dz) == 2;
                    }
                    dens += double(hit) / P.density_n;
                }
                if (dens < P.density_min) {
                    lap(S_SITE);
                    continue;
                }
            }
            // the flood starts: the first target cell on rings around the site, or (zone stage) cells inside its zone
            std::vector<std::pair<int, int>> starts;
            if (P.zone_step > 0) {
                const NormalNoise &Z = s.get(P.zone_channel);
                auto zv = [&](int x, int z) { return Z.sample(x, 0, z); }; // (no shift: a zone is coarse)
                auto inzone = [&](double v) { return P.zone_ge ? v >= P.zone_value : v <= P.zone_value; };
                int hx = c.fx, hz = c.fz;
                double bv = zv(hx, hz); // the zone's best point near the site
                for (int dz = -2; dz <= 2; dz++)
                    for (int dx = -2; dx <= 2; dx++) {
                        const double v = zv(c.fx + dx * P.zone_step, c.fz + dz * P.zone_step);
                        if (P.zone_ge ? v > bv : v < bv) {
                            bv = v;
                            hx = c.fx + dx * P.zone_step;
                            hz = c.fz + dz * P.zone_step;
                        }
                    }
                auto zkey = [&](int x, int z) {
                    return (int64_t(floordiv(x, P.zone_step)) << 32) ^ uint32_t(floordiv(z, P.zone_step));
                };
                if (!inzone(bv) || zcovered.count(zkey(hx, hz))) {
                    lap(S_SITE);
                    continue;
                }
                auto zpred = [&](int x, int z) { return inzone(zv(x, z)) ? 2 : 0; };
                const int zhalf = std::max(1, P.zone_window / P.zone_step);
                // most zones are far too small: a coarser look first
                if (P.zone_pre_step > 0) {
                    const Area z2 = lattice_flood(zpred, hx, hz, P.zone_pre_step, std::max(1, P.zone_window / P.zone_pre_step),
                                                  st, stack, false, P.region == "bounded");
                    if (double(z2.cells) * P.zone_pre_step * P.zone_pre_step * 16 < P.zone_pre_frac * P.zone_min * 1e6) {
                        zcovered.insert(zkey(hx, hz));
                        lap(S_SITE);
                        continue;
                    }
                }
                const Area za = lattice_flood(zpred, hx, hz, P.zone_step, zhalf, st, stack, false, P.region == "bounded");
                const int n = 2 * zhalf + 1;
                for (int j = 0; j < n; j++)
                    for (int i = 0; i < n; i++)
                        if (st[size_t(j) * n + i] == 3) {
                            const int x = hx + (i - zhalf) * P.zone_step, z = hz + (j - zhalf) * P.zone_step;
                            zcovered.insert(zkey(x, z));
                            if (double(za.cells) * P.zone_step * P.zone_step * 16 >= P.zone_min * 1e6 &&
                                (i - zhalf) % P.zone_starts == 0 && (j - zhalf) % P.zone_starts == 0)
                                starts.push_back({x, z});
                        }
                if (double(za.cells) * P.zone_step * P.zone_step * 16 < P.zone_min * 1e6) {
                    lap(S_SITE);
                    continue;
                }
                std::vector<std::pair<int, int>> kept; // the starts on the target
                for (const auto &q : starts)
                    if (pred(q.first, q.second) == 2) kept.push_back(q);
                starts.swap(kept);
            } else {
                for (int r = 0; r <= P.probe_rings && starts.empty(); r++)
                    for (int dz = -r; dz <= r && starts.empty(); dz++)
                        for (int dx = -r; dx <= r && starts.empty(); dx++) {
                            if (std::max(std::abs(dx), std::abs(dz)) != r) continue;
                            if (pred(c.fx + P.probe_step * dx, c.fz + P.probe_step * dz) == 2)
                                starts.push_back({c.fx + P.probe_step * dx, c.fz + P.probe_step * dz});
                        }
            }
            if (starts.empty()) {
                lap(S_SITE);
                continue;
            }
            C[S_SITE].out++;
            lap(S_SITE);
            // the lowpass rule: the octaves up to a number only (each noise's first octaves), no shift
            auto lowpass_pred = [&](int lp, float wscale) {
                int j1[6] = {};
                for (int c = 0; c < 6; c++) {
                    const OctavePlan plan(s.config(Channel(c)));
                    while (j1[c] < plan.n && plan.number[j1[c]] <= lp) j1[c]++;
                    if (!j1[c]) j1[c] = 1;
                }
                return [&s, &T, j1, wscale](int x, int z) {
                    float v[5];
                    v[0] = float(s.get(Temperature).sample_part(x, z, 0, j1[Temperature]));
                    v[1] = float(s.get(Humidity).sample_part(x, z, 0, j1[Humidity]));
                    v[2] = float(s.get(Continentalness).sample_part(x, z, 0, j1[Continentalness]));
                    v[3] = float(s.get(Erosion).sample_part(x, z, 0, j1[Erosion]));
                    v[4] = float(s.get(Weirdness).sample_part(x, z, 0, j1[Weirdness])) * wscale;
                    return T.state_of(v);
                };
            };
            for (auto [sx, sz] : starts) {
                const FloodSpec &f0 = P.floods.empty() ? FloodSpec{} : P.floods[0];
                if (!P.floods.empty() && flooded.count((int64_t(floordiv(sx, f0.step)) << 32) ^ uint32_t(floordiv(sz, f0.step))))
                    continue; // inside a patch already flooded
                uint64_t est[5] = {0, 0, 0, 0, 0}, exact = 0;
                bool go = true, repeat = false;
                double chain = 0;
                int links = 0;
                for (size_t i = 0; i < P.floods.size(); i++) {
                    const FloodSpec &f = P.floods[i];
                    const int stage = S_FLOOD + int(i);
                    C[stage].in++;
                    const int fhalf = std::max(1, P.window / f.step);
                    const Area ar = f.lowpass < 99 ? lattice_flood(lowpass_pred(f.lowpass, f.wscale), sx, sz, f.step, fhalf, st,
                                                                   stack, f.conn8, P.region == "bounded")
                                                   : lattice_flood([&](int x, int z) { return T.state(s, x, z, f.wscale); }, sx,
                                                                   sz, f.step, fhalf, st, stack, f.conn8, P.region == "bounded");
                    // the next flood from the target cell nearest the component's centre
                    if (f.lowpass < 99 && i + 1 < P.floods.size() && ar.cells > 0) {
                        const int n = 2 * fhalf + 1;
                        double cx = 0, cz = 0;
                        std::vector<std::pair<int, int>> pts;
                        for (int jj = 0; jj < n; jj++)
                            for (int ii = 0; ii < n; ii++)
                                if (st[size_t(jj) * n + ii] == 3) {
                                    const int x = sx + (ii - fhalf) * f.step, z = sz + (jj - fhalf) * f.step;
                                    pts.push_back({x, z});
                                    cx += x;
                                    cz += z;
                                }
                        cx /= double(pts.size());
                        cz /= double(pts.size());
                        std::sort(pts.begin(), pts.end(), [&](const std::pair<int, int> &a, const std::pair<int, int> &b) {
                            return std::hypot(a.first - cx, a.second - cz) < std::hypot(b.first - cx, b.second - cz);
                        });
                        // the nearest cell that is the target with its four neighbours a lattice step away (inside the
                        // body, not in a fragment beside it); else the nearest that is the target
                        bool got = false;
                        const int d = f.step;
                        for (size_t q = 0; q < pts.size() && q < 96 && !got; q++) {
                            const int x = pts[q].first, z = pts[q].second;
                            if (pred(x, z) == 2 && pred(x - d, z) == 2 && pred(x + d, z) == 2 && pred(x, z - d) == 2 &&
                                pred(x, z + d) == 2) {
                                sx = x;
                                sz = z;
                                got = true;
                            }
                        }
                        for (size_t q = 0; q < pts.size() && q < 64 && !got; q++)
                            if (pred(pts[q].first, pts[q].second) == 2) {
                                sx = pts[q].first;
                                sz = pts[q].second;
                                got = true;
                            }
                    }
                    const uint64_t a = ar.cells * uint64_t(f.step) * f.step * 16;
                    const int col = f.step >= 64 || f.wscale != 1 ? 0 : f.step >= 32 ? 1 : f.step >= 16 ? 2 : f.step >= 8 ? 3 : 4;
                    est[col] = a;
                    lap(stage);
                    // a patch this world already flooded (same box and size) is not measured twice
                    if (i == 0) {
                        const int64_t box = (int64_t(ar.minx) * 1000003 + ar.maxx) * 1000003 + int64_t(ar.minz) * 31 + ar.maxz;
                        for (auto &d : done)
                            if (d.first == box && d.second == ar.cells) repeat = true;
                        if (repeat) break;
                        done.push_back({box, ar.cells});
                        wfirst = std::max(wfirst, double(a));
                        // its samples, so later starts inside it are skipped
                        if (starts.size() > 1) {
                            const int n = 2 * fhalf + 1;
                            for (int jj = 0; jj < n; jj++)
                                for (int ii = 0; ii < n; ii++)
                                    if (st[size_t(jj) * n + ii] >= 2)
                                        flooded.insert((int64_t(floordiv(sx + (ii - fhalf) * f.step, f.step)) << 32) ^
                                                       uint32_t(floordiv(sz + (jj - fhalf) * f.step, f.step)));
                        }
                    }
                    chain = f.mean ? chain + double(a) : 0;
                    links = f.mean ? links + 1 : 0;
                    if ((f.mean ? chain / links : double(a)) < f.next * 1e6) {
                        go = false;
                        break;
                    }
                    C[stage].out++;
                }
                if (repeat) continue;
                if (go) {
                    C[S_EXACT].in++;
                    exact = exact_flood(pred, sx, sz).cells * 16;
                    lap(S_EXACT);
                    wbest = std::max(wbest, double(exact));
                    if (double(exact) >= P.candidate * 1e6) {
                        C[S_EXACT].out++;
                        log.candidate(seed, 4 * sx + 2, 4 * sz + 2, P.y, P.biome, exact, P.world == LB ? "LB" : "SB");
                        fprintf(stderr, "CANDIDATE %lld %d %d %s%d %s %llu\n", (long long)seed, 4 * sx + 2, 4 * sz + 2,
                                P.world == LB ? "LB " : "", P.y, biome_key(P.biome), (unsigned long long)exact);
                    }
                }
                char extra[96];
                snprintf(extra, sizeof extra, placelog ? ",%.3f,%.3f,-1,0,0,0,0,0" : ",%.3f,%.3f", c.score, c.fine);
                if ((hitfloor <= 0 ||
                     double(std::max<uint64_t>(exact, *std::max_element(est, est + 5))) >= hitfloor * P.candidate * 1e6) &&
                    (hitfine <= 0 || finest(est, exact) >= hitfine * 1e6))
                    // (hitfloor: the small patches are not logged)
                    log.hit(index, seed, sx, sz, P.biome, est, exact, extra);
            }
        }
        worlds++;
        std::lock_guard<std::mutex> l(mu);
        best = std::max(best, wbest);
        fprintf(wout, "%lld,%.3f,%.3f,%.0f,%.0f,%.4f\n", (long long)seed, cand.empty() ? 0.0 : cand[0].score,
                places.empty() ? 0.0 : places[0].fine, wfirst, wbest, amax);
    };
    auto stages = [&] {
        std::vector<Stage> out;
        double total = 0;
        for (auto &c : C) total += double(c.cyc.load());
        for (size_t i = 0; i < C.size(); i++)
            out.push_back({stage_names[i], double(C[i].in.load()), double(C[i].out.load()),
                           total > 0 ? double(C[i].cyc.load()) / total : 0});
        return out;
    };
    std::thread feeder;
#ifdef OCTAVIAN_CUDA
    // the worth screen's tables: over the coarse terms' own period (the scan's can be longer, by a view's temperature:
    // the sum would count each place several times)
    const int64_t wperiod = period_of(P.coarse), wra = P.screen(0) * P.worth_sub, wrb = P.screen(1) * P.worth_sub,
                  wcells = (wperiod / std::min(wra, wrb)) * (wperiod / std::min(wra, wrb));
    if (gpu) {
        try {
            gg.init(std::string(argv[0]).substr(0, std::string(argv[0]).rfind('/') + 1) + "gate.spv", 1u << 23);
            const std::vector<CudaTerm> terms = cuda_terms(P, P.coarse);
            // the feeder's screen buffers (only an amp screen uses them: a profile without one leaves the room to the tablers)
            // (a worth screen alone: buffers for its own coarser tables, at most ~400 MB; at the scan's step they would
            // take gigabytes from the floods)
            if (P.amp > -1e29 ? !ct.init(terms, P.amp_terms, wperiod, P.screen(0), P.screen(1), std::max(1, P.amp_sub), 512,
                                         P.scheme == Scheme::AP         ? 0
                                         : P.scheme == Scheme::SPLITMIX ? 1
                                                                        : 2,
                                         gfp64 != 0)
                              : P.worth_tilt != 0 && P.worth_terms.empty() &&
                                    !ct.init(terms, 0, wperiod, wra, wrb, 1,
                                             int(std::clamp<int64_t>((int64_t(400) << 20) / (24 * wcells), 8, 512)),
                                             P.scheme == Scheme::AP         ? 0
                                             : P.scheme == Scheme::SPLITMIX ? 1
                                                                            : 2,
                                             gfp64 != 0))
                throw std::runtime_error("no room on the card for the tables");
            // (without an amp screen ct has the worth screen's step)
            if (!ww.init(P, &ct, P.amp > -1e29 ? 1 : std::max(1, P.worth_sub), gfp64 != 0))
                throw std::runtime_error("no room on the card for the worth's tables");
            // (past the border the scan works on residue classes: the CPU's)
            if (residue) gscan = 0;
            // band biomes: each band's terms must be one run of the coarse terms (the card builds a run at a time)
            std::vector<std::pair<int, int>> branges;
            std::vector<double> bc, bh;
            for (const auto &b : P.bands) {
                int first = -1, last = -1, k = 0;
                for (const auto &t : P.coarse) {
                    const OctavePlan plan(CONFIGS[P.world][t.channel]);
                    if (plan.index_of(t.octave) < 0) continue;
                    if (t.channel == b.channel) {
                        if (first < 0) first = k;
                        last = k + 1;
                    }
                    k++;
                }
                if (first < 0) {
                    gtables = 0;
                    break;
                }
                for (int q = first; q < last; q++)
                    if (terms[q].na != terms[first].na) gtables = 0; // (not one run: the CPU makes them)
                branges.push_back({first, last});
                bc.push_back(b.centre);
                bh.push_back(b.half);
            }
            const size_t room = CudaTables::free_memory();
            if (gtablers <= 0)
                gtablers = P.share_top <= 0 ? 3 : room < (size_t(8) << 30) ? 2 : 3; // (the floods of a tabler want ~2 GB)
            fprintf(stderr, "%.1f GB free on the card, %d tablers\n", double(room) / (1 << 30), gtablers);
            if (!P.ideals.empty()) { // the scan for the ideal climate: its own tables
                if (P.share_top <= 0) throw std::runtime_error("ideal lines need a share line");
                std::vector<CudaTerm> cterm, fterm;
                std::vector<CudaIdealChannel> ch;
                auto add = [&](const Profile::Term &t, std::vector<CudaTerm> &out) {
                    const NoiseConfig &cf = CONFIGS[P.world][t.channel];
                    const OctavePlan plan(cf);
                    const int j = plan.index_of(t.octave);
                    if (j < 0) return;
                    const uint64_t *salt = octave_salt(t.octave);
                    out.push_back({cf.a, cf.b, salt[0], salt[1], plan.frequency[j], plan.factor * plan.weight[j], 1.0, 0});
                };
                for (const auto &b : P.ideals) {
                    CudaIdealChannel c{int(cterm.size()), 0, int(fterm.size()), 0, b.centre, b.half, b.abs};
                    for (const auto &t : P.coarse)
                        if (t.channel == b.channel) add(t, cterm);
                    for (const auto &t : P.fine)
                        if (t.channel == b.channel) add(t, fterm);
                    c.c1 = int(cterm.size());
                    c.f1 = int(fterm.size());
                    ch.push_back(c);
                }
                for (int k = 0; k < gtablers; k++) {
                    cis.push_back(std::make_unique<CudaIdeal>());
                    if (!cis.back()->init(cterm, fterm, ch, period, P.table_r, P.table_rb, P.scan_fa, P.places * 16, copies,
                                          P.bucket, P.fine_step, P.fine_half, P.sites, 16,
                                          P.scheme == Scheme::AP         ? 0
                                          : P.scheme == Scheme::SPLITMIX ? 1
                                                                         : 2))
                        throw std::runtime_error("no room on the card for the ideal scan");
                    cts.push_back(std::make_unique<CudaTables>());
                }
            }
            if (!P.views.empty() || !P.pviews.empty()) { // the scan over the profile's views
                if (P.share_top <= 0) throw std::runtime_error("view lines need a share line");
                std::vector<CudaTerm> vt;
                std::vector<CudaIdealChannel> ch;
                int lead = 0;
                if (P.lean1 > 0) {
                    for (const auto &v : P.views)
                        if (v.fd) throw std::runtime_error("slope fd, curve fd: not in the lean scan");
                    views_of(P, vt, ch, nullptr, 1);
                    lead = int(ch.size());
                    views_of(P, vt, ch, nullptr, 0);
                } else views_of(P, vt, ch);
                CudaRescan again;
                if (P.rescan_pairs > 0) {
                    again.pairs = P.rescan_pairs;
                    again.mid = P.rescan_mid;
                    again.weight = P.rescan_weight;
                    again.radius = P.rescan_radius;
                    for (const auto &b : P.rescan_bands) {
                        CudaRescan::Band g{int(again.terms.size()), 0, b.lo, b.hi, b.width};
                        const NoiseConfig &cf = CONFIGS[P.world][b.channel];
                        const OctavePlan plan(cf);
                        for (int j = 0; j < plan.n; j++)
                            if (plan.number[j] >= b.first && plan.number[j] <= b.last) {
                                const uint64_t *salt = octave_salt(plan.number[j]);
                                again.terms.push_back(
                                    {cf.a, cf.b, salt[0], salt[1], plan.frequency[j], plan.factor * plan.weight[j], 1.0, 0});
                            }
                        g.t1 = int(again.terms.size());
                        again.bands.push_back(g);
                    }
                    if (!P.pviews.empty()) {
                        again.sigma = P.points_sigma;
                        vt = again.terms;
                        ch.clear();
                        for (const auto &v : P.pviews) {
                            again.views.push_back({v.kind, v.centre, v.width, v.off, v.a});
                            for (int part = 0; part < (v.kind == 's' ? 1 : 2); part++)
                                ch.push_back({0, int(vt.size()), 0, 0, v.centre, v.width, 0});
                        }
                    }
                } else if (!P.pviews.empty()) throw std::runtime_error("pview lines need a rescan line");
                for (const auto &v : P.views)
                    if (v.move && (P.rescan_pairs > 0 || P.box_tau > 0))
                        throw std::runtime_error("curve fd move: not with rescan or viewbox");
                for (int k = 0; k < gtablers; k++) {
                    cis.push_back(std::make_unique<CudaIdeal>());
                    if (P.lean1 > 0) {
                        cis.back()->lean = new CudaLean;
                        if (!cis.back()->lean->init(vt, ch, lead, P.table_r, P.table_rb, P.radius, P.scan_fa, P.lean1, P.lean2,
                                                    P.lean_slack, P.bucket, P.sites,
                                                    P.scheme == Scheme::AP         ? 0
                                                    : P.scheme == Scheme::SPLITMIX ? 1
                                                                                   : 2,
                                                    P.lean_meet))
                            throw std::invalid_argument("the lean scan does not take this profile (or no room on the card)");
                        cts.push_back(std::make_unique<CudaTables>());
                        continue;
                    }
                    if (!cis.back()->init_views(
                            vt, ch, period, P.table_r, P.table_rb, P.scan_fa, P.places * 16, copies, P.bucket, P.sites,
                            std::clamp(int((size_t(256) << 20) / (size_t(P.sites) * sizeof(CudaSite))), 8, VIEW_WORLDS),
                            P.scheme == Scheme::AP         ? 0
                            : P.scheme == Scheme::SPLITMIX ? 1
                                                           : 2,
                            P.stacks, P.rescan_pairs > 0 ? &again : nullptr, P.box_tau, P.box_below, P.pair_move))
                        throw std::runtime_error("no room on the card for the views' scan");
                    cts.push_back(std::make_unique<CudaTables>());
                }
            }
            // each tabler's own buffers (16 seeds a pass: the screen's 64-seed buffers are bigger)
            for (int k = 0; k < gtablers && gtables && cis.empty(); k++) {
                auto t = std::make_unique<CudaTables>();
                if (!t->init(terms, P.amp_terms, period, P.table_r, P.table_rb, std::max(1, P.amp_sub), 16,
                             P.scheme == Scheme::AP         ? 0
                             : P.scheme == Scheme::SPLITMIX ? 1
                                                            : 2,
                             gfp64 != 0)) {
                    fprintf(stderr, "room on the card for %d tablers (%s)\n", k, CudaTables::error());
                    break;
                }
                if (!P.bands.empty()) { // the band scan on the card
                    if (!t->band_init(branges, bc, bh, P.band_r, P.scan_fa, P.scan_stride, P.places * 16, copies)) {
                        if (k == 0) {
                            gtables = 0;
                            fprintf(stderr, "no room on the card for the band scan (%s): the CPU scans\n", CudaTables::error());
                        }
                        break;
                    }
                    cts.push_back(std::move(t));
                    continue;
                }
                if (gscan && !t->scan_init(P.scan_fa, P.scan_stride, P.places * 16, copies)) {
                    if (k == 0) {
                        gscan = 0;
                        fprintf(stderr, "no room on the card for the scan (%s): the CPU scans\n", CudaTables::error());
                    } else {
                        fprintf(stderr, "room on the card for %d tablers with the scan (%s)\n", k, CudaTables::error());
                        break;
                    }
                }
                cts.push_back(std::move(t));
            }
            if (cts.empty()) gtables = 0;
            // (a profile without a share line was tuned on the best PLACES by the coarse score)
            if (gfine < 0) gfine = P.share_top > 0;
            if (!gtables || !gscan || P.fine_half > 3) gfine = 0;
            if (gfine) { // the fine score on the card
                std::vector<CudaTerm> ft;
                std::vector<std::pair<int, int>> fb;
                std::vector<double> fc, fh;
                auto add = [&](const Profile::Term &t) {
                    const NoiseConfig &cf = CONFIGS[P.world][t.channel];
                    const OctavePlan plan(cf);
                    const int j = plan.index_of(t.octave);
                    if (j < 0) return;
                    const uint64_t *salt = octave_salt(t.octave);
                    ft.push_back({cf.a, cf.b, salt[0], salt[1], plan.frequency[j], plan.factor * plan.weight[j], t.coef, 0});
                };
                if (P.bands.empty())
                    for (const auto &t : P.fine) add(t);
                for (const auto &b : P.bands) {
                    const int f = int(ft.size());
                    for (const auto &t : P.fine)
                        if (t.channel == b.channel) add(t);
                    fb.push_back({f, int(ft.size())});
                    fc.push_back(b.centre);
                    fh.push_back(b.half);
                }
                if (cis.empty())
                    for (auto &t : cts)
                        if (gfine && !t->fine_init(ft, P.bucket, P.fine_step, P.fine_half, P.sites, fb, fc, fh))
                            throw std::runtime_error("no room on the card for the fine score (try gfine=0)");
            }
            if (gfine && P.share_top > 0) { // the look at each site and the floods on the card
                FloodRule R;
                std::vector<uint8_t> table;
                int mh = 1;
                bool can = P.density_n == 0 && P.zone_step == 0 && P.floods.size() <= 6 &&
                           flood_rule(T, P.world, P.region == "bounded", R, table);
                for (const auto &f : P.floods) {
                    if (!fsteps.empty() && f.step < P.hold) dsteps.push_back(flood_step(f, P.window, P.world));
                    else {
                        fsteps.push_back(flood_step(f, P.window, P.world));
                        mh = std::max(mh, f.contour == 1 ? fsteps.back().half * 9 / 4 + 8 : fsteps.back().half);
                    }
                } // (a contour flood keeps five bitmaps)
                // (the last floods and the exact count: an instance of their own, with room for long fronts)
                {
                    FloodSpec one;
                    one.step = 1;
                    one.next = 0;
                    dsteps.push_back(flood_step(one, P.window, P.world));
                }
                fprobe = probe_rings(P.probe_step, P.probe_rings);
                // (a flood's room in tiles of 1024 blocks2 at a step of 1: eight candidates' worth, for thin patches
                // fill a third of their tiles; one that overflows is counted on the CPU)
                uint32_t droom = 1u << 12;
                while (droom < (1u << 18) && droom * 1024. < 8e6 * P.candidate) droom *= 2;
                const size_t dbytes = size_t(dtiles) << 20;
                for (size_t k = 0; k < cts.size() && can; k++) {
                    cfs.push_back(std::make_unique<CudaFlood>());
                    cfs.back()->look_min = lookmin;
                    can = cfs.back()->init(R, table,
                                           P.scheme == Scheme::AP         ? 0
                                           : P.scheme == Scheme::SPLITMIX ? 1
                                                                          : 2,
                                           2048, mh, size_t(1) << 28);
                    if (can) {
                        cds.push_back(std::make_unique<CudaFlood>());
                        cds.back()->stage = CARD_FINE;
                        cds.back()->room = droom;
                        cds.back()->tile_bytes = dbytes;
                        can = cds.back()->init(R, table,
                                               P.scheme == Scheme::AP         ? 0
                                               : P.scheme == Scheme::SPLITMIX ? 1
                                                                              : 2,
                                               2048, P.window, size_t(3) << 28, 1u << 17);
                    }
                }
                if (!can)
                    throw std::runtime_error(
                        "the card cannot take this profile's sites and floods (share=0 leaves them to the CPU)");
            }
            if (!cfs.empty()) {
                card_all = true;
                if (P.bands.empty() && cis.empty() && gquick) {
                    quick = true;
                    for (auto &t : cts)
                        if (!t->quick_init(P.sites)) throw std::runtime_error("no room on the card for the quick scan");
                }
                if (gtables == 2) gtables = 1;
            } else if (P.share_top > 0) fprintf(stderr, "share: only with the fine score on the card: left out\n");
            if (!gtables) gscan = 0;
            feeding = true;
            fprintf(stderr, "GPU gate and screen on %s%s (%zu tablers)\n", gg.name.c_str(),
                    gscan     ? ", tables and scan too"
                    : gtables ? ", tables too"
                              : "",
                    cts.size());
            // (a card is there, the profile is at fault: no silent run without it)
        } catch (const std::invalid_argument &ex) {
            fprintf(stderr, "%s: stopped (gpu=0 runs it on the CPU, a hundred times slower)\n", ex.what());
            exit(2);
        } catch (const std::exception &ex) { fprintf(stderr, "no GPU (%s): CPU only\n", ex.what()); }
        // the card gates a block of indices (the phase sum too), then the feeder screens and queues its survivors a batch
        // at a time: the queue fills evenly, and a stop is seen within one batch
        if (feeding)
            feeder = std::thread([&] {
                uint64_t blk = uint64_t(ggroups) * 64 * gper;
                std::vector<uint64_t> pend, got;
                std::vector<float> val;
                size_t pi = 0;
                // (a first cut leaves a tenth or so: full batches for the rest; REFINE: worlds past the sequences taken
                // to the exact octaves at once)
                const size_t BATCH = P.first_sub > 0 ? 8192 : P.seq_quick ? 128 : 1024, REFINE = P.seq_quick ? 65536 : 8192;
                {
                    std::lock_guard<std::mutex> l(gmu);
                    if (P.phasecost.empty()) gg.set(P.gate, P.scheme, P.phasesum, P.phasesum_limit, P.phasesum_sq ? 2 : 0);
                    else gg.set(P.gate, P.scheme, P.phasecost_sums(), P.phasecost_limit, 1);
                }
                // given worlds: what the gate and the screens say of each goes to seeds.csv, and every one is scanned
                if (!seedlist.empty()) {
                    FILE *f = fopen((dir + "/seeds.csv").c_str(), "w");
                    fprintf(f, "seed,gate,first,worth\n");
                    for (size_t a = 0; a < seedlist.size() && !stop_; a += 512) {
                        const std::vector<uint64_t> part(seedlist.begin() + a,
                                                         seedlist.begin() + std::min(seedlist.size(), a + 512));
                        std::vector<float> v1(part.size(), 0.f), v2(part.size(), 0.f);
                        if (P.worth_tilt != 0) {
                            std::lock_guard<std::mutex> l(gmu);
                            if (P.first_sub > 0 && !ww.first(part, v1, float(P.worth_tilt), P.first_sub, P.first_terms))
                                v1.assign(part.size(), 0.f);
                            ww.worth(part, v2, float(P.worth_tilt), P.worth_sub);
                        }
                        for (size_t i = 0; i < part.size(); i++)
                            fprintf(f, "%lld,%d,%.4f,%.4f\n", (long long)part[i],
                                    int(P.gate.pass(part[i]) && P.phasesum_pass(part[i])), v1[i], v2[i]);
                        std::lock_guard<std::mutex> l(qmu);
                        for (const uint64_t k : part) gq.push_back(k);
                    }
                    fclose(f);
                    C[S_GATE].in += seedlist.size();
                    C[S_GATE].out += seedlist.size();
                    feeding = false;
                    return;
                }
                std::unique_ptr<SeqScreen> seq;
                std::vector<float> psum;
                std::unordered_map<uint64_t, float> sval;
                if (P.seq_keep > 0) {
                    std::lock_guard<std::mutex> l(gmu);
                    seq = std::make_unique<SeqScreen>();
                    bool ok = seq->init(P);
                    // blocks long enough for half a million gated worlds each: every step of the sequences is a round
                    // trip to the card
                    if (ok) {
                        std::vector<uint64_t> i1;
                        std::vector<float> s1;
                        uint64_t gated = 0;
                        ok = seq->feed(gg, 0, blk, i1, s1, gated);
                        while (blk < (1ull << 31) && double(gated) < 5e5) {
                            blk *= 2;
                            gated *= 2;
                            if (!gated) {
                                blk = 1ull << 31;
                                break;
                            }
                        }
                    }
                    ok = ok && seq->calibrate(P, gg, ww, blk, 6);
                    if (!ok) {
                        fprintf(
                            stderr,
                            CudaGate::failed()
                                ? "CARD FAILED while the screens were set up: stopping\n"
                                : "REFUSED: the sequences or the joint worth do not take this profile (the lines above say why), or the card has no room for them: stopping\n");
                        card_failed = true;
                        stop_ = 1;
                        feeding = false;
                        return;
                    }
                    fprintf(stderr, "%s\n", seq->text.c_str());
                    if (!seq->prices(gg, blk)) {
                        fprintf(stderr, "CARD FAILED in the screens: stopping\n");
                        card_failed = true;
                        stop_ = 1;
                        feeding = false;
                        return;
                    }
                    for (int q = 0; q < 3; q++) alone[q] = seq->price[q];
                }
                while (!stop_) {
                    if (CudaGate::failed()) {
                        fprintf(stderr, "CARD FAILED in the gate or the screen (%s): stopping\n", CudaGate::error());
                        card_failed = true;
                        stop_ = 1;
                        break;
                    }
                    size_t qs;
                    {
                        std::lock_guard<std::mutex> l(qmu);
                        qs = gq.size();
                    }
                    if (qs >= gqueue) {
                        nap(2, feed_us);
                        continue;
                    }
                    // blocks through the gate and on through the gradient sequences without leaving the card, until
                    // there is a batch
                    if (pi == pend.size() && seq) {
                        pend.clear();
                        psum.clear();
                        pi = 0;
                        bool end = false;
                        std::vector<uint64_t> i1;
                        std::vector<float> s1;
                        const bool exact = !seq->level2.empty() || seq->joint_on;
                        // (full batches are for the first cut and the worth tables; the joint worth takes the place of
                        // both, and at a strict share a full batch would take minutes)
                        const size_t enough = seq->joint_on ? 1 : BATCH;
                        while (pend.size() < enough && !end && !stop_ && !CudaGate::failed()) {
                            const uint64_t base = next.fetch_add(blk);
                            if (count && base >= start + count) end = true;
                            std::lock_guard<std::mutex> l(gmu);
                            if (!end) {
                                uint64_t gated = 0;
                                const size_t had = i1.size();
                                if (!seq->feed(gg, base, blk, i1, s1, gated)) break;
                                C[S_GATE].out += gated;
                                C[S_SEQ].in += gated;
                                C[S_SEQ].out += i1.size() - had;
                                C[S_GATE].in += count ? std::min<uint64_t>(blk, start + count - base) : blk;
                            }
                            if (exact && i1.size() < REFINE && !end) continue;
                            if (exact) {
                                C[S_OCT].in += i1.size();
                                if (!seq->refine(i1, s1)) break;
                                C[S_OCT].out += i1.size();
                            }
                            pend.insert(pend.end(), i1.begin(), i1.end());
                            psum.insert(psum.end(), s1.begin(), s1.end());
                            i1.clear();
                            s1.clear();
                        }
                        if (count) {
                            size_t q = 0;
                            for (size_t i = 0; i < pend.size(); i++)
                                if (pend[i] < start + count) {
                                    pend[q] = pend[i];
                                    psum[q++] = psum[i];
                                }
                            pend.resize(q);
                            psum.resize(q);
                        }
                        if (pend.empty() && end) break;
                        std::vector<std::pair<uint64_t, float>> o(pend.size());
                        for (size_t i = 0; i < o.size(); i++) o[i] = {pend[i], psum[i]};
                        std::sort(o.begin(), o.end());
                        {
                            std::lock_guard<std::mutex> lw(wmu);
                            sval.clear();
                            for (size_t i = 0; i < o.size(); i++) {
                                pend[i] = o[i].first;
                                sval[o[i].first] = o[i].second;
                                if (seq->joint_on) winfo[o[i].first] = {o[i].second, o[i].second};
                            }
                        }
                        continue;
                    }
                    if (pi == pend.size()) {
                        const uint64_t base = next.fetch_add(blk);
                        if (count && base >= start + count) break;
                        pend.clear();
                        pi = 0;
                        {
                            std::lock_guard<std::mutex> l(gmu);
                            gate_all(gg, base, ggroups, gper, pend);
                        }
                        std::sort(pend.begin(), pend.end());
                        if (count)
                            pend.erase(std::remove_if(pend.begin(), pend.end(), [&](uint64_t k) { return k >= start + count; }),
                                       pend.end());
                        C[S_GATE].in += count ? std::min<uint64_t>(blk, start + count - base) : blk;
                        C[S_GATE].out += pend.size();
                        continue;
                    }
                    const size_t take = std::min(BATCH, pend.size() - pi);
                    got.assign(pend.begin() + pi, pend.begin() + pi + take);
                    pi += take;
                    if (P.amp > -1e29 && P.amp_sub > 1 && !got.empty()) {
                        {
                            std::lock_guard<std::mutex> l(gmu);
                            ct.screen(got, val);
                        }
                        C[S_SUB].in += got.size();
                        size_t q = 0;
                        for (size_t i = 0; i < got.size(); i++)
                            if (val[i] >= P.amp - P.amp_margin) got[q++] = got[i];
                        got.resize(q);
                        C[S_SUB].out += q;
                    }
                    // the screened terms at full resolution: the tables' own first check
                    if (P.amp > -1e29 && !got.empty()) {
                        {
                            std::lock_guard<std::mutex> l(gmu);
                            ct.screen(got, val, 1);
                        }
                        C[S_TABLES].in += got.size();
                        size_t q = 0;
                        for (size_t i = 0; i < got.size(); i++)
                            if (val[i] >= P.amp) got[q++] = got[i];
                        C[S_TABLES].out += q;
                        got.resize(q);
                    }
                    // by the first terms alone on coarser tables: a cheap first cut
                    if (P.worth_tilt != 0 && P.first_sub > 0 && !got.empty()) {
                        {
                            std::lock_guard<std::mutex> l(gmu);
                            if (!ww.first(got, val, float(P.worth_tilt), P.first_sub, P.first_terms)) {
                                fprintf(stderr, "worth: the card's first cut does not take these terms or this step\n");
                                P.first_sub = 0;
                                continue;
                            }
                            if (seq) seq->add_traits(got, val);
                        }
                        C[S_SUB].in += got.size();
                        size_t q = 0;
                        for (size_t i = 0; i < got.size(); i++)
                            if (val[i] >= P.first_min) got[q++] = got[i];
                        got.resize(q);
                        C[S_SUB].out += q;
                    }
                    // what the world's places are worth together (a least value of -1e30 and no keep: the worth is for
                    // the sequences alone)
                    if (P.worth_tilt != 0 && (P.worth_keep > 0 || P.worth_min > -1e29) && !got.empty()) {
                        {
                            std::lock_guard<std::mutex> l(gmu);
                            ww.worth(got, val, float(P.worth_tilt), P.worth_sub);
                            if (seq) seq->add_traits(got, val);
                        }
                        const int stage = P.first_sub > 0 ? S_TABLES : S_SUB;
                        C[stage].in += got.size();
                        size_t q = 0;
                        for (size_t i = 0; i < got.size(); i++)
                            if (val[i] >= P.worth_min) {
                                got[q] = got[i];
                                val[q++] = val[i];
                            }
                        C[stage].out += q;
                        got.resize(q);
                        std::lock_guard<std::mutex> lw(wmu);
                        for (size_t i = 0; i < q; i++) {
                            const auto it = sval.find(got[i]);
                            winfo[got[i]] = {it == sval.end() ? 0.f : it->second, val[i]};
                        }
                    }
                    std::lock_guard<std::mutex> l(qmu);
                    for (const uint64_t k : got) gq.push_back(k);
                }
                feeding = false;
            });
    }
#else
    (void)gper;
    (void)ggroups;
    (void)gqueue;
    (void)gfp64;
    (void)gtables;
    if (gpu) fprintf(stderr, "built without CUDA: CPU only\n");
#endif
#ifdef OCTAVIAN_CUDA
    // the tabler: screened seeds from the queue's front (the oldest first: a stopped run is then complete up to its
    // last worlds), their full tables on the card 16 at a time, kept ready for the CPU threads (at most 48 waiting)
    std::vector<std::thread> tablers;
    if (feeding && gtables)
        for (size_t tk = 0; tk < cts.size(); tk++) {
            tabling++;
            tablers.emplace_back([&, tk] {
                CudaTables &ct2 = *cts[tk];
                std::vector<uint64_t> take;
                std::vector<std::vector<float>> A, B;
                std::vector<std::vector<CudaCand>> cands;
                std::vector<float> am;
                std::vector<uint8_t> ok;
                std::vector<SharePlace> spl;
                std::vector<ShareResult> sres;
                std::vector<SpreadResult> spr;
                std::vector<int> softv;
                std::vector<float> jvalue;
                std::vector<FloodJob> jobs;
                std::vector<FloodResult> fres, dres;
                std::vector<FloodJob> djobs;
                std::vector<std::pair<int, int>> dat;
                std::vector<std::array<int64_t, 6>> ids;
                std::vector<std::pair<int, int>> jsite, jshare;
                // the sites of a batch: the share of target cells around each, the best TOP a seed from the middle of
                // theirs (one per half a look's width), flooded; what reached a first flood goes to the CPU threads
                // with its estimates
                const bool early = P.soft_step > 0 && P.soft_keep > 0 && !softcheck && !placelog &&
                                   !(P.floor_place > -1e8 || P.floor_world > -1e8) && P.peeks.empty() &&
                                   !(getenv("OCTAVIAN_PLACES_HOST"));
                std::atomic<bool> first_failed{false};
                // the soft order's first pass on the scan's own list of places: a world's tens of thousands of them
                // stay on the card
                if (early) {
                    const CardPlaces take = [&, tk](const std::vector<uint64_t> &worlds, CudaSite *at, size_t stride,
                                                    const std::vector<unsigned> &n, std::vector<CudaSite> *out) {
                        const int cut1 = P.soft_cut1 ? P.soft_cut1 : P.soft_cut - 1, rad1 = P.soft_rad1 ? P.soft_rad1 : 4,
                                  step1 = int(std::lround(P.soft_step * (P.soft_rad + .5) / (rad1 + .5)));
                        for (const unsigned x : n) C[S_FINE].in += x;
                        std::vector<std::vector<CudaSite>> o;
                        if (!cfs[tk]->soft_best(worlds, at, stride, n, cut1, step1, rad1, P.soft_keep, o, 1,
                                                float(P.soft_shift))) {
                            first_failed = true;
                            return false;
                        }
                        for (size_t i = 0; i < o.size(); i++) out[i].swap(o[i]);
                        return true;
                    };
                    if (cis.empty()) ct2.places = take;
                    else cis[tk]->places = take;
                }
                auto flood_sites = [&](const std::vector<uint64_t> &idx, std::vector<Ready> &rd) {
                    if (first_failed) return false;
                    auto t0 = std::chrono::steady_clock::now();
                    auto lap = [&](int k) {
                        const auto t = std::chrono::steady_clock::now();
                        card_us[k] += uint64_t(std::chrono::duration<double, std::micro>(t - t0).count());
                        t0 = t;
                    };
#ifdef OCT_SYNTH
                    auto trace = [&](int stage, auto &&each) {
                        if (!(trace_r > 0)) return;
                        std::vector<char> hit(idx.size(), 0);
                        each([&](int i, double x, double z) {
                            if (std::hypot(x, z) <= trace_r) hit[i] = 1;
                        });
                        for (char h : hit) TRACE[stage] += h;
                    };
#else
                    auto trace = [](int, auto &&) {};
#endif
                    auto sites_near = [&](auto &&f) {
                        for (size_t i = 0; i < idx.size(); i++)
                            if (ok[i])
                                for (const auto &c : ct2.sites[i]) f(int(i), c.fx, c.fz);
                    };
                    trace(0, sites_near);
                    CudaFlood &cf = *cfs[tk];
                    ids.clear();
                    djobs.clear();
                    dat.clear();
                    spl.clear();
                    jobs.clear();
                    jsite.clear();
                    jshare.clear();
                    jvalue.clear();
                    const size_t look = size_t(P.look);
                    size_t nsite = 0;
                    for (size_t i = 0; i < idx.size(); i++)
                        if (ok[i]) {
                            C[S_SITE].in += ct2.sites[i].size();
                            nsite += ct2.sites[i].size();
                        }
                    // (placelog: each site's first-look count)
                    std::vector<std::vector<int>> firsts(placelog ? idx.size() : 0);
                    // (placelog: the scan's scores of every site, for the ranks)
                    std::vector<std::vector<float>> allscores(placelog ? idx.size() : 0);
                    for (size_t i = 0; i < allscores.size(); i++)
                        if (ok[i]) {
                            for (const auto &c : ct2.sites[i]) allscores[i].push_back(c.score);
                            std::sort(allscores[i].begin(), allscores[i].end());
                        }
                    // no look at a site under the floor, nor at any of a world whose best one is under the world's
                    if (P.floor_place > -1e8 || P.floor_world > -1e8)
                        for (size_t i = 0; i < idx.size(); i++)
                            if (ok[i]) {
                                auto &S = ct2.sites[i];
                                float best = -1e9f;
                                for (const auto &c : S) best = std::max(best, c.score);
                                const float least = best < float(P.floor_world) ? 1e9f : float(P.floor_place);
                                S.erase(std::remove_if(S.begin(), S.end(), [&](const CudaSite &c) { return c.score < least; }),
                                        S.end());
                            }
                    // cheap looks at every site, each of fewer points than the full one: most sites have nothing of a
                    // large patch and go here
                    if (!P.peeks.empty()) {
                        std::vector<std::vector<int>> cnt(idx.size());
                        for (const auto &pk : P.peeks) {
                            spl.clear();
                            for (size_t i = 0; i < idx.size(); i++)
                                if (ok[i])
                                    for (const auto &c : ct2.sites[i]) spl.push_back({int(i), c.fx, c.fz});
                            if (!cf.share(idx, spl, pk.step, pk.half, lookshift, sres)) return false;
                            if (bygroup > 1)
                                for (auto &q : sres) q.count = q.group;
                            size_t at = 0;
                            C[S_FINE].in += spl.size();
                            for (size_t i = 0; i < idx.size(); i++)
                                if (ok[i]) {
                                    auto &S = ct2.sites[i];
                                    const size_t n = S.size();
                                    size_t q = 0;
                                    cnt[i].clear();
                                    for (size_t k = 0; k < n; k++)
                                        if (sres[at + k].count >= pk.least) {
                                            S[q++] = S[k];
                                            cnt[i].push_back(sres[at + k].count);
                                        }
                                    S.resize(q);
                                    at += n;
                                    C[S_FINE].out += q;
                                }
                        }
                        const float w = float((2 * P.share_half + 1) * (2 * P.share_half + 1)) /
                                        float((2 * P.peeks.back().half + 1) * (2 * P.peeks.back().half + 1));
                        const int gap = P.share_half * P.share_step / 2;
                        // of those left the best by count and score, none within a quarter of the look's width of a better one
                        for (size_t i = 0; i < idx.size(); i++)
                            if (ok[i]) {
                                auto &S = ct2.sites[i];
                                std::vector<std::pair<float, int>> v(S.size());
                                for (size_t q = 0; q < S.size(); q++)
                                    v[q] = {-(w * float(cnt[i][q]) + float(P.order) * S[q].score), int(q)};
                                std::sort(v.begin(), v.end());
                                std::vector<CudaSite> kept;
                                std::vector<int> kc;
                                for (const auto &e : v) {
                                    if (look > 0 && kept.size() >= look) break;
                                    const auto &c = S[e.second];
                                    bool near = false;
                                    for (const auto &k : kept)
                                        if (std::abs(k.fx - c.fx) < gap && std::abs(k.fz - c.fz) < gap) {
                                            near = true;
                                            break;
                                        }
                                    if (!near) {
                                        kept.push_back(c);
                                        kc.push_back(cnt[i][e.second]);
                                    }
                                }
                                S.swap(kept);
                                if (placelog) firsts[i] = kc;
                            }
                        spl.clear();
                    }
                    std::vector<std::vector<int>> softs(P.soft_step > 0 ? idx.size() : 0); // (each kept site's soft area)
                    // the soft area around every site: the best `look` go to the full look, that finds where to start
                    // in them, and to the floods in this order
                    if (P.soft_step > 0) {
                        spl.clear();
                        for (size_t i = 0; i < idx.size(); i++)
                            if (ok[i])
                                for (const auto &c : ct2.sites[i]) spl.push_back({int(i), c.fx, c.fz});
                        if (!early) C[S_FINE].in += spl.size();
                        // fewer points across the disc and coarser octaves at every site first, only a world's best
                        // `soft_keep` get all of them
                        if (P.soft_keep > 0 && !early) {
                            const int cut1 = P.soft_cut1 ? P.soft_cut1 : P.soft_cut - 1, rad1 = P.soft_rad1 ? P.soft_rad1 : 4,
                                      step1 = int(std::lround(P.soft_step * (P.soft_rad + .5) / (rad1 + .5)));
                            if (!cf.soft(idx, spl, cut1, step1, rad1, softv, 1)) return false;
                            // how many of the whole pass's best 8 and 32 of a world are among the first pass's best
                            // 250, 500, .. 8000
                            if (softcheck) {
                                std::vector<int> full;
                                if (!cf.soft(idx, spl, P.soft_cut, P.soft_step, P.soft_rad, full)) return false;
                                std::lock_guard<std::mutex> lk(softm);
                                size_t a = 0;
                                std::vector<int> o;
                                for (size_t i = 0; i < idx.size(); i++)
                                    if (ok[i]) {
                                        const size_t n = ct2.sites[i].size(), t = std::min<size_t>(32, n);
                                        o.resize(n);
                                        for (size_t q = 0; q < n; q++) o[q] = int(q);
                                        std::partial_sort(o.begin(), o.begin() + t, o.end(),
                                                          [&](int x, int y) { return full[a + x] > full[a + y]; });
                                        for (size_t k = 0; k < t; k++) {
                                            size_t up = 0;
                                            for (size_t q = 0; q < n; q++) up += softv[a + q] > softv[a + o[k]];
                                            for (int b = 0; b < 6; b++)
                                                for (int j = k < 8 ? 0 : 1; j < 2; j++) softin[j][b] += up < (size_t(250) << b);
                                        }
                                        softn[0] += std::min<size_t>(8, t);
                                        softn[1] += t;
                                        softsites += n;
                                        softworlds++;
                                        a += n;
                                    }
                            }
                            size_t a = 0;
                            const size_t most = size_t(P.soft_keep);
                            std::vector<std::pair<int, int>> v;
                            for (size_t i = 0; i < idx.size(); i++)
                                if (ok[i]) {
                                    auto &S = ct2.sites[i];
                                    const size_t n = S.size();
                                    if (n > most) {
                                        v.resize(n);
                                        for (size_t q = 0; q < n; q++) v[q] = {-softv[a + q], int(q)};
                                        std::nth_element(v.begin(), v.begin() + most, v.end());
                                        std::vector<CudaSite> kept(most);
                                        for (size_t q = 0; q < most; q++) kept[q] = S[v[q].second];
                                        S.swap(kept);
                                    }
                                    a += n;
                                }
                            spl.clear();
                            for (size_t i = 0; i < idx.size(); i++)
                                if (ok[i])
                                    for (const auto &c : ct2.sites[i]) spl.push_back({int(i), c.fx, c.fz});
                        }
                        if (!cf.soft(idx, spl, P.soft_cut, P.soft_step, P.soft_rad, softv)) return false;
                        size_t at = 0;
                        for (size_t i = 0; i < idx.size(); i++)
                            if (ok[i]) {
                                auto &S = ct2.sites[i];
                                std::vector<std::pair<int, int>> v(S.size());
                                for (size_t q = 0; q < S.size(); q++) v[q] = {-softv[at + q], int(q)};
                                size_t n = look > 0 ? std::min(look, S.size()) : S.size();
                                // (places that moved to the same patch: only the best of those within a quarter of the
                                // look's width of each other)
                                if (P.soft_shift > 0 && look > 0) {
                                    const int gap = P.share_half * P.share_step / 2;
                                    std::sort(v.begin(), v.end());
                                    size_t m = 0;
                                    for (size_t q = 0; q < v.size() && m < n; q++) {
                                        const auto &c = S[v[q].second];
                                        bool near = false;
                                        for (size_t k = 0; k < m && !near; k++) {
                                            const auto &o = S[v[k].second];
                                            near = std::abs(o.fx - c.fx) < gap && std::abs(o.fz - c.fz) < gap;
                                        }
                                        if (!near) v[m++] = v[q];
                                    }
                                    n = m;
                                } else std::partial_sort(v.begin(), v.begin() + n, v.end());
                                if (P.soft_min > 0) {
                                    const int m = int(P.soft_min * 65536);
                                    while (n > 0 && -v[n - 1].first < m) n--;
                                }
                                std::vector<CudaSite> kept(n);
                                softs[i].resize(n);
                                for (size_t q = 0; q < n; q++) {
                                    kept[q] = S[v[q].second];
                                    softs[i][q] = -v[q].first;
                                }
                                at += S.size();
                                C[S_FINE].out += n;
                                S.swap(kept);
                                if (placelog) firsts[i] = softs[i];
                            }
                        spl.clear();
                        // a third pass on what is left, with finer octaves and more points: the order of the floods,
                        // and only places of `soft3_min` or more get one
                        if (P.soft3_step > 0) {
                            for (size_t i = 0; i < idx.size(); i++)
                                if (ok[i])
                                    for (const auto &c : ct2.sites[i]) spl.push_back({int(i), c.fx, c.fz});
                            if (!cf.soft(idx, spl, P.soft3_cut, P.soft3_step, P.soft3_rad, softv, 2)) return false;
                            size_t a = 0;
                            const int m = int(P.soft3_min * 65536);
                            std::vector<std::pair<int, int>> v;
                            for (size_t i = 0; i < idx.size(); i++)
                                if (ok[i]) {
                                    auto &S = ct2.sites[i];
                                    v.clear();
                                    for (size_t q = 0; q < S.size(); q++)
                                        if (softv[a + q] >= m) v.push_back({-softv[a + q], int(q)});
                                    a += S.size();
                                    std::sort(v.begin(), v.end());
                                    std::vector<CudaSite> kept(v.size());
                                    softs[i].resize(v.size());
                                    for (size_t q = 0; q < v.size(); q++) {
                                        kept[q] = S[v[q].second];
                                        softs[i][q] = -v[q].first;
                                    }
                                    S.swap(kept);
                                    if (placelog) firsts[i] = softs[i];
                                }
                            spl.clear();
                        }
                    }
                    const bool narrow =
                        P.soft_step == 0 && P.spread_step == 0 && P.peeks.empty() && look > 0 && nsite > look * idx.size();
                    // a first look of 25 points as wide as the full one: the best `look` sites a seed get the full one
                    if (P.soft_step == 0 && P.spread_step == 0 && P.peeks.empty() && (narrow || placelog)) {
                        for (size_t i = 0; i < idx.size(); i++)
                            if (ok[i])
                                for (const auto &c : ct2.sites[i]) spl.push_back({int(i), c.fx, c.fz});
                        if (!cf.share(idx, spl, std::max(1, P.share_step * P.share_half / 2), 2, lookshift, sres)) return false;
                        size_t at = 0;
                        for (size_t i = 0; i < idx.size(); i++)
                            if (ok[i]) {
                                auto &S = ct2.sites[i];
                                int n[26] = {}, least = 25;
                                for (size_t q = 0; q < S.size(); q++) n[std::clamp(int(sres[at + q].count), 0, 25)]++;
                                // (whole levels only: the first `look` at most, one level at least)
                                for (size_t sum = n[25]; least > 1 && sum + n[least - 1] <= look;) sum += n[--least];
                                if (!narrow) least = 0; // (placelog alone: every site stays)
                                std::vector<int> keep, level;
                                // (by the count and the scan's score, as for the floods; the count in cells of the full look)
                                if (narrow && P.order != 0 && S.size() > look) {
                                    const float w = float((2 * P.share_half + 1) * (2 * P.share_half + 1)) / 25;
                                    std::vector<std::pair<float, int>> v(S.size());
                                    for (size_t q = 0; q < S.size(); q++)
                                        v[q] = {-(w * float(sres[at + q].count) + float(P.order) * S[q].score), int(q)};
                                    std::nth_element(v.begin(), v.begin() + look, v.end());
                                    for (size_t q = 0; q < look; q++) keep.push_back(v[q].second);
                                } else
                                    for (size_t q = 0; q < S.size(); q++)
                                        if (const int c = int(sres[at + q].count); c >= least)
                                            (narrow && c == least ? level : keep).push_back(int(q));
                                // (a level of thousands: some of them, whatever order the card gave them in. Not the
                                // best by the fine score: of an ocean, a band between two others, those lie past it)
                                if (const size_t room = 2 * look - std::min(2 * look, keep.size());
                                    narrow && level.size() > room) {
                                    auto rank = [&](int q) { return mix((uint64_t(uint32_t(S[q].x)) << 32) | uint32_t(S[q].z)); };
                                    std::nth_element(level.begin(), level.begin() + room, level.end(),
                                                     [&](int a, int b) { return rank(a) < rank(b); });
                                    level.resize(room);
                                }
                                keep.insert(keep.end(), level.begin(), level.end());
                                if (placelog)
                                    for (const int q : keep) firsts[i].push_back(sres[at + q].count);
                                std::vector<CudaSite> kept;
                                kept.reserve(keep.size());
                                for (const int q : keep) kept.push_back(S[q]);
                                at += S.size();
                                S.swap(kept);
                            }
                        spl.clear();
                    }
                    trace(1, sites_near);
                    // a coarse flood at every site: the largest patches of a world go to the floods, each once
                    if (P.spread_step > 0) {
                        const int st = P.spread_step;
                        auto near = [&](int v) { return int(std::lround(double(v) / st)) * st; };
                        spl.clear();
                        // (one lattice for the whole world: the same patch from another site is the same)
                        for (size_t i = 0; i < idx.size(); i++)
                            if (ok[i])
                                for (const auto &c : ct2.sites[i]) spl.push_back({int(i), near(c.fx), near(c.fz)});
                        if (!cf.spread(idx, spl, st, P.spread_mul, P.spread_least, P.spread_w, spr)) return false;
                        const float least = float(std::max(1., P.spread_min * 1e6 / (16. * st * st)));
                        size_t at = 0;
                        for (size_t i = 0; i < idx.size(); i++)
                            if (ok[i]) {
                                const auto &S = ct2.sites[i];
                                std::vector<std::pair<std::pair<float, float>, int>> o;
                                if (placelog) firsts[i].assign(S.size(), 0);
                                for (size_t q = 0; q < S.size(); q++) {
                                    const auto &r = spr[at + q];
                                    if (placelog) firsts[i][q] = r.first;
                                    if (r.first >= P.spread_least) {
                                        C[S_FINE].out++;
                                        if (float(r.cells) >= least)
                                            o.push_back({{-(float(r.cells) + float(P.order) * S[q].score), -S[q].score}, int(q)});
                                    }
                                }
                                C[S_FINE].in += S.size();
                                std::sort(o.begin(), o.end());
                                std::vector<std::array<int, 3>> kept;
                                for (const auto &e : o) {
                                    if (int(kept.size()) >= P.spread_top) break;
                                    const auto &r = spr[at + e.second];
                                    const auto &p = spl[at + e.second];
                                    const int x = p.x + r.sx, z = p.z + r.sz;
                                    bool seen = false;
                                    for (const auto &k : kept)
                                        if (k[0] == x && k[1] == z) {
                                            seen = true;
                                            break;
                                        }
                                    if (seen) continue;
                                    kept.push_back({x, z, r.cells});
                                    jobs.push_back({idx[i], x, z});
                                    jsite.push_back({int(i), e.second});
                                    if (placelog) jshare.push_back({r.cells, int(kept.size()) - 1});
                                }
                                C[S_SITE].out += kept.size();
                                at += S.size();
                                Ready &r = rd[i];
                                r.flooded = true;
                                if (!S.empty()) {
                                    r.bcoarse = r.bfine = -1e30f;
                                    for (const auto &c : S) {
                                        r.bcoarse = std::max(r.bcoarse, c.score);
                                        r.bfine = std::max(r.bfine, c.fine);
                                    }
                                }
                            }
                    } else {
                        for (size_t i = 0; i < idx.size(); i++)
                            if (ok[i])
                                for (const auto &c : ct2.sites[i]) spl.push_back({int(i), c.fx, c.fz});
                        if (!cf.share(idx, spl, P.share_step, P.share_half, lookshift, sres)) return false;
                        if (bygroup)
                            for (auto &q : sres) q.count = q.group;
                        const int side = 2 * P.share_half + 1, least = std::max(1, int(std::ceil(P.share_min * side * side))),
                                  apart = P.share_half * P.share_step;
                        size_t at = 0;
                        // the soft area around each start takes the first one's place
                        if (P.soft_step > 0 && P.last_step > 0) {
                            std::vector<SharePlace> at2;
                            std::vector<int> v2;
                            std::vector<std::pair<int, int>> who;
                            size_t a = 0;
                            for (size_t i = 0; i < idx.size(); i++)
                                if (ok[i]) {
                                    const auto &S = ct2.sites[i];
                                    for (size_t q = 0; q < S.size(); q++)
                                        if (const auto &r = sres[a + q]; r.count >= least) {
                                            at2.push_back({int(i), S[q].fx + int(r.sx), S[q].fz + int(r.sz)});
                                            who.push_back({int(i), int(q)});
                                        }
                                    a += S.size();
                                }
                            if (!cf.soft(idx, at2, P.last_cut, P.last_step, P.last_n + 256 * P.last_m, v2, 3)) return false;
                            for (size_t k = 0; k < who.size(); k++) {
                                softs[who[k].first][who[k].second] = v2[k];
                                if (placelog) firsts[who[k].first][who[k].second] = v2[k];
                            }
                        }
                        for (size_t i = 0; i < idx.size(); i++)
                            if (ok[i]) {
                                // (order K LEAST: the count and K times the scan's score, places under LEAST left out)
                                const auto &S = ct2.sites[i];
                                std::vector<std::pair<std::pair<float, float>, int>> o;
                                for (size_t q = 0; q < S.size(); q++)
                                    if (sres[at + q].count >= least && sres[at + q].count + P.order * S[q].score >= P.order_min &&
                                        (P.sift_a <= 0 || sres[at + q].count + P.sift_k * S[q].score >= P.sift_least))
                                        o.push_back({{P.soft_step > 0
                                                          ? -(float(softs[i][q]) + float(65536 * P.soft_count / (side * side)) *
                                                                                       float(sres[at + q].count))
                                                          : -float(sres[at + q].count + P.order * S[q].score),
                                                      -S[q].fine},
                                                     int(q)});
                                std::sort(o.begin(), o.end());
                                std::vector<std::pair<int, int>> kept;
                                for (const auto &e : o) {
                                    if (int(kept.size()) >= P.share_top) break;
                                    const auto &q = sres[at + e.second];
                                    const int x = S[e.second].fx + int(q.dx), z = S[e.second].fz + int(q.dz);
                                    bool near = false;
                                    for (const auto &k : kept)
                                        if (std::abs(k.first - x) < apart && std::abs(k.second - z) < apart) {
                                            near = true;
                                            break;
                                        }
                                    if (near) continue;
                                    kept.push_back({x, z});
                                    jobs.push_back(
                                        {idx[i], inner ? S[e.second].fx + q.sx : x, inner ? S[e.second].fz + q.sz : z});
                                    jsite.push_back({int(i), e.second});
                                    if (P.sift_a > 0) jvalue.push_back(float(q.count + P.sift_k * S[e.second].score));
                                    if (placelog) jshare.push_back({q.count, int(kept.size()) - 1});
                                }
                                C[S_SITE].out += kept.size();
                                at += S.size();
                                Ready &r = rd[i];
                                r.flooded = true;
                                if (!S.empty()) {
                                    r.bcoarse = r.bfine = -1e30f;
                                    for (const auto &c : S) {
                                        r.bcoarse = std::max(r.bcoarse, c.score);
                                        r.bfine = std::max(r.bfine, c.fine);
                                    }
                                }
                            }
                    }
                    lap(1);
                    // the first flood on every kept place; many of a world's lie in one patch: of those whose first
                    // floods have the same bounds (to two steps of the lattice, which starts elsewhere for each) two go
                    // on, and one after the next floods
                    trace(2, [&](auto &&f) {
                        for (size_t j = 0; j < jobs.size(); j++) f(jsite[j].first, double(jobs[j].x), double(jobs[j].z));
                    });
                    const std::vector<FloodStep> first(fsteps.begin(), fsteps.begin() + 1),
                        rest(fsteps.begin() + 1, fsteps.end());
                    // a contour flood (then a finer one from up to three of its places), then the exact count: the
                    // floods of one component by its name, one count for them all, from the next start where one lay in
                    // a fragment
                    if (first[0].contour > 1 && (rest.empty() || (rest.size() == 1 && rest[0].contour > 1)) &&
                        dsteps.size() == 1) {
                        if (!cf.run(jobs, first, {}, fres)) return false;
                        lap(2);
                        struct Group {
                            std::vector<int> floods;
                            std::vector<std::pair<int, int>> starts;
                            size_t next = 0;
                            uint64_t exact = 0;
                            int x = 0, z = 0;
                            bool open = true;
                            uint32_t est2 = 0;
                            std::vector<std::pair<int, int>> starts2;
                        };
                        std::vector<Group> gs;
                        std::vector<int> by(jobs.size());
                        const double unit = 16. * first[0].step * first[0].step;
                        for (size_t j = 0; j < by.size(); j++) by[j] = int(j);
                        std::stable_sort(by.begin(), by.end(), [&](int a, int b) {
                            return jsite[a].first != jsite[b].first ? jsite[a].first < jsite[b].first
                                                                    : fres[a].cells[0] > fres[b].cells[0];
                        });
                        size_t world0 = 0;
                        for (size_t k = 0; k < by.size(); k++) {
                            const int j = by[k];
                            if (k == 0 || jsite[j].first != jsite[by[k - 1]].first) world0 = gs.size();
                            C[S_FLOOD].in++;
                            if (fres[j].cells[0] < std::max(1u, first[0].min_cells)) continue;
                            C[S_FLOOD].out++;
                            size_t g = world0;
                            const uint32_t *a = cf.more[j].id;
                            for (; g < gs.size(); g++) {
                                const uint32_t *b = cf.more[gs[g].floods[0]].id;
                                if (a[0] == b[0] || a[1] == b[1] || a[2] == b[2] || a[3] == b[3]) break;
                            }
                            if (g == gs.size()) gs.emplace_back();
                            gs[g].floods.push_back(j);
                        }
                        for (auto &g : gs) {
                            for (size_t i = 0; i < g.floods.size() && i < 3; i++)
                                g.starts.push_back({cf.more[g.floods[i]].x[0], cf.more[g.floods[i]].z[0]});
                            for (int i = 1; i < 5; i++)
                                g.starts.push_back({cf.more[g.floods[0]].x[i], cf.more[g.floods[0]].z[i]});
                            g.x = g.starts[0].first;
                            g.z = g.starts[0].second;
                        }
                        // the finer flood: from the next place of the first one where it stays under its bar
                        const bool finer = !rest.empty();
                        const double unit2 = finer ? 16. * rest[0].step * rest[0].step : unit;
                        std::vector<FloodResult> at2;
                        for (int round = 0; finer && round < 3; round++) {
                            std::vector<FloodJob> pj;
                            std::vector<int> pg;
                            for (size_t g = 0; g < gs.size(); g++)
                                if (gs[g].est2 < rest[0].min_cells && size_t(round) < gs[g].starts.size()) {
                                    const auto &q = gs[g].starts[size_t(round)];
                                    pj.push_back({jobs[gs[g].floods[0]].index, q.first, q.second});
                                    pg.push_back(int(g));
                                }
                            if (pj.empty()) break;
                            if (!cf.run(pj, rest, {}, at2)) return false;
                            for (size_t i = 0; i < pj.size(); i++) {
                                Group &g = gs[pg[i]];
                                const uint32_t c = at2[i].cells[0];
                                C[S_FLOOD + 1].in++;
                                if (c <= g.est2) continue;
                                g.est2 = c;
                                if (c >= rest[0].min_cells) {
                                    C[S_FLOOD + 1].out++;
                                    g.starts2.clear();
                                    for (int k = 0; k < 5; k++) g.starts2.push_back({cf.more[i].x[k], cf.more[i].z[k]});
                                }
                            }
                        }
                        if (finer)
                            for (auto &g : gs) {
                                g.open = g.est2 >= rest[0].min_cells;
                                if (g.open) {
                                    g.starts = g.starts2;
                                    g.x = g.starts[0].first;
                                    g.z = g.starts[0].second;
                                }
                            }
                        // (300 rivers of 6.5M+: 21% lie in a fragment at the first start, 6% at two, 1% at three)
                        for (int round = 0; round < 3; round++) {
                            std::vector<FloodJob> pj;
                            std::vector<int> pg;
                            std::vector<FloodResult> at;
                            djobs.clear();
                            for (size_t g = 0; g < gs.size(); g++)
                                if (gs[g].open) {
                                    if (gs[g].next == gs[g].starts.size()) {
                                        gs[g].open = false;
                                        continue;
                                    }
                                    const auto &q = gs[g].starts[gs[g].next++];
                                    pj.push_back({jobs[gs[g].floods[0]].index, q.first, q.second});
                                    pg.push_back(int(g));
                                }
                            if (pj.empty()) break;
                            if (!cf.run(pj, {}, fprobe, at)) return false;
                            std::vector<int> dg;
                            for (size_t i = 0; i < pj.size(); i++)
                                if (!(at[i].flags & FLOOD_NO_START)) {
                                    djobs.push_back({pj[i].index, at[i].x, at[i].z});
                                    dg.push_back(pg[i]);
                                }
                            if (!cds[tk]->run(djobs, dsteps, {}, dres)) return false;
                            for (size_t i = 0; i < djobs.size(); i++) {
                                Group &g = gs[dg[i]];
                                const FloodResult &f = dres[i];
                                const bool whole = f.steps == 1 && !(f.edge & 1);
                                const uint64_t e = uint64_t(f.cells[0]) * 16;
                                C[S_EXACT].in++;
                                // (it met the window's edge or outgrew the room: the CPU's count)
                                if (!whole) {
                                    g.exact = 0;
                                    g.x = djobs[i].x;
                                    g.z = djobs[i].z;
                                    g.open = false;
                                    continue;
                                }
                                if (e == g.exact || double(e) * 2 >= double(finer ? g.est2 : fres[g.floods[0]].cells[0]) * unit2)
                                    g.open = false;
                                if (e > g.exact) {
                                    g.exact = e;
                                    g.x = djobs[i].x;
                                    g.z = djobs[i].z;
                                }
                            }
                        }
                        std::vector<int> own(jobs.size(), -1);
                        for (size_t g = 0; g < gs.size(); g++)
                            for (size_t i = 0; i < gs[g].floods.size(); i++) own[gs[g].floods[i]] = i ? -2 : int(g);
                        for (size_t j = 0; j < jobs.size(); j++) {
                            const FloodResult &f = fres[j];
                            const CudaSite &c = ct2.sites[jsite[j].first][jsite[j].second];
                            RFlood q{c.score, c.fine, f.x, f.z, 0, 0, {0, 0, uint64_t(double(f.cells[0]) * unit), 0, 0}, 0};
                            if (placelog) {
                                const auto &S = ct2.sites[jsite[j].first];
                                const auto &F = firsts[jsite[j].first];
                                q.first = F[jsite[j].second];
                                q.share = jshare[j].first;
                                q.rank = jshare[j].second;
                                for (size_t k = 0; k < S.size(); k++) q.frank += F[k] > q.first;
                                const auto &V = allscores[jsite[j].first];
                                q.nsites = int(V.size());
                                q.srank = int(V.end() - std::upper_bound(V.begin(), V.end(), c.score));
                            }
                            if (own[j] == -2) q.flags |= 16;
                            else if (own[j] >= 0) {
                                const Group &g = gs[own[j]];
                                q.steps = finer && g.est2 >= rest[0].min_cells ? 2 : 1;
                                q.exact = g.exact;
                                q.x = g.x;
                                q.z = g.z;
                                if (finer) q.est[3] = uint64_t(double(g.est2) * unit2);
                            }
                            rd[jsite[j].first].floods.push_back(q);
                        }
                        djobs.clear();
                        dat.clear();
                        lap(4);
                        return true;
                    }
                    // (a lowpass first flood starts from its place whatever that is; what it leaves in gets a start on
                    // the target after it)
                    const bool blind = first[0].lowpass;
                    static const std::vector<std::pair<int, int>> none;
                    if (!cf.run(jobs, first, blind ? none : fprobe, fres)) return false;
                    lap(2);
                    // the places before it with these bounds: `most` of them already?
                    auto same = [&](const FloodResult &f, int seed, int tol, int most) {
                        int n = 0;
                        for (const auto &o : ids)
                            if (o[0] == seed && std::abs(o[2] - f.minx) <= tol && std::abs(o[3] - f.maxx) <= tol &&
                                std::abs(o[4] - f.minz) <= tol && std::abs(o[5] - f.maxz) <= tol)
                                n++;
                        if (n >= most) return true;
                        ids.push_back({seed, int64_t(f.cells[0]), f.minx, f.maxx, f.minz, f.maxz});
                        return false;
                    };
                    // its floods into the counters and the estimates; true: all passed
                    auto count = [&](RFlood &q, const FloodResult &f, const std::vector<FloodStep> &st, int k0) {
                        q.flags |= f.flags & FLOOD_OVERFLOW;
                        for (int k = 0; k < f.steps && k < int(st.size()); k++) {
                            const int s = st[k].step;
                            C[S_FLOOD + k0 + k].in++;
                            q.est[s >= 64 || st[k].wscale != 1 ? 0
                                  : s >= 32                    ? 1
                                  : s >= 16                    ? 2
                                  : s >= 8                     ? 3
                                                               : 4] = uint64_t(f.cells[k]) * s * s * 16;
                            if (!flood_passes(st.data(), k, f.cells)) return false;
                            C[S_FLOOD + k0 + k].out++;
                            q.steps++;
                        }
                        return f.steps >= int(st.size()) && !(f.flags & FLOOD_OVERFLOW);
                    };
                    std::vector<FloodJob> j2;
                    std::vector<std::pair<int, int>> d2;
                    for (size_t j = 0; j < jobs.size(); j++) {
                        const FloodResult &f = fres[j];
                        if (f.flags & FLOOD_NO_START) continue;
                        const CudaSite &c = ct2.sites[jsite[j].first][jsite[j].second];
                        RFlood q{c.score, c.fine, f.x, f.z, 0, 0, {0, 0, 0, 0, 0}, 0};
                        if (placelog) { // where it stood among its world's sites, by each measure
                            const auto &S = ct2.sites[jsite[j].first];
                            const auto &F = firsts[jsite[j].first];
                            q.first = F[jsite[j].second];
                            q.share = jshare[j].first;
                            q.rank = jshare[j].second;
                            q.nsites = int(S.size());
                            for (size_t k = 0; k < S.size(); k++) {
                                q.frank += F[k] > q.first;
                                q.srank += S[k].score > c.score;
                            }
                            if (!allscores.empty()) {
                                const auto &V = allscores[jsite[j].first];
                                q.nsites = int(V.size());
                                q.srank = int(V.end() - std::upper_bound(V.begin(), V.end(), c.score));
                            }
                        }
                        const bool on =
                            count(q, f, first, 0) &&
                            (jvalue.empty() ||
                             jvalue[j] + P.sift_a * std::log(double(f.cells[0]) * first[0].step * first[0].step * 16e-6 + .5) >=
                                 P.sift_bar);
                        if (on && same(f, jsite[j].first, 2 * first[0].step,
                                       P.floods[0].starts     ? P.floods[0].starts
                                       : first[0].contour > 1 ? 1
                                                              : 2))
                            continue;
                        if (on) {
                            j2.push_back({jobs[j].index, f.x, f.z});
                            d2.push_back({jsite[j].first, int(rd[jsite[j].first].floods.size())});
                        }
                        rd[jsite[j].first].floods.push_back(q);
                    }
                    if (blind && !j2.empty()) {
                        if (!cf.run(j2, {}, fprobe, fres)) return false;
                        size_t n = 0;
                        for (size_t j = 0; j < j2.size(); j++)
                            if (!(fres[j].flags & FLOOD_NO_START)) {
                                j2[j].x = fres[j].x;
                                j2[j].z = fres[j].z;
                                RFlood &q = rd[d2[j].first].floods[d2[j].second];
                                q.x = fres[j].x;
                                q.z = fres[j].z;
                                j2[n] = j2[j];
                                d2[n++] = d2[j];
                            }
                        j2.resize(n);
                        d2.resize(n);
                    }
                    trace(3, [&](auto &&f) {
                        for (size_t j = 0; j < j2.size(); j++) f(d2[j].first, double(j2[j].x), double(j2[j].z));
                    });
                    if (rest.empty()) {
                        djobs = j2;
                        dat = d2;
                    } else {
                        if (!cf.run(j2, rest, {}, fres)) return false;
                        ids.clear();
                        for (size_t j = 0; j < j2.size(); j++) {
                            RFlood &q = rd[d2[j].first].floods[d2[j].second];
                            const FloodResult &f = fres[j];
                            if (!count(q, f, rest, 1)) continue;
                            // (16: another place's patch, neither finished nor logged)
                            if (same(f, d2[j].first, rest[0].step, P.floods[1].starts ? P.floods[1].starts : 1)) {
                                q.flags |= 16;
                                continue;
                            }
                            djobs.push_back(j2[j]);
                            dat.push_back(d2[j]);
                        }
                    }
                    trace(4, [&](auto &&f) {
                        for (size_t j = 0; j < djobs.size(); j++) f(dat[j].first, double(djobs[j].x), double(djobs[j].z));
                    });
                    lap(3);
                    return true; // (djobs: the last floods and the exact count, for `settle`)
                };
                // The last floods and the exact counts of many batches together: a pass lasts as long as its longest
                // patch, and few floods leave most of the card idle meanwhile. A world with such floods open is held
                // until `gather` of them wait (or 4 s have gone by (`hold`), or the search ends); the others go on at
                // once
                std::vector<Ready> held;
                std::vector<FloodJob> hjobs;
                std::vector<std::pair<int, int>> hat;
                auto hsince = std::chrono::steady_clock::now();
                const size_t full = size_t(gather > 0 ? gather : P.hold_many);
                auto settle = [&](bool all) {
                    if (hjobs.empty() || (!all && hjobs.size() < full &&
                                          std::chrono::steady_clock::now() - hsince < std::chrono::duration<double>(P.hold_wait)))
                        return true;
                    const auto t0 = std::chrono::steady_clock::now();
                    if (!cds[tk]->run(hjobs, dsteps, {}, dres)) return false;
                    for (size_t j = 0; j < hjobs.size(); j++) {
                        RFlood &q = held[hat[j].first].floods[hat[j].second];
                        const FloodResult &f = dres[j];
                        const int n = int(dsteps.size()), k0 = int(fsteps.size());
                        q.flags |= f.flags & FLOOD_OVERFLOW;
                        for (int k = 0; k < f.steps && k + 1 < n; k++) {
                            const int st = dsteps[k].step;
                            C[S_FLOOD + k0 + k].in++;
                            q.est[dsteps[k].wscale != 1 ? 0
                                  : st >= 32            ? 1
                                  : st >= 16            ? 2
                                  : st >= 8             ? 3
                                                        : 4] = uint64_t(f.cells[k]) * st * st * 16;
                            if (!flood_passes(dsteps.data(), k, f.cells)) break;
                            C[S_FLOOD + k0 + k].out++;
                            q.steps++;
                        }
                        if (f.steps == n && !(f.edge >> (n - 1) & 1)) {
                            q.exact = uint64_t(f.cells[n - 1]) * 16;
                            C[S_EXACT].in++;
                        }
                    }
                    card_us[4] +=
                        uint64_t(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
                    {
                        std::lock_guard<std::mutex> l(rmu);
                        for (Ready &r : held) rq.push_back(std::move(r));
                    }
                    held.clear();
                    hjobs.clear();
                    hat.clear();
                    return true;
                };
                // a batch's worlds, their first floods done: to the CPU threads, or held
                auto hand = [&](std::vector<Ready> &rd) {
                    std::vector<int> open(rd.size(), -1);
                    if (hjobs.empty()) hsince = std::chrono::steady_clock::now();
                    for (size_t j = 0; j < djobs.size(); j++) {
                        int &o = open[dat[j].first];
                        if (o < 0) {
                            o = int(held.size());
                            held.push_back(std::move(rd[dat[j].first]));
                        }
                        hjobs.push_back(djobs[j]);
                        hat.push_back({o, dat[j].second});
                    }
                    {
                        std::lock_guard<std::mutex> l(rmu);
                        for (size_t i = 0; i < rd.size(); i++)
                            if (open[i] < 0) rq.push_back(std::move(rd[i]));
                    }
                    djobs.clear();
                    dat.clear();
                    return settle(false);
                };
                int waited = 0;
                while (!stop_) {
                    if (!tab_on.load(std::memory_order_relaxed)) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(2));
                        continue;
                    }
                    size_t rs;
                    {
                        std::lock_guard<std::mutex> l(rmu);
                        rs = rq.size();
                    }
                    // (a scanned seed is ~100 KB of places, a tabled one ~20 MB of tables)
                    if (rs >= (gscan ? 1024 : 48 * cts.size())) {
                        nap(1, full_us);
                        continue;
                    }
                    // (a broken card answers nothing or nonsense: better no run than an empty one)
                    if (CudaTables::failed()) {
                        fprintf(stderr, "CARD FAILED: %s: stopping\n", CudaTables::error());
                        card_failed = true;
                        stop_ = 1;
                        break;
                    }
                    // (the lean scan takes 128 worlds a launch, the views' some 16 to 32: few at a time would cost as much)
                    if (const size_t many = P.lean1 > 0                             ? 128
                                            : (P.views.empty() && P.pviews.empty()) ? (P.take > 16 ? size_t(P.take) : 0)
                                                                                    : VIEW_WORLDS / 2;
                        many && feeding) {
                        size_t n;
                        {
                            std::lock_guard<std::mutex> l(qmu);
                            n = gq.size();
                        }
                        if (n && n < many && waited < (P.lean1 > 0 || P.take > 16 ? 500 : 40)) {
                            waited++;
                            nap(1, empty_us);
                            continue;
                        }
                        waited = 0;
                    }
                    take.clear();
                    {
                        std::lock_guard<std::mutex> l(qmu);
                        while (!gq.empty() && take.size() < (P.lean1 > 0                             ? 128
                                                             : (P.views.empty() && P.pviews.empty()) ? size_t(P.take)
                                                                                                     : VIEW_WORLDS)) {
                            take.push_back(gq.front());
                            gq.pop_front();
                        }
                    }
                    if (take.empty()) {
                        if (!feeding) break;
                        if (!settle(false)) {
                            card_failed = true;
                            stop_ = 1;
                            break;
                        }
                        nap(1, empty_us);
                        continue;
                    }
                    // the band scan: places only; a seed with too many candidates goes back to the CPU
                    if (!P.bands.empty()) {
                        const auto scan0 = std::chrono::steady_clock::now();
                        ct2.sorted = P.soft_step <= 0; // (the soft order ranks them anew)
                        ct2.band_batch(take, cands, ok);
                        card_us[0] +=
                            uint64_t(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - scan0).count());
                        std::vector<Ready> rd(take.size());
                        if (!cfs.empty() && !flood_sites(take, rd)) {
                            fprintf(stderr, "CARD FAILED in the floods (%s; %.2f GB free): stopping\n", CudaTables::error(),
                                    double(CudaTables::free_memory()) / (1 << 30));
                            card_failed = true;
                            stop_ = 1;
                            break;
                        }
                        for (size_t i = 0; i < take.size(); i++) {
                            Ready &r = rd[i];
                            r.index = take[i];
                            (ok[i] ? card_done : card_back)++;
                            if (r.flooded) {
                                r.scanned = r.fined = true;
                                if (!am.empty()) r.amax = am[i];
                            } else if (ok[i] && gfine) {
                                r.scanned = r.fined = true;
                                r.sites.resize(ct2.sites[i].size());
                                std::memcpy(r.sites.data(), ct2.sites[i].data(), r.sites.size() * sizeof(RSite));
                            } else if (ok[i]) {
                                r.scanned = true;
                                r.cand.resize(cands[i].size());
                                std::memcpy(r.cand.data(), cands[i].data(), cands[i].size() * sizeof(RCand));
                            }
                        }
                        if (!hand(rd)) {
                            fprintf(stderr, "CARD FAILED in the last floods (%s; %.2f GB free): stopping\n", CudaTables::error(),
                                    double(CudaTables::free_memory()) / (1 << 30));
                            card_failed = true;
                            stop_ = 1;
                            break;
                        }
                        continue;
                    }
                    if (gscan) {
                        const auto scan0 = std::chrono::steady_clock::now();
                        if (!cis.empty()) {
                            cis[tk]->run(take, ct2.sites);
                            am.assign(take.size(), 0.f);
                            ok.assign(take.size(), 1);
                        } else if (quick) {
                            ct2.quick_batch(take, am);
                            ok.assign(take.size(), 1);
                        } else ct2.scan_batch(take, cands, am, ok, A, B);
                        card_us[0] +=
                            uint64_t(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - scan0).count());
                        std::vector<Ready> rd(take.size());
                        if (!cfs.empty() && !flood_sites(take, rd)) {
                            fprintf(stderr, "CARD FAILED in the floods (%s; %.2f GB free): stopping\n", CudaTables::error(),
                                    double(CudaTables::free_memory()) / (1 << 30));
                            card_failed = true;
                            stop_ = 1;
                            break;
                        }
                        for (size_t i = 0; i < take.size(); i++) {
                            Ready &r = rd[i];
                            r.index = take[i];
                            (ok[i] ? card_done : card_back)++;
                            if (r.flooded) {
                                r.scanned = r.fined = true;
                                if (!am.empty()) r.amax = am[i];
                            } else if (ok[i] && gfine) {
                                r.scanned = r.fined = true;
                                r.amax = am[i];
                                r.sites.resize(ct2.sites[i].size());
                                std::memcpy(r.sites.data(), ct2.sites[i].data(), r.sites.size() * sizeof(RSite));
                            } else if (ok[i]) {
                                r.scanned = true;
                                r.amax = am[i];
                                r.cand.resize(cands[i].size());
                                std::memcpy(r.cand.data(), cands[i].data(), cands[i].size() * sizeof(RCand));
                            } else {
                                r.A = std::move(A[i]);
                                r.B = std::move(B[i]);
                            }
                        }
                        if (!hand(rd)) {
                            fprintf(stderr, "CARD FAILED in the last floods (%s; %.2f GB free): stopping\n", CudaTables::error(),
                                    double(CudaTables::free_memory()) / (1 << 30));
                            card_failed = true;
                            stop_ = 1;
                            break;
                        }
                        continue;
                    }
                    ct2.tables_batch(take, A, B);
                    std::lock_guard<std::mutex> l(rmu);
                    for (size_t i = 0; i < take.size(); i++) {
                        Ready r;
                        r.index = take[i];
                        r.A = std::move(A[i]);
                        r.B = std::move(B[i]);
                        rq.push_back(std::move(r));
                    }
                }
                if (!card_failed && !settle(true)) card_failed = true;
                tabling--;
            });
        }
#endif
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; t++) pool.emplace_back(worker, t);
    std::atomic<bool> done{false};
    std::thread reporter([&] {
        auto last = t0;
#ifdef OCTAVIAN_CUDA
        CardBusy cb0;
#endif
        // gtables=2: the tablers on or off, whichever makes more worlds a second: after 10 s, 4 phases of 10 s (on, off,
        // on, off), each measured from 3 s in (the off ones once the card's ready seeds are used up), then the faster stays
        int phase = gtables == 2 && tabling > 0 ? 0 : -1;
        double ph_t = 10, m_t = -1, rate[2] = {0, 0};
        uint64_t m_w = 0;
        while (!done) {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            if (phase >= 0) {
                const double now = std::chrono::duration<double>(Clock::now() - t0).count();
                if (now >= ph_t) {
                    size_t rs;
                    {
                        std::lock_guard<std::mutex> l(rmu);
                        rs = rq.size();
                    }
                    if (m_t < 0 && now - ph_t >= 3 && (phase % 2 == 0 || rs == 0)) {
                        m_t = now;
                        m_w = worlds.load();
                    }
                    if (m_t >= 0 && now - m_t >= 7) {
                        rate[phase % 2 == 0] += double(worlds.load() - m_w) / (now - m_t);
                        ph_t = now;
                        m_t = -1;
                        phase++;
                        if (phase == 4) {
                            tab_on = rate[1] >= rate[0];
                            phase = -1;
                            fprintf(stderr, "gtables=2: tables (and scan) on the card %.2f worlds/s, on the CPU %.2f: %s\n",
                                    rate[1] / 2, rate[0] / 2, tab_on ? "on the card" : "on the CPU");
                        } else tab_on = phase % 2 == 0;
                    }
                }
            }
            if (std::chrono::duration<double>(Clock::now() - last).count() < 60) continue;
            last = Clock::now();
            const double sec = std::chrono::duration<double>(last - t0).count(), seeds = double(C[S_GATE].in.load());
            double b;
            {
                std::lock_guard<std::mutex> l(mu);
                b = best;
                fflush(wout);
            }
            log.tick(sec, seeds, next.load(), stages(), b);
            fprintf(stderr, "%.0f s: %.3e seeds, %llu worlds (%.2f/s), best %.0f; next index %llu\n", sec, seeds,
                    (unsigned long long)worlds.load(), worlds.load() / sec, b, (unsigned long long)next.load());
#ifdef OCTAVIAN_CUDA
            if (!cts.empty()) {
                const CardBusy cb = card_busy();
                fprintf(stderr, "  the last minute: %s\n", card_line(cb, cb0).c_str());
                cb0 = cb;
            }
#endif
            for (int t = 0; t < threads; t++) {
                const int64_t since = busy[t].since.load();
                if (since && now_ms() - since > 60000)
                    fprintf(stderr, "  thread %d: index %llu for %.0f s (last stage done: %s)\n", t,
                            (unsigned long long)busy[t].index.load(), (now_ms() - since) / 1e3,
                            busy[t].stage.load() < 0 ? "none" : stage_names[busy[t].stage.load()].c_str());
            }
        }
    });
    for (auto &t : pool) t.join();
    const bool feeder_ran = feeder.joinable();
    (void)feeder_ran;
    if (feeder_ran) feeder.join();
#ifdef OCTAVIAN_CUDA
    for (auto &t : tablers) t.join();
    // (what a stopped search has flooded already)
    {
        Work w = make_work();
        w.tid = 0;
        while (!rq.empty() && rq.front().flooded) {
            card_taken++;
            finish(w, rq.front());
            rq.pop_front();
        }
    }
#endif
    done = true;
    reporter.join();
    const double sec = std::chrono::duration<double>(Clock::now() - t0).count(), seeds = double(C[S_GATE].in.load());
    const uint64_t resume = std::min<uint64_t>(next.load(), count ? start + count : UINT64_MAX);
    log.tick(sec, seeds, resume, stages(), best);
    fclose(wout);
    for (const auto &stg : stages())
        fprintf(stderr, "  %-22s in %.4g out %.4g time %.1f%%\n", stg.name.c_str(), stg.in, stg.out, 100 * stg.share);
#ifdef OCTAVIAN_CUDA
    if (card_done + card_back) {
        size_t rs;
        {
            std::lock_guard<std::mutex> l(rmu);
            rs = rq.size();
        }
        if (softworlds) {
            fprintf(
                stderr,
                "  soft check: %.0f places a world; of the whole pass's best 8 and 32 the first pass keeps, at KEEP 250, 500, .. 8000:",
                double(softsites) / double(softworlds));
            for (int j = 0; j < 2; j++) {
                for (int b = 0; b < 6; b++)
                    fprintf(stderr, " %.3f", double(softin[j][b]) / double(std::max<uint64_t>(1, softn[j])));
                fprintf(stderr, j ? "\n" : " |");
            }
        }
        fprintf(stderr,
                "  the card scanned %llu seeds, gave %llu back to the CPU; the CPU threads took %llu of them; %zu left waiting\n",
                (unsigned long long)card_done.load(), (unsigned long long)card_back.load(), (unsigned long long)card_taken.load(),
                rs);
    }
    for (const auto &c : cis)
        if (c->lean) {
            fprintf(stderr, "%s\n", c->lean->stats().c_str());
            break;
        }
    double all = 0;
    for (const auto &u : card_us) all += double(u.load());
    if (card_us[1])
        fprintf(
            stderr,
            "  the tablers' time: tables and scan %.0f%%, looks at the sites %.0f%%, first floods %.0f%%, next %.0f%%, last and exact %.0f%%; waiting for the gate %.0f%%\n",
            100 * card_us[0] / all, 100 * card_us[1] / all, 100 * card_us[2] / all, 100 * card_us[3] / all,
            100 * card_us[4] / all, std::max(0., 100 - all / 1e4 / std::max(1e-9, sec * double(cts.size()))));
#endif
    std::string card;
#ifdef OCTAVIAN_CUDA
    // the waits tell what a card short of work waits for: tablers at a full queue: the CPU threads; tablers without
    // seeds: the gate and the screen; idle CPU threads: the card
    if (feeder_ran) {
        const CardBusy cb = card_busy(true);
        const double nt = double(std::max<size_t>(1, cts.size()));
        fprintf(
            stderr,
            "  %s; tablers waiting at a full queue %.0f%%, without seeds %.0f%%; feeder at a full queue %.0f%%; CPU threads without work %.0f%%\n",
            card_line(cb, {}, sec).c_str(), 100 * full_us.load() / 1e6 / sec / nt, 100 * empty_us.load() / 1e6 / sec / nt,
            100 * feed_us.load() / 1e6 / sec, 100 * idle_us.load() / 1e6 / sec / threads);
        // the screens at what they cost on a card with nothing else to do; what is over is the scan's, the looks' and the floods'
        if (alone[0] > 0) {
            const double in = double(C[S_SEQ].in.load()), on = double(C[S_OCT].in.load()), tg = seeds * alone[0],
                         ts = in * alone[1], to = on * alone[2], rest = cb.busy - tg - ts - to;
            fprintf(
                stderr,
                "  by their prices alone: gate %.1f ps a seed = %.0f%% of the card, sequences %.2f ns a gated world = %.0f%%, exact octaves or joint worth %.2f us a world = %.0f%%; left for the scan and all behind it %.0f%% = %.3f ms a world\n",
                1e12 * alone[0], 100 * tg / cb.busy, 1e9 * alone[1], 100 * ts / cb.busy, 1e6 * alone[2], 100 * to / cb.busy,
                100 * rest / cb.busy, 1e3 * rest / std::max<double>(1, double(worlds.load())));
        }
        char t[40];
        snprintf(t, sizeof t, "; card busy %.1f%%", 100 * cb.busy / sec);
        card = t;
    }
#endif
#ifdef OCT_SYNTH
    if (trace_r > 0)
        fprintf(
            stderr,
            "trace: worlds with a place within %.0f quarts of the origin: scan %ld, first look %ld, full look %ld, first flood %ld, next floods %ld\n",
            trace_r, TRACE[0].load(), TRACE[1].load(), TRACE[2].load(), TRACE[3].load(), TRACE[4].load());
#endif
    if (card_failed) fprintf(stderr, "STOPPED EARLY: what follows is not a full run\n");
    fprintf(stderr, "done: %.4g seeds in %.1f s, %llu worlds (%.2f/s), best %.0f; next index %llu%s\n", seeds, sec,
            (unsigned long long)worlds.load(), worlds.load() / sec, best, (unsigned long long)resume, card.c_str());
    return card_failed ? 3 : 0;
}
