// tools/bench/floodbench.cpp: how long the card's floods take, stage by stage, on a profile's own seeds: the lowpass
// first flood, the start's test with the shallow floods, the finer floods with the exact count. Built against any
// version of core/gpu/cudaflood.h, so two builds can be compared on one card: the answers' hash must be the same, the
// times are the comparison.
// usage: floodbench PROFILE [FIRST=7000000000] [BLOCKS=64 of 2^24 indices] [REPEATS=3] [DEEPEST=1024 jobs of the last
// stage] [TILES PATIENCE MOST LARGE: CudaFlood's]
#include "gpugate.hpp"
#include "gpu/cudacuts.h"
#include "gpu/originspec.hpp"
#include "gpu/floodrule.hpp"
#include "flood.hpp"
#include <algorithm>
#include <chrono>
using namespace octavian;
using Clock = std::chrono::steady_clock;
static double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
static uint64_t hash_of(const std::vector<FloodResult> &v) {
    uint64_t h = 1469598103934665603ULL;
    auto add = [&](uint64_t x) { h = (h ^ x) * 1099511628211ULL; };
    for (const auto &r : v) {
        add(r.flags);
        add(r.steps);
        add(r.edge);
        for (int k = 0; k < r.steps; k++) add(r.cells[k]);
        if (!(r.flags & FLOOD_NO_START)) {
            add(r.x);
            add(r.z);
        }
        if (r.steps) {
            add(r.minx);
            add(r.maxx);
            add(r.minz);
            add(r.maxz);
        }
    }
    return h;
}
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
int main(int argc, char **argv) {
    if (argc < 2) return 2;
    const Profile P = Profile::load(argv[1]);
    const uint64_t first = argc > 2 ? std::stoull(argv[2]) : 7000000000ULL;
    const int blocks = argc > 3 ? atoi(argv[3]) : 64, reps = argc > 4 ? atoi(argv[4]) : 3;
    const size_t deepest = argc > 5 ? atol(argv[5]) : 1024;
    const int tiles = argc > 6 ? atoi(argv[6]) : -1, patience = argc > 7 ? atoi(argv[7]) : -1,
              most = argc > 8 ? atoi(argv[8]) : -1, large = argc > 9 ? atoi(argv[9]) : -1;
    const int sch = P.scheme == Scheme::AP ? 0 : P.scheme == Scheme::SPLITMIX ? 1 : 2;
    const Target T(P.biome, P.y);
    FloodRule R;
    std::vector<uint8_t> table;
    if (!flood_rule(T, P.world, false, R, table)) return 1;
    GpuGate gg;
    gg.init(std::string(argv[0]).substr(0, std::string(argv[0]).rfind('/') + 1) + "gate.spv", 1u << 23);
    gg.set(P.gate, P.scheme);
    const CudaOriginSpec os = origin_spec(P, T, RULE_FIRST);
    CudaCuts cc;
    cc.init(1u << 22);
    cc.set(cut_specs(P), sch, &os, &R, &table);
    std::vector<uint64_t> got, all;
    auto t0 = Clock::now();
    size_t gated = 0;
    for (int b = 0; b < blocks; b++) {
        got.clear();
        gate_all(gg, first + (uint64_t(b) << 24), 4096, 64, got);
        std::sort(got.begin(), got.end());
        gated += got.size();
        cc.run(got);
        all.insert(all.end(), got.begin(), got.end());
    }
    std::sort(all.begin(), all.end());
    if (all.size() > 400000) all.resize(400000);
    printf("%s on %s: %zu gated, %zu past the origin's test, %.2f s\n", P.key.c_str(), gg.name.c_str(), gated, all.size(),
           since(t0));
    std::vector<FloodJob> jobs;
    for (const uint64_t k : all) jobs.push_back({k, 0, 0});
    std::vector<FloodStep> low, shallow, deep;
    int half = 1;
    for (const auto &f : P.floods) {
        const FloodStep s = flood_step(f, P.window, P.world);
        if (s.lowpass && low.empty() && shallow.empty()) low.push_back(s);
        else if (f.step >= 8 || shallow.empty()) shallow.push_back(s);
        else deep.push_back(s);
        half = std::max(half, f.step >= 8 || deep.empty() ? s.half : 1);
    }
    {
        FloodSpec one;
        one.step = 1;
        one.next = 0;
        deep.push_back(flood_step(one, P.window, P.world));
    }
    CudaFlood a, d;
    if (!a.init(R, table, sch, 4096, half) || !d.init(R, table, sch, 512, P.window, size_t(3) << 29, 1u << 17)) {
        printf("no room on the card\n");
        return 1;
    }
    const std::vector<std::pair<int, int>> origin{{0, 0}};
    auto stage = [&](const char *name, auto &c, std::vector<FloodJob> js, const std::vector<FloodStep> &steps,
                     const std::vector<std::pair<int, int>> &probe) {
        std::vector<FloodResult> r;
        std::vector<double> ts;
        if constexpr (requires { c.tiles; }) {
            if (tiles >= 0) c.tiles = tiles;
            if (patience >= 0) c.patience = patience;
            if (most > 0) c.most = most;
            if (large >= 0) c.large = large;
        }
        for (int k = 0; k < reps; k++) {
            const auto t = Clock::now();
            if (!c.run(js, steps, probe, r)) {
                printf("CARD FAILED\n");
                exit(3);
            }
            ts.push_back(since(t));
        }
        std::sort(ts.begin(), ts.end());
        double cells[6] = {}, most = 0;
        long starts = 0;
        std::vector<FloodJob> on;
        for (size_t i = 0; i < js.size(); i++) {
            starts += !(r[i].flags & FLOOD_NO_START);
            for (int k = 0; k < r[i].steps; k++) {
                cells[k] += r[i].cells[k];
                most = std::max(most, double(r[i].cells[k]));
            }
            if (!(r[i].flags & (FLOOD_NO_START | FLOOD_OVERFLOW)) &&
                (steps.empty() || (r[i].steps == int(steps.size()) && r[i].cells[steps.size() - 1] >= steps.back().min_cells)))
                on.push_back(js[i]);
        }
        printf("  %-16s %7zu jobs %7ld starts %7zu on; %9.2f ms (%.2f-%.2f), %.4g jobs/s; cells", name, js.size(), starts,
               on.size(), 1e3 * ts[reps / 2], 1e3 * ts[0], 1e3 * ts.back(), js.size() / ts[reps / 2]);
        double sum = 0;
        for (size_t k = 0; k < steps.size(); k++) {
            printf(" %d:%.4g", steps[k].step, cells[k]);
            sum += cells[k];
        }
        printf(" (most %.3g), %.4g cells/ms; hash %016llx\n", most, sum / (1e3 * ts[reps / 2]), (unsigned long long)hash_of(r));
        fflush(stdout);
        return on;
    };
    if (jobs.empty()) return 0;
    std::vector<FloodJob> on = jobs;
    const std::vector<int> widths{96, 128, 192, 256, 384};
    if (P.count.step) { // the count before the floods, by the threads of a block
        const auto points = P.count.points();
        const CountStep cs = count_step(P.count, P.world);
        std::vector<int> n, n0;
        CudaFlood c;
        if (!c.init(R, table, sch, 16384, 1, size_t(1) << 20, 1024)) return 1;
        for (const int w : widths) {
            c.low_threads = w;
            double best = 1e9;
            for (int k = 0; k < reps; k++) {
                const auto t = Clock::now();
                if (!c.count(on, cs, points, n)) return 1;
                best = std::min(best, since(t));
            }
            if (n0.empty()) n0 = n;
            long in = 0;
            for (int v : n) in += v >= 0;
            printf("  count, %3d threads: %zu jobs, %ld on, %.2f ms, %.3f us a job%s\n", w, on.size(), in, 1e3 * best,
                   1e6 * best / double(on.size()), n == n0 ? "" : "  ANSWERS DIFFER");
        }
        std::vector<FloodJob> kept;
        for (size_t i = 0; i < on.size(); i++)
            if (n[i] >= 0) kept.push_back(on[i]);
        on.swap(kept);
        if (on.empty()) return 0;
    }
    if (!low.empty()) {
        const auto all_ = on;
        for (const int w : widths) {
            a.low_threads = w;
            printf("  %3d threads", w);
            on = stage("lowpass", a, all_, low, {});
        }
        a.low_threads = 128;
    }
    if (on.empty()) return 0;
    stage("start only", a, on, {}, origin);
    on = stage("shallow", a, on, shallow, origin);
    if (on.empty()) return 0;
    if (on.size() > deepest) on.resize(deepest);
    if (deep.size() > 1) stage("fine", d, on, std::vector<FloodStep>(deep.begin(), deep.end() - 1), {});
    stage("fine and exact", d, on, deep, {});
    {
        auto small = on;
        if (small.size() > 16) small.resize(16);
        stage("16 of them", d, small, deep, {});
    }
    return 0;
}
