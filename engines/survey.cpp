// engines/survey.cpp: every biome at (0, 0) in one pass: calibration data (docs/EVALUATION.md, "Calibration"), and
// the every-biome (0, 0) hunter (candidates against each biome's record).
//
// Per seed index (the scheme's seeds; no gate):
//   - the biome MC-Measure would measure at (0, 0): the block (0, 256, 0) through the block-level zoom, and for each cave
//     biome its own height (dripstone and sulfur 0, lush and ice -16, deep dark -64) when the block there is that cave biome
//   - its patch: an 8-connected lattice-64 estimate, refined at 32, 16, 8 and 4 while the estimate is at least a
//     share of that biome's record (records file), the exact count from REFINE_EXACT of the record
//   - the y-phases of the low octaves of every climate noise (both stacks) and their part of the noise at (0, 0, 0)
// A row is written when the patch reaches KEEP of the record, and for one seed in BASE regardless (weight BASE):
// the tail and the bulk of every biome's distribution together.
//
// usage: survey sb|lb START COUNT OUT_DIR THREADS RECORDS [key=value ...]
//   RECORDS: lines "biome_key blocks2 [y]": the size to compare with, and the height a cave biome is measured at
//   (records/sb_origin.txt, records/lb_origin.txt). A biome without a line is left out: the table has none for ice
//   caves, so to count them add a line to a copy (ice_caves BLOCKS2 -16)
//   keys: scheme=splitmix, keep=0.15, base=200, refine64=0.15, refine32=0.3, refine16=0.5, refine8=0.7, exact=0.85,
//   cand=1.0 (exact counts from that share of the record go to candidates.txt and stderr), only=biome,biome (the others
//   are not flooded). Run as the every-biome (0, 0) hunter: the noise is made once per seed and only the biome
//   MC-Measure would measure there is flooded, against its own record.
// Writes OUT_DIR/survey.csv (index,seed,biome,y,weight,s64,s32,s16,s8,s4,exact, then for each layer CHANNEL_OCT:
// phase A, phase B, part) and OUT_DIR/progress.jsonl, run.json.
#include "measure.hpp"
#include "runlog.hpp"
#include "gate.hpp"
#include "stop.hpp"
#include <atomic>
#include <csignal>
#include <fstream>
#include <map>
#include <sstream>
#include <thread>

using namespace octavian;
using Clock = std::chrono::steady_clock;
static volatile sig_atomic_t stop_ = 0;

struct Layer {
    Channel channel;
    int octave;
};

int main(int argc, char **argv) {
    if (argc < 7) {
        fprintf(stderr, "usage: survey sb|lb START COUNT OUT_DIR THREADS RECORDS [key=value ...]\n");
        return 2;
    }
    const World world = std::string(argv[1]) == "lb" ? LB : SB;
    const uint64_t start = std::stoull(argv[2]), count = std::stoull(argv[3]);
    const std::string dir = argv[4];
    const int threads = std::stoi(argv[5]);
    Scheme scheme = Scheme::SPLITMIX;
    double keep = 0.15, refine[5] = {0.15, 0.3, 0.5, 0.7, 0.85}, cand = 1.0;
    uint64_t base = 200;
    std::string only;
    for (int i = 7; i < argc; i++) {
        const std::string kv = argv[i];
        const auto e = kv.find('=');
        const std::string k = kv.substr(0, e), v = kv.substr(e + 1);
        if (k == "scheme") scheme = scheme_of(v);
        else if (k == "keep") keep = std::stod(v);
        else if (k == "base") base = std::stoull(v);
        else if (k == "refine64") refine[0] = std::stod(v);
        else if (k == "refine32") refine[1] = std::stod(v);
        else if (k == "refine16") refine[2] = std::stod(v);
        else if (k == "refine8") refine[3] = std::stod(v);
        else if (k == "exact") refine[4] = std::stod(v);
        else if (k == "cand") cand = std::stod(v);
        else if (k == "only") only = v;
        else {
            fprintf(stderr, "unknown key %s\n", k.c_str());
            return 2;
        }
    }
    std::map<int, double> record; // biome -> blocks2
    std::map<int, int> rec_y;     // biome -> the record's height
    {
        std::ifstream f(argv[6]);
        std::string line;
        while (std::getline(f, line)) {
            std::istringstream in(line);
            std::string key;
            double b;
            int yy = 256;
            if (!(in >> key >> b)) continue;
            in >> yy;
            const int id = biome_id(key);
            if (id >= 0) {
                record[id] = b;
                rec_y[id] = yy;
            }
        }
    }
    if (record.empty()) {
        fprintf(stderr, "no records read from %s\n", argv[6]);
        return 2;
    }
    if (!only.empty()) { // only=a,b,c: the other biomes are not flooded
        std::map<int, double> kept;
        std::stringstream ss(only);
        std::string b;
        while (std::getline(ss, b, ',')) {
            const int id = biome_id(b);
            if (record.count(id)) kept[id] = record[id];
        }
        record.swap(kept);
    }

    // the layers: the two lowest octaves of temperature and humidity, the three lowest of the others (not shift)
    std::vector<Layer> layers;
    for (Channel c : {Temperature, Humidity, Continentalness, Erosion, Weirdness}) {
        const OctavePlan plan(CONFIGS[world][c]);
        const int k = (c == Temperature || c == Humidity) ? 2 : 3;
        for (int j = 0; j < std::min(k, plan.n); j++) layers.push_back({c, plan.number[j]});
    }
    const int caves[5] = {biome_id("dripstone_caves"), biome_id("sulfur_caves"), biome_id("lush_caves"), biome_id("deep_dark"),
                          biome_id("ice_caves")};
    int cave_y[5] = {0, 0, -16, -64, -16}; // the records' heights when they give one
    for (int i = 0; i < 5; i++)
        if (caves[i] >= 0 && rec_y.count(caves[i]) && rec_y[caves[i]] != 256) cave_y[i] = rec_y[caves[i]];
    std::map<int, Target> targets; // made once per (biome, y)
    std::mutex tmu;
    auto target_of = [&](int biome, int y) -> const Target & {
        std::lock_guard<std::mutex> l(tmu);
        const int key = biome * 1000 + (y + 500);
        auto it = targets.find(key);
        if (it == targets.end()) it = targets.emplace(key, Target(biome, y)).first;
        return it->second;
    };
    for (int b = 0; b < 256; b++)
        if (record.count(b)) {
            target_of(b, 256);
            for (int i = 0; i < 5; i++)
                if (caves[i] == b) target_of(b, cave_y[i]);
        }

    for (size_t i = 1; i <= dir.size(); i++)
        if (i == dir.size() || dir[i] == '/') mkdir(dir.substr(0, i).c_str(), 0755);
    FILE *out = fopen((dir + "/survey.csv").c_str(), "a");
    if (!out) {
        fprintf(stderr, "cannot write to %s\n", dir.c_str());
        return 2;
    }
    fprintf(out, "index,seed,biome,y,weight,s64,s32,s16,s8,s4,exact");
    for (const auto &l : layers)
        fprintf(out, ",%c%d_pa,%c%d_pb,%c%d_v", CHANNEL_NAMES[l.channel][0], l.octave, CHANNEL_NAMES[l.channel][0], l.octave,
                CHANNEL_NAMES[l.channel][0], l.octave);
    fprintf(out, "\n");
    FILE *prog = fopen((dir + "/progress.jsonl").c_str(), "a"), *cands = fopen((dir + "/candidates.txt").c_str(), "a");
    {
        FILE *f = fopen((dir + "/run.json").c_str(), "w");
        std::string args;
        for (int i = 1; i < argc; i++) args += (i > 1 ? " " : "") + std::string(argv[i]);
        fprintf(
            f,
            "{\"engine\": \"survey\", \"version\": \"0.1\", \"world\": \"%s\", \"first\": %llu, \"threads\": %d, \"scheme\": \"%s\", \"keep\": %g, \"base\": %llu, \"args\": %s, \"started\": \"%s\"}\n",
            world == LB ? "lb" : "sb", (unsigned long long)start, threads, scheme_name(scheme), keep, (unsigned long long)base,
            RunLog::str(args).c_str(), now_iso().c_str());
        fclose(f);
    }
    catch_stop(stop_);
    constexpr uint64_t CHUNK = 1 << 12;
    std::atomic<uint64_t> next(start), done_seeds(0), rows(0), floods(0);
    std::mutex mu;
    const auto t0 = Clock::now();

    auto worker = [&] {
        Sampler s;
        std::vector<uint8_t> st;
        std::vector<int> stack;
        std::string line;
        while (!stop_) {
            const uint64_t k0 = next.fetch_add(CHUNK);
            if (count && k0 >= start + count) break;
            const uint64_t n = count ? std::min<uint64_t>(CHUNK, start + count - k0) : CHUNK;
            for (uint64_t index = k0; index < k0 + n; index++) {
                const uint64_t seed = seed_of(scheme, index);
                s.reset(seed, world);
                s.build_all();
                const uint64_t sha = voronoi_sha(seed);
                // the patches to measure: the surface biome at (0, 256, 0), and a cave biome at its height
                struct Job {
                    int biome, y;
                } jobs[6];
                int nj = 0;
                jobs[nj++] = {block_biome(s, sha, 0, 256, 0), 256};
                for (int i = 0; i < 5; i++)
                    if (caves[i] >= 0 && record.count(caves[i]) && block_biome(s, sha, 0, cave_y[i], 0) == caves[i])
                        jobs[nj++] = {caves[i], cave_y[i]};
                const bool base_row = mix(seed ^ 0x5bd1e995ULL) % base == 0;
                bool any = false;
                uint64_t sz[6][6] = {};
                for (int jb = 0; jb < nj; jb++) {
                    const auto rec = record.find(jobs[jb].biome);
                    if (rec == record.end()) continue;
                    const Target &T = target_of(jobs[jb].biome, jobs[jb].y);
                    // MC-Measure's start: the origin cell, or the first cell of the biome on rings around it
                    const int qy = jobs[jb].y >> 2;
                    int sx = 0, sz0 = 0;
                    bool found = cell_biome(s, 0, qy, 0) == jobs[jb].biome;
                    for (int r = 1; r <= 24 && !found; r++)
                        for (int dx = -r; dx <= r && !found; dx++)
                            for (int dz = -r; dz <= r && !found; dz++) {
                                if (std::abs(dx) != r && std::abs(dz) != r) continue;
                                if (cell_biome(s, dx, qy, dz) == jobs[jb].biome) {
                                    sx = dx;
                                    sz0 = dz;
                                    found = true;
                                }
                            }
                    if (!found) continue;
                    auto pred = [&](int x, int z) { return T.state(s, x, z); };
                    static constexpr int steps[5] = {64, 32, 16, 8, 4};
                    uint64_t *v = sz[jb];
                    for (int lv = 0; lv < 5; lv++) {
                        const int stp = steps[lv];
                        v[lv] = lattice_flood(pred, sx, sz0, stp, std::max(1, 8000 / stp), st, stack, lv < 2).cells *
                                uint64_t(stp) * stp * 16;
                        floods++;
                        if (double(v[lv]) < refine[lv] * rec->second) break;
                        if (lv == 4) {
                            v[5] = exact_flood(pred, sx, sz0).cells * 16;
                            // a candidate for the record: MC-Measure SEED 0 0 [LB] [Y]
                            if (double(v[5]) >= cand * rec->second) {
                                std::lock_guard<std::mutex> lk(mu);
                                fprintf(cands, "%lld 0 0 %s %d %s %llu\n", (long long)seed, world == LB ? "LB" : "SB", jobs[jb].y,
                                        biome_key(jobs[jb].biome), (unsigned long long)v[5]);
                                fflush(cands);
                                fprintf(stderr, "CANDIDATE %lld 0 0 %s%d %s %llu (record %.0f)\n", (long long)seed,
                                        world == LB ? "LB " : "", jobs[jb].y, biome_key(jobs[jb].biome), (unsigned long long)v[5],
                                        rec->second);
                            }
                        }
                    }
                    if (base_row || double(*std::max_element(v, v + 5)) >= keep * rec->second) any = true;
                }
                done_seeds++;
                if (!any) continue;
                // the layers' phases and parts at (0, 0, 0)
                char buf[64];
                std::string tail;
                for (const auto &l : layers) {
                    const OctavePlan plan(CONFIGS[world][l.channel]);
                    const int j = plan.index_of(l.octave);
                    const NormalNoise &N = s.get(l.channel);
                    const double pa = N.octave[0][j].oy - std::floor(N.octave[0][j].oy),
                                 pb = N.octave[1][j].oy - std::floor(N.octave[1][j].oy);
                    const double part = N.factor * (N.octave[0][j].weight * N.octave[0][j].sample(0, 0, 0) +
                                                    N.octave[1][j].weight * N.octave[1][j].sample(0, 0, 0));
                    snprintf(buf, sizeof buf, ",%.4f,%.4f,%.4f", pa, pb, part);
                    tail += buf;
                }
                std::lock_guard<std::mutex> lk(mu);
                for (int jb = 0; jb < nj; jb++) {
                    const auto rec = record.find(jobs[jb].biome);
                    if (rec == record.end()) continue;
                    const uint64_t *v = sz[jb];
                    const bool big = double(*std::max_element(v, v + 5)) >= keep * rec->second;
                    if (!big && !base_row) continue;
                    fprintf(out, "%llu,%lld,%d,%d,%llu,%llu,%llu,%llu,%llu,%llu,%llu%s\n", (unsigned long long)index,
                            (long long)seed, jobs[jb].biome, jobs[jb].y, (unsigned long long)(big ? 1 : base),
                            (unsigned long long)v[0], (unsigned long long)v[1], (unsigned long long)v[2],
                            (unsigned long long)v[3], (unsigned long long)v[4], (unsigned long long)v[5], tail.c_str());
                    rows++;
                }
            }
        }
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; t++) pool.emplace_back(worker);
    std::atomic<bool> fin{false};
    std::thread reporter([&] {
        auto last = t0;
        while (!fin) {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            if (std::chrono::duration<double>(Clock::now() - last).count() < 60) continue;
            last = Clock::now();
            const double sec = std::chrono::duration<double>(last - t0).count();
            std::lock_guard<std::mutex> lk(mu);
            fflush(out);
            fprintf(prog, "{\"t\": %.1f, \"seeds\": %llu, \"next\": %llu, \"rows\": %llu, \"floods\": %llu}\n", sec,
                    (unsigned long long)done_seeds.load(), (unsigned long long)next.load(), (unsigned long long)rows.load(),
                    (unsigned long long)floods.load());
            fflush(prog);
            fprintf(stderr, "%.0f s: %.3e seeds (%.3e/s), %llu rows; next index %llu\n", sec, double(done_seeds.load()),
                    done_seeds.load() / sec, (unsigned long long)rows.load(), (unsigned long long)next.load());
        }
    });
    for (auto &t : pool) t.join();
    fin = true;
    reporter.join();
    const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
    const uint64_t resume = std::min<uint64_t>(next.load(), count ? start + count : UINT64_MAX);
    fprintf(prog, "{\"t\": %.1f, \"seeds\": %llu, \"next\": %llu, \"rows\": %llu, \"floods\": %llu}\n", sec,
            (unsigned long long)done_seeds.load(), (unsigned long long)resume, (unsigned long long)rows.load(),
            (unsigned long long)floods.load());
    fclose(prog);
    fclose(out);
    fclose(cands);
    fprintf(stderr, "done: %llu seeds in %.1f s (%.3e/s), %llu rows; next index %llu\n", (unsigned long long)done_seeds.load(),
            sec, done_seeds.load() / sec, (unsigned long long)rows.load(), (unsigned long long)resume);
}
