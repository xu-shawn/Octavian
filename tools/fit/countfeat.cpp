// tools/fit/countfeat.cpp: what a COUNT of target cells on a sparse lattice around the origin (no flood, no shift, the
// octaves up to LOWPASS only) says about the seeds that reach a (0, 0)
// profile's floods. Random seeds that pass the profile's gate, phase cost, discs (each limit ROOM nats wider), looks
// and the origin's rule, or synthetic worlds with a patch of X there.
// usage: countfeat OUT RADIUS PROFILE LOWPASS STEP random N ROOM [FIRST]      STEP: the lattice flood's, for its price
// and estimate (0: no flood)
//        countfeat OUT RADIUS PROFILE LOWPASS STEP synth FILE.bin ..          every world, passing or not
// MENU (environment), e.g. "16:99:0 16:-5:0 24:-5:2": floods STEP:LOWPASS:NEAR (8-connected; 99: the whole rule with
// the shift), two more floats a row for each: its cells that count, the cells it looked at.
// STEP:LOWPASS:NEAR:W, and COUNTW, FULLW for the flags and the lattice flood: the weirdness times W (rivers)
// NEARBIN=FILE (synth): the worlds within 1.5 nats of the profile's limits and gate, in core/synth.hpp's format.
// NOGRID=1: no flags (A world that a cut or a look of the profile turns down: 50 in the first column.)
// OUT: int32 rows, 4 + 289 + the menu's; then float32 rows: the running cost over its limits (the worst line's cost -
// limit; > 0: the profile turns it down; 100: outside the gate), origin is the target (after the shift), the flood's
// cells, the cells it looked at; then 17 x 17 flags at GSTEP (environment, .2) RADIUS (x first): 1 the target, .5
// crossed, 0 not. Last line on stdout: the seeds looked at
#include "biome.hpp"
#include "climate.hpp"
#include "flood.hpp"
#include "gate.hpp"
#include "look.hpp"
#include "profile.hpp"
#include "synth.hpp"
#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <fstream>
#include <sstream>
#include <thread>
using namespace octavian;
int main(int argc, char **argv) {
    if (argc < 8) {
        fprintf(stderr, "usage: see the head of tools/fit/countfeat.cpp\n");
        return 2;
    }
    const double R = std::stod(argv[2]);
    Profile P = Profile::load(argv[3]);
    const int lp = atoi(argv[4]), fstep = atoi(argv[5]), nt = getenv("THREADS") ? atoi(getenv("THREADS")) : 2;
    const Target T(P.biome, P.y);
    constexpr int G = 17;
    const bool syn = !strcmp(argv[6], "synth");
    const double room = syn ? 1e9 : atof(argv[8]);
    const size_t want = syn ? 0 : std::stoul(argv[7]);
    std::atomic<uint64_t> next{!syn && argc > 9 ? std::stoull(argv[9]) : 5000000000000000ull};
    const uint64_t first = next;
    Profile W = P;
    W.phasecost_limit += room;
    for (auto &d : W.discs) d.limit += room;
    // the worst of cost - limit over the lines (the same sums as costs_pass)
    auto excess = [&](Sampler &s, uint64_t seed, bool synth) {
        double sum = 0, worst = -1e9;
        if (!P.phasecost.empty()) {
            sum = synth ? 0 : P.phase_cost(seed);
            if (!synth) worst = sum - P.phasecost_limit;
        }
        if (synth) {
            for (const auto &g : P.phasecost) {
                const OctavePlan plan(CONFIGS[P.world][g.channel]);
                const int j = plan.index_of(g.octave);
                for (int k = 0; k < 2; k++) {
                    const double y = s.noise[g.channel].octave[k][j].oy;
                    const double f = std::fabs(std::remainder(y - std::floor(y) - g.centre, 1.)) * 2;
                    sum += g.weight * f * f * (3 - 2 * f);
                }
            }
            worst = sum - P.phasecost_limit;
            for (const auto &g : P.gate.layers) {
                const OctavePlan plan(CONFIGS[P.world][g.channel]);
                const int j = plan.index_of(g.octave);
                for (int k = 0; k < 2; k++) {
                    const double y = s.noise[g.channel].octave[k][j].oy;
                    if (std::fabs(std::remainder(y - std::floor(y) - g.centre, 1.)) > g.half) worst = std::max(worst, 100.);
                }
            }
        }
        // (synthetic worlds: by the seeds in SEEDS, whose y-phases they have)
        if (!P.areas.empty() && seed) {
            std::vector<double> all;
            areas_pass(P, s, seed, &all);
            worst = std::max(worst, all[0] - P.phasecost_limit);
            for (size_t i = 0; i < P.areas.size(); i++)
                for (int h = 0; h < 2; h++) worst = std::max(worst, all[1 + 2 * i + h] - P.areas[i].limit[h]);
            return worst;
        }
        for (const auto &d : P.discs) {
            if (!synth && worst > room) return worst;
            const OctavePlan plan(CONFIGS[P.world][d.channel]);
            uint32_t bits = 0;
            std::vector<int> js;
            for (int o : d.octaves) {
                const int j = plan.index_of(o);
                if (j >= 0) {
                    js.push_back(j);
                    bits |= (1u << j) | (1u << (9 + j));
                }
            }
            s.build_bits(d.channel, bits);
            const NormalNoise &N = s.noise[d.channel];
            double v = 0;
            std::vector<double> at(d.points.size(), 0.);
            for (int side = 0; side < 2; side++)
                for (int j : js) {
                    const Perlin &o = N.octave[side][j];
                    const double f = o.frequency * (side ? 337. / 331. : 1.);
                    for (size_t i = 0; i < at.size(); i++)
                        at[i] += o.weight * plan.factor *
                                 (d.blur > 0 ? gauss_octave(o, d.blur, o.frequency)
                                             : o.sample(d.points[i].first * f, 0, d.points[i].second * f));
                }
            for (double q : at) v += q / double(at.size());
            if (d.var > 0) {
                double m2 = 0;
                for (double q : at) m2 += (q - v) * (q - v) / double(at.size());
                sum += .5 * m2 / (d.var * d.var);
            }
            const double e = ((d.abs ? std::fabs(v) : v) - d.centre) / d.width;
            sum += .5 * e * e;
            worst = std::max(worst, sum - d.limit);
        }
        return worst;
    };
    int j1[6];
    for (int c = 0; c < 6; c++) {
        const OctavePlan plan(CONFIGS[P.world][c]);
        j1[c] = 0;
        while (j1[c] < plan.n && plan.number[j1[c]] <= lp) j1[c]++;
        if (!j1[c]) j1[c] = 1;
    }
    const float countw = getenv("COUNTW") ? float(atof(getenv("COUNTW"))) : 1.f,
                fullw = getenv("FULLW") ? float(atof(getenv("FULLW"))) : 1.f;
    auto cut_out = [&](Sampler &s) {
        for (const auto &c : P.cuts) {
            const OctavePlan plan(CONFIGS[P.world][c.channel]);
            uint32_t bits = 0;
            for (int o : c.octaves) {
                const int j = plan.index_of(o);
                if (j >= 0) bits |= (1u << j) | (1u << (9 + j));
            }
            s.build_bits(c.channel, bits);
            double v = 0;
            for (int side = 0; side < 2; side++)
                for (int o : c.octaves) {
                    const int j = plan.index_of(o);
                    if (j >= 0) {
                        const Perlin &p = s.noise[c.channel].octave[side][j];
                        v += p.weight * plan.factor * p.sample(0, 0, 0);
                    }
                }
            if (c.le ? v > c.value : v < c.value) return true;
        }
        return !looks_pass(P, s);
    };
    struct Item {
        int step, lp, near, n[6];
        float w = 1;
    };
    std::vector<Item> menu;
    if (const char *m = getenv("MENU")) {
        std::string a;
        for (std::istringstream in(m); in >> a;) {
            Item q{};
            if (sscanf(a.c_str(), "%d:%d:%d:%f", &q.step, &q.lp, &q.near, &q.w) < 3) {
                fprintf(stderr, "MENU: %s?\n", a.c_str());
                return 2;
            }
            for (int c = 0; c < 6; c++) {
                const OctavePlan plan(CONFIGS[P.world][c]);
                while (q.n[c] < plan.n && plan.number[q.n[c]] <= q.lp) q.n[c]++;
                if (!q.n[c]) q.n[c] = 1;
            }
            menu.push_back(q);
        }
    }
    const bool grid = !getenv("NOGRID");
    const double gstep = getenv("GSTEP") ? atof(getenv("GSTEP")) : .2;
    auto fill = [&](Sampler &s, double ex, std::vector<float> &row, std::vector<uint8_t> &st, std::vector<int> &stack) {
        row.assign(4 + G * G, 0.f);
        row[0] = float(ex);
        row[1] = T.state(s, 0, 0) == 2;
        if (grid)
            for (int j = 0; j < G; j++)
                for (int i = 0; i < G; i++) {
                    const int x = int(std::lround((i - G / 2) * gstep * R)), z = int(std::lround((j - G / 2) * gstep * R));
                    float v[5];
                    v[0] = float(s.get(Temperature).sample_part(x, z, 0, j1[Temperature]));
                    v[1] = float(s.get(Humidity).sample_part(x, z, 0, j1[Humidity]));
                    v[2] = float(s.get(Continentalness).sample_part(x, z, 0, j1[Continentalness]));
                    v[3] = float(s.get(Erosion).sample_part(x, z, 0, j1[Erosion]));
                    v[4] = float(s.get(Weirdness).sample_part(x, z, 0, j1[Weirdness])) * countw;
                    row[4 + j * G + i] = T.state_of(v) * .5f;
                }
        if (fstep && row[1]) {
            const Area a = lattice_flood([&](int x, int z) { return T.state(s, x, z, fullw); }, 0, 0, fstep,
                                         std::max(1, P.window / fstep), st, stack, true);
            row[2] = float(a.cells);
            row[3] = float(a.sampled);
        }
        for (const auto &q : menu) {
            const auto low = [&](int x, int z) {
                float v[5];
                v[0] = float(s.get(Temperature).sample_part(x, z, 0, q.n[Temperature]));
                v[1] = float(s.get(Humidity).sample_part(x, z, 0, q.n[Humidity]));
                v[2] = float(s.get(Continentalness).sample_part(x, z, 0, q.n[Continentalness]));
                v[3] = float(s.get(Erosion).sample_part(x, z, 0, q.n[Erosion]));
                v[4] = float(s.get(Weirdness).sample_part(x, z, 0, q.n[Weirdness])) * q.w;
                return T.state_of(v);
            };
            Area a;
            if (row[1])
                a = q.lp >= 99 ? lattice_flood([&](int x, int z) { return T.state(s, x, z, q.w); }, 0, 0, q.step,
                                               std::max(1, P.window / q.step), st, stack, true, true, q.near)
                               : lattice_flood(low, 0, 0, q.step, std::max(1, P.window / q.step), st, stack, true, true, q.near);
            row.push_back(float(a.cells));
            row.push_back(float(a.sampled));
        }
    };
    std::vector<std::vector<float>> rows;
    std::mutex mu;
    std::vector<std::thread> pool;
    SynthFile S;
    if (syn)
        for (int i = 7; i < argc; i++) {
            SynthFile q = synth_load(argv[i]);
            S.worlds.insert(S.worlds.end(), q.worlds.begin(), q.worlds.end());
        }
    std::vector<uint64_t> seeds;
    if (const char *sf = getenv("SEEDS"); sf && syn) {
        std::ifstream in(sf);
        for (std::string l; std::getline(in, l);)
            if (!l.empty()) seeds.push_back(uint64_t(std::stoll(l)));
    }
    if (syn) rows.resize(S.worlds.size());
    std::atomic<size_t> at{0};
    std::atomic<bool> enough{false};
    uint64_t looked = 0;
    for (int t = 0; t < nt; t++)
        pool.emplace_back([&] {
            auto s = std::make_unique<Sampler>();
            std::vector<uint8_t> st;
            std::vector<int> stack;
            std::vector<float> row;
            std::vector<uint64_t> pass, work;
            if (syn) {
                for (size_t i; (i = at++) < rows.size();) {
                    synth_fill(*s, S.worlds[i]);
                    const double e = excess(*s, i < seeds.size() ? seeds[i] : 0, true);
                    fill(*s, std::max(e, cut_out(*s) ? 50. : e), rows[i], st, stack);
                }
                return;
            }
            while (!enough) {
                const uint64_t a = next.fetch_add(1 << 18);
                pass.clear();
                P.gate.run(P.scheme, a, 1 << 18, pass, &work);
                std::vector<std::vector<float>> got;
                for (const uint64_t k : pass) {
                    const uint64_t seed = seed_of(P.scheme, k);
                    if (!P.phasecost.empty() && P.phase_cost(seed) > W.phasecost_limit) continue;
                    s->reset(seed, P.world);
                    const double ex = excess(*s, seed, false);
                    if (ex > room) continue;
                    if (T.state(*s, 0, 0) != 2 || cut_out(*s)) continue;
                    fill(*s, ex, row, st, stack);
                    got.push_back(row);
                }
                std::lock_guard<std::mutex> l(mu);
                looked += 1 << 18;
                for (auto &r : got) rows.push_back(std::move(r));
                if (rows.size() >= want) enough = true;
            }
        });
    for (auto &t : pool) t.join();
    FILE *f = fopen(argv[1], "wb");
    if (!f || rows.empty()) {
        fprintf(stderr, "no rows\n");
        return 1;
    }
    const int32_t h[2] = {int32_t(rows.size()), int32_t(rows[0].size())};
    fwrite(h, 4, 2, f);
    for (const auto &r : rows) fwrite(r.data(), 4, r.size(), f);
    if (fclose(f)) return 1;
    if (const char *nb = getenv("NEARBIN"); nb && syn) {
        std::vector<SynthWorld> w;
        for (size_t i = 0; i < rows.size(); i++)
            if (rows[i][0] <= 1.5f && rows[i][1] > 0) w.push_back(S.worlds[i]);
        if (!synth_save(nb, P.biome, P.y, w)) return 1;
    }
    printf("%zu rows from %llu seeds (first %llu)\n", rows.size(), (unsigned long long)looked, (unsigned long long)first);
    return 0;
}
