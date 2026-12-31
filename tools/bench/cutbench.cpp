// tools/bench/cutbench.cpp: how long the card's gate and cuts (with the looks and the origin test) take on a profile,
// and a hash of the seeds that pass, so that two builds can be compared on one card.
// usage: cutbench FIRST BLOCKS(of 2^26 indices) PROFILE...
#include "gpugate.hpp"
#include "gpu/cudacuts.h"
#include "gpu/originspec.hpp"
#include "gpu/floodrule.hpp"
#include <algorithm>
#include <chrono>
#include <memory>
using namespace octavian;
using Clock = std::chrono::steady_clock;
static double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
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
    if (argc < 4) return 2;
    setbuf(stdout, nullptr);
    const uint64_t first = std::stoull(argv[1]);
    const int blocks = atoi(argv[2]);
    GpuGate gg;
    gg.init(std::string(argv[0]).substr(0, std::string(argv[0]).rfind('/') + 1) + "gate.spv", 1u << 23);
    CudaCuts cc;
    cc.init(1u << 22);
    printf("%s\n%-26s %10s %10s %12s %10s %10s %10s\n", gg.name.c_str(), "profile", "gate ns/k", "gated/1e9", "cuts ns/gated",
           "past cuts", "past all", "hash");
    FILE *dump = getenv("DUMP") ? fopen(getenv("DUMP"), "w") : nullptr;
    for (int a = 3; a < argc; a++) {
        const Profile P = Profile::load(argv[a]);
        const int sch = P.scheme == Scheme::AP ? 0 : P.scheme == Scheme::SPLITMIX ? 1 : 2;
        const Target T(P.biome, P.y);
        // (the cuts copy a rule once by its address: each profile's stays where it is)
        static std::vector<std::unique_ptr<std::pair<FloodRule, std::vector<uint8_t>>>> kept;
        kept.push_back(std::make_unique<std::pair<FloodRule, std::vector<uint8_t>>>());
        auto &[R, table] = *kept.back();

        if (!flood_rule(T, P.world, false, R, table)) continue;
        gg.set(P.gate, P.scheme);
        gg.set_steps(P);
        const CudaOriginSpec os = origin_spec(P, T, RULE_FIRST);
        cc.cascade = P.cascade;
        cc.set(cut_specs(P), sch, &os, &R, &table);
        // (as the engine does, before every block)
        const FloodRule *rule = &R;
        const std::vector<uint8_t> *tab = &table;
        auto set_cuts = [&]() { cc.set(cut_specs(P), sch, &os, rule, tab); };
        double tg = 0, tc = 0;
        uint64_t gated = 0, cut = 0, all = 0, h = 0;
        // (blocks of about 2 million gated seeds)
        int size = 26;
        {
            uint32_t found = 0;
            gg.g.run_card(first, 1ull << 26, found);
            while (size < 31 && (uint64_t(found) << (size - 26)) < 1500000) size++;
        }
        const double n = double(blocks) * double(1u << 26);
        for (uint64_t at = 0; at < uint64_t(blocks) << 26; at += 1ull << size) {
            uint32_t found;
            auto t0 = Clock::now();
            const uint64_t *idx =
                gg.g.run_card(first + at, std::min<uint64_t>(1ull << size, (uint64_t(blocks) << 26) - at), found);
            tg += since(t0);
            if (!idx) {
                printf("%s: more gated seeds than room\n", P.key.c_str());
                break;
            }
            std::vector<uint64_t> got;
            size_t ok = 0;
            t0 = Clock::now();
            set_cuts();
            cc.run_card(idx, found, got, &ok, gg.g.cost);
            tc += since(t0);
            gated += found;
            cut += ok;
            all += got.size();
            for (const uint64_t k : got) h += mix(k);
            if (dump)
                for (const uint64_t k : got) fprintf(dump, "%s %llu\n", P.key.c_str(), (unsigned long long)k);
        }
#ifndef OLD_CUTS
        printf("%26s octaves a gated seed %.2f, ns an octave %.3f\n", "", double(cc.turns) / double(gated),
               1e9 * tc / double(cc.turns));
        cc.turns = 0;
#endif
        printf("%-26s %10.4f %10.3e %12.3f %10llu %10llu %016llx\n", P.key.c_str(), 1e12 * tg / n, 1e9 * gated / n,
               1e9 * tc / double(gated), (unsigned long long)cut, (unsigned long long)all, (unsigned long long)h);
    }
    return 0;
}
