// core/runlog.hpp: the run directory every engine writes (docs/EVALUATION.md): run.json, progress.jsonl, hits.csv,
// candidates.txt. Lines are appended under a mutex and flushed, so a run stopped at any time leaves readable files.
#pragma once
#include "biome.hpp"
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <ctime>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace octavian {

inline std::string json_escape(const std::string &s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') {
            o += '\\';
            o += c;
        } else if (c == '\n') o += "\\n";
        else if (c == '\t') o += "\\t";
        else if (uint8_t(c) < 0x20) {
            char b[8];
            snprintf(b, sizeof b, "\\u%04x", c);
            o += b;
        } else o += c;
    }
    return o;
}

struct Stage {
    std::string name;
    double in = 0, out = 0, share = 0;
};

struct RunLog {
    std::string dir;
    FILE *progress = nullptr, *hits = nullptr, *cands = nullptr;
    std::mutex mu;
    explicit RunLog(const std::string &d, const std::string &extra_columns = "") : dir(d) {
        for (size_t i = 1; i <= dir.size(); i++)
            if (i == dir.size() || dir[i] == '/') mkdir(dir.substr(0, i).c_str(), 0755); // (mkdir -p)
        progress = fopen((dir + "/progress.jsonl").c_str(), "a");
        const std::string hp = dir + "/hits.csv";
        struct stat st;
        const bool fresh = stat(hp.c_str(), &st) != 0 || st.st_size == 0;
        hits = fopen(hp.c_str(), "a");
        cands = fopen((dir + "/candidates.txt").c_str(), "a");
        if (!progress || !hits || !cands) {
            fprintf(stderr, "cannot write to %s\n", dir.c_str());
            std::exit(2);
        }
        if (fresh) {
            fprintf(hits, "index,seed,x,z,biome,s64,s32,s16,s8,s4,exact%s\n", extra_columns.c_str());
            fflush(hits);
        }
    }
    ~RunLog() {
        if (progress) fclose(progress);
        if (hits) fclose(hits);
        if (cands) fclose(cands);
    }
    // run.json: a flat object of the given fields (values already JSON)
    void meta(const std::vector<std::pair<std::string, std::string>> &fields) {
        FILE *f = fopen((dir + "/run.json").c_str(), "w");
        fprintf(f, "{");
        for (size_t i = 0; i < fields.size(); i++)
            fprintf(f, "%s\n \"%s\": %s", i ? "," : "", fields[i].first.c_str(), fields[i].second.c_str());
        fprintf(f, "\n}\n");
        fclose(f);
    }
    static std::string str(const std::string &s) { return "\"" + json_escape(s) + "\""; }
    void hit(uint64_t index, uint64_t seed, int x, int z, int biome, const uint64_t s[5], uint64_t exact,
             const std::string &extra = "") {
        std::lock_guard<std::mutex> l(mu);
        fprintf(hits, "%llu,%lld,%d,%d,%d,%llu,%llu,%llu,%llu,%llu,%llu%s\n", (unsigned long long)index, (long long)seed, x, z,
                biome, (unsigned long long)s[0], (unsigned long long)s[1], (unsigned long long)s[2], (unsigned long long)s[3],
                (unsigned long long)s[4], (unsigned long long)exact, extra.c_str());
        if (exact) fflush(hits);
    }
    void candidate(uint64_t seed, int bx, int bz, int y, int biome, uint64_t blocks2, const char *world) {
        std::lock_guard<std::mutex> l(mu);
        fprintf(cands, "%lld %d %d %s %d %s %llu\n", (long long)seed, bx, bz, world, y, biome_key(biome),
                (unsigned long long)blocks2);
        fflush(cands);
        fflush(hits);
    }
    void tick(double t, double seeds, uint64_t next, const std::vector<Stage> &stages, double best) {
        std::lock_guard<std::mutex> l(mu);
        fprintf(progress, "{\"t\": %.1f, \"seeds\": %.0f, \"next\": %llu, \"best\": %.0f, \"stages\": [", t, seeds,
                (unsigned long long)next, best);
        for (size_t i = 0; i < stages.size(); i++)
            fprintf(progress, "%s{\"name\": \"%s\", \"in\": %.0f, \"out\": %.0f, \"share\": %.4f}", i ? ", " : "",
                    stages[i].name.c_str(), stages[i].in, stages[i].out, stages[i].share);
        fprintf(progress, "]}\n");
        fflush(progress);
        fflush(hits);
    }
};
inline std::string now_iso() {
    char b[32];
    const std::time_t t = std::time(nullptr);
    std::strftime(b, sizeof b, "%Y-%m-%dT%H:%M:%S", std::localtime(&t));
    return b;
}
}
