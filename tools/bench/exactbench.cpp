// tools/bench/exactbench.cpp: how long the card's exact counts take, by how many go in one pass and how much room a
// flood has. The places: "seed x z [size]" a line (quarts; a flood's start in hits.csv). Prints milliseconds a count,
// the cells counted, and how many differ from the first setting's (0).
// usage: exactbench BIOME[:Y] WINDOW FILE STEP[:W] SETTINGS..   a setting: JOBS A PASS:ROOM (2^ROOM tiles):MB:FLOODS
//                                                               (the largest number of tablers' worth at once: 1)
#include "biome.hpp"
#include "flood.hpp"
#include "gpu/cudaflood.h"
#include "gpu/floodrule.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
using namespace octavian;
using Clock = std::chrono::steady_clock;
int main(int argc, char **argv) {
    if (argc < 6) return 2;
    std::string b = argv[1];
    int y = 256;
    if (const auto c = b.find(':'); c != std::string::npos) {
        y = std::stoi(b.substr(c + 1));
        b = b.substr(0, c);
    }
    const Target T(biome_id(b), y);
    FloodRule R;
    std::vector<uint8_t> table;
    if (!flood_rule(T, SB, true, R, table)) return 1;
    const int window = atoi(argv[2]);
    std::vector<FloodJob> jobs;
    FILE *f = fopen(argv[3], "r");
    char line[256];
    if (!f) return 1;
    while (fgets(line, sizeof line, f)) {
        long long s;
        int x, z;
        if (sscanf(line, "%lld %d %d", &s, &x, &z) == 3) jobs.push_back({uint64_t(s), x, z});
    }
    FloodSpec sp;
    sp.step = atoi(argv[4]);
    sp.next = 0;
    sp.conn8 = sp.step > 1;
    if (const char *c = strchr(argv[4], ':')) sp.wscale = float(atof(c + 1));
    const std::vector<FloodStep> steps{flood_step(sp, window, SB)};
    std::vector<uint32_t> want;
    for (int a = 5; a < argc; a++) {
        int per = 256, room = 18, mb = 384;
        sscanf(argv[a], "%d:%d:%d", &per, &room, &mb);
        CudaFlood cf;
        cf.room = 1u << room;
        cf.tile_bytes = size_t(mb) << 20;
        if (!cf.init(R, table, 2, 2048, window / sp.step, size_t(1) << 28, 1u << 17)) {
            puts("no room");
            return 1;
        }
        std::vector<FloodResult> out;
        double t = 0;
        uint64_t cells = 0;
        int differ = 0, edge = 0, over = 0;
        std::vector<uint32_t> got;
        for (int rep = 0; rep < 3; rep++) {
            got.clear();
            const auto t0 = Clock::now();
            cells = 0;
            differ = edge = over = 0;
            for (size_t at = 0; at < jobs.size(); at += per) {
                const std::vector<FloodJob> j(jobs.begin() + at, jobs.begin() + std::min(jobs.size(), at + per));
                if (!cf.run(j, steps, {}, out)) {
                    puts("failed");
                    return 1;
                }
                for (const auto &r : out) {
                    got.push_back(r.cells[0]);
                    cells += r.cells[0];
                    edge += r.edge & 1;
                    over += (r.flags & FLOOD_OVERFLOW) != 0;
                }
            }
            t = std::chrono::duration<double>(Clock::now() - t0).count();
        }
        if (want.empty()) want = got;
        for (size_t i = 0; i < got.size(); i++) differ += got[i] != want[i];
        printf("%s: %zu floods, %.3f ms each, %.1f ns a cell, %.0f cells each, %d at the edge, %d over the room, %d differ\n",
               argv[a], jobs.size(), 1e3 * t / jobs.size(), 1e9 * t / double(cells), double(cells) / jobs.size(), edge, over,
               differ);
        fflush(stdout);
    }
}
