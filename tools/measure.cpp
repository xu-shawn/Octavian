// tools/measure.cpp: MC-Measure's measure, natively: measure SEED X Z [LB] [Y] [ties]  (block coordinates; Y 256 by
// default), by the biomes of Minecraft 26.4.
// ties: for a cave biome two more counts, since the game in play settles an exact tie of two biomes by what its thread
// looked up before (core/measure.hpp).
// Prints MC-Measure's line ("Biome: NAME | 1:4 Size: N | Blocks^2 Size: M"); with several "SEED X Z [LB] [Y]" lines on
// stdin instead of arguments, one line each, prefixed by the input.
#include "measure.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>

using namespace octavian;

static std::string one(int argc, char **argv) {
    const uint64_t seed = uint64_t(strtoll(argv[0], nullptr, 10));
    const int x = atoi(argv[1]), z = atoi(argv[2]);
    World world = SB;
    int y = 256;
    bool yset = false, ties = false;
    for (int i = 3; i < argc; i++) {
        char *end;
        if (!strcmp(argv[i], "LB") || !strcmp(argv[i], "lb")) world = LB;
        else if (!strcmp(argv[i], "ties")) ties = true;
        else if (!strcmp(argv[i], "26.4")) continue; // (there is no other version any more)
        else {
            y = int(strtol(argv[i], &end, 10));
            yset = true;
            if (*end || end == argv[i]) {
                fprintf(stderr, "measure: what is '%s'?\n", argv[i]);
                exit(2);
            }
        }
    }
    const Measured m = measure(seed, world, x, y, z, 300000000ULL, ties);
    char buf[256], ys[32] = "";
    if (yset) snprintf(ys, sizeof ys, "Y=%d | ", y);
    snprintf(buf, sizeof buf, "Biome: %s%s | %s1:4 Size: %llu | Blocks^2 Size: %llu", biome_name(m.biome),
             world == LB ? " LB" : "", ys, (unsigned long long)m.area.cells, (unsigned long long)m.blocks2());
    std::string line = buf;
    if (m.ties[0] || m.ties[1])
        line += " | ties of two biomes all against it: " + std::to_string(m.ties[0]) +
                " cells, all for them: " + std::to_string(m.ties[1]);
    return line;
}

int main(int argc, char **argv) {
    if (argc >= 4) {
        printf("%s\n", one(argc - 1, argv + 1).c_str());
        return 0;
    }
    if (argc != 1) {
        fprintf(stderr, "usage: measure SEED X Z [LB] [Y] [ties]   (or lines of that on stdin)\n");
        return 2;
    }
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string w;
        std::vector<std::string> words;
        while (in >> w) words.push_back(w);
        if (words.size() < 3) continue;
        std::vector<char *> args;
        for (auto &s : words) args.push_back(s.data());
        printf("%s %s\n", line.c_str(), one(int(args.size()), args.data()).c_str());
        fflush(stdout);
    }
}
