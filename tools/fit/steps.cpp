// tools/fit/steps.cpp: what every flood lattice makes of a place, the data for a ladder (steps, neighbours, thresholds).
// For each line "seed x z [size]" (quarts; a flood's start in hits.csv) on stdin: the flood from that place on lattices
// of 64, 32, 16 and 8 quarts, with 4 and with 8 neighbours (blocks2, 0: the start is no target cell), and the size,
// given or counted here exactly (exact=1; else 0). Lowest climate octaves as the card's: all of them.
// steps=4,2 other lattices; wide=1,0.7 (rivers and shores, thin bands of weirdness): each lattice also with the
// weirdness times W (columns a4w0.7, b4w0.7).
// usage: steps BIOME[:Y] [HALF_WINDOW_QUARTS=8192] [exact=1] [steps=..] [wide=..] < places      build: make bin/steps
#include "measure.hpp"
#include "flood.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
using namespace octavian;
int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: steps BIOME[:Y] [HALF_WINDOW] [exact=1] < places\n");
        return 2;
    }
    std::string b = argv[1];
    int y = 256;
    if (const auto c = b.find(':'); c != std::string::npos) {
        y = std::stoi(b.substr(c + 1));
        b = b.substr(0, c);
    }
    auto list = [](const char *a) {
        std::vector<double> v;
        char *e;
        for (;;) {
            v.push_back(strtod(a, &e));
            if (*e != ',') return v;
            a = e + 1;
        }
    };
    std::vector<double> steps{64, 32, 16, 8}, wides{1};
    int window = 8192;
    bool exact = false;
    for (int i = 2; i < argc; i++)
        if (!strcmp(argv[i], "exact=1")) exact = true;
        else if (!strncmp(argv[i], "steps=", 6)) steps = list(argv[i] + 6);
        else if (!strncmp(argv[i], "wide=", 5)) wides = list(argv[i] + 5);
        else window = atoi(argv[i]);
    const Target T(biome_id(b), y);
    printf("seed,x,z,size");
    for (double s : steps)
        for (double w : wides) {
            char n[32];
            snprintf(n, sizeof n, w == 1 ? "%g" : "%gw%g", s, w);
            printf(",a%s,b%s", n, n);
        }
    puts(""); // (a: 4 neighbours, b: 8)
    Sampler s;
    std::vector<uint8_t> st;
    std::vector<int> stack;
    char line[256];
    while (fgets(line, sizeof line, stdin)) {
        long long seed;
        int x, z;
        double size = 0;
        if (sscanf(line, "%lld %d %d %lf", &seed, &x, &z, &size) < 3) continue;
        s.reset(uint64_t(seed), SB);
        auto pred = [&](int a, int c) { return T.state(s, a, c); };
        if (size <= 0 && exact) size = double(exact_flood(pred, x, z, 1 << 26).cells) * 16;
        printf("%lld,%d,%d,%.0f", seed, x, z, size);
        for (double d : steps)
            for (double w : wides)
                for (int c8 = 0; c8 < 2; c8++) {
                    const int q = int(d);
                    const Area a = lattice_flood([&](int i, int k) { return T.state(s, i, k, float(w)); }, x, z, q, window / q,
                                                 st, stack, c8 == 1);
                    printf(",%.0f", double(a.cells) * q * q * 16);
                }
        puts("");
        fflush(stdout);
    }
}
