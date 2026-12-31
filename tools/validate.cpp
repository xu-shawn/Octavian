// tools/validate.cpp: the core against cubiomes (MC-Measure's copy, Minecraft 26.4), small and large biomes.
//   1. the climate q[6] of random 1:4 cells at several heights (sampleBiomeNoise) and their biome (getBiomeAt, scale 4)
//   2. the biome of random blocks (scale 1: the block-level zoom)
//   3. Target::state against the exact rule (the cell's biome; MC-Measure's under_river for a bridged river)
//   4. the vector-lane noise build against the one-at-a-time Perlin::init
//   5. the biome of climates on and next to every range's ends, without noise (climateToBiome): the whole surface table, and
//      random ones of these at random depths, where the exact ties are
// usage: validate [SEEDS=200] [POINTS=200]      prints the mismatches of each part; exit 1 if any
#include "measure.hpp"
#include <math.h>          // (first, so its using std::lerp is not renamed below)
#define lerp cubiomes_lerp // (cubiomes defines a lerp that clashes with std::lerp)
extern "C" {
#include "generator.h"
}
#undef lerp
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>

using namespace octavian;

int main(int argc, char **argv) {
    const int seeds = argc > 1 ? atoi(argv[1]) : 200, points = argc > 2 ? atoi(argv[2]) : 200;
    const int heights[] = {256, 64, 12, 0, -16, -40, -64};
    std::mt19937_64 rng(12345);
    long n_climate = 0, bad_climate = 0, n_biome = 0, bad_biome = 0, n_block = 0, bad_block = 0, n_state = 0, bad_state = 0,
         n_build = 0, bad_build = 0;
    for (int world = 0; world < 2; world++) {
        Generator g;
        setupGenerator(&g, MC_26_4, world ? LARGE_BIOMES : 0);
        for (int k = 0; k < seeds; k++) {
            const uint64_t seed = rng();
            applySeed(&g, DIM_OVERWORLD, seed);
            Sampler s(seed, World(world));
            const uint64_t sha = voronoi_sha(seed);
            for (int p = 0; p < points; p++) {
                const int range = p % 4 == 0 ? 7500000 : 200000;
                const int x = int(rng() % (2 * range)) - range, z = int(rng() % (2 * range)) - range;
                const int y = heights[p % std::size(heights)], qy = y >> 2;
                int64_t q[6], np[6];
                s.climate(x, qy, z, q);
                sampleBiomeNoise(&g.bn, np, x, qy, z, NULL, SAMPLE_NO_BIOME);
                n_climate++;
                bool same = true;
                for (int i = 0; i < 6; i++) same &= q[i] == np[i];
                if (!same && bad_climate++ < 5)
                    printf(
                        "climate %s seed %lld at %d %d %d: T %lld/%lld H %lld/%lld C %lld/%lld E %lld/%lld D %lld/%lld W %lld/%lld\n",
                        world ? "LB" : "SB", (long long)seed, x, qy, z, (long long)q[0], (long long)np[0], (long long)q[1],
                        (long long)np[1], (long long)q[2], (long long)np[2], (long long)q[3], (long long)np[3], (long long)q[4],
                        (long long)np[4], (long long)q[5], (long long)np[5]);
                const int mine = cell_biome(s, x, qy, z), theirs = getBiomeAt(&g, 4, x, qy, z);
                n_biome++;
                if (mine != theirs && bad_biome++ < 5)
                    printf("biome %s seed %lld at %d %d %d: %s, cubiomes %s\n", world ? "LB" : "SB", (long long)seed, x, qy, z,
                           biome_key(mine), biome_key(theirs));
                // a block next to the cell
                const int bx = x * 4 + int(rng() % 4), bz = z * 4 + int(rng() % 4), by = y + int(rng() % 4);
                const int mb = block_biome(s, sha, bx, by, bz), tb = getBiomeAt(&g, 1, bx, by, bz);
                n_block++;
                if (mb != tb && bad_block++ < 5)
                    printf("block %s seed %lld at %d %d %d: %s, cubiomes %s\n", world ? "LB" : "SB", (long long)seed, bx, by, bz,
                           biome_key(mb), biome_key(tb));
                // the patch test of the cell's own biome, of its biome under a river, and of a biome it is not
                const int under = [&] {
                    int64_t u[6];
                    for (int i = 0; i < 6; i++) u[i] = np[i];
                    if (u[5] > 500 || u[5] < -500) return -1;
                    u[5] = u[5] >= 0 ? 501 : -501;
                    return classify(u);
                }();
                for (int target : {theirs, under, int(BIOME_NAMES[p % std::size(BIOME_NAMES)].id)}) {
                    if (target < 0) continue;
                    static std::map<std::pair<int, int>, Target> made; // (a Target works its bounds out once)
                    auto it = made.find({target, y});
                    if (it == made.end()) it = made.emplace(std::make_pair(target, y), Target(target, y)).first;
                    const Target &t = it->second;
                    const int want = theirs == target ? 2 : (t.bridge && t.crossable(theirs) && under == target) ? 1 : 0;
                    const int got = t.state(s, x, z);
                    n_state++;
                    if (got != want && bad_state++ < 5)
                        printf("state %s seed %lld at %d %d %d target %s: %d, exact %d (cell %s)\n", world ? "LB" : "SB",
                               (long long)seed, x, qy, z, biome_key(target), got, want, biome_key(theirs));
                }
            }
            // the vector-lane build against Perlin::init, every noise
            if (k < 50)
                for (int c = 0; c < 6; c++) {
                    const NoiseConfig &cf = CONFIGS[world][c];
                    const OctavePlan plan(cf);
                    const NoiseRoots roots = noise_roots(s.a, s.b, cf);
                    const NormalNoise &N = s.get(Channel(c));
                    for (int side = 0; side < 2; side++)
                        for (int j = 0; j < plan.n; j++) {
                            Perlin ref;
                            ref.init(octave_random(roots, side, plan.number[j]), plan.frequency[j], plan.weight[j]);
                            n_build++;
                            if (ref.permutation != N.octave[side][j].permutation || ref.ox != N.octave[side][j].ox ||
                                ref.oy != N.octave[side][j].oy)
                                bad_build++;
                        }
                }
        }
    }
    long n_rule = 0, bad_rule = 0;
    const Biomes &B = Biomes::get();
    auto rule = [&](const int64_t *q, bool surface) {
        uint64_t np[6];
        for (int i = 0; i < 6; i++) np[i] = uint64_t(q[i]);
        const int mine = B.biome(q, surface), theirs = climateToBiome(MC_26_4, np, NULL);
        n_rule++;
        if (mine != theirs && bad_rule++ < 5)
            printf("rule T %ld H %ld C %ld E %ld D %ld W %ld: %s, cubiomes %s\n", long(q[0]), long(q[1]), long(q[2]), long(q[3]),
                   long(q[4]), long(q[5]), biome_key(mine), biome_key(theirs));
    };
    // every band of the table from its first and its last value
    for (size_t cell = 0; cell < B.lut.size(); cell++)
        for (int ends = 0; ends < 32; ends++) {
            int64_t q[6];
            size_t rest = cell;
            int k = 0;
            q[4] = -1;
            for (int p : {0, 1, 2, 3, 5}) {
                const int bands = int(B.bounds[p].size()) - 1, b = int(rest % bands);
                rest /= bands;
                q[p] = ends >> k++ & 1 ? B.bounds[p][b + 1] - 1 : B.bounds[p][b];
            }
            rule(q, true);
        }
    for (long i = 0; i < 20000L * seeds; i++) {
        int64_t q[6];
        for (int p : {0, 1, 2, 3, 5})
            q[p] = rng() % 8 ? B.bounds[p][rng() % B.bounds[p].size()] + int64_t(rng() % 5) - 2 : int64_t(rng() % 36001) - 18000;
        q[4] = rng() % 2 ? int64_t(rng() % 30001) - 10000 : int64_t(rng() % 12) * 1000 + int64_t(rng() % 5) - 2;
        rule(q, false);
    }
    printf(
        "climate %ld/%ld, cell biome %ld/%ld, block biome %ld/%ld, patch test %ld/%ld, noise build %ld/%ld, rule %ld/%ld mismatching\n",
        bad_climate, n_climate, bad_biome, n_biome, bad_block, n_block, bad_state, n_state, bad_build, n_build, bad_rule, n_rule);
    return (bad_climate || bad_biome || bad_block || bad_state || bad_build || bad_rule) ? 1 : 0;
}
