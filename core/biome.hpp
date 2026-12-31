// core/biome.hpp: the biome of a 1:4 cell at any height by the rules of Minecraft 26.4 (the same in 26.4.1), and a target
// biome's patch test as MC-Measure counts it.
//   classify(q)      the biome tree's nearest leaf (Climate.RTree.search), exact and slow (~1.5 us). A range ends before its
//                    upper bound: a value on it is 1 away. Of equally near leaves the first in the tree's order wins: that
//                    is a lookup of its own; in play the game keeps the leaf its thread found last if that one is as near
//   Biomes           the tree's leaves; a table over the bands of T, H, C, E, W for the surface (every point is nearest to
//                    one surface leaf, so the table is the tree's answer); the biome at a depth as the nearer of that
//                    surface leaf and the leaves at other depths (cave biomes); the tree is asked on every tie
//   Target           one biome at one height: state(x, z) = 2 counted, 1 crossed (a bridged river), 0 outside; channel
//                    bounds from the target's leaves let most cells out after one or two noises
#pragma once
#include "biome_names.hpp"
#include "climate.hpp"
#include <climits>
#include <cstring>
#include <string>
#include <vector>

namespace octavian {

enum : int {
    OCEAN = 0,
    PLAINS = 1,
    DESERT = 2,
    FOREST = 4,
    TAIGA = 5,
    RIVER = 7,
    FROZEN_RIVER = 11,
    SNOWY_PLAINS = 12,
    BEACH = 16,
    DARK_FOREST = 29,
    SNOWY_TAIGA = 30,
    SAVANNA = 35,
    BADLANDS = 37,
    WOODED_BADLANDS = 38,
    STONY_SHORE = 25,
    SNOWY_BEACH = 26,
    ICE_SPIKES = 140,
    DRIPSTONE_CAVES = 174,
    LUSH_CAVES = 175,
    GROVE = 178,
    SNOWY_SLOPES = 179,
    SULFUR_CAVES = 187,
    ICE_CAVES = 189
};

inline int biome_id(const std::string &key) {
    for (const auto &b : BIOME_NAMES)
        if (key == b.key) return b.id;
    return -1;
}
inline const char *biome_key(int id) {
    for (const auto &b : BIOME_NAMES)
        if (b.id == id) return b.key;
    return "?";
}
inline const char *biome_name(int id) {
    for (const auto &b : BIOME_NAMES)
        if (b.id == id) return b.name;
    return "?";
}
// MC-Measure's list of biomes joined across rivers
inline bool bridges(int biome) {
    switch (biome) {
    case PLAINS:
    case DESERT:
    case FOREST:
    case DARK_FOREST:
    case TAIGA:
    case SNOWY_TAIGA:
    case SNOWY_PLAINS:
    case SAVANNA:
    case BADLANDS:
    case WOODED_BADLANDS:
    case BEACH:
    case SNOWY_BEACH:
    case STONY_SHORE:
    case GROVE:
    case SNOWY_SLOPES: return true;
    default: return false;
    }
}

// ------------------------------------------------------------------------------------------------- the tree
// how far v lies outside a range (last: its last value, the game's upper bound - 1)
inline int64_t outside(int64_t v, int64_t lo, int64_t last) { return v > last ? v - last : v < lo ? lo - v : 0; }
inline uint64_t tree_distance(int node, const int64_t *v) {
    const uint64_t e = tree[node];
    uint64_t sum = 0;
    for (int i = 0; i < 6; i++) {
        const auto &r = parameters[(e >> (8 * i)) & 255];
        const int64_t d = outside(v[i], r[0], r[1] - 1);
        sum += uint64_t(d * d);
    }
    return sum;
}
inline int tree_nearest(int node, int level, const int64_t *v, int best, uint64_t &best_distance) {
    if ((tree[node] >> 56) == 255) {
        const uint64_t d = tree_distance(node, v);
        if (d < best_distance) {
            best_distance = d;
            best = node;
        }
        return best;
    }
    int child = int(tree[node] >> 48), step;
    // compressed levels: the next smaller stride
    do { step = steps[level++]; } while (node + step >= int(std::size(tree)));
    for (int i = 0; i < children && child < int(std::size(tree)); i++, child += step)
        if (tree_distance(child, v) < best_distance) best = tree_nearest(child, level, v, best, best_distance);
    return best;
}
inline int classify(const int64_t *q) {
    uint64_t d = UINT64_MAX;
    return int((tree[tree_nearest(0, 0, q, 0, d)] >> 48) & 255);
}

// q order: T, H, C, E, depth, W; hi: the last value inside
struct Leaf {
    int32_t lo[6], hi[6];
    int biome;
};
// (the surface's leaves lie at the depths 0 and 1, points: no value is inside)
inline bool is_cave(const Leaf &l) { return !(l.hi[4] < l.lo[4] && (l.lo[4] == 0 || l.lo[4] == 10000)); }

struct Biomes {
    static constexpr int OFFSET = 20000, SPAN = 40001;
    std::vector<Leaf> leaves, cave_leaves;
    std::vector<int32_t> bounds[6];
    std::vector<uint8_t> band[6];
    int stride[6] = {};
    std::vector<uint8_t> lut;
    int32_t surface_lo[6], surface_hi[6]; // the box the surface leaves fill together

    static const Biomes &get() {
        static const Biomes b;
        return b;
    }
    Biomes() {
        for (size_t n = 0; n < std::size(tree); n++) {
            const uint64_t e = tree[n];
            if ((e >> 56) != 255) continue;
            Leaf l;
            l.biome = int((e >> 48) & 255);
            for (int i = 0; i < 6; i++) {
                const auto &r = parameters[(e >> (8 * i)) & 255];
                l.lo[i] = r[0];
                l.hi[i] = r[1] - 1;
                bounds[i].push_back(r[0]);
                bounds[i].push_back(r[1]);
            }
            leaves.push_back(l);
        }
        for (int p = 0; p < 6; p++) {
            surface_lo[p] = INT32_MAX;
            surface_hi[p] = INT32_MIN;
        }
        for (const Leaf &l : leaves) {
            if (is_cave(l)) {
                cave_leaves.push_back(l);
                continue;
            }
            for (int p = 0; p < 6; p++) {
                surface_lo[p] = std::min(surface_lo[p], l.lo[p]);
                surface_hi[p] = std::max(surface_hi[p], l.hi[p]);
            }
        }
        size_t cells = 1;
        for (int p : {0, 1, 2, 3, 5}) {
            std::sort(bounds[p].begin(), bounds[p].end());
            bounds[p].erase(std::unique(bounds[p].begin(), bounds[p].end()), bounds[p].end());
            band[p].resize(SPAN);
            const int bands = int(bounds[p].size()) - 1;
            // (a bound belongs to the band above it; past the ends: the end band)
            for (int q = 0; q < SPAN; q++) {
                int b = 0;
                while (b + 1 < bands && q - OFFSET >= bounds[p][b + 1]) b++;
                band[p][q] = uint8_t(b);
            }
            stride[p] = int(cells);
            cells *= bands;
        }
        lut.resize(cells);
        for (size_t cell = 0; cell < cells; cell++) {
            int64_t q[6];
            size_t rest = cell;
            for (int p : {0, 1, 2, 3, 5}) {
                const int bands = int(bounds[p].size()) - 1, b = int(rest % bands);
                rest /= bands;
                q[p] = (bounds[p][b] + bounds[p][b + 1]) / 2;
            }
            q[4] = 0;
            lut[cell] = uint8_t(classify(q));
        }
    }
    int band_of(int p, int64_t q) const {
        const int64_t i = q + OFFSET;
        return band[p][i < 0 ? 0 : i >= SPAN ? SPAN - 1 : i];
    }
    // the surface biome by the table
    int surface(const int64_t *q) const {
        size_t i = 0;
        for (int p : {0, 1, 2, 3, 5}) i += size_t(band_of(p, q[p])) * stride[p];
        return lut[i];
    }
    static int64_t distance(const Leaf &l, const int64_t *q) {
        int64_t s = 0;
        for (int i = 0; i < 6; i++) {
            const int64_t d = outside(q[i], l.lo[i], l.hi[i]);
            s += d * d;
        }
        return s;
    }
    // of the nearest surface leaf: its depth is 0 or 1, and past the box of all of them every channel costs the same
    int64_t surface_distance(const int64_t *q) const {
        const int64_t d0 = outside(q[4], 0, -1), d1 = outside(q[4], 10000, 9999);
        int64_t s = std::min(d0 * d0, d1 * d1);
        for (int p : {0, 1, 2, 3, 5}) {
            const int64_t d = outside(q[p], surface_lo[p], surface_hi[p]);
            s += d * d;
        }
        return s;
    }
    // The biome at the depth q[4]: the surface leaf (depth 0 or 1) against the leaves at other depths. tie: another of
    // them is exactly as near
    int at_depth(const int64_t *q, bool &tie) const {
        int64_t best = surface_distance(q);
        int biome = -1;
        tie = false;
        for (const Leaf &l : cave_leaves) {
            const int64_t d = distance(l, q);
            if (d < best) {
                best = d;
                biome = l.biome;
                tie = false;
            } else if (d == best) tie = true;
        }
        return biome >= 0 ? biome : surface(q);
    }
    // the biome of q (exact): the table, the closed form for depth, the tree on ties
    int biome(const int64_t *q, bool surface_only) const {
        if (surface_only) return surface(q);
        bool tie;
        const int b = at_depth(q, tie);
        return tie ? classify(q) : b;
    }
};

// Heights where no cave biome can win: the depth there is below 0 for every column (the spline stays under 1.5), and a cave
// leaf's depth range starts at 0.2, farther than a surface leaf's 0 copy. (Only a weirdness over 1.25 under the very highest
// terrain could still favour ice caves, whose range goes on past the surface's: 40 million climates against the tree.)
inline bool surface_only(int y) { return depth_at(1.5f, y >> 2) < 0; }

// One biome at one height, as MC-Measure floods it.
struct Target {
    int biome = -1, y = 256, qy = 64;
    bool bridge = false, surface = true;
    int cross[4] = {RIVER, FROZEN_RIVER, RIVER, FROZEN_RIVER}; // the cells a bridged patch crosses
    // channel bounds of every cell that counts or is crossed
    int64_t lo[6], hi[6];

    Target() = default;
    Target(int biome_, int y_) : biome(biome_), y(y_), qy(y_ >> 2) {
        const Biomes &B = Biomes::get();
        surface = surface_only(y);
        // (MC-Measure bridges at every height; under a river the depth there decides)
        bridge = bridges(biome);
        if (biome == GROVE) {
            cross[2] = SNOWY_TAIGA;
            cross[3] = TAIGA;
        }
        if (biome == SNOWY_SLOPES) {
            cross[2] = SNOWY_PLAINS;
            cross[3] = ICE_SPIKES;
        }
        for (int p = 0; p < 6; p++) {
            lo[p] = INT64_MAX;
            hi[p] = INT64_MIN;
        }
        for (const Leaf &l : B.leaves) {
            if (l.biome != biome) continue;
            const bool cave_leaf = is_cave(l);
            int64_t a[6], b[6];
            if (!surface && cave_leaf) cave_reach(l, qy, a, b);
            // a leaf on the edge of the surface box reaches past it (the noise can go there and nothing is nearer)
            else
                for (int p = 0; p < 6; p++) {
                    a[p] = p != 4 && l.lo[p] <= B.surface_lo[p] ? OPEN_LO : l.lo[p];
                    b[p] = p != 4 && l.hi[p] >= B.surface_hi[p] ? OPEN_HI : l.hi[p];
                }
            for (int p = 0; p < 6; p++) {
                lo[p] = std::min(lo[p], a[p]);
                hi[p] = std::max(hi[p], b[p]);
            }
        }
        if (bridge) {
            lo[5] = std::min<int64_t>(lo[5], -500);
            hi[5] = std::max<int64_t>(hi[5], 500);
        } // the crossed rivers
    }
    static constexpr int64_t OPEN_LO = INT64_MIN / 4, OPEN_HI = INT64_MAX / 4; // no bound on that side
    // The values of each channel at which a cave leaf can still be the nearest at height qy. A value costs the leaf and
    // the surface what it lies outside their boxes (squared); the leaf can be nearer as long as the channel's
    // difference is no more than the depth can favour it (the surface's leaves sit at depth 0 and 1, the leaf over its
    // depth range) and the other channels can, where the leaf's box reaches past the surface's. The channels as far as
    // the noise can go (all octaves at the Perlin maximum)
    static void cave_reach(const Leaf &l, int qy, int64_t a[6], int64_t b[6]) {
        const Biomes &B = Biomes::get();
        static constexpr int FAR = 40000;
        double favour[6] = {}, sum = 0;
        auto cost = [](int64_t q, int64_t lo, int64_t last) {
            const double d = double(outside(q, lo, last));
            return d * d;
        };
        // (what q costs the leaf more than the surface)
        auto more = [&](int p, int64_t q) {
            return cost(q, l.lo[p], l.hi[p]) -
                   (p == 4 ? std::min(cost(q, 0, -1), cost(q, 10000, 9999)) : cost(q, B.surface_lo[p], B.surface_hi[p]));
        };
        for (int p = 0; p < 6; p++) {
            int64_t from = fixed(depth_at(-3, qy)), to = fixed(depth_at(3, qy));
            if (p != 4) {
                const OctavePlan plan(CONFIGS[SB][p == 5 ? Weirdness : Channel(p)]);
                double most = 0;
                for (int j = 0; j < plan.n; j++) most += 2 * plan.weight[j];
                to = std::min<int64_t>(FAR, int64_t(most * plan.factor * 1.04e4));
                from = -to;
            }
            for (int64_t q = from; q <= to; q++) favour[p] = std::max(favour[p], -more(p, q));
            sum += favour[p];
            a[p] = from;
            b[p] = to;
        }
        for (int p = 0; p < 6; p++) {
            const int64_t from = a[p], to = b[p];
            const double room = sum - favour[p];
            while (a[p] < to && more(p, a[p]) > room) a[p]++;
            while (b[p] > from && more(p, b[p]) > room) b[p]--;
            if (a[p] == from || a[p] < -32000) a[p] = OPEN_LO; // (the card's thresholds are shorts)
            if (b[p] == to || b[p] > 32000) b[p] = OPEN_HI;
        }
    }
    bool valid() const { return biome >= 0 && lo[0] <= hi[0]; }
    bool crossable(int b) const { return b == cross[0] || b == cross[1] || b == cross[2] || b == cross[3]; }

    // 2: the cell counts, 1: it is crossed (bridged), 0: outside. The cheapest noises first, each against the bounds.
    int state(Sampler &s, int x, int z, float wscale = 1) const {
        double px, pz;
        s.shifted(x, z, px, pz);
        float v[5];
        v[0] = s.get(Temperature).sample(px, 0, pz);
        if (fixed(v[0]) < lo[0] || fixed(v[0]) > hi[0]) return 0;
        v[1] = s.get(Humidity).sample(px, 0, pz);
        if (fixed(v[1]) < lo[1] || fixed(v[1]) > hi[1]) return 0;
        v[3] = s.get(Erosion).sample(px, 0, pz);
        if (fixed(v[3]) < lo[3] || fixed(v[3]) > hi[3]) return 0;
        v[2] = s.get(Continentalness).sample(px, 0, pz);
        if (fixed(v[2]) < lo[2] || fixed(v[2]) > hi[2]) return 0;
        v[4] = s.get(Weirdness).sample(px, 0, pz) * wscale;
        if (fixed(v[4]) < lo[5] || fixed(v[4]) > hi[5]) return 0;
        return state_of(v);
    }
    // the same from the five values
    int state_of(const float v[5]) const {
        const Biomes &B = Biomes::get();
        int64_t q[6] = {fixed(v[0]), fixed(v[1]), fixed(v[2]), fixed(v[3]), 0, fixed(v[4])};
        if (!surface) q[4] = fixed(depth_at(terrain(v[2], v[3], v[4]), qy));
        auto biome_of = [&]() { return B.biome(q, surface); };
        const int b = biome_of();
        if (b == biome) return 2;
        if (!bridge || !crossable(b) || q[5] > 500 || q[5] < -500) return 0;
        // MC-Measure's under_river: the weirdness pushed out of the river band
        q[5] = q[5] >= 0 ? 501 : -501;
        return biome_of() == biome ? 1 : 0;
    }
};
}
