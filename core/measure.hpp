// core/measure.hpp: MC-Measure's measure of the patch at a block, natively.
//   voronoi_sha / voronoi_cell   the game's block-level biome zoom (cubiomes getVoronoiSHA, voronoiAccess3D)
//   block_biome                  the biome of a block (scale 1)
//   measure                      the biome of the block (x, y, z); from the 1:4 cell (x >> 2, z >> 2) at y >> 2, or if
//                                that cell is another biome the first of that biome on rings out to 24 (MC-Measure's
//                                order); then its patch, bridged as MC-Measure bridges
#pragma once
#include "biome.hpp"
#include "flood.hpp"

namespace octavian {

inline uint64_t voronoi_sha(uint64_t seed) {
    static constexpr uint32_t K[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
        0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
        0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
        0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
        0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
        0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    static constexpr uint32_t B[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                      0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    auto rotr = [](uint32_t x, int k) { return (x >> k) | (x << (32 - k)); };
    uint32_t m[64] = {};
    m[0] = __builtin_bswap32(uint32_t(seed));
    m[1] = __builtin_bswap32(uint32_t(seed >> 32));
    m[2] = 0x80000000;
    m[15] = 0x40;
    for (int i = 16; i < 64; i++) {
        m[i] = m[i - 7] + m[i - 16];
        uint32_t x = m[i - 15];
        m[i] += rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3);
        x = m[i - 2];
        m[i] += rotr(x, 17) ^ rotr(x, 19) ^ (x >> 10);
    }
    uint32_t a[8];
    for (int i = 0; i < 8; i++) a[i] = B[i];
    for (int i = 0; i < 64; i++) {
        uint32_t x = a[7] + K[i] + m[i];
        x += rotr(a[4], 6) ^ rotr(a[4], 11) ^ rotr(a[4], 25);
        x += (a[4] & a[5]) ^ (~a[4] & a[6]);
        uint32_t y = rotr(a[0], 2) ^ rotr(a[0], 13) ^ rotr(a[0], 22);
        y += (a[0] & a[1]) ^ (a[0] & a[2]) ^ (a[1] & a[2]);
        a[7] = a[6];
        a[6] = a[5];
        a[5] = a[4];
        a[4] = a[3] + x;
        a[3] = a[2];
        a[2] = a[1];
        a[1] = a[0];
        a[0] = x + y;
    }
    a[0] += B[0];
    a[1] += B[1];
    return __builtin_bswap32(a[0]) | (uint64_t(__builtin_bswap32(a[1])) << 32);
}
inline uint64_t lcg_step(uint64_t s, uint64_t salt) { return s * (s * 6364136223846793005ULL + 1442695040888963407ULL) + salt; }
// the 1:4 cell whose biome the block (x, y, z) takes
inline void voronoi_cell(uint64_t sha, int x, int y, int z, int &x4, int &y4, int &z4) {
    x -= 2;
    y -= 2;
    z -= 2;
    const int pX = x >> 2, pY = y >> 2, pZ = z >> 2, dx = (x & 3) * 10240, dy = (y & 3) * 10240, dz = (z & 3) * 10240;
    uint64_t dmin = UINT64_MAX;
    x4 = pX;
    y4 = pY;
    z4 = pZ;
    for (int i = 0; i < 8; i++) {
        const int bx = (i & 4) != 0, by = (i & 2) != 0, bz = (i & 1) != 0, cx = pX + bx, cy = pY + by, cz = pZ + bz;
        uint64_t s = sha;
        s = lcg_step(s, int64_t(cx));
        s = lcg_step(s, int64_t(cy));
        s = lcg_step(s, int64_t(cz));
        s = lcg_step(s, int64_t(cx));
        s = lcg_step(s, int64_t(cy));
        s = lcg_step(s, int64_t(cz));
        int rx = int(((s >> 24) & 1023) - 512) * 36;
        s = lcg_step(s, sha);
        int ry = int(((s >> 24) & 1023) - 512) * 36;
        s = lcg_step(s, sha);
        int rz = int(((s >> 24) & 1023) - 512) * 36;
        rx += dx - 40 * 1024 * bx;
        ry += dy - 40 * 1024 * by;
        rz += dz - 40 * 1024 * bz;
        const uint64_t d = rx * uint64_t(rx) + ry * uint64_t(ry) + rz * uint64_t(rz);
        if (d < dmin) {
            dmin = d;
            x4 = cx;
            y4 = cy;
            z4 = cz;
        }
    }
}
// the biome of the 1:4 cell (x, qy, z), exact
inline int cell_biome(Sampler &s, int x, int qy, int z) {
    int64_t q[6];
    s.climate(x, qy, z, q);
    return Biomes::get().biome(q, surface_only(qy * 4));
}
inline int block_biome(Sampler &s, uint64_t sha, int x, int y, int z) {
    int x4, y4, z4;
    voronoi_cell(sha, x, y, z, x4, y4, z4);
    return cell_biome(s, x4, y4, z4);
}

struct Measured {
    int biome = -1;
    int start_x = 0, start_z = 0;
    Area area;
    uint64_t ties[2] = {};
    uint64_t blocks2() const { return area.cells * 16; }
};

// MC-Measure SEED X Z [LB] [Y]. Every cell is a lookup of its own; the game in play settles an exact tie of two biomes
// by what its thread looked up before. ties: for a cave biome also the count if every such tie went against it
// (ties[0]) and if every one went to it (ties[1])
inline Measured measure(uint64_t seed, World world, int bx, int by, int bz, uint64_t max_cells = 300000000ULL,
                        bool ties = false) {
    Sampler s(seed, world);
    const int qy = by >> 2;
    Measured m;
    m.biome = block_biome(s, voronoi_sha(seed), bx, by, bz);
    int sx = bx >> 2, sz = bz >> 2;
    if (cell_biome(s, sx, qy, sz) != m.biome) {
        bool found = false;
        for (int r = 1; r <= 24 && !found; r++)
            for (int dx = -r; dx <= r && !found; dx++)
                for (int dz = -r; dz <= r && !found; dz++) {
                    if (std::abs(dx) != r && std::abs(dz) != r) continue;
                    if (cell_biome(s, sx + dx, qy, sz + dz) == m.biome) {
                        sx += dx;
                        sz += dz;
                        found = true;
                    }
                }
        if (!found) m.biome = cell_biome(s, sx, qy, sz);
    }
    m.start_x = sx;
    m.start_z = sz;
    const Target t(m.biome, by);
    const Biomes &B = Biomes::get();
    m.area = exact_flood([&](int x, int z) { return t.state(s, x, z); }, sx, sz, max_cells);
    if (ties && !t.surface && !t.bridge)
        for (int k : {0, 1})
            m.ties[k] = exact_flood(
                            [&](int x, int z) {
                                int64_t q[6], own = INT64_MAX;
                                s.climate(x, qy, z, q);
                                int64_t rest = B.surface_distance(q);
                                for (const Leaf &l : B.cave_leaves) {
                                    int64_t &d = l.biome == m.biome ? own : rest;
                                    d = std::min(d, B.distance(l, q));
                                }
                                return own < rest || (k && own == rest) ? 2 : 0;
                            },
                            sx, sz, max_cells)
                            .cells;
    return m;
}
}
