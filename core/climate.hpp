// core/climate.hpp: a seed's six noises (made on first use) and the climate of a 1:4 cell in the arithmetic of Minecraft 26.4
// (Climate.Sampler.sample; the same since 26.3): the shift moves the point, then temperature, humidity, continentalness,
// erosion and weirdness at y = 0 there, and the depth from the terrain's spline of (C, E, peaks-and-valleys, W) and the
// cell's height. All in floats but for the coordinates. q[6] is the tree's order: T, H, C, E, depth, W, as int64(10000 * value).
#pragma once
#include "fastinit.hpp"

namespace octavian {

inline int64_t fixed(float v) { return int64_t(10000.f * v); }
// the terrain's spline (CubicSpline), v: C, E, peaks and valleys, W
inline float spline(int index, const float *v) {
    const auto &s = splines[index];
    if (s.n == 0) return s.value;
    const float x = v[s.axis];
    const int last = s.n - 1;
    if (x <= s.x[0] || x >= s.x[last]) {
        const int k = x <= s.x[0] ? 0 : last;
        const float y = spline(s.child[k], v);
        return s.slope[k] == 0.f ? y : y + s.slope[k] * (x - s.x[k]);
    }
    int k = 1;
    while (k < last && x >= s.x[k]) k++;
    const float a = spline(s.child[k - 1], v), b = spline(s.child[k], v), width = s.x[k] - s.x[k - 1],
                t = (x - s.x[k - 1]) / width;
    return interpolate(t, a, b) + t * (1.f - t) * interpolate(t, s.slope[k - 1] * width - (b - a), -s.slope[k] * width + (b - a));
}
inline float terrain(float c, float e, float w) {
    const float v[] = {c, e, (std::fabs(std::fabs(w) + -0.6666667f) + -0.33333334f) * -3.f, w};
    return spline(0, v);
}
// the tree's depth parameter at quart height qy, from the spline's value
inline float depth_at(float terrain, int qy) {
    return (1.5f + float(std::clamp(qy * 4, -64, 320) + 64) * -0.0078125f) + (terrain + -0.50375f);
}

struct Sampler;
// (synthetic worlds: core/gpu/synthcard.h fills the noises of their seeds)
inline void (*sampler_hook)(Sampler &, uint64_t) = nullptr;
struct Sampler {
    World world = SB;
    uint64_t a = 0, b = 0;
    NormalNoise noise[6];
    bool ready[6] = {};
    uint32_t built[6] = {}; // octave (side, j) is made: bit side * 9 + j
    Sampler() = default;
    Sampler(uint64_t seed, World w) { reset(seed, w); }
    void reset(uint64_t seed, World w) {
        world = w;
        world_halves(seed, a, b);
        for (int c = 0; c < 6; c++) {
            ready[c] = false;
            built[c] = 0;
        }
        if (sampler_hook) sampler_hook(*this, seed);
    }
    const NoiseConfig &config(Channel c) const { return CONFIGS[world][c]; }

    // the octaves (side, j) of a noise not made yet among `want` (bits side * 9 + j), the permutations in vector lanes.
    // Every octave has its own RNG (the noise's root for its stack, salted by the octave), so any subset can be made in
    // any order.
    void build_bits(Channel c, uint32_t want) {
        want &= ~built[c];
        if (!want) return;
        const NoiseConfig &cf = config(c);
        const OctavePlan plan(cf);
        const NoiseRoots roots = noise_roots(a, b, cf);
        NormalNoise &N = noise[c];
        Perlin *ps[18];
        Random rs[18] = {Random(0, 0), Random(0, 0), Random(0, 0), Random(0, 0), Random(0, 0), Random(0, 0),
                         Random(0, 0), Random(0, 0), Random(0, 0), Random(0, 0), Random(0, 0), Random(0, 0),
                         Random(0, 0), Random(0, 0), Random(0, 0), Random(0, 0), Random(0, 0), Random(0, 0)};
        double fs[18], ws[18];
        int m = 0;
        for (int side = 0; side < 2; side++)
            for (int j = 0; j < plan.n; j++) {
                if (!(want >> (side * 9 + j) & 1)) continue;
                ps[m] = &N.octave[side][j];
                rs[m] = octave_random(roots, side, plan.number[j]);
                fs[m] = plan.frequency[j];
                ws[m] = plan.weight[j];
                m++;
            }
        fastinit::init_many(ps, rs, fs, ws, m);
        built[c] |= want;
        N.plan(plan);
        const uint32_t all = ((1u << plan.n) - 1) | (((1u << plan.n) - 1) << 9);
        ready[c] = (built[c] & all) == all;
    }
    void build(Channel c) { build_bits(c, 0x3ffff); }
    // octaves made elsewhere (in lanes across seeds, engines/origin.cpp): mark them made
    void mark(Channel c, uint32_t bits) {
        const OctavePlan plan(config(c));
        built[c] |= bits;
        noise[c].plan(plan);
        const uint32_t all = ((1u << plan.n) - 1) | (((1u << plan.n) - 1) << 9);
        ready[c] = (built[c] & all) == all;
    }
    const NormalNoise &get(Channel c) {
        if (!ready[c]) build(c);
        return noise[c];
    }
    void build_all() {
        for (int c = 0; c < 6; c++) get(Channel(c));
    }

    // the shifted position of quart (x, z)
    void shifted(double x, double z, double &px, double &pz) {
        const NormalNoise &sh = get(Shift);
        px = x + sh.sample(x, 0, z) * 4.f;
        pz = z + sh.sample(z, x, 0) * 4.f;
    }
    // v = T, H, C, E, W at quart (x, z)
    void values(int x, int z, float v[5]) {
        double px, pz;
        shifted(x, z, px, pz);
        v[2] = get(Continentalness).sample(px, 0, pz);
        v[3] = get(Erosion).sample(px, 0, pz);
        v[4] = get(Weirdness).sample(px, 0, pz);
        v[0] = get(Temperature).sample(px, 0, pz);
        v[1] = get(Humidity).sample(px, 0, pz);
    }
    // q = T, H, C, E, depth, W (x 10000) at quart (x, qy, z)
    void climate(int x, int qy, int z, int64_t q[6]) {
        float v[5];
        values(x, z, v);
        const float d = depth_at(terrain(v[2], v[3], v[4]), qy);
        q[0] = fixed(v[0]);
        q[1] = fixed(v[1]);
        q[2] = fixed(v[2]);
        q[3] = fixed(v[3]);
        q[4] = fixed(d);
        q[5] = fixed(v[4]);
    }
};
}
