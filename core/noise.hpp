// core/noise.hpp: the overworld climate noise of Minecraft 26.4 with the game's exact values, for the default world
// type (SB) and large biomes (LB). No cubiomes code or types (tools/validate compares every value with cubiomes).
// Since 26.3 the game adds a noise up in floats; only the coordinates are doubles. The compiler must not fuse those sums
// (-ffp-contract=off), or about 1 cell in 100 gets a climate value that is 1 off.
//   Random       the xoroshiro128++ of the game (seeded as RandomSupport.upgradeSeedTo128bit)
//   Perlin       ImprovedNoise: init from a Random (offsets, then the permutation); value: the game's float; sample: the
//                same in doubles, for the gates, cuts and looks, which only choose
//   NormalNoise  two stacks of octaves (stack B sampled at x 337/331); octave j of a stack is octave number oct[j]; sample
//                and sample_part are the game's floats, added up in its order
//   Sampler      a seed's six noises, made on first use (the permutations built in vector lanes, fastinit.hpp)
//   perlin_bound the most an octave can give at (0, 0, 0), from its offsets alone (RNG only, no permutation);
//                perlin_bound_at the same at (x, 0, z)
//   perlin_var   the variance of an octave at a point over its random gradients
#pragma once
#include "worldgen_data.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>

namespace octavian {

inline uint64_t mix(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
constexpr uint64_t GOLDEN = 0x9e3779b97f4a7c15ULL, SILVER = 0x6a09e667f3bcc909ULL;

struct Random {
    uint64_t a, b;
    explicit Random(uint64_t seed) {
        seed ^= SILVER;
        a = mix(seed);
        b = mix(seed + GOLDEN);
    }
    Random(uint64_t a_, uint64_t b_) : a(a_), b(b_) {}
    Random() : a(0), b(0) {}
    uint64_t next() {
        const uint64_t result = std::rotl(a + b, 17) + a;
        b ^= a;
        a = std::rotl(a, 49) ^ b ^ (b << 21);
        b = std::rotl(b, 28);
        return result;
    }
    double uniform() { return (next() >> 11) * 0x1p-53; }
    uint32_t bounded(uint32_t n) {
        uint64_t r = uint64_t(uint32_t(next())) * n;
        if (uint32_t(r) < n)
            while (uint32_t(r) < uint32_t(-n) % n) r = uint64_t(uint32_t(next())) * n;
        return uint32_t(r >> 32);
    }
};

inline double fade(double t) { return t * t * t * (t * (t * 6. - 15.) + 10.); }
inline float fade(float t) { return t * t * t * (t * (t * 6.f - 15.f) + 10.f); }
template <class T> inline T interpolate(T t, T a, T b) { return a + t * (b - a); }
inline double gradient(unsigned h, double x, double y, double z) {
    // The game's 16 gradients (with its four duplicates); components are 0 or +-1, so the products are exact and the
    // zero term never changes a sum: branch-free and bit-identical to the two-term forms.
    static constexpr double gx[16] = {1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0, 1, 0, -1, 0};
    static constexpr double gy[16] = {1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1};
    static constexpr double gz[16] = {0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1, 0, 1, 0, -1};
    h &= 15;
    return gx[h] * x + gy[h] * y + gz[h] * z;
}
inline float gradientf(unsigned h, float x, float y, float z) {
    static constexpr float gx[16] = {1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0, 1, 0, -1, 0};
    static constexpr float gy[16] = {1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1};
    static constexpr float gz[16] = {0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1, 0, 1, 0, -1};
    h &= 15;
    return gx[h] * x + gy[h] * y + gz[h] * z;
}
// the game's wrap of a coordinate far out (PerlinNoise.wrap): the lattice repeats every 256 cells, so only the rounding differs
inline double wrap_far(double x) {
    return x >= -16777215.999999996 && x < 16777215.999999996 ? x : x - std::floor(x / 33554432. + .5) * 33554432.;
}

struct Perlin {
    std::array<uint8_t, 256> permutation;
    double ox, oy, oz, frequency, weight;
    double fy, vy;
    float gy, gty; // fy and its fade as the game has them
    int iy;
    void init(Random r, double f, double w) {
        ox = r.uniform() * 256;
        oy = r.uniform() * 256;
        oz = r.uniform() * 256;
        frequency = f;
        weight = w;
        for (int i = 0; i < 256; i++) permutation[i] = uint8_t(i);
        for (int i = 0; i < 256; i++) std::swap(permutation[i], permutation[i + r.bounded(256 - i)]);
        finish();
    }
    void finish() {
        iy = int(std::floor(oy));
        fy = oy - std::floor(oy);
        vy = fade(fy);
        gy = float(fy);
        gty = fade(gy);
    }
    double sample(double x, double y, double z) const {
        x += ox;
        z += oz;
        const double bx = std::floor(x), bz = std::floor(z);
        const int ix = int(bx), iz = int(bz);
        int jy = iy;
        x -= bx;
        z -= bz;
        double dy = fy, ty = vy;
        if (y != 0) {
            y += oy;
            const double by = std::floor(y);
            jy = int(by);
            dy = y - by;
            ty = fade(dy);
        }
        auto hash = [&](int dx, int dyy, int dz) {
            const int a = permutation[(ix + dx) & 255];
            const int b = permutation[(a + jy + dyy) & 255];
            return permutation[(b + iz + dz) & 255];
        };
        const double tx = fade(x), tz = fade(z);
        const double zlo =
            interpolate(ty, interpolate(tx, gradient(hash(0, 0, 0), x, dy, z), gradient(hash(1, 0, 0), x - 1, dy, z)),
                        interpolate(tx, gradient(hash(0, 1, 0), x, dy - 1, z), gradient(hash(1, 1, 0), x - 1, dy - 1, z)));
        const double zhi = interpolate(
            ty, interpolate(tx, gradient(hash(0, 0, 1), x, dy, z - 1), gradient(hash(1, 0, 1), x - 1, dy, z - 1)),
            interpolate(tx, gradient(hash(0, 1, 1), x, dy - 1, z - 1), gradient(hash(1, 1, 1), x - 1, dy - 1, z - 1)));
        return interpolate(tz, zlo, zhi);
    }
    float value(double x, double y, double z) const {
        x = wrap_far(x) + ox;
        z = wrap_far(z) + oz;
        const double bx = std::floor(x), bz = std::floor(z);
        const int ix = int(bx), iz = int(bz);
        int jy = iy;
        const float dx = float(x - bx), dz = float(z - bz);
        float dy = gy, ty = gty;
        if (y != 0) {
            y = wrap_far(y) + oy;
            const double by = std::floor(y);
            jy = int(by);
            dy = float(y - by);
            ty = fade(dy);
        }
        const int a = permutation[ix & 255] + jy, b = permutation[(ix + 1) & 255] + jy;
        const int aa = permutation[a & 255] + iz, ab = permutation[(a + 1) & 255] + iz, ba = permutation[b & 255] + iz,
                  bb = permutation[(b + 1) & 255] + iz;
        const float tx = fade(dx), tz = fade(dz);
        auto plane = [&](int k, float z1) {
            return interpolate(ty,
                               interpolate(tx, gradientf(permutation[(aa + k) & 255], dx, dy, z1),
                                           gradientf(permutation[(ba + k) & 255], dx - 1.f, dy, z1)),
                               interpolate(tx, gradientf(permutation[(ab + k) & 255], dx, dy - 1.f, z1),
                                           gradientf(permutation[(bb + k) & 255], dx - 1.f, dy - 1.f, z1)));
        };
        return interpolate(tz, plane(0, dz), plane(1, dz - 1.f));
    }
};

// The most |octave| can be anywhere (y = 0 planes included), from its offsets: per lattice corner the largest |g . d|
// over the gradients, weighted by the fade products. RNG only: the permutation is never made.
// the most the octave can give at the input (x, 0, z) (its gradients unknown: only its offsets, from the RNG)
inline double perlin_bound_at(Random r, double x, double z) {
    const double ox = r.uniform() * 256 + x, oy = r.uniform() * 256, oz = r.uniform() * 256 + z;
    const double f[3] = {ox - std::floor(ox), oy - std::floor(oy), oz - std::floor(oz)},
                 t[3] = {fade(f[0]), fade(f[1]), fade(f[2])};
    double b = 0;
    for (int c = 0; c < 8; c++) {
        double d[3], w = 1;
        for (int k = 0; k < 3; k++) {
            const int e = (c >> k) & 1;
            d[k] = std::fabs(f[k] - e);
            w *= e ? t[k] : 1 - t[k];
        }
        b += w * std::max({d[0] + d[1], d[0] + d[2], d[1] + d[2]});
    }
    return b;
}
inline double perlin_bound(Random r) { // (at the input (0, 0, 0))
    const double ox = r.uniform() * 256, oy = r.uniform() * 256, oz = r.uniform() * 256;
    const double f[3] = {ox - std::floor(ox), oy - std::floor(oy), oz - std::floor(oz)},
                 t[3] = {fade(f[0]), fade(f[1]), fade(f[2])};
    double b = 0;
    for (int c = 0; c < 8; c++) {
        double d[3], w = 1;
        for (int k = 0; k < 3; k++) {
            const int e = (c >> k) & 1;
            d[k] = std::fabs(f[k] - e);
            w *= e ? t[k] : 1 - t[k];
        }
        b += w * std::max({d[0] + d[1], d[0] + d[2], d[1] + d[2]});
    }
    return b;
}
// The variance of an octave at cell fractions (fx, fy, fz) over its random gradients: the eight corners are
// independent, E[g g^T] = diag(0.625, 0.75, 0.625), and the fade weights factor per axis.
inline double perlin_var(double fx, double fy, double fz) {
    auto ax = [](double f, double &W, double &S) {
        const double t = fade(f), a = (1 - t) * (1 - t), b = t * t;
        W = a + b;
        S = a * f * f + b * (f - 1) * (f - 1);
    };
    double Wx, Sx, Wy, Sy, Wz, Sz;
    ax(fx, Wx, Sx);
    ax(fy, Wy, Sy);
    ax(fz, Wz, Sz);
    return 0.625 * Sx * Wy * Wz + 0.75 * Wx * Sy * Wz + 0.625 * Wx * Wy * Sz;
}

enum World { SB = 0, LB = 1 };
enum Channel { Temperature, Humidity, Continentalness, Erosion, Shift, Weirdness };
inline constexpr const char *CHANNEL_NAMES[6] = {"temperature", "humidity", "continentalness", "erosion", "shift", "weirdness"};
struct NoiseConfig {
    uint64_t a, b;
    int first, len;
    double amplitude[9];
    double base;
};
// md5 of the noise's name (minecraft:temperature, ..._large; vegetation = humidity; offset = shift; ridge = weirdness); its
// first octave, amplitudes and base_amplitude (data/minecraft/worldgen/noise/*.json)
inline constexpr NoiseConfig CONFIGS[2][6] = {
    {{0x5c7e6b29735f0d7fULL, 0xf7d86f1bbc734988ULL, -10, 6, {1.5, 0, 1, 0, 0, 0}, 1.2453007926713473},
     {0x81bb4d22e8dc168eULL, 0xf1c8b4bea16303cdULL, -8, 6, {1, 1, 0, 0, 0, 0}, 0.9494731054427978},
     {0x83886c9d0ae3a662ULL, 0xafa638a61b42e8adULL, -9, 9, {1, 1, 2, 2, 2, 1, 1, 1, 1}, 0.8880832896205223},
     {0xd02491e6058f6fd8ULL, 0x4792512c94c17a80ULL, -9, 5, {1, 1, 0, 1, 1}, 1.063180125160734},
     {0x080518cf6af25384ULL, 0x3f3dfb40a54febd5ULL, -3, 4, {1, 1, 1, 0}, 0.9381732587751005},
     {0xefc8ef4d36102b34ULL, 0x1beeeb324a0f24eaULL, -7, 6, {1, 2, 1, 0, 0, 0}, 0.9147152149950137}},
    {{0x944b0073edf549dbULL, 0x4ff44347e9d22b96ULL, -12, 6, {1.5, 0, 1, 0, 0, 0}, 1.2453007926713473},
     {0x71b8ab943dbd5301ULL, 0xbb63ddcf39ff7a2bULL, -10, 6, {1, 1, 0, 0, 0, 0}, 0.9494731054427978},
     {0x9a3f51a113fce8dcULL, 0xee2dbd157e5dcdadULL, -11, 9, {1, 1, 2, 2, 2, 1, 1, 1, 1}, 0.8880832896205223},
     {0x8c984b1f8702a951ULL, 0xead7b1f92bae535fULL, -11, 5, {1, 1, 0, 1, 1}, 1.063180125160734},
     {0x080518cf6af25384ULL, 0x3f3dfb40a54febd5ULL, -3, 4, {1, 1, 1, 0}, 0.9381732587751005},
     {0xefc8ef4d36102b34ULL, 0x1beeeb324a0f24eaULL, -7, 6, {1, 2, 1, 0, 0, 0}, 0.9147152149950137}}};
// md5 of "octave_N", N = -12 .. 0
inline constexpr uint64_t OCTAVE_SALT[13][2] = {
    {0xb198de63a8012672ULL, 0x7b84cad43ef7b5a8ULL}, {0x0fd787bfbc403ec3ULL, 0x74a4a31ca21b48b8ULL},
    {0x36d326eed40efeb2ULL, 0x5be9ce18223c636aULL}, {0x082fe255f8be6631ULL, 0x4e96119e22dedc81ULL},
    {0x0ef68ec68504005eULL, 0x48b6bf93a2789640ULL}, {0xf11268128982754fULL, 0x257a1d670430b0aaULL},
    {0xe51c98ce7d1de664ULL, 0x5f9478a733040c45ULL}, {0x6d7b49e7e429850aULL, 0x2e3063c622a24777ULL},
    {0xbd90d5377ba1b762ULL, 0xc07317d419a7548dULL}, {0x53d39c6752dac858ULL, 0xbcd1c5a80ab65b3eULL},
    {0xb4a24d7a84e7677bULL, 0x023ff9668e89b5c4ULL}, {0xdffa22b534c5f608ULL, 0xb9b67517d3665ca9ULL},
    {0xd50708086cef4d7cULL, 0x6e1651ecc7f43309ULL}};
inline const uint64_t *octave_salt(int octave) { return OCTAVE_SALT[octave + 12]; }

// One noise's octaves in the game's order: for each stack, the octaves with a nonzero amplitude.
struct OctavePlan {
    int n = 0, number[9]; // octave numbers (-12 .. 0)
    double frequency[9], weight[9];
    double factor = 0;
    // the game's: weight times factor, as it works them out (NormalNoise.computeNormalizationFactor)
    float amplitude[9];
    explicit OctavePlan(const NoiseConfig &c) {
        double f = std::ldexp(1., c.first), w = double(1 << (c.len - 1)) / ((1 << c.len) - 1);
        for (int i = 0; i < c.len; i++, f *= 2, w *= .5)
            if (c.amplitude[i]) {
                number[n] = c.first + i;
                frequency[n] = f;
                weight[n] = w * c.amplitude[i];
                n++;
            }
        int lo = 0, hi = c.len - 1;
        while (!c.amplitude[lo]) lo++;
        while (!c.amplitude[hi]) hi--;
        const int span = hi - lo + 1;
        factor = (5. * span) / (3. * (span + 1));
        double a = c.base * (std::ldexp(1., c.len - 1) / (std::ldexp(1., c.len) - 1.)), sum = 0, var = 0, amp[9];
        for (int i = 0, j = 0; i < c.len; i++, a *= .5)
            if (c.amplitude[i]) {
                amp[j] = a * c.amplitude[i];
                sum += amp[j];
                const double d = 0.2702247831245211 * amp[j];
                var += d * d;
                j++;
            }
        const double norm = sum * 0.3333333333333333 / (std::sqrt(var) * std::sqrt(2.));
        for (int j = 0; j < n; j++) amplitude[j] = float(norm * amp[j]);
    }
    int index_of(int octave) const {
        for (int j = 0; j < n; j++)
            if (number[j] == octave) return j;
        return -1;
    }
};

struct NormalNoise {
    Perlin octave[2][9];
    int n = 0;
    double factor = 0;
    float amplitude[9];
    void plan(const OctavePlan &p) {
        n = p.n;
        factor = p.factor;
        for (int j = 0; j < n; j++) amplitude[j] = p.amplitude[j];
    }
    float sample(double x, double y, double z) const { return sum(x, y, z, 0, n); }
    // the part of it from the octave indices [j0, j1) of both stacks, at y = 0
    float sample_part(double x, double z, int j0, int j1) const { return sum(x, 0, z, j0, j1); }

private:
    float sum(double x, double y, double z, int j0, int j1) const {
        const double bx = x * (337. / 331.), by = y * (337. / 331.), bz = z * (337. / 331.);
        float v = 0;
        for (int j = j0; j < j1; j++) { // (an octave of stack A, then stack B's)
            const Perlin &a = octave[0][j], &b = octave[1][j];
            const double f = a.frequency;
            v += amplitude[j] * a.value(x * f, y * f, z * f);
            v += amplitude[j] * b.value(bx * f, by * f, bz * f);
        }
        return v;
    }
};

// The two stacks' RNGs of a noise: stack s's octave of number k is seeded Random(ra[s] ^ salt_k.lo, rb[s] ^ salt_k.hi).
struct NoiseRoots {
    uint64_t ra[2], rb[2];
};
inline NoiseRoots noise_roots(uint64_t a, uint64_t b, const NoiseConfig &c) {
    Random r(a ^ c.a, b ^ c.b);
    NoiseRoots out;
    for (int side = 0; side < 2; side++) {
        out.ra[side] = r.next();
        out.rb[side] = r.next();
    }
    return out;
}
inline Random octave_random(const NoiseRoots &r, int side, int octave) {
    const uint64_t *s = octave_salt(octave);
    return Random(r.ra[side] ^ s[0], r.rb[side] ^ s[1]);
}
// The world seed's two halves (xSetSeed, then two nextLongs)
inline void world_halves(uint64_t seed, uint64_t &a, uint64_t &b) {
    Random r(seed);
    a = r.next();
    b = r.next();
}
}
