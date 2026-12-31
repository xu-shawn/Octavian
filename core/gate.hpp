// core/gate.hpp: seed numbering and the phase gate.
//
// Seeds: index k of a run is a seed by a scheme:
//   ap        (k G) ^ X with G = 0x9e3779b97f4a7c15, X = 0x6a09e667f3bcc909: the seed's Random mixes t = k G and
//             t + G, and t + G is index k+1's t, so a block of indices needs one mix per seed
//   splitmix  mix(k) (splitmix64(START + k))
//   direct    k itself
//
// Gate: each layer is one octave of one climate noise; a seed passes when, in both noise stacks, the octave's y-phase
// (the fraction of its y offset, where the plane y = 0 cuts its lattice) is within HALF of CENTRE (circularly). An
// octave swings most at mid-cell (0.5), least on a lattice plane (0). Phases are the low 45 bits of the 53 that
// nextDouble uses (the fraction of 256 u, exactly). The test is RNG only: no permutation is made.
//   pass(seed)       scalar reference
//   run(first, n)    the indices in [first, first + n) that pass: 8 seeds a step in AVX2, every layer after the first
//                    on the packed survivors of the one before
#pragma once
#include "noise.hpp"
#include <immintrin.h>
#include <string>
#include <vector>

namespace octavian {

enum class Scheme { AP, SPLITMIX, DIRECT };
inline Scheme scheme_of(const std::string &s) {
    return s == "splitmix" ? Scheme::SPLITMIX : s == "direct" ? Scheme::DIRECT : Scheme::AP;
}
inline const char *scheme_name(Scheme s) { return s == Scheme::SPLITMIX ? "splitmix" : s == Scheme::DIRECT ? "direct" : "ap"; }
inline uint64_t seed_of(Scheme s, uint64_t k) {
    return s == Scheme::AP ? (k * GOLDEN) ^ SILVER : s == Scheme::SPLITMIX ? mix(k) : k;
}

constexpr uint64_t PHASE_ONE = 1ULL << 45, PHASE_MASK = PHASE_ONE - 1;
struct GateLayer {
    Channel channel;
    int octave;
    double centre, half;
    uint64_t c45 = 0, h45 = 0; // centre and half in units of 2^-45
};

// the 32-bit lane order that packs the set 64-bit lanes of a 4-bit mask to the front
struct PackTable {
    alignas(32) int32_t idx[16][8];
    constexpr PackTable() : idx{} {
        for (int m = 0; m < 16; m++) {
            int k = 0;
            for (int j = 0; j < 4; j++)
                if (m >> j & 1) {
                    idx[m][2 * k] = 2 * j;
                    idx[m][2 * k + 1] = 2 * j + 1;
                    k++;
                }
        }
    }
};
inline constexpr PackTable GATE_PACK{};

struct Gate {
    World world = SB;
    std::vector<GateLayer> layers;
    void add(Channel c, int octave, double centre, double half) {
        GateLayer l{c, octave, centre, half};
        l.c45 = uint64_t(std::llround((centre - std::floor(centre)) * double(PHASE_ONE))) & PHASE_MASK;
        l.h45 = uint64_t(std::max(0.0, std::min(0.5, half)) * double(PHASE_ONE));
        for (auto &o : layers)
            if (o.channel == c && o.octave == octave && o.c45 == l.c45) {
                if (l.h45 < o.h45) o = l;
                return;
            } // (one window an octave: the narrower)
        layers.push_back(l);
    }
    // the share of seeds that pass (the stacks and layers are independent; tied octaves of one noise are not, see
    // docs/DESIGN.md: a profile should not gate two of them)
    double share() const {
        double p = 1;
        for (const auto &l : layers) p *= 4 * std::min(0.5, l.half) * std::min(0.5, l.half);
        return p;
    }

    static bool within(uint64_t v, uint64_t c, uint64_t h) {
        uint64_t d = v > c ? v - c : c - v;
        if (d > PHASE_ONE / 2) d = PHASE_ONE - d;
        return d <= h;
    }
    // the y-phase (45-bit fraction) of an octave in stack `side`, from the world halves
    static uint64_t phase(uint64_t lo, uint64_t hi, World w, Channel c, int octave, int side) {
        const NoiseRoots r = noise_roots(lo, hi, CONFIGS[w][c]);
        Random o = octave_random(r, side, octave);
        o.next();
        return (o.next() >> 11) & PHASE_MASK;
    }
    bool pass(uint64_t seed) const {
        uint64_t lo, hi;
        world_halves(seed, lo, hi);
        for (const auto &l : layers)
            for (int side = 0; side < 2; side++)
                if (!within(phase(lo, hi, world, l.channel, l.octave, side), l.c45, l.h45)) return false;
        return true;
    }

    // ---- AVX2
    static __m256i rotl(__m256i a, int k) { return _mm256_or_si256(_mm256_slli_epi64(a, k), _mm256_srli_epi64(a, 64 - k)); }
    static __m256i next(__m256i &a, __m256i &b) { // xoroshiro128++, four lanes
        const __m256i r = _mm256_add_epi64(rotl(_mm256_add_epi64(a, b), 17), a);
        b = _mm256_xor_si256(b, a);
        a = _mm256_xor_si256(_mm256_xor_si256(rotl(a, 49), b), _mm256_slli_epi64(b, 21));
        b = rotl(b, 28);
        return r;
    }
    static __m256i mul64(__m256i a, __m256i b) { // low 64 bits of a * b
        const __m256i ll = _mm256_mul_epu32(a, b);
        const __m256i cross =
            _mm256_add_epi64(_mm256_mul_epu32(_mm256_srli_epi64(a, 32), b), _mm256_mul_epu32(a, _mm256_srli_epi64(b, 32)));
        return _mm256_add_epi64(ll, _mm256_slli_epi64(cross, 32));
    }
    static __m256i vmix(__m256i x) {
        x = mul64(_mm256_xor_si256(x, _mm256_srli_epi64(x, 30)), _mm256_set1_epi64x((long long)0xbf58476d1ce4e5b9ULL));
        x = mul64(_mm256_xor_si256(x, _mm256_srli_epi64(x, 27)), _mm256_set1_epi64x((long long)0x94d049bb133111ebULL));
        return _mm256_xor_si256(x, _mm256_srli_epi64(x, 31));
    }
    // 4 lanes of one layer: mask of the lanes whose both stacks are within the window
    int test4(__m256i lo, __m256i hi, const GateLayer &l) const {
        const NoiseConfig &c = CONFIGS[world][l.channel];
        const uint64_t *salt = octave_salt(l.octave);
        __m256i a = _mm256_xor_si256(lo, _mm256_set1_epi64x((long long)c.a)),
                b = _mm256_xor_si256(hi, _mm256_set1_epi64x((long long)c.b));
        const __m256i r0a = next(a, b), r0b = next(a, b), r1a = next(a, b), r1b = next(a, b);
        const __m256i M = _mm256_set1_epi64x((long long)PHASE_MASK), C = _mm256_set1_epi64x((long long)l.c45),
                      H = _mm256_set1_epi64x((long long)(l.h45 + 1));
        const __m256i HALF = _mm256_set1_epi64x((long long)(PHASE_ONE / 2)), ONE = _mm256_set1_epi64x((long long)PHASE_ONE);
        int mask = 0xf;
        const __m256i ra[2] = {r0a, r1a}, rb[2] = {r0b, r1b};
        for (int side = 0; side < 2; side++) {
            __m256i oa = _mm256_xor_si256(ra[side], _mm256_set1_epi64x((long long)salt[0])),
                    ob = _mm256_xor_si256(rb[side], _mm256_set1_epi64x((long long)salt[1]));
            next(oa, ob);
            const __m256i v = _mm256_and_si256(_mm256_srli_epi64(next(oa, ob), 11), M);
            // circular distance to the centre: |v - c| (values below 2^45, so signed compares are safe), then min(d, 1 - d)
            const __m256i diff = _mm256_sub_epi64(v, C), neg = _mm256_sub_epi64(C, v);
            __m256i d = _mm256_blendv_epi8(diff, neg, _mm256_cmpgt_epi64(C, v));
            d = _mm256_blendv_epi8(d, _mm256_sub_epi64(ONE, d), _mm256_cmpgt_epi64(d, HALF));
            mask &= _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(H, d)));
            if (!mask) break;
        }
        return mask;
    }
    // the world halves of 4 consecutive indices
    void halves4(Scheme s, uint64_t k, __m256i &lo, __m256i &hi) const {
        const __m256i ks = _mm256_add_epi64(_mm256_set1_epi64x((long long)k), _mm256_setr_epi64x(0, 1, 2, 3));
        __m256i a, b;
        // Random(seed): seed ^ X = k G, so a = mix(k G), b = mix((k + 1) G)
        if (s == Scheme::AP) {
            const __m256i t = mul64(ks, _mm256_set1_epi64x((long long)GOLDEN));
            a = vmix(t);
            b = vmix(_mm256_add_epi64(t, _mm256_set1_epi64x((long long)GOLDEN)));
        } else {
            alignas(32) uint64_t sd[4];
            for (int i = 0; i < 4; i++) sd[i] = seed_of(s, k + i) ^ SILVER;
            const __m256i x = _mm256_load_si256((const __m256i *)sd);
            a = vmix(x);
            b = vmix(_mm256_add_epi64(x, _mm256_set1_epi64x((long long)GOLDEN)));
        }
        lo = next(a, b);
        hi = next(a, b);
    }
    // ---- the cascade: one stage per (layer, stack), each over the packed survivors of the one before
    struct Window {
        __m256i lo, hi, c, h;
        bool wraps;
    };
    Window window(const GateLayer &l) const {
        Window w;
        w.wraps = l.c45 < l.h45 || l.c45 + l.h45 >= PHASE_ONE;
        w.lo = _mm256_set1_epi64x((long long)(l.c45 - l.h45));
        w.hi = _mm256_set1_epi64x((long long)(l.c45 + l.h45));
        w.c = _mm256_set1_epi64x((long long)l.c45);
        w.h = _mm256_set1_epi64x((long long)(l.h45 + 1));
        return w;
    }
    // one stack's octave: the lanes whose y-phase is in the window
    static int stack_test(__m256i ra, __m256i rb, const uint64_t *salt, const Window &w) {
        __m256i oa = _mm256_xor_si256(ra, _mm256_set1_epi64x((long long)salt[0])),
                ob = _mm256_xor_si256(rb, _mm256_set1_epi64x((long long)salt[1]));
        next(oa, ob);
        const __m256i v = _mm256_and_si256(_mm256_srli_epi64(next(oa, ob), 11), _mm256_set1_epi64x((long long)PHASE_MASK));
        if (!w.wraps) // lo <= v <= hi (values below 2^45: signed compares are safe)
            return _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_andnot_si256(
                _mm256_or_si256(_mm256_cmpgt_epi64(w.lo, v), _mm256_cmpgt_epi64(v, w.hi)), _mm256_set1_epi64x(-1))));
        const __m256i ONE = _mm256_set1_epi64x((long long)PHASE_ONE), HALF = _mm256_set1_epi64x((long long)(PHASE_ONE / 2));
        __m256i d = _mm256_blendv_epi8(_mm256_sub_epi64(v, w.c), _mm256_sub_epi64(w.c, v), _mm256_cmpgt_epi64(w.c, v));
        d = _mm256_blendv_epi8(d, _mm256_sub_epi64(ONE, d), _mm256_cmpgt_epi64(d, HALF));
        return _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(w.h, d)));
    }
    // the set lanes of v packed to the front (a 4-bit mask of 64-bit lanes), written at dst (4 lanes are written)
    static void pack_store(uint64_t *dst, __m256i v, int mask) {
        _mm256_storeu_si256((__m256i *)dst,
                            _mm256_permutevar8x32_epi32(v, _mm256_load_si256((const __m256i *)GATE_PACK.idx[mask])));
    }
    static __m256i shift1(__m256i a, __m256i b) {
        return _mm256_blend_epi32(_mm256_permute4x64_epi64(a, _MM_SHUFFLE(0, 3, 2, 1)), _mm256_permute4x64_epi64(b, 0), 0xC0);
    }

    // indices in [first, first + n) that pass, appended to out (n a multiple of 8). Blocks of 1024 indices, so the
    // packed arrays stay in the core's own cache (whole chunks spill out of the shared caches when every core gates).
    void run(Scheme s, uint64_t first, int n, std::vector<uint64_t> &out, std::vector<uint64_t> *work = nullptr) const {
        if (layers.empty()) {
            for (int i = 0; i < n; i++) out.push_back(first + i);
            return;
        }
        std::vector<uint64_t> local;
        std::vector<uint64_t> &buf = work ? *work : local;
        constexpr int BLOCK = 1024;
        buf.resize(size_t(BLOCK + 16) * 10);
        for (int b = 0; b < n; b += BLOCK) run_block(s, first + b, std::min(BLOCK, n - b), out, buf.data());
    }
    void run_block(Scheme s, uint64_t first, int n, std::vector<uint64_t> &out, uint64_t *buf) const {
        const size_t W = size_t(1024) + 16;
        // two sets of packed arrays: index, world lo, world hi, the stack-1 roots ra, rb
        uint64_t *A[2][5];
        for (int set = 0; set < 2; set++)
            for (int f = 0; f < 5; f++) A[set][f] = buf + W * (set * 5 + f);
        const NoiseConfig &c0 = CONFIGS[world][layers[0].channel];
        const uint64_t *salt0 = octave_salt(layers[0].octave);
        const Window w0 = window(layers[0]);
        const __m256i CA0 = _mm256_set1_epi64x((long long)c0.a), CB0 = _mm256_set1_epi64x((long long)c0.b);
        int m = 0;
        // stage 0: every index, layer 0, stack 0; two 4-lane groups a step
        const __m256i G4 = _mm256_set1_epi64x((long long)(4 * GOLDEN));
        __m256i T = _mm256_add_epi64(_mm256_set1_epi64x((long long)(first * GOLDEN)),
                                     _mm256_setr_epi64x(0, (long long)GOLDEN, (long long)(2 * GOLDEN), (long long)(3 * GOLDEN)));
        __m256i Mprev = s == Scheme::AP ? vmix(T) : _mm256_setzero_si256();
        for (int k = 0; k < n; k += 8) {
            __m256i a[2], b[2];
            // seed (k G) ^ X: Random mixes t = k G and t + G, and t + G is index k+1's t
            if (s == Scheme::AP) {
                const __m256i T1 = _mm256_add_epi64(T, G4), T2 = _mm256_add_epi64(T1, G4), M1 = vmix(T1), M2 = vmix(T2);
                a[0] = Mprev;
                b[0] = shift1(Mprev, M1);
                a[1] = M1;
                b[1] = shift1(M1, M2);
                Mprev = M2;
                T = T2;
            } else {
                for (int g = 0; g < 2; g++) {
                    alignas(32) uint64_t sd[4];
                    for (int i = 0; i < 4; i++) sd[i] = seed_of(s, first + k + 4 * g + i) ^ SILVER;
                    const __m256i x = _mm256_load_si256((const __m256i *)sd);
                    a[g] = vmix(x);
                    b[g] = vmix(_mm256_add_epi64(x, _mm256_set1_epi64x((long long)GOLDEN)));
                }
            }
            for (int g = 0; g < 2; g++) {
                const __m256i lo = next(a[g], b[g]), hi = next(a[g], b[g]);
                __m256i ra = _mm256_xor_si256(lo, CA0), rb = _mm256_xor_si256(hi, CB0);
                // stack 0's fork; (ra, rb) moves on to stack 1's
                const __m256i f0a = next(ra, rb), f0b = next(ra, rb);
                const int mask = stack_test(f0a, f0b, salt0, w0);
                if (!mask) continue;
                const __m256i idx =
                    _mm256_add_epi64(_mm256_set1_epi64x((long long)(first + k + 4 * g)), _mm256_setr_epi64x(0, 1, 2, 3));
                pack_store(A[0][0] + m, idx, mask);
                pack_store(A[0][1] + m, lo, mask);
                pack_store(A[0][2] + m, hi, mask);
                pack_store(A[0][3] + m, ra, mask);
                pack_store(A[0][4] + m, rb, mask);
                m += __builtin_popcount(mask);
            }
        }
        // stages 1 ..: (layer 0, stack 1), (layer 1, stack 0), (layer 1, stack 1), ...
        int cur = 0;
        const int stages = 2 * int(layers.size());
        for (int st = 1; st < stages && m; st++) {
            const GateLayer &l = layers[st / 2];
            const int side = st & 1;
            const NoiseConfig &c = CONFIGS[world][l.channel];
            const uint64_t *salt = octave_salt(l.octave);
            const Window w = window(l);
            const __m256i CA = _mm256_set1_epi64x((long long)c.a), CB = _mm256_set1_epi64x((long long)c.b);
            const int nxt = cur ^ 1;
            int m2 = 0;
            for (int f = 0; f < 5; f++)
                for (int j = m; j < m + 8; j++) A[cur][f][j] = 0; // (lanes past the end read zeros)
            // two 4-lane groups a step (independent chains for the core to overlap)
            for (int k = 0; k < m; k += 8) {
                __m256i idx[2], lo[2], hi[2], ra[2], rb[2];
                int mask[2];
                for (int g = 0; g < 2; g++) {
                    const int kk = k + 4 * g;
                    idx[g] = _mm256_loadu_si256((const __m256i *)(A[cur][0] + kk));
                    lo[g] = _mm256_loadu_si256((const __m256i *)(A[cur][1] + kk));
                    hi[g] = _mm256_loadu_si256((const __m256i *)(A[cur][2] + kk));
                    if (side) {
                        ra[g] = _mm256_loadu_si256((const __m256i *)(A[cur][3] + kk));
                        rb[g] = _mm256_loadu_si256((const __m256i *)(A[cur][4] + kk));
                    } else {
                        ra[g] = _mm256_xor_si256(lo[g], CA);
                        rb[g] = _mm256_xor_si256(hi[g], CB);
                    }
                }
                for (int g = 0; g < 2; g++) {
                    const __m256i fa = next(ra[g], rb[g]), fb = next(ra[g], rb[g]);
                    mask[g] = stack_test(fa, fb, salt, w);
                }
                for (int g = 0; g < 2; g++) {
                    const int kk = k + 4 * g;
                    int mk = kk >= m ? 0 : m - kk < 4 ? mask[g] & ((1 << (m - kk)) - 1) : mask[g];
                    if (!mk) continue;
                    pack_store(A[nxt][0] + m2, idx[g], mk);
                    pack_store(A[nxt][1] + m2, lo[g], mk);
                    pack_store(A[nxt][2] + m2, hi[g], mk);
                    pack_store(A[nxt][3] + m2, ra[g], mk);
                    pack_store(A[nxt][4] + m2, rb[g], mk);
                    m2 += __builtin_popcount(mk);
                }
            }
            m = m2;
            cur = nxt;
        }
        for (int i = 0; i < m; i++) out.push_back(A[cur][0][i]);
    }
};
}
