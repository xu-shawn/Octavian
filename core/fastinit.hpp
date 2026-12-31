// core/fastinit.hpp: Perlin permutations built several at a time with the RNG in AVX2 lanes (3, 4 or 8 octaves a
// step: 1.2-1.4x over one at a time); the swaps stay scalar. Same draws in the same order per octave, so the same noise
// (tools/validate checks it). A lane whose draw could meet Java's rejection (about 1 octave in 130,000) is redone by
// Perlin::init.
#pragma once
#include "noise.hpp"
#include <immintrin.h>

namespace octavian::fastinit {
struct V4 {
    using T = __m256i;
    static constexpr int W = 4;
    static T load(const uint64_t *p) { return _mm256_loadu_si256((const __m256i *)p); }
    static void store(uint64_t *p, T v) { _mm256_storeu_si256((__m256i *)p, v); }
    static T add(T a, T b) { return _mm256_add_epi64(a, b); }
    static T x(T a, T b) { return _mm256_xor_si256(a, b); }
    static T band(T a, T b) { return _mm256_and_si256(a, b); }
    template <int k> static T shl(T a) { return _mm256_slli_epi64(a, k); }
    template <int k> static T shr(T a) { return _mm256_srli_epi64(a, k); }
    template <int k> static T rotl(T a) { return _mm256_or_si256(_mm256_slli_epi64(a, k), _mm256_srli_epi64(a, 64 - k)); }
    static T mul32(T a, T b) { return _mm256_mul_epu32(a, b); }
    static T set1(uint64_t v) { return _mm256_set1_epi64x((long long)v); }
    static int lt(T a, T b) { return _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(b, a))); }
};
inline void head(Perlin *p, Random &r, double f, double w) {
    p->ox = r.uniform() * 256;
    p->oy = r.uniform() * 256;
    p->oz = r.uniform() * 256;
    p->frequency = f;
    p->weight = w;
    for (int i = 0; i < 256; i++) p->permutation[i] = uint8_t(i);
}
template <int K> inline void init_v4(Perlin *const *p, const Random *r, const double *f, const double *w) {
    alignas(32) uint64_t A[4], B[4];
    for (int k = 0; k < 4; k++) {
        if (k < K) {
            Random q = r[k];
            head(p[k], q, f[k], w[k]);
            A[k] = q.a;
            B[k] = q.b;
        } else {
            A[k] = GOLDEN;
            B[k] = 1;
        }
    }
    __m256i a = V4::load(A), b = V4::load(B);
    const __m256i LOW = V4::set1(0xffffffffULL);
    int odd = 0;
    uint8_t *pm[K];
    for (int k = 0; k < K; k++) pm[k] = p[k]->permutation.data();
    for (int i = 0; i < 256; i++) {
        const __m256i n = V4::set1(256 - i);
        const __m256i out = V4::add(V4::rotl<17>(V4::add(a, b)), a);
        b = V4::x(b, a);
        a = V4::x(V4::x(V4::rotl<49>(a), b), V4::shl<21>(b));
        b = V4::rotl<28>(b);
        const __m256i m = V4::mul32(out, n);
        odd |= V4::lt(V4::band(m, LOW), n);
        alignas(32) uint64_t J[4];
        V4::store(J, V4::shr<32>(m));
        for (int k = 0; k < K; k++) {
            const uint32_t j = i + (uint32_t)J[k];
            const uint8_t t = pm[k][i];
            pm[k][i] = pm[k][j];
            pm[k][j] = t;
        }
    }
    for (int k = 0; k < K; k++) {
        if (odd >> k & 1) p[k]->init(r[k], f[k], w[k]);
        else p[k]->finish();
    }
}
inline void init_v8(Perlin *const *p, const Random *r, const double *f, const double *w) {
    alignas(32) uint64_t A[8], B[8];
    for (int k = 0; k < 8; k++) {
        Random q = r[k];
        head(p[k], q, f[k], w[k]);
        A[k] = q.a;
        B[k] = q.b;
    }
    __m256i a0 = V4::load(A), b0 = V4::load(B), a1 = V4::load(A + 4), b1 = V4::load(B + 4);
    const __m256i LOW = V4::set1(0xffffffffULL);
    int odd = 0;
    uint8_t *pm[8];
    for (int k = 0; k < 8; k++) pm[k] = p[k]->permutation.data();
    for (int i = 0; i < 256; i++) {
        const __m256i n = V4::set1(256 - i);
        const __m256i o0 = V4::add(V4::rotl<17>(V4::add(a0, b0)), a0), o1 = V4::add(V4::rotl<17>(V4::add(a1, b1)), a1);
        b0 = V4::x(b0, a0);
        a0 = V4::x(V4::x(V4::rotl<49>(a0), b0), V4::shl<21>(b0));
        b0 = V4::rotl<28>(b0);
        b1 = V4::x(b1, a1);
        a1 = V4::x(V4::x(V4::rotl<49>(a1), b1), V4::shl<21>(b1));
        b1 = V4::rotl<28>(b1);
        const __m256i m0 = V4::mul32(o0, n), m1 = V4::mul32(o1, n);
        odd |= V4::lt(V4::band(m0, LOW), n) | V4::lt(V4::band(m1, LOW), n) << 4;
        alignas(32) uint64_t J[8];
        V4::store(J, V4::shr<32>(m0));
        V4::store(J + 4, V4::shr<32>(m1));
        for (int k = 0; k < 8; k++) {
            const uint32_t j = i + (uint32_t)J[k];
            const uint8_t t = pm[k][i];
            pm[k][i] = pm[k][j];
            pm[k][j] = t;
        }
    }
    for (int k = 0; k < 8; k++) {
        if (odd >> k & 1) p[k]->init(r[k], f[k], w[k]);
        else p[k]->finish();
    }
}
// m octaves, 8, 4 or 3 at a time; 1 or 2 left over are built one at a time (two SSE lanes gained nothing)
inline void init_many(Perlin *const *p, const Random *r, const double *f, const double *w, int m) {
    for (int j = 0; j < m;) {
        if (m - j >= 8) {
            init_v8(p + j, r + j, f + j, w + j);
            j += 8;
            continue;
        }
        const int k = std::min(4, m - j);
        if (k == 4) init_v4<4>(p + j, r + j, f + j, w + j);
        else if (k == 3) init_v4<3>(p + j, r + j, f + j, w + j);
        else
            for (int q = 0; q < k; q++) p[j + q]->init(r[j + q], f[j + q], w[j + q]);
        j += k;
    }
}
}
