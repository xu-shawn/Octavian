// core/gpu/fastperm.cuh: an octave's random numbers and permutation on the card, as core/noise.hpp makes them (Random,
// Perlin::init), with the cost cut to what is used: the state in 32-bit halves (rotations as funnel shifts), of each
// draw only the low 32 bits, its product with n <= 256 from two 16-bit products, and Java's rejection (about 1 octave
// in 130,000) only noticed, not branched on: such an octave is made again the plain way. Also the float Perlin sample
// all kernels share.
#pragma once
#include <cstdint>
#ifdef OCT_SYNTH
#include "synthrng.cuh"
#endif

namespace octavian {
// three words' exclusive or, one instruction, said outright: nvcc regroups the terms (rl ^ bl ^ al, then the shifted x)
// and takes one more a word, two a draw
__device__ __forceinline__ uint32_t xor3(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
struct FastRng {
    uint32_t al, ah, bl, bh;
// (a synthetic world's octave: its state never moves, its draws come from the file)
#ifdef OCT_SYNTH
    const GSynthOct *syn;
    int at;
    __device__ FastRng(uint64_t a, uint64_t b)
        : al(uint32_t(a)), ah(uint32_t(a >> 32)), bl(uint32_t(b)), bh(uint32_t(b >> 32)), syn(synth_find(a, b)), at(0) {}
    __device__ void step() {
        if (syn) {
            at++;
            return;
        }
        step_();
    }
    __device__ uint64_t next() {
        if (syn) return synth_draw(syn, at++);
        return next_();
    }
#define step step_
#define next next_
#else
    __device__ __forceinline__ FastRng(uint64_t a, uint64_t b)
        : al(uint32_t(a)), ah(uint32_t(a >> 32)), bl(uint32_t(b)), bh(uint32_t(b >> 32)) {}
#endif
    __device__ __forceinline__ void step() {
        const uint32_t xl = bl ^ al, xh = bh ^ ah;                                           // b ^= a
        const uint32_t rl = __funnelshift_lc(al, ah, 17), rh = __funnelshift_lc(ah, al, 17); // a = rotl(a, 49) ^ b ^ (b << 21)
        al = xor3(rl, xl, xl << 21);
        ah = xor3(rh, xh, __funnelshift_lc(xl, xh, 21));
        bl = __funnelshift_lc(xh, xl, 28);
        bh = __funnelshift_lc(xl, xh, 28); // b = rotl(b, 28)
    }
    // the low half of rotl(a + b, 17) + a, then the step
    __device__ __forceinline__ uint32_t low() {
        const uint64_t s = ((uint64_t(ah) << 32) | al) + ((uint64_t(bh) << 32) | bl);
        const uint32_t r = __funnelshift_lc(uint32_t(s >> 32), uint32_t(s), 17) + al;
        step();
        return r;
    }
    __device__ __forceinline__ uint64_t next() {
        const uint64_t a = (uint64_t(ah) << 32) | al, s = a + ((uint64_t(bh) << 32) | bl);
        const uint32_t l = uint32_t(s), h = uint32_t(s >> 32);
        const uint64_t r = ((uint64_t(__funnelshift_lc(l, h, 17)) << 32) | __funnelshift_lc(h, l, 17)) + a;
        step();
        return r;
    }
#ifdef OCT_SYNTH
#undef step
#undef next
#endif
};
// (an octave's y-phase, its upper 32 bits: 24 .. 55 of the second draw)
__device__ __forceinline__ uint32_t phase_top(FastRng o) {
    o.step();
    const uint64_t r = o.next();
    return __funnelshift_lc(uint32_t(r), uint32_t(r >> 32), 8);
}
// 16 x 16 bit products (and a sum), one instruction each; said outright, as nvcc makes three of a 32-bit product even
// where it could know better
__device__ __forceinline__ uint32_t mul16(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mul.wide.u16 %0, %1, %2;" : "=r"(r) : "h"(uint16_t(a)), "h"(uint16_t(b)));
    return r;
}
__device__ __forceinline__ uint32_t mad16(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("mad.wide.u16 %0, %1, %2, %3;" : "=r"(r) : "h"(uint16_t(a)), "h"(uint16_t(b)), "r"(c));
    return r;
}
__device__ __forceinline__ uint32_t mad16h(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("{ .reg .u16 l, h; mov.b32 {l, h}, %1; mad.wide.u16 %0, h, %2, %3; }" : "=r"(r) : "r"(a), "h"(uint16_t(b)), "r"(c));
    return r;
}                                                                                     // (a's upper half: no shift of its own)
static __device__ __noinline__ void slow_perm(FastRng r, uint8_t *p, uint32_t turn) { // with the rejection
    for (int i = 0; i < 256; i++) p[(i + turn) & 255] = uint8_t(i);
    for (int i = 0; i < 256; i++) {
        const uint32_t n = 256 - i;
        uint64_t m = uint64_t(r.low()) * n;
        if (uint32_t(m) < n)
            while (uint32_t(m) < uint32_t(-int(n)) % n) m = uint64_t(r.low()) * n;
        const uint32_t j = (i + uint32_t(m >> 32) + turn) & 255, k = (i + turn) & 255;
        const uint8_t t = p[k];
        p[k] = p[j];
        p[j] = t;
    }
}
// the permutation (w: 64 words = its 256 bytes); r: the octave's state after its three offsets
__device__ __forceinline__ void fast_perm(FastRng r, uint32_t *w) {
    uint8_t *p = reinterpret_cast<uint8_t *>(w);
    const FastRng r0 = r;
#ifdef OCT_SYNTH
    if (r.syn) {
        for (int i = 0; i < 256; i++) p[i] = r.syn->p[i];
        return;
    }
#endif
    {
        uint32_t v = 0x03020100u;
        for (int i = 0; i < 64; i++, v += 0x04040404u) w[i] = v;
    }
    uint32_t odd = 0xffffffffu;
#pragma unroll 4
    for (uint32_t i = 0; i < 256; i++) {
        const uint32_t n = 256 - i, x = r.low(), t = mul16(x, n), u = mad16(x >> 16, n, t >> 16); // x n = u 2^16 + (t & 0xffff)
        // 0: x n's low half is under 256: a rejection is possible
        const uint32_t f = (u & 0xffff) | ((t & 0xffff) >> 8);
        odd = f < odd ? f : odd;
        const uint32_t j = i + (u >> 16);
        const uint8_t a = p[i], b = p[j];
        p[j] = a;
        p[i] = b;
    }
    if (odd == 0) slow_perm(r0, p, 0);
}
// the same with entry i at byte (i + turn) & 255, turn a multiple of 4: threads whose tables lie a multiple of 128
// bytes apart would otherwise all want the same bank of the shared memory at every step (32 turns instead of one)
__device__ __forceinline__ void turned_perm(FastRng r, uint32_t *w, uint32_t turn) {
    uint8_t *p = reinterpret_cast<uint8_t *>(w);
    const FastRng r0 = r;
#ifdef OCT_SYNTH
    if (r.syn) {
        for (int i = 0; i < 256; i++) p[(i + turn) & 255] = r.syn->p[i];
        return;
    }
#endif
    {
        uint32_t v = 0x03020100u;
        for (int i = 0; i < 64; i++, v += 0x04040404u) w[(i + (turn >> 2)) & 63] = v;
    }
    uint32_t odd = 0xffffffffu, base = turn;
    for (uint32_t i = 0; i < 256; i += 4, base = (base + 4) & 255) {
#pragma unroll
        for (uint32_t q = 0; q < 4; q++) {
            const uint32_t n = 256 - i - q, x = r.low(), t = mul16(x, n), u = mad16(x >> 16, n, t >> 16);
            const uint32_t f = (u & 0xffff) | ((t & 0xffff) >> 8);
            odd = f < odd ? f : odd;
            const uint32_t k = base + q, j = (k + (u >> 16)) & 255;
            const uint8_t a = p[k], b = p[j];
            p[j] = a;
            p[k] = b;
        }
    }
    if (odd == 0) slow_perm(r0, p, turn);
}
// A table a thread in blocks of 128 threads: thread t's entry i is byte 128 i + col, col = 4 (t % 32) + t / 32. A
// warp's 32 lanes each keep to a bank of their own whatever entries they want (tables one after another make them wait
// for each other at every random entry), and an entry's place is one multiply-add: 1.2 ns a permutation on a GTX 1080
// Ti against 2.3 for tables one after another with plain products (tools/bench/permbench.cu).
// The block's shared memory begins with the tables: 32 KB.
constexpr uint32_t COL_BYTES = 32768;
extern __shared__ uint8_t col_sm[];
struct ColPerm {
    uint32_t col;
    __device__ __forceinline__ uint8_t &operator[](uint32_t i) const { return col_sm[128 * i + col]; }
};
__device__ __forceinline__ ColPerm col_of(uint32_t thread) { return ColPerm{(thread & 31) * 4 + (thread >> 5)}; }
static __device__ __noinline__ void slow_col_perm(FastRng r, uint32_t col) { // with the rejection
    for (uint32_t i = 0; i < 256; i++) col_sm[128 * i + col] = uint8_t(i);
    for (uint32_t i = 0; i < 256; i++) {
        const uint32_t n = 256 - i;
        uint64_t m = uint64_t(r.low()) * n;
        if (uint32_t(m) < n)
            while (uint32_t(m) < uint32_t(-int(n)) % n) m = uint64_t(r.low()) * n;
        const uint32_t j = i + uint32_t(m >> 32);
        const uint8_t t = col_sm[128 * i + col];
        col_sm[128 * i + col] = col_sm[128 * j + col];
        col_sm[128 * j + col] = t;
    }
}
// (CHECK false: a permutation with a rejection, 1 in 130,000, comes out wrong: for tests that may lose as many)
// (INIT false: the identity is there already)
template <bool CHECK = true, bool INIT = true> __device__ __forceinline__ void col_perm(FastRng r, uint32_t col) {
#ifdef OCT_SYNTH
    if (r.syn) {
        for (uint32_t i = 0; i < 256; i++) col_sm[128 * i + col] = r.syn->p[i];
        return;
    }
#endif
    const FastRng r0 = r;
    if (INIT) {
#pragma unroll 8
        for (uint32_t i = 0; i < 256; i++) col_sm[128 * i + col] = uint8_t(i);
    }
    uint32_t n = 256, odd = 0xffffffffu;
    for (uint32_t base = col; n; base += 128 * 16) {
#pragma unroll
        for (uint32_t q = 0; q < 16; q++, n--) {
            const uint32_t x = r.low(), t = mul16(x, n), u = mad16h(x, n, t >> 16), at = mad16h(u, 128, base);
            if (CHECK) {
                const uint32_t f = (u & 0xffff) | ((t & 0xffff) >> 8);
                odd = f < odd ? f : odd;
            }
            const uint8_t a = col_sm[base + 128 * q], b = col_sm[at + 128 * q];
            col_sm[at + 128 * q] = a;
            col_sm[base + 128 * q] = b;
        }
    }
    if (CHECK && odd == 0) slow_col_perm(r0, col);
}
// ---- the sample in float
__device__ __forceinline__ float fp_flip(float v, uint32_t h, int bit) {
    return __uint_as_float(__float_as_uint(v) ^ ((h >> bit) << 31));
}
__device__ __forceinline__ float fp_grad(uint32_t h, float x, float y, float z) { // the game's 16 gradients
    h &= 15;
    const float u = h < 8 ? x : y, v = h < 4 ? y : (h & 13) == 12 ? x : z;
    return fp_flip(u, h, 0) + fp_flip(v, h, 1);
}
__device__ __forceinline__ float fp_fade(float t) { return t * t * t * (t * (t * 6.f - 15.f) + 10.f); }
__device__ __forceinline__ float fp_lerp(float t, float a, float b) { return a + t * (b - a); }
// the octave in the lattice cell (ix, jy, iz) at the fractions (x, dy, z); ty = fade(dy)
template <class Table>
__device__ __forceinline__ float fp_sample(const Table &p, int ix, int jy, int iz, float x, float dy, float z, float ty) {
    const int a0 = p[ix & 255] + jy, a1 = p[(ix + 1) & 255] + jy;
    const int b00 = p[a0 & 255] + iz, b01 = p[(a0 + 1) & 255] + iz, b10 = p[a1 & 255] + iz, b11 = p[(a1 + 1) & 255] + iz;
    const float tx = fp_fade(x), tz = fp_fade(z), x1 = x - 1.f, y1 = dy - 1.f, z1 = z - 1.f;
    const float lo = fp_lerp(ty, fp_lerp(tx, fp_grad(p[b00 & 255], x, dy, z), fp_grad(p[b10 & 255], x1, dy, z)),
                             fp_lerp(tx, fp_grad(p[b01 & 255], x, y1, z), fp_grad(p[b11 & 255], x1, y1, z)));
    const float hi = fp_lerp(ty, fp_lerp(tx, fp_grad(p[(b00 + 1) & 255], x, dy, z1), fp_grad(p[(b10 + 1) & 255], x1, dy, z1)),
                             fp_lerp(tx, fp_grad(p[(b01 + 1) & 255], x, y1, z1), fp_grad(p[(b11 + 1) & 255], x1, y1, z1)));
    return fp_lerp(tz, lo, hi);
}
}
