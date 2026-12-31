// core/gpu/cudagate.cu: the phase gate on an NVIDIA card (see cudagate.h). Thread t handles PER consecutive indices.
#include "cudagate.h"
#include "cardbusy.h"
#include "slots.h"
#include "fastperm.cuh"
#include <cuda_runtime.h>
#include <atomic>
#include <algorithm>
#include <array>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace octavian {
struct CudaGateState {
    int slot = -1;
    cudaStream_t stream = nullptr;
    uint64_t *hout = nullptr;
    uint32_t *found = nullptr;
    uint64_t *out = nullptr, *windowed = nullptr;
    uint32_t cap = 0;
    int nlayers = 0, nwindows = 0, scheme = 0;
    uint64_t room = ~0ULL;
    int mode = 0;
    double share = 1;
    bool steps = false;
    std::array<uint64_t, 512> step_job{};
    float *cost = nullptr;
};

constexpr int SLOTS = 16;
static Slots_<SLOTS> slots;
// The card's queues for this process. Every feeder and flood thread has a stream of its own. With the variable unset the flood
// queue ran empty in most runs (the feeders held up, it seems, behind the second-long passes of the finer floods): dripstone
// caves at 0.71-1.0 of its speed, deep ocean at 0.83. Set to 8: 0.98-1.01 in 8 jobs of 8; 16 and 32 are 1-4% slower. CUDA reads
// it when it starts, so it is set before main.
static const int queues = setenv("CUDA_DEVICE_MAX_CONNECTIONS", "8", 0);
// a layer: the noise's hash, the octave's salt, centre - half (2^-45 units, circular), twice the half; centre and
// weight in the phase sum
__constant__ uint64_t cLayer[SLOTS][32 * 8];
constexpr uint64_t GG = 0x9e3779b97f4a7c15ULL, GX = 0x6a09e667f3bcc909ULL, MASK45 = (1ULL << 45) - 1;
__device__ __forceinline__ uint64_t mixz(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
// the octave's phase in the stack whose root generator r stands at (moves r to the next stack)
__device__ __forceinline__ uint64_t phase45(FastRng &r, uint64_t s0, uint64_t s1) {
    const uint64_t fa = r.next(), fb = r.next();
    FastRng o(fa ^ s0, fb ^ s1);
    o.step();
    return (o.next() >> 11) & MASK45;
}
// (within half of the centre, circularly)
__device__ __forceinline__ bool inside(uint64_t v, const uint64_t *L) { return ((v - L[4]) & MASK45) <= L[5]; }
__device__ __forceinline__ void halves(int scheme, uint64_t k, uint64_t &wlo, uint64_t &whi) {
    const uint64_t s = scheme == 0 ? k * GG : (scheme == 1 ? mixz(k) : k) ^ GX;
    FastRng w(mixz(s), mixz(s + GG));
    wlo = w.next();
    whi = w.next();
}
// Both stacks of every layer but the first, whose part of the phase sum is known (sum). The sum
// (Profile::phasesum_pass) is taken in integers over the distances to the wanted phases, which only grow it: a seed is
// out as soon as the part so far is over the room.
// MODE 1: the sum of WEIGHT s(2 d), s(t) = t^2 (3 - 2 t), in place of WEIGHT d (phasecost); 2: of WEIGHT d^2
// (phasesum2). These are no sums of distances: the first layer is drawn once more, last.
template <int MODE>
__device__ __forceinline__ bool rest_pass(int slot, uint64_t wlo, uint64_t whi, int nlayers, uint64_t room, uint64_t sum) {
    if (MODE) sum = 0;
    for (int i = 1; i < nlayers + int(MODE > 0); i++) {
        const uint64_t *L = cLayer[slot] + 8 * (i < nlayers ? i : 0);
        const uint32_t weight = uint32_t(L[7]);
        if (MODE && i == nlayers && !weight) return true;
        FastRng r(wlo ^ L[0], whi ^ L[1]);
        for (int side = 0; side < 2; side++) {
            const uint64_t v = phase45(r, L[2], L[3]);
            if (!inside(v, L)) return false;
            const uint64_t d = (v - L[6]) & MASK45;
            uint32_t e = uint32_t((d >> 44 ? MASK45 + 1 - d : d) >> 13);
            if (MODE == 2) e = __umulhi(e, e);
            if (MODE == 1) {
                const float t = float(e) * 0x1p-31f;
                e = uint32_t(fminf(t * t * (3.f - 2.f * t), .9999999f) * 4294967296.f);
            }
            sum += uint64_t(e) * weight;
        }
        if (sum > room) return false;
    }
    return true;
}
// A warp works as one: its 32 threads test the first layer's first stack (the narrowest layer goes first) on 32 seeds
// at a time, the seeds that pass wait in the warp's own queue in shared memory, and every further test (the layer's
// second stack, then all the rest) runs when 32 of them wait: no test ever runs with most of the threads idle (before:
// a bit mask a thread, and 1.4e10 to 4.8e10 seeds a second by the first window's width alone).
// The threads of a warp go through the same branches, so the queues' lengths are plain variables, the same in each.
// The queued tests compare the phase's upper 32 bits: a seed within 2^-31 of a window's edge may pass where the CPU's
// gate says no.
// The first layer's distances to its centre (upper 32 bits) wait with a seed: its part of the phase sum is tested as
// soon as both are there.
// the first queue's five words a seed (index, the root generator at the second stack), the second's one, 64 seeds each;
// then their distances
constexpr int WARP_WORDS = 8 * 64;
extern __shared__ uint32_t gate_sm[];
struct GateQueues {
    uint32_t *q;
    uint32_t n1, n2;
    __device__ __forceinline__ static uint32_t rank(uint32_t mask, uint32_t lane) { return __popc(mask & ((1u << lane) - 1)); }
};
template <int MODE>
__device__ __forceinline__ void gate_rest(uint32_t *q, uint32_t &n2, uint32_t lane, bool full, int slot, uint64_t base,
                                          int nlayers, uint64_t room, int scheme, uint32_t *found, uint64_t *out, uint32_t cap) {
    const uint32_t m = full ? 32 : n2;
    n2 -= m;
    bool ok = lane < m;
    uint64_t k = 0;
    if (ok) {
        k = base + q[320 + n2 + lane];
        if (nlayers) {
            uint64_t wlo, whi;
            halves(scheme, k, wlo, whi);
            ok = rest_pass<MODE>(slot, wlo, whi, nlayers, room, uint64_t(q[448 + n2 + lane]) * uint32_t(cLayer[slot][7]));
        }
    }
    const uint32_t mask = __ballot_sync(0xffffffffu, ok);
    if (!mask) return;
    uint32_t at = 0;
    if (lane == 0) at = atomicAdd(found, uint32_t(__popc(mask)));
    at = __shfl_sync(0xffffffffu, at, 0);
    if (ok) {
        at += GateQueues::rank(mask, lane);
        if (at < cap) out[at] = k;
    }
}
__device__ __forceinline__ void gate_second(uint32_t *q, uint32_t &n1, uint32_t &n2, uint32_t lane, bool full, const uint32_t c,
                                            const uint32_t h, uint64_t s0, uint64_t s1, uint32_t mid, uint32_t most) {
    const uint32_t m = full ? 32 : n1;
    n1 -= m;
    bool ok = lane < m;
    uint32_t at = 0, d = 0;
    if (ok) {
        const uint32_t p = n1 + lane;
        at = q[p];
        FastRng r(uint64_t(q[128 + p]) << 32 | q[64 + p], uint64_t(q[256 + p]) << 32 | q[192 + p]);
        r.step();
        const uint64_t fa = r.next(), fb = r.next();
        const uint32_t v = phase_top(FastRng(fa ^ s0, fb ^ s1));
        d = q[384 + p] + min(v - mid, mid - v);
        ok = v - c <= h && d <= most;
    }
    const uint32_t mask = __ballot_sync(0xffffffffu, ok);
    if (ok) {
        const uint32_t p = n2 + GateQueues::rank(mask, lane);
        q[320 + p] = at;
        q[448 + p] = d;
    }
    n2 += __popc(mask);
    __syncwarp();
}
template <int MODE>
__global__ void gate_kernel(int slot, uint64_t base, uint64_t count, uint32_t per, int nlayers, uint64_t room, int scheme,
                            uint32_t *found, uint64_t *out, uint32_t cap) {
    const uint32_t lane = threadIdx.x & 31;
    uint32_t *q = gate_sm + (threadIdx.x >> 5) * WARP_WORDS, n1 = 0, n2 = 0;
    const uint64_t i0 = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) * per, k0 = base + i0;
    const uint32_t n = i0 >= count ? 0 : count - i0 < per ? uint32_t(count - i0) : per;
    const uint64_t *L = cLayer[slot];
    const uint64_t na = L[0], nb = L[1], s0 = L[2], s1 = L[3];
    // (the window's upper 32 bits, a hair wide)
    const uint32_t c = uint32_t(L[4] >> 13);
    const uint64_t w45 = ((L[4] & 0x1fff) + L[5]) >> 13;
    const uint32_t h = w45 >> 32 ? 0xffffffffu : uint32_t(w45);
    const uint32_t mid = uint32_t(L[6] >> 13), w1 = uint32_t(L[7]);
    const uint64_t far = w1 && !MODE ? room / w1 : ~0ULL;
    const uint32_t most = far >> 32 ? 0xffffffffu : uint32_t(far); // most: what both distances may come to
    uint64_t t = k0 * GG, mnext = scheme == 0 ? mixz(t) : 0;
    for (uint32_t i = 0; i < per; i++) {
        uint64_t wlo, whi;
        if (scheme == 0) {
            const uint64_t m = mnext;
            t += GG;
            mnext = mixz(t);
            FastRng g(m, mnext);
            wlo = g.next();
            whi = g.next();
        } // (consecutive seeds share a mix)
        else
            halves(scheme, k0 + i, wlo, whi);
        bool ok = i < n;
        FastRng r(wlo ^ na, whi ^ nb);
        uint32_t v = 0;
        if (nlayers) {
            const uint64_t fa = r.next();
            FastRng r2 = r;
            const uint64_t fb = r2.next();
            v = phase_top(FastRng(fa ^ s0, fb ^ s1));
            ok &= v - c <= h;
        }
        const uint32_t mask = __ballot_sync(0xffffffffu, ok);
        if (!mask) continue;
        const uint32_t got = __popc(mask);
        if (nlayers) {
            if (ok) {
                const uint32_t p = n1 + GateQueues::rank(mask, lane);
                q[p] = uint32_t(i0 + i);
                q[64 + p] = r.al;
                q[128 + p] = r.ah;
                q[192 + p] = r.bl;
                q[256 + p] = r.bh;
                q[384 + p] = min(v - mid, mid - v);
            }
            n1 += got;
            __syncwarp();
            if (n1 >= 32) gate_second(q, n1, n2, lane, true, c, h, s0, s1, mid, most);
        } else {
            if (ok) q[320 + n2 + GateQueues::rank(mask, lane)] = uint32_t(i0 + i);
            n2 += got;
            __syncwarp();
        }
        if (n2 >= 32) gate_rest<MODE>(q, n2, lane, true, slot, base, nlayers, room, scheme, found, out, cap);
    }
    if (n1) {
        gate_second(q, n1, n2, lane, false, c, h, s0, s1, mid, most);
        if (n2 >= 32) gate_rest<MODE>(q, n2, lane, true, slot, base, nlayers, room, scheme, found, out, cap);
    }
    if (n2) gate_rest<MODE>(q, n2, lane, false, slot, base, nlayers, room, scheme, found, out, cap);
}

#ifndef OCT_SYNTH
// The same gate for consecutive seeds (scheme 0) without a phase sum, 1.15 to 1.2 times as fast on a GTX 1080 Ti: the
// products' constants as operands from the constant memory (as immediates every product fetches its own again), what
// does not depend on the seed taken out of the phase's test (PhaseKey), the second layer tested the same way. Its
// windows are up to 2^-23 wider than the CPU's gate.
__constant__ uint64_t cMix[3] = {0xbf58476d1ce4e5b9ULL, 0x94d049bb133111ebULL, GG};
// a 64-bit product with cMix[K], its low 64 bits: nvcc makes the low word twice
__device__ __forceinline__ uint64_t mulc(uint32_t l, uint32_t h, int k) {
    const uint32_t cl = reinterpret_cast<const uint32_t &>(cMix[k]), ch = uint32_t(cMix[k] >> 32);
    uint64_t w;
    uint32_t lo, hi;
    asm("mul.wide.u32 %0, %1, %2;" : "=l"(w) : "r"(l), "r"(cl));
    asm("mov.b64 {%0, %1}, %2;" : "=r"(lo), "=r"(hi) : "l"(w));
    asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(hi) : "r"(l), "r"(ch), "r"(hi));
    asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(hi) : "r"(h), "r"(cl), "r"(hi));
    return uint64_t(hi) << 32 | lo;
}
__device__ __forceinline__ uint64_t mixc(uint64_t z) {
    uint32_t l = uint32_t(z), h = uint32_t(z >> 32);
    z = mulc(l ^ __funnelshift_rc(l, h, 30), h ^ (h >> 30), 0);
    l = uint32_t(z);
    h = uint32_t(z >> 32);
    z = mulc(l ^ __funnelshift_rc(l, h, 27), h ^ (h >> 27), 1);
    l = uint32_t(z);
    h = uint32_t(z >> 32);
    return uint64_t(h ^ (h >> 31)) << 32 | (l ^ __funnelshift_rc(l, h, 31));
}
// of a layer: s0 ^ s1 and rotl(s0, 49) of the octave's salt, the window's start and width (upper 32 bits)
struct PhaseKey {
    uint32_t xl, xh, al, ah, c, h;
};
__device__ __forceinline__ PhaseKey key_of(const uint64_t *L) {
    PhaseKey K;
    const uint64_t x = L[2] ^ L[3], w = (((L[4] & 0x1fff) + L[5]) >> 13) + 512;
    const uint32_t l = uint32_t(L[2]), h = uint32_t(L[2] >> 32);
    K.c = uint32_t(L[4] >> 13) - 256;
    K.h = w >> 32 ? 0xffffffffu : uint32_t(w);
    K.xl = uint32_t(x);
    K.xh = uint32_t(x >> 32);
    K.al = __funnelshift_lc(l, h, 17);
    K.ah = __funnelshift_lc(h, l, 17);
    return K;
}
// phase_top of the generator (fa ^ s0, fb ^ s1) after its first step, less K.c (a carry of its lowest word is left out:
// 2^-24); phase_in: whether it lies in the window
__device__ __forceinline__ uint32_t phase_off(uint64_t fa, uint64_t fb, const PhaseKey &K) {
    const uint32_t fl = uint32_t(fa), fh = uint32_t(fa >> 32), xl = xor3(fl, uint32_t(fb), K.xl),
                   xh = xor3(fh, uint32_t(fb >> 32), K.xh);
    const uint32_t ah = xor3(__funnelshift_lc(fh, fl, 17), xh, __funnelshift_lc(xl, xh, 21)) ^ K.ah,
                   bh = __funnelshift_lc(xl, xh, 28), al = xor3(__funnelshift_lc(fl, fh, 17), xl, xl << 21) ^ K.al,
                   bl = __funnelshift_lc(xh, xl, 28);
    const uint64_t s = (uint64_t(ah) << 32 | al) + (uint64_t(bh) << 32 | bl);
    return ((__funnelshift_lc(uint32_t(s), uint32_t(s >> 32), 17) + ah) << 8) - K.c;
}
__device__ __forceinline__ bool phase_in(uint64_t fa, uint64_t fb, const PhaseKey &K) { return phase_off(fa, fb, K) <= K.h; }
struct ApJob {
    int slot, nlayers;
    uint64_t base, count;
    uint32_t *found;
    uint64_t *out;
    uint32_t cap;
};
// a warp's: 64 seeds past the first test (the root generator at the second stack, the index), 64 past the second (the index)
struct ApQueue {
    uint64_t *a, *b;
    uint32_t *i, *second, n1, n2;
};
__device__ __forceinline__ void ap_rest(const ApJob &J, ApQueue &q, uint32_t lane, bool full,
                                        const PhaseKey &K2) { // the other layers
    const uint32_t m = full ? 32 : q.n2;
    q.n2 -= m;
    bool ok = lane < m;
    uint64_t k = 0;
    if (ok) {
        const uint32_t i = q.second[q.n2 + lane];
        k = J.base + i;
        ok = i < J.count;
        const uint64_t t = k * cMix[2];
        FastRng w(mixc(t), mixc(t + cMix[2]));
        const uint64_t wlo = w.next(), whi = w.next();
        if (J.nlayers > 1) {
            const uint64_t *L = cLayer[J.slot] + 8;
            FastRng r(wlo ^ L[0], whi ^ L[1]);
            uint64_t fa = r.next(), fb = r.next();
            ok &= phase_in(fa, fb, K2);
            fa = r.next();
            fb = r.next();
            ok &= phase_in(fa, fb, K2);
        }
        for (int j = 2; j < J.nlayers && ok; j++) {
            const uint64_t *L = cLayer[J.slot] + 8 * j;
            FastRng r(wlo ^ L[0], whi ^ L[1]);
            ok = inside(phase45(r, L[2], L[3]), L) && inside(phase45(r, L[2], L[3]), L);
        }
    }
    const uint32_t mask = __ballot_sync(0xffffffffu, ok);
    if (!mask) return;
    uint32_t at = 0;
    if (lane == 0) at = atomicAdd(J.found, uint32_t(__popc(mask)));
    at = __shfl_sync(0xffffffffu, at, 0);
    if (ok) {
        at += GateQueues::rank(mask, lane);
        if (at < J.cap) J.out[at] = k;
    }
}
__device__ __forceinline__ void ap_second(const ApJob &J, ApQueue &q, uint32_t lane, bool full, const PhaseKey &K,
                                          const PhaseKey &K2) {
    const uint32_t m = full ? 32 : q.n1;
    q.n1 -= m;
    const uint32_t p = q.n1 + (lane < m ? lane : 0), at = q.i[p];
    FastRng r(q.a[p], q.b[p]);
    r.step();
    const uint64_t fa = r.next(), fb = r.next();
    const bool ok = phase_in(fa, fb, K) & (lane < m);
    const uint32_t mask = __ballot_sync(0xffffffffu, ok);
    if (ok) q.second[q.n2 + GateQueues::rank(mask, lane)] = at;
    q.n2 += __popc(mask);
    __syncwarp();
    if (q.n2 >= 32) ap_rest(J, q, lane, true, K2);
}
__global__ void gate_ap(const ApJob J, uint32_t per) {
    const uint32_t lane = threadIdx.x & 31, i0 = (blockIdx.x * blockDim.x + threadIdx.x) * per;
    uint32_t *const w = gate_sm + (threadIdx.x >> 5) * WARP_WORDS;
    ApQueue q{reinterpret_cast<uint64_t *>(w), reinterpret_cast<uint64_t *>(w + 128), w + 256, w + 320, 0, 0};
    const uint64_t *L = cLayer[J.slot];
    const uint64_t na = L[0], nb = L[1];
    const PhaseKey K = key_of(L), K2 = key_of(L + 8);
    uint64_t t = (J.base + i0) * cMix[2], m = mixc(t);
    for (uint32_t i = i0; i < i0 + per; i++) {
        t += cMix[2];
        const uint64_t m2 = mixc(t);
        FastRng g(m, m2);
        m = m2;
        const uint64_t wlo = g.next(), whi = g.next();
        FastRng r(wlo ^ na, whi ^ nb);
        const uint64_t fa = r.next();
        FastRng r2 = r;
        const uint64_t fb = r2.next();
        const bool ok = phase_in(fa, fb, K);
        const uint32_t mask = __ballot_sync(0xffffffffu, ok), p = q.n1 + GateQueues::rank(mask, lane);
        if (ok) {
            q.a[p] = uint64_t(r.ah) << 32 | r.al;
            q.b[p] = uint64_t(r.bh) << 32 | r.bl;
            q.i[p] = i;
        }
        q.n1 += __popc(mask);
        __syncwarp();
        if (q.n1 >= 32) ap_second(J, q, lane, true, K, K2);
    }
    if (q.n1) ap_second(J, q, lane, false, K, K2);
    if (q.n2) ap_rest(J, q, lane, false, K2);
}
// The phase sum over the seeds that gate_ap's windows let through, from their packed list (some 1% of the seeds: next
// to nothing, where rest_pass in the warp's queue holds 32 threads until the last one is done); MODE as there. FOUND:
// how many wait, and behind it how many pass.
struct SumJob {
    int slot, nlayers;
    uint64_t room;
    const uint64_t *in;
    uint32_t *found;
    uint64_t *out;
    uint32_t cap;
};
template <int MODE> __global__ void gate_sum(const SumJob J) {
    // (the list was full: the caller halves the block)
    const uint32_t n = J.found[0], lane = threadIdx.x & 31;
    if (n > J.cap) {
        if (threadIdx.x == 0 && blockIdx.x == 0) atomicOr(J.found + 1, 0x80000000u);
        return;
    }
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; (i & ~31u) < n; i += gridDim.x * blockDim.x) {
        bool ok = i < n;
        uint64_t k = 0, sum = 0;
        if (ok) {
            k = J.in[i];
            uint64_t wlo, whi;
            halves(0, k, wlo, whi);
            for (int j = 0; j < J.nlayers && ok; j++) {
                const uint64_t *L = cLayer[J.slot] + 8 * j;
                const uint32_t weight = uint32_t(L[7]);
                if (!weight) continue;
                FastRng r(wlo ^ L[0], whi ^ L[1]);
                for (int side = 0; side < 2; side++) {
                    const uint64_t d = (phase45(r, L[2], L[3]) - L[6]) & MASK45;
                    uint32_t e = uint32_t((d >> 44 ? MASK45 + 1 - d : d) >> 13);
                    if (MODE == 2) e = __umulhi(e, e);
                    if (MODE == 1) {
                        const float t = float(e) * 0x1p-31f;
                        e = uint32_t(fminf(t * t * (3.f - 2.f * t), .9999999f) * 4294967296.f);
                    }
                    sum += uint64_t(e) * weight;
                }
                ok = sum <= J.room;
            }
        }
        const uint32_t mask = __ballot_sync(0xffffffffu, ok);
        if (!mask) continue;
        uint32_t at = 0;
        if (lane == 0) at = atomicAdd(J.found + 1, uint32_t(__popc(mask)));
        at = __shfl_sync(0xffffffffu, at, 0);
        if (ok) {
            at += GateQueues::rank(mask, lane);
            if (at < J.cap) J.out[at] = k;
        }
    }
}
// The gate in steps (a profile's `gatesteps` line): the phase cost itself as the gate. The first test is on the first
// stack's phase of the cost's first octave alone; then the running cost is held against a limit after that octave's
// second stack, after the second octave (both stacks), and after all of them. A warp's queue before each step, as
// above, so that no step runs with idle threads; what waits is the state of the first noise's generator, from which the
// others follow (its step undone, the noises' hashes exchanged), so nothing is made twice. The seeds come out with
// their cost: no stage of its own is needed for it.
// K.c: the wanted phase (upper 32 bits); the cost of a distance x (2^-32): x^2 (k2 - k3 |x|) = WEIGHT s(2 d)
struct StepOct {
    PhaseKey K;
    float k2, k3;
};
// ea, eb: the second octave's noise ^ the first's; a, b: likewise for the others; root: 1 where the noise differs from
// the one before
struct StepJob {
    uint64_t base, count;
    uint32_t *found;
    uint64_t *out;
    float *cost;
    uint32_t cap, half;
    float l1, l2, l3;
    int nrest;
    uint64_t na, nb, ea, eb, a[12], b[12];
    StepOct lead, second, rest[12];
    uint32_t root[12];
};
static_assert(sizeof(StepJob) < 4096 - 64, "a kernel's arguments");
__device__ __forceinline__ float step_cost(uint32_t off, const StepOct &o, float sum) {
    const float f = float(int(off));
    return fmaf(f * f, fmaf(-o.k3, fabsf(f), o.k2), sum);
}
// 64 seeds: the generator's state, the index (low half) and the first phase or the cost so far (high half)
struct StepQueue {
    uint64_t *a, *b, *i;
    uint32_t n;
};
constexpr int STEP_WORDS = 3 * 3 * 2 * 64, STEP_BLOCK = 128, STEP_PER = 512;
__device__ __forceinline__ void step_push(StepQueue &q, uint32_t lane, bool ok, uint64_t a, uint64_t b, uint32_t i, uint32_t v) {
    const uint32_t mask = __ballot_sync(0xffffffffu, ok);
    if (ok) {
        const uint32_t p = q.n + GateQueues::rank(mask, lane);
        q.a[p] = a;
        q.b[p] = b;
        q.i[p] = uint64_t(v) << 32 | i;
    }
    q.n += __popc(mask);
    __syncwarp();
}
__device__ __forceinline__ uint64_t rotr64(uint64_t v, int k) {
    const uint32_t l = uint32_t(v), h = uint32_t(v >> 32);
    return k < 32 ? uint64_t(__funnelshift_rc(h, l, k)) << 32 | __funnelshift_rc(l, h, k)
                  : uint64_t(__funnelshift_rc(l, h, k - 32)) << 32 | __funnelshift_rc(h, l, k - 32);
}
// the other octaves; what is left goes out
__device__ __forceinline__ void steps_rest(const StepJob &J, StepQueue &q, uint32_t lane) {
    const uint32_t m = min(q.n, 32u);
    q.n -= m;
    const uint32_t p = q.n + (lane < m ? lane : 0);
    const uint64_t a = q.a[p], b = q.b[p], iv = q.i[p];
    const uint32_t i = uint32_t(iv);
    float cost = __uint_as_float(uint32_t(iv >> 32));
    uint64_t ra[2] = {0, 0}, rb[2] = {0, 0};
#pragma unroll
    for (int t = 0; t < 12; t++) {
        if (t >= J.nrest) break;
        if (J.root[t]) {
            FastRng r(a ^ J.a[t], b ^ J.b[t]);
            ra[0] = r.next();
            rb[0] = r.next();
            ra[1] = r.next();
            rb[1] = r.next();
        }
        const StepOct &o = J.rest[t];
        cost = step_cost(phase_off(ra[0], rb[0], o.K), o, cost);
        cost = step_cost(phase_off(ra[1], rb[1], o.K), o, cost);
    }
    const bool ok = lane < m && cost <= J.l3 && i < J.count;
    const uint32_t mask = __ballot_sync(0xffffffffu, ok);
    if (!mask) return;
    uint32_t at = 0;
    if (lane == 0) at = atomicAdd(J.found, uint32_t(__popc(mask)));
    at = __shfl_sync(0xffffffffu, at, 0);
    if (ok) {
        at += GateQueues::rank(mask, lane);
        if (at < J.cap) {
            J.out[at] = J.base + i;
            J.cost[at] = cost;
        }
    }
}
__device__ __forceinline__ void steps_third(const StepJob &J, StepQueue &q, StepQueue &to,
                                            uint32_t lane) { // the second octave, both stacks
    const uint32_t m = min(q.n, 32u);
    q.n -= m;
    const uint32_t p = q.n + (lane < m ? lane : 0);
    const uint64_t a1 = q.a[p], b1 = q.b[p], iv = q.i[p];
    const uint64_t x = rotr64(b1, 28), a = rotr64(a1 ^ x ^ (x << 21), 49), b = x ^ a; // (the generator's step undone)
    FastRng r(a ^ J.ea, b ^ J.eb);
    uint64_t fa = r.next(), fb = r.next();
    float cost = step_cost(phase_off(fa, fb, J.second.K), J.second, __uint_as_float(uint32_t(iv >> 32)));
    fa = r.next();
    fb = r.next();
    cost = step_cost(phase_off(fa, fb, J.second.K), J.second, cost);
    step_push(to, lane, lane < m && cost <= J.l2, a, b, uint32_t(iv), __float_as_uint(cost));
    if (to.n >= 32) steps_rest(J, to, lane);
}
__device__ __forceinline__ void steps_second(const StepJob &J, StepQueue &q, StepQueue &to, StepQueue &last,
                                             uint32_t lane) { // the first octave's second stack
    const uint32_t m = min(q.n, 32u);
    q.n -= m;
    const uint32_t p = q.n + (lane < m ? lane : 0);
    const uint64_t a = q.a[p], b = q.b[p], iv = q.i[p];
    FastRng r(a, b);
    r.step();
    const uint64_t fa = r.next(), fb = r.next();
    const float cost = step_cost(phase_off(fa, fb, J.lead.K), J.lead, step_cost(uint32_t(iv >> 32), J.lead, 0.f));
    step_push(to, lane, lane < m && cost <= J.l1, a, b, uint32_t(iv), __float_as_uint(cost));
    if (to.n >= 32) steps_third(J, to, last, lane);
}
__global__ void gate_steps(const StepJob J) {
    const uint32_t lane = threadIdx.x & 31, i0 = (blockIdx.x * blockDim.x + threadIdx.x) * STEP_PER;
    uint64_t *const w = reinterpret_cast<uint64_t *>(gate_sm + (threadIdx.x >> 5) * STEP_WORDS);
    StepQueue q[3];
#pragma unroll
    for (int k = 0; k < 3; k++) q[k] = {w + 192 * k, w + 192 * k + 64, w + 192 * k + 128, 0};
    uint64_t t = (J.base + i0) * cMix[2], m = mixc(t);
    for (uint32_t i = i0; i < i0 + STEP_PER; i++) {
        t += cMix[2];
        const uint64_t m2 = mixc(t);
        FastRng g(m, m2);
        m = m2;
        const uint64_t wlo = g.next(), whi = g.next();
        FastRng r(wlo ^ J.na, whi ^ J.nb);
        const uint64_t fa = r.next();
        FastRng r2 = r;
        const uint64_t fb = r2.next();
        const uint32_t off = phase_off(fa, fb, J.lead.K);
        step_push(q[0], lane, off + J.half <= 2 * J.half, uint64_t(r.ah) << 32 | r.al, uint64_t(r.bh) << 32 | r.bl, i, off);
        if (q[0].n >= 32) steps_second(J, q[0], q[1], q[2], lane);
    }
    if (q[0].n) steps_second(J, q[0], q[1], q[2], lane);
    if (q[1].n) steps_third(J, q[1], q[2], lane);
    if (q[2].n) steps_rest(J, q[2], lane);
}
#endif

// CudaFamily: all of a job travels as the kernel's arguments (at most 4 KB). The octaves in the order of what they turn
// away; a thread makes an octave's two phases while any target it is still good for asks about them.
struct FamilyOct {
    uint64_t na, nb, s0, s1;
    uint32_t users;
    uint16_t from, to;
};
// (who: the target, and above bit 8 the sum's mode)
struct FamilyTerm {
    uint32_t mid, half;
    float weight;
    uint32_t who;
};
struct FamilyJob {
    int noct, cut, ntarget;
    uint32_t count, cap, all;
    const uint64_t *in;
    uint32_t *n;
    uint64_t *out;
    float limit[CudaFamily::MOST];
    FamilyOct o[24];
    FamilyTerm t[144];
};
static_assert(sizeof(FamilyJob) < 4096 - 64, "a kernel's arguments");
extern __shared__ uint32_t family_sm[];
// octaves [from, to) of a seed: what is left of `alive`; the targets' sums at sum[t * stride]
__device__ __forceinline__ uint32_t family_octaves(const FamilyJob &J, int from, int to, uint64_t wlo, uint64_t whi,
                                                   uint32_t alive, float *sum, uint32_t stride) {
    for (int q = from; q < to; q++) {
        const FamilyOct &O = J.o[q];
        if (!(alive & O.users)) continue;
        FastRng r(wlo ^ O.na, whi ^ O.nb);
        uint32_t v[2];
        for (int side = 0; side < 2; side++) {
            const uint64_t fa = r.next(), fb = r.next();
            v[side] = phase_top(FastRng(fa ^ O.s0, fb ^ O.s1));
        }
        for (int e = O.from; e < O.to; e++) {
            const FamilyTerm &T = J.t[e];
            const uint32_t who = T.who & 255, mode = T.who >> 8;
            if (!(alive >> who & 1)) continue;
            const uint32_t a = min(v[0] - T.mid, T.mid - v[0]), b = min(v[1] - T.mid, T.mid - v[1]);
            bool ok = max(a, b) <= T.half;
            if (T.weight > 0) {
                float x = float(a) * 0x1p-32f, y = float(b) * 0x1p-32f;
                if (mode == 1) {
                    x = 4.f * x * x * (3.f - 4.f * x);
                    y = 4.f * y * y * (3.f - 4.f * y);
                } else if (mode == 2) {
                    x *= x;
                    y *= y;
                }
                const float s = sum[who * stride] + T.weight * (x + y);
                sum[who * stride] = s;
                ok &= s <= J.limit[who];
            }
            if (!ok) alive &= ~(1u << who);
        }
    }
    return alive;
}
// A warp's queue (64 seeds: place in the list, targets left, their sums) holds the seeds past the first J.cut octaves,
// and the other octaves run when 32 wait.
__device__ __forceinline__ void family_rest(const FamilyJob &J, uint32_t *q, uint32_t &n, uint32_t lane) {
    const uint32_t m = min(n, 32u);
    n -= m;
    const uint32_t p = n + lane;
    uint64_t k = 0;
    uint32_t alive = 0;
    if (lane < m) {
        k = J.in[q[p]];
        uint64_t wlo, whi;
        halves(0, k, wlo, whi);
        alive = family_octaves(J, J.cut, J.noct, wlo, whi, q[64 + p], reinterpret_cast<float *>(q + 128 + p), 64);
    }
    if (!__ballot_sync(0xffffffffu, alive != 0)) return;
    for (int t = 0; t < J.ntarget; t++) {
        const bool ok = alive >> t & 1;
        const uint32_t mask = __ballot_sync(0xffffffffu, ok);
        if (!mask) continue;
        uint32_t at = 0;
        if (lane == 0) at = atomicAdd(J.n + t, uint32_t(__popc(mask)));
        at = __shfl_sync(0xffffffffu, at, 0);
        if (ok) {
            at += GateQueues::rank(mask, lane);
            if (at < J.cap) J.out[uint64_t(J.cap) * t + at] = k;
        }
    }
}
__global__ void family_kernel(const FamilyJob J) {
    const uint32_t lane = threadIdx.x & 31, each = 32 * J.ntarget;
    uint32_t *const own = family_sm + (threadIdx.x >> 5) * (each + 64 * (2 + J.ntarget)), *const q = own + each;
    uint32_t n = 0;
    float *const sum = reinterpret_cast<float *>(own) + lane;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; (i & ~31u) < J.count; i += gridDim.x * blockDim.x) {
        uint32_t alive = 0;
        for (int t = 0; t < J.ntarget; t++) sum[t * 32] = 0;
        if (i < J.count) {
            uint64_t wlo, whi;
            halves(0, J.in[i], wlo, whi);
            alive = family_octaves(J, 0, J.cut, wlo, whi, J.all, sum, 32);
        }
        const uint32_t mask = __ballot_sync(0xffffffffu, alive != 0);
        if (!mask) continue;
        if (alive) {
            const uint32_t p = n + GateQueues::rank(mask, lane);
            q[p] = i;
            q[64 + p] = alive;
            for (int t = 0; t < J.ntarget; t++) reinterpret_cast<float *>(q)[128 + 64 * t + p] = sum[t * 32];
        }
        n += __popc(mask);
        __syncwarp();
        if (n >= 32) family_rest(J, q, n, lane);
    }
    if (n) family_rest(J, q, n, lane);
}
struct CudaFamilyState {
    cudaStream_t stream = nullptr;
    FamilyJob J{};
};
bool CudaFamily::init(const std::vector<CudaFamilyTarget> &targets, uint32_t capacity) {
    st = new CudaFamilyState;
    FamilyJob &J = st->J;
    n.assign(targets.size(), 0);
    if (targets.empty() || targets.size() > size_t(MOST)) return false;
    struct Oct {
        std::array<uint64_t, 4> q;
        double worth = 0;
        std::vector<FamilyTerm> t;
    };
    std::vector<Oct> all;
    for (size_t t = 0; t < targets.size(); t++)
        for (const auto &c : targets[t].terms) {
            const std::array<uint64_t, 4> q{c.q[0], c.q[1], c.q[2], c.q[3]};
            auto o = std::find_if(all.begin(), all.end(), [&](const Oct &a) { return a.q == q; });
            if (o == all.end()) {
                all.push_back({q});
                o = all.end() - 1;
            }
            const double w = std::floor(c.half * 4294967296.) + 1;
            o->t.push_back({uint32_t(uint64_t(std::llround((c.centre - std::floor(c.centre)) * 4294967296.))),
                            w >= 4294967295. ? 0xffffffffu : uint32_t(w), float(c.weight),
                            uint32_t(t) | uint32_t(targets[t].mode) << 8});
            o->worth +=
                -2 * std::log(std::min(1., 2 * std::max(1e-9, c.half))) + .5 * c.weight / std::max(1e-9, targets[t].limit);
        }
    std::stable_sort(all.begin(), all.end(), [](const Oct &a, const Oct &b) { return a.worth > b.worth; });
    size_t terms = 0;
    for (const auto &o : all) terms += o.t.size();
    if (all.size() > 24 || terms > 144) return false;
    J.noct = int(all.size());
    J.ntarget = int(targets.size());
    J.cap = capacity;
    J.all = (1u << targets.size()) - 1;
    int at = 0;
    for (size_t t = 0; t < targets.size(); t++) J.limit[t] = float(targets[t].limit * 1.000002 + 1e-6);
    for (size_t i = 0; i < all.size(); i++) {
        FamilyOct &O = J.o[i];
        O = {all[i].q[0], all[i].q[1], all[i].q[2], all[i].q[3], 0, uint16_t(at), 0};
        for (const auto &t : all[i].t) {
            O.users |= 1u << (t.who & 255);
            J.t[at++] = t;
        }
        O.to = uint16_t(at);
    }
    // the cut: from 20,000 random seeds within the first octave's windows, how many are left after each octave; a seed
    // that waits costs about two octaves more
    std::vector<double> left(J.noct + 1, 0);
    uint64_t z = 1;
    auto draw = [&]() {
        z = z * 6364136223846793005ULL + 1442695040888963407ULL;
        return uint32_t(z >> 32);
    };
    for (int s = 0; s < 20000; s++) {
        uint32_t alive = J.all;
        float sum[MOST] = {};
        left[0]++;
        for (int q = 0; q < J.noct && alive; q++) {
            uint32_t v[2];
            bool in = false;
            for (int turn = 0; !in && turn < 1000; turn++) {
                v[0] = draw();
                v[1] = draw();
                if (q) break;
                for (int e = J.o[0].from; e < J.o[0].to; e++)
                    in |= std::max(std::min(v[0] - J.t[e].mid, J.t[e].mid - v[0]),
                                   std::min(v[1] - J.t[e].mid, J.t[e].mid - v[1])) <= J.t[e].half;
            }
            for (int e = J.o[q].from; e < J.o[q].to; e++) {
                const FamilyTerm &T = J.t[e];
                const int who = T.who & 255, mode = T.who >> 8;
                const uint32_t a = std::min(v[0] - T.mid, T.mid - v[0]), b = std::min(v[1] - T.mid, T.mid - v[1]);
                double x = a / 4294967296., y = b / 4294967296.;
                if (mode == 1) {
                    x = 4 * x * x * (3 - 4 * x);
                    y = 4 * y * y * (3 - 4 * y);
                } else if (mode == 2) {
                    x *= x;
                    y *= y;
                }
                sum[who] += float(T.weight * (x + y));
                if (std::max(a, b) > T.half || sum[who] > J.limit[who]) alive &= ~(1u << who);
            }
            if (alive) left[q + 1]++;
        }
    }
    double best = 1e30;
    for (int c = 1; c <= J.noct; c++) {
        const double cost = c + left[c] / left[0] * (J.noct - c + 2);
        if (cost < best) {
            best = cost;
            J.cut = c;
        }
    }
    return cudaStreamCreateWithFlags(&st->stream, cudaStreamNonBlocking) == cudaSuccess &&
           cudaMalloc(&J.n, MOST * sizeof(uint32_t)) == cudaSuccess &&
           cudaMalloc(&J.out, size_t(capacity) * 8 * targets.size()) == cudaSuccess;
}
const uint64_t *CudaFamily::list(int t) const { return st->J.out + size_t(st->J.cap) * t; }
bool CudaFamily::run(const uint64_t *in, uint32_t count) {
    FamilyJob &J = st->J;
    J.in = in;
    J.count = count;
    uint32_t now[MOST] = {};
    std::copy(n.begin(), n.end(), now);
    if (!count) return true;
    cudaMemcpyAsync(J.n, now, sizeof now, cudaMemcpyHostToDevice, st->stream);
    card_on(CARD_GATE, st->stream);
    family_kernel<<<std::min(2048u, (count + 127) / 128), 128, 4 * unsigned(32 * J.ntarget + 64 * (2 + J.ntarget)) * 4,
                    st->stream>>>(J);
    card_off();
    // (the caller looks at CudaGate::failed())
    cudaMemcpyAsync(now, J.n, sizeof now, cudaMemcpyDeviceToHost, st->stream);
    if (cudaStreamSynchronize(st->stream) != cudaSuccess) return true;
    for (int t = 0; t < J.ntarget; t++)
        if (now[t] > J.cap) return false;
    n.assign(now, now + J.ntarget);
    return true;
}
CudaFamily::~CudaFamily() {
    if (st) {
        cudaFree(st->J.n);
        cudaFree(st->J.out);
        if (st->stream) cudaStreamDestroy(st->stream);
        delete st;
    }
}
bool CudaGate::init(int device, uint32_t capacity) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n <= device) {
        name = "no CUDA device";
        return false;
    }
    // (a thread waiting for the card sleeps: spinning feeders took whole CPU threads)
    if (!getenv("OCTAVIAN_CUDA_SPIN")) cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
    cudaSetDevice(device);
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, device);
    name = p.name;
    st = new CudaGateState;
    st->cap = capacity;
    if ((st->slot = slots.take()) < 0) {
        name = "too many gates at once";
        return false;
    }
    if (cudaStreamCreateWithFlags(&st->stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaMallocHost(&st->hout, size_t(capacity) * 8) != cudaSuccess) {
        name = "no stream or host memory";
        return false;
    }
    if (cudaMalloc(&st->found, 2 * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&st->out, size_t(capacity) * 8) != cudaSuccess) {
        name = "out of card memory";
        return false;
    }
    return true;
}
void CudaGate::set(const uint64_t *layers, int nlayers, int scheme, const uint64_t *sums, const double *weights, int nsums,
                   double limit, int mode) {
    st->scheme = scheme;
    st->steps = false;
    cost = nullptr;
    st->mode = nsums > 0 ? mode : 0;
    constexpr uint64_t ONE = 1ULL << 45;
    // the sum in integers: weights of at most 2^24, distances in 2^-32; its terms are layers too (Profile adds the
    // window each implies)
    double most = 0, room = limit;
    for (int i = 0; i < nsums; i++) {
        most = std::max(most, fabs(weights[i]));
        if (weights[i] < 0 && mode != 1) room -= weights[i];
    }
    st->room = nsums ? uint64_t(std::max(0., room / most) * 72057594037927936.) : ~0ULL; // (2^56)
    std::vector<std::array<uint64_t, 8>> all;
    std::vector<char> used(nsums, 0);
    auto weight_of = [&](const uint64_t *q, uint64_t centre) {
        uint64_t w = 0;
        for (int s = 0; s < nsums; s++)
            if (!used[s] && std::equal(q, q + 4, sums + 4 * s) && centre == (weights[s] > 0 ? ONE / 2 : 0)) {
                used[s] = 1;
                w += uint64_t(fabs(weights[s]) / most * 16777216.);
            }
        return w;
    };
    // (a window open all round tests nothing)
    for (int i = 0; i < nlayers; i++) {
        const uint64_t *q = layers + 6 * i, w = weight_of(q, q[4]);
        if (w || q[5] < ONE / 2) all.push_back({q[0], q[1], q[2], q[3], (q[4] - q[5]) & (ONE - 1), 2 * q[5], q[4], w});
    }
    for (int s = 0; s < nsums; s++)
        if (!used[s]) {
            const uint64_t *q = sums + 4 * s, c = weights[s] > 0 ? ONE / 2 : 0, w = weight_of(q, c);
            all.push_back({q[0], q[1], q[2], q[3], (c + ONE / 2) & (ONE - 1), ONE, c, w});
        }
    // the narrowest layer first (any order passes the same seeds); centre and half as one circular interval
    std::stable_sort(all.begin(), all.end(), [](const auto &a, const auto &b) { return a[5] < b[5]; });
    if (all.size() > 32) all.resize(32);
    st->nlayers = int(all.size());
    st->nwindows = 0;
    st->share = 1;
    for (const auto &a : all)
        if (a[5] < ONE) {
            st->nwindows++;
            const double w = double(a[5]) / double(ONE);
            st->share *= w * w;
        } // (those open all round come last)
    (void)cudaStreamSynchronize(st->stream);
    if (!all.empty())
        cudaMemcpyToSymbolAsync(cLayer, all.data(), all.size() * sizeof all[0], st->slot * sizeof cLayer[0],
                                cudaMemcpyHostToDevice, st->stream);
    cudaStreamSynchronize(st->stream); // (`all` goes out of scope)
}
bool CudaGate::set_steps(const std::vector<CudaStepTerm> &t, double half, double l1, double l2, double l3) {
#ifndef OCT_SYNTH
    if (st->scheme != 0 || t.size() < 2 || t.size() > 14) return false;
    if (!st->cost && cudaMalloc(&st->cost, size_t(st->cap) * 4) != cudaSuccess) {
        st->cost = nullptr;
        (void)cudaGetLastError();
        return false;
    }
    StepJob J{};
    auto oct = [](const CudaStepTerm &q) {
        StepOct o{};
        const uint64_t L[8] = {q.q[0], q.q[1], q.q[2], q.q[3]};
        const uint64_t x = L[2] ^ L[3];
        const uint32_t l = uint32_t(L[2]), h = uint32_t(L[2] >> 32);
        o.K.xl = uint32_t(x);
        o.K.xh = uint32_t(x >> 32);
        o.K.al = h << 17 | l >> 15;
        o.K.ah = l << 17 | h >> 15;
        o.K.c = uint32_t(uint64_t(std::llround((q.centre - std::floor(q.centre)) * 4294967296.)));
        o.k2 = float(3 * q.weight * 0x1p-62);
        o.k3 = float(2 * q.weight * 0x1p-93);
        return o;
    };
    J.cap = st->cap;
    J.found = st->found;
    J.out = st->out;
    J.cost = st->cost;
    J.half = uint32_t(std::min(half * 4294967296., 2147483647.));
    J.l1 = float(l1);
    J.l2 = float(l2);
    J.l3 = float(l3);
    J.lead = oct(t[0]);
    J.second = oct(t[1]);
    J.na = t[0].q[0];
    J.nb = t[0].q[1];
    J.ea = t[1].q[0] ^ J.na;
    J.eb = t[1].q[1] ^ J.nb;
    for (size_t i = 2; i < t.size(); i++) {
        const int k = J.nrest++;
        J.rest[k] = oct(t[i]);
        J.a[k] = t[i].q[0] ^ J.na;
        J.b[k] = t[i].q[1] ^ J.nb;
        J.root[k] = !k || J.a[k] != J.a[k - 1] || J.b[k] != J.b[k - 1];
    }
    static_assert(sizeof J <= sizeof st->step_job);
    std::memcpy(st->step_job.data(), &J, sizeof J);
    return st->steps = true;
#else
    return false;
#endif
}
const uint64_t *CudaGate::run_card(uint64_t base, uint64_t count, uint32_t &found) {
    static const int fail_at = getenv("OCTAVIAN_FAIL_AT") ? atoi(getenv("OCTAVIAN_FAIL_AT")) : 0;
    static std::atomic<int> runs{0};
    // (a test: this thread's card calls fail from here on)
    if (fail_at && ++runs == fail_at) cudaFree(reinterpret_cast<void *>(16));
    // (indices wait as 32-bit offsets: the caller halves the block)
    if (count >> 32) {
        found = 0;
        return nullptr;
    }
    const uint32_t per = 256, threads = 256;
    const uint64_t blocks = (count + uint64_t(per) * threads - 1) / (uint64_t(per) * threads);
    cudaMemsetAsync(st->found, 0, 2 * sizeof(uint32_t), st->stream);
    found = 0;
    bool summed = false;
    card_on(CARD_GATE, st->stream);
    cost = nullptr;
#ifndef OCT_SYNTH
    if (st->steps) {
        StepJob J;
        std::memcpy(&J, st->step_job.data(), sizeof J);
        J.base = base;
        J.count = count;
        gate_steps<<<uint32_t((count + uint64_t(STEP_PER) * STEP_BLOCK - 1) / (uint64_t(STEP_PER) * STEP_BLOCK)), STEP_BLOCK,
                     STEP_BLOCK / 32 * STEP_WORDS * 4, st->stream>>>(J);
        card_off();
        cudaMemcpyAsync(&found, st->found, sizeof found, cudaMemcpyDeviceToHost, st->stream);
        cudaStreamSynchronize(st->stream);
        cost = st->cost;
        return found <= st->cap ? st->out : nullptr;
    }
    // (1: the kernel for all kinds of seeds, to compare)
    static const bool slow = getenv("OCTAVIAN_GATE_SLOW") && atoi(getenv("OCTAVIAN_GATE_SLOW"));
    // (no room for the list: the kernel below does it all)
    const bool sum = st->room != ~0ULL;
    if (sum && st->scheme == 0 && st->nwindows && !slow && !st->windowed &&
        cudaMalloc(&st->windowed, size_t(st->cap) * 8) != cudaSuccess) {
        st->windowed = nullptr;
        (void)cudaGetLastError();
    }
    const bool ap = st->scheme == 0 && st->nwindows && !slow && (!sum || (st->windowed && st->share < .2));
    summed = ap && sum;
    if (ap && !sum)
        gate_ap<<<uint32_t(blocks), threads, threads / 32 * WARP_WORDS * 4, st->stream>>>(
            ApJob{st->slot, st->nwindows, base, count, st->found, st->out, st->cap}, per);
    else if (ap) { // parts whose seeds within the windows fill about 0.4 of the list
        const uint64_t unit = uint64_t(per) * threads,
                       part = std::max<uint64_t>(1, uint64_t(.4 * st->cap / st->share) / unit) * unit;
        const auto pass = st->mode == 2 ? gate_sum<2> : st->mode == 1 ? gate_sum<1> : gate_sum<0>;
        for (uint64_t a = 0; a < count; a += part) {
            const uint64_t n = std::min(part, count - a);
            cudaMemsetAsync(st->found, 0, sizeof(uint32_t), st->stream);
            gate_ap<<<uint32_t((n + unit - 1) / unit), threads, threads / 32 * WARP_WORDS * 4, st->stream>>>(
                ApJob{st->slot, st->nwindows, base + a, n, st->found, st->windowed, st->cap}, per);
            pass<<<1024, 256, 0, st->stream>>>(
                SumJob{st->slot, st->nlayers, st->room, st->windowed, st->found, st->out, st->cap});
        }
    } else
#endif
        (st->mode == 2   ? gate_kernel<2>
         : st->mode == 1 ? gate_kernel<1>
                         : gate_kernel<0>)<<<uint32_t(blocks), threads, threads / 32 * WARP_WORDS * 4, st->stream>>>(
            st->slot, base, count, per, st->nlayers, st->room, st->scheme, st->found, st->out, st->cap);
    card_off();
    uint32_t f[2];
    cudaMemcpyAsync(f, st->found, sizeof f, cudaMemcpyDeviceToHost, st->stream);
    cudaStreamSynchronize(st->stream);
    found = f[summed];
    return found <= st->cap ? st->out : nullptr;
}
bool CudaGate::run(uint64_t base, uint64_t count, std::vector<uint64_t> &out) {
    uint32_t found;
    const bool ok = run_card(base, count, found) != nullptr;
    const uint32_t n = std::min(found, st->cap);
    cudaMemcpyAsync(st->hout, st->out, size_t(n) * 8, cudaMemcpyDeviceToHost, st->stream);
    cudaStreamSynchronize(st->stream);
    out.insert(out.end(), st->hout, st->hout + n);
    return ok;
}
bool CudaGate::failed() { return cudaPeekAtLastError() != cudaSuccess; }
const char *CudaGate::error() { return cudaGetErrorString(cudaPeekAtLastError()); }
CudaGate::~CudaGate() {
    if (st) {
        cudaFree(st->found);
        cudaFree(st->out);
        cudaFree(st->cost);
        if (st->windowed) cudaFree(st->windowed);
        if (st->hout) cudaFreeHost(st->hout);
        if (st->stream) cudaStreamDestroy(st->stream);
        slots.give(st->slot);
        delete st;
    }
}
}
#ifdef OCT_SYNTH
namespace octavian {
void synth_card_gate(const GSynthTab &t) { synth_set(t); }
}
#endif
