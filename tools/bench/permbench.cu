// tools/bench/permbench.cu: how fast a card makes octave permutations, in several memory layouts (one thread an octave,
// as in core/gpu/cudacuts.cu).
// usage: permbench [ROUNDS=64]. Prints ns a permutation and a checksum (the same for every exact variant, but for the
// few octaves with a rejection).
#include "../../core/gpu/fastperm.cuh"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <chrono>
using namespace octavian;
namespace bench_ {
extern __shared__ uint8_t sm8[];
// byte columns: entry i at 128 i + col. INIT: write the identity; SWAP 0: only the addresses are made, 1: read a, b and
// write both, 2: no write of the final entry
template <int UNROLL, int INIT, int SWAP> __device__ __forceinline__ uint32_t col(FastRng r, uint32_t c) {
    if (INIT) {
#pragma unroll 8
        for (uint32_t i = 0; i < 256; i++) sm8[128 * i + c] = uint8_t(i);
    }
    uint32_t n = 256, z = 0;
    for (uint32_t base = c; n; base += 128 * UNROLL) {
#pragma unroll
        for (uint32_t q = 0; q < UNROLL; q++, n--) {
            const uint32_t x = r.low(), t = mul16(x, n), u = mad16(x >> 16, n, t >> 16), at = mad16(u >> 16, 128, base);
            if (!SWAP) {
                z += at;
                continue;
            }
            const uint8_t a = sm8[base + 128 * q], b = sm8[at + 128 * q];
            sm8[at + 128 * q] = a;
            if (SWAP == 1) sm8[base + 128 * q] = b;
            else z += b;
        }
    }
    return z;
}
// words: entry i at byte i & 3 of word i >> 2, the words of a thread 128 bytes apart: the identity is 64 writes, and
// the final entries go out four at a time (PACK)
__device__ __forceinline__ uint32_t word_at(uint32_t j, uint32_t c) { return ((mul16(j, 32) & 0x1f80u) | c) + (j & 3u); }
template <int UNROLL, int PACK> __device__ __forceinline__ void words(FastRng r, uint32_t c) {
#pragma unroll 8
    for (uint32_t i = 0; i < 64; i++) *reinterpret_cast<uint32_t *>(sm8 + 128 * i + c) = 0x03020100u + i * 0x04040404u;
    uint32_t n = 256;
    uint32_t base = c;
    for (uint32_t i = 0; i < 256; i += 4 * UNROLL) {
#pragma unroll
        for (uint32_t g = 0; g < UNROLL; g++, base += 128) {
            uint32_t w[4];
#pragma unroll
            for (uint32_t q = 0; q < 4; q++, n--) {
                const uint32_t x = r.low(), t = mul16(x, n), u = mad16(x >> 16, n, t >> 16),
                               at = word_at(i + 4 * g + q + (u >> 16), c);
                const uint8_t a = sm8[base + q], b = sm8[at];
                sm8[at] = a;
                if (PACK) w[q] = b;
                else sm8[base + q] = b;
            }
            if (PACK) {
                const uint32_t lo = mad16(w[1], 256, w[0]), hi = mad16(w[3], 256, w[2]);
                if (PACK == 1) *reinterpret_cast<uint32_t *>(sm8 + base) = lo | hi << 16;
                else {
                    *reinterpret_cast<uint16_t *>(sm8 + base) = uint16_t(lo);
                    *reinterpret_cast<uint16_t *>(sm8 + base + 2) = uint16_t(hi);
                }
            }
        }
    }
}
// draws from the state's low halves alone: the 17 high bits of rotl(a + b, 17)'s low half are the sum's low 15 bits and
// two more, so x's upper 16 bits come out right but for the carry of what is below them (about 1 draw in 500 is one
// off)
__device__ __forceinline__ uint32_t near_low(FastRng &r) {
    const uint32_t x = ((r.al + r.bl) << 17) + r.al;
    r.step();
    return x;
}
__device__ __forceinline__ uint32_t mulhi16(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mul.wide.u16 %0, %1, %2;" : "=r"(r) : "h"(uint16_t(a >> 16)), "h"(uint16_t(b)));
    return r;
}
// MODE 1: the upper 16 bits of an exact draw; 2: of a near one
template <int UNROLL, int MODE> __device__ __forceinline__ uint32_t near_col(FastRng r, uint32_t c) {
#pragma unroll 8
    for (uint32_t i = 0; i < 256; i++) sm8[128 * i + c] = uint8_t(i);
    uint32_t n = 256;
    for (uint32_t base = c; n; base += 128 * UNROLL) {
#pragma unroll
        for (uint32_t q = 0; q < UNROLL; q++, n--) {
            const uint32_t x = MODE == 2 ? near_low(r) : r.low(), u = mulhi16(x, n), at = mad16(u >> 16, 128, base);
            const uint8_t a = sm8[base + 128 * q], b = sm8[at + 128 * q];
            sm8[at + 128 * q] = a;
            sm8[base + 128 * q] = b;
        }
    }
    return 0;
}
template <int V> __global__ void bench(uint32_t rounds, uint64_t *sum) {
    uint64_t acc = 0;
    const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x, c = V < 10 || V >= 20
                                                                       ? (threadIdx.x & 31) * 4 + (threadIdx.x >> 5)
                                                                       : (threadIdx.x & 31) * 4 + (threadIdx.x >> 5) * 8192;
    for (uint32_t k = 0; k < rounds; k++) {
        FastRng r((uint64_t(id + 1) * 0x9e3779b97f4a7c15ULL) ^ k, uint64_t(k + 1) * 0xbf58476d1ce4e5b9ULL + id);
        r.step();
        r.step();
        r.step();
        const uint32_t i0 = (id * 7 + k) & 255, i1 = (id + 31 * k) & 255;
        if (V == 0) {
            uint32_t x = 0;
            for (int i = 0; i < 256; i++) x += r.low();
            acc += x;
        } else if (V == 1) acc += col<8, 0, 0>(r, c);
        else if (V < 10) {
            acc += V == 2   ? col<8, 1, 0>(r, c)
                   : V == 3 ? col<8, 0, 1>(r, c)
                   : V == 4 ? col<8, 0, 2>(r, c)
                   : V == 5 ? col<8, 1, 1>(r, c)
                            : col<16, 1, 1>(r, c);
            acc += sm8[128 * i0 + c] * 256u + sm8[128 * i1 + c];
        } else if (V == 10) {
            col_perm(r, c);
        } else if (V == 20) {
            col_perm<false>(r, c & 127);
            acc += sm8[128 * i0 + (c & 127)] * 256u + sm8[128 * i1 + (c & 127)];
        } else if (V == 21) {
            near_col<16, 1>(r, c & 127);
            acc += sm8[128 * i0 + (c & 127)] * 256u + sm8[128 * i1 + (c & 127)];
        } else if (V == 22) {
            near_col<16, 2>(r, c & 127);
            acc += sm8[128 * i0 + (c & 127)] * 256u + sm8[128 * i1 + (c & 127)];
        } else {
            if (V == 11) words<2, 0>(r, c);
            else if (V == 12) words<2, 1>(r, c);
            else if (V == 13) words<2, 2>(r, c);
            else if (V == 14) words<4, 1>(r, c);
            else words<8, 1>(r, c);
            acc += sm8[word_at(i0, c)] * 256u + sm8[word_at(i1, c)];
        }
    }
    atomicAdd(reinterpret_cast<unsigned long long *>(sum), (unsigned long long)acc);
}
template <int V> void go(const char *name, int blocks, uint32_t rounds, uint64_t *sum) {
    double best = 1e9;
    uint64_t h = 0;
    for (int rep = 0; rep < 4; rep++) {
        cudaMemset(sum, 0, 8);
        cudaDeviceSynchronize();
        const auto t0 = std::chrono::steady_clock::now();
        bench<V><<<blocks, 128, 32768>>>(rounds, sum);
        cudaDeviceSynchronize();
        const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (t < best) best = t;
        cudaMemcpy(&h, sum, 8, cudaMemcpyDeviceToHost);
    }
    printf("%-50s %.3f ns a permutation, sum %016llx %s\n", name, 1e9 * best / (double(blocks) * 128 * rounds),
           (unsigned long long)h, cudaGetErrorString(cudaGetLastError()));
}
}
using namespace bench_;
int main(int argc, char **argv) {
    setbuf(stdout, nullptr);
    const uint32_t rounds = argc > 1 ? atoi(argv[1]) : 64;
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, 0);
    uint64_t *sum;
    cudaMalloc(&sum, 8);
    const int b = p.multiProcessorCount * 48;
    printf("%s, %d processors\n", p.name, p.multiProcessorCount);
    go<0>("draws only", b, rounds, sum);
    go<1>("draws and places", b, rounds, sum);
    go<2>("identity, draws and places", b, rounds, sum);
    go<3>("columns without the identity", b, rounds, sum);
    go<4>("... nor the final writes", b, rounds, sum);
    go<5>("columns, 8", b, rounds, sum);
    go<6>("columns, 16", b, rounds, sum);
    go<11>("words, 8", b, rounds, sum);
    go<12>("words, 8, packed", b, rounds, sum);
    go<13>("words, 8, packed by halves", b, rounds, sum);
    go<14>("words, 16, packed", b, rounds, sum);
    go<15>("words, 32, packed", b, rounds, sum);
    go<20>("engine's, no check", b, rounds, sum);
    go<21>("exact draws, 16 bits", b, rounds, sum);
    go<22>("near draws, 16 bits", b, rounds, sum);
    return 0;
}
