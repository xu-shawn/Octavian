// tools/fit/cpucard/cuda_runtime.h: the few CUDA calls tools/fit/cardsample.cpp makes, on plain memory: with
// cpucard.cpp the sampler runs on a CPU (bin/cardsample_cpu)
#pragma once
#include <cstdlib>
#include <cstring>
#include <type_traits>
enum cudaError_t { cudaSuccess = 0 };
enum { cudaMemcpyHostToDevice };
inline cudaError_t cudaMallocHost(auto **p, size_t n) {
    *p = static_cast<std::remove_reference_t<decltype(*p)>>(malloc(n));
    return cudaSuccess;
}
inline cudaError_t cudaMalloc(auto **p, size_t n) {
    *p = static_cast<std::remove_reference_t<decltype(*p)>>(malloc(n));
    return cudaSuccess;
}
inline cudaError_t cudaMemcpy(void *a, const void *b, size_t n, int) {
    memcpy(a, b, n);
    return cudaSuccess;
}
