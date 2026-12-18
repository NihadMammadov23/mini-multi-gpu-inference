// Error-checking macros and small helpers shared by every source file.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__,    \
                    __LINE__, cudaGetErrorString(err_));                        \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

#define CUBLAS_CHECK(call)                                                      \
    do {                                                                        \
        cublasStatus_t st_ = (call);                                            \
        if (st_ != CUBLAS_STATUS_SUCCESS) {                                     \
            fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)st_, __FILE__,   \
                    __LINE__);                                                  \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

// Check for errors from the most recent kernel launch.
#define CUDA_CHECK_LAST() CUDA_CHECK(cudaGetLastError())

// Placeholder for code that is not written yet. Throws so tests can report
// "not implemented" instead of crashing.
#define NOT_IMPLEMENTED()                                                       \
    throw std::runtime_error(std::string("not implemented: ") + __func__)

__host__ __device__ inline int ceil_div(int a, int b) { return (a + b - 1) / b; }
