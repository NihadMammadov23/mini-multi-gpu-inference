// Tensor-parallel context: one per GPU. Single-GPU runs use world_size = 1
// and never call NCCL.
//
// Process model: one process, one host thread per GPU, communicators from
// ncclCommInitAll (docs/ARCHITECTURE.md section 6).
//
// Owner: Huseyn Aliyev
#pragma once

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#include <nccl.h>

#define NCCL_CHECK(call)                                                        \
    do {                                                                        \
        ncclResult_t r_ = (call);                                               \
        if (r_ != ncclSuccess) {                                                \
            fprintf(stderr, "NCCL error %s at %s:%d: %s\n", #call, __FILE__,    \
                    __LINE__, ncclGetErrorString(r_));                          \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

struct TPContext {
    int rank = 0;
    int world_size = 1;
    int device = 0;
    ncclComm_t comm = nullptr; // nullptr when world_size == 1
    cudaStream_t stream = nullptr;
};

// Create world_size contexts on GPUs 0..world_size-1 (one stream each).
std::vector<TPContext> tp_init(int world_size);
void tp_destroy(std::vector<TPContext>& ctxs);

// In-place sum across all ranks; no-op when world_size == 1.
void tp_allreduce_sum(float* buf, size_t count, const TPContext& ctx);
