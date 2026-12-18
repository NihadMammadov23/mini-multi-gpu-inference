// NCCL setup for single-process, multi-GPU tensor parallelism.
#include "common.h"
#include "distributed.h"

std::vector<TPContext> tp_init(int world_size) {
    int n_dev = 0;
    CUDA_CHECK(cudaGetDeviceCount(&n_dev));
    if (world_size > n_dev) {
        fprintf(stderr, "requested %d GPUs but only %d visible\n", world_size, n_dev);
        exit(EXIT_FAILURE);
    }

    std::vector<TPContext> ctxs(world_size);
    std::vector<ncclComm_t> comms(world_size, nullptr);
    std::vector<int> devs(world_size);
    for (int r = 0; r < world_size; ++r) devs[r] = r;
    if (world_size > 1) NCCL_CHECK(ncclCommInitAll(comms.data(), world_size, devs.data()));

    for (int r = 0; r < world_size; ++r) {
        ctxs[r].rank = r;
        ctxs[r].world_size = world_size;
        ctxs[r].device = devs[r];
        ctxs[r].comm = comms[r];
        CUDA_CHECK(cudaSetDevice(devs[r]));
        CUDA_CHECK(cudaStreamCreate(&ctxs[r].stream));
    }
    return ctxs;
}

void tp_destroy(std::vector<TPContext>& ctxs) {
    for (auto& c : ctxs) {
        cudaSetDevice(c.device);
        if (c.comm) ncclCommDestroy(c.comm);
        if (c.stream) cudaStreamDestroy(c.stream);
    }
    ctxs.clear();
}

void tp_allreduce_sum(float* buf, size_t count, const TPContext& ctx) {
    if (ctx.world_size == 1) return;
    NCCL_CHECK(ncclAllReduce(buf, buf, count, ncclFloat, ncclSum, ctx.comm, ctx.stream));
}
