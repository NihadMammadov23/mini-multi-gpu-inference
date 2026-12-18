# Profiling with Nsight Systems (Phase 5, Huseyn Aliyev)

```bash
nsys profile -t cuda,nvtx,cublas,osrt --cuda-graph-trace=node \
     -o profiling/tp4_b1 ./build/gpt2 --weights models/gpt2_124M.bin \
     --tokens "$IDS" --max-new-tokens 32
nsys stats profiling/tp4_b1.nsys-rep --report cuda_gpu_kern_sum
```

Goal: show what fraction of one **decode step** is `ncclAllReduce` on 2 and 4
GPUs. Add NVTX ranges (`nvtxRangePushA("decode_step")`) around steps to make
the timeline readable.

- Commit **screenshots** to `screenshots/` (PNG); `.nsys-rep` traces are git-ignored.
