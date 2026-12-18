# Roadmap

Owner tags: **[Nihad]** Nihad Mammadov, **[Huseyn]** Huseyn Aliyev, **[both]** both.
Every item is closed by a merged PR. Put the PR number next to the item when you tick it.

## Midterm demo (21 December): scope

Nobody expects the full project at the midterm. The goal is to show that the
**foundation is solid and correctness is measurable**: a working repo and
workflow, a validated reference, weights on the GPU, and the first kernels
passing tests. That is enough to show the end-to-end path is under control.

### Must show (realistic in 3 days)

| # | Deliverable | Owner | Branch | How to demo it |
|---|---|---|---|---|
| M1 | Repo, workflow, architecture doc | both | `main` | GitHub: branches, PRs with reviews, this roadmap |
| M2 | 4-GPU node verified, NCCL AllReduce works | Huseyn | `main` | `./build/nccl_smoke 4` |
| M3 | HF reference: prompt → golden token IDs | Huseyn | `feature/hf-reference` | `python scripts/reference_hf.py ...` |
| M4 | Weight converter + verification | Huseyn | `feature/weight-conversion` | `convert_weights.py` (writes, then verifies bit-for-bit) |
| M5 | Engine loads all 124M params onto the GPU | Nihad | `main` | `./build/gpt2 --weights ...` prints param count + GPU memory |
| M6 | Embedding, LayerNorm, GELU, causal softmax, argmax kernels pass unit tests | Nihad | `feature/cuda-kernels` | `./build/test_kernels` |

### Stretch (if M1–M6 are done early)

| # | Deliverable | Owner |
|---|---|---|
| S1 | Full single-GPU prefill; first generated token matches HF | A (B validates) |
| S2 | Layer-by-layer activation comparison vs HF dumps (`--dump-activations`) | Huseyn |

### Suggested schedule

| Day | Nihad Mammadov | Huseyn Aliyev |
|---|---|---|
| Dec 18 | Merge skeleton, build on the node, M5 | Merge skeleton, M2, open PRs for M3/M4 |
| Dec 19 | Embedding, LayerNorm, GELU kernels | Review A's PRs; generate golden outputs; S2 dumps |
| Dec 20 | Softmax + argmax; start forward pass (S1) | Prepare demo slides: architecture, TP plan, roadmap |
| Dec 21 | **Demo.** Tag `v0.1-midterm` on `main` | **Demo** |

### What to say about the rest

Show the TP diagram from `ARCHITECTURE.md` §6 and this roadmap. Phases 2–5
are planned, owners are assigned, and interfaces (`include/*.h`) are frozen so
both of you can work in parallel.

---

## Phase 1: Foundation
- [ ] [both] Create GitHub repository, branch protection on `main`
- [ ] [Huseyn] Verify access to a 4-GPU node (`nvidia-smi topo -m`, `nccl_smoke`)
- [ ] [Nihad] CUDA + cuBLAS + NCCL build works (`make`)
- [ ] [Huseyn] Download GPT-2 small, inspect weights
- [ ] [Huseyn] Weight conversion script
- [ ] [Huseyn] Hugging Face reference script
- [ ] [Nihad] Weight loader: all params on the GPU

## Phase 2: Single-GPU
- [ ] [Nihad] Embedding kernel
- [ ] [Nihad] LayerNorm kernel
- [ ] [Nihad] Causal softmax kernel
- [ ] [Nihad] GELU kernel
- [ ] [Nihad] Sampling kernels (argmax + temperature sampling)
- [ ] [Nihad] cuBLAS matmuls + bias/residual kernels
- [ ] [Nihad] Transformer block + prefill
- [ ] [Nihad] KV cache + autoregressive decode
- [ ] [Huseyn] Token-by-token comparison vs HF (`tests/test_correctness.py`)

## Phase 3: Two GPUs
- [ ] [Huseyn] NCCL init, one thread per GPU
- [ ] [Huseyn] Sharded weight loading (heads / columns / rows)
- [ ] [Huseyn] Attention AllReduce + MLP AllReduce
- [ ] [Huseyn] Per-rank KV cache
- [ ] [both] Output identical to 1 GPU and to HF

## Phase 4: Four GPUs
- [ ] [Huseyn] 3 heads/GPU, MLP split by 4
- [ ] [both] Output identical to HF

## Phase 5: Performance
- [ ] [Huseyn] Benchmark 1/2/4 GPUs × batch sizes {1, 4, 16, 32} × prompt lengths
- [ ] [Huseyn] Prefill tokens/s, decode ms/token
- [ ] [Huseyn] Nsight Systems: AllReduce share of a decode step
- [ ] [both] Explain where TP stops helping

## Phase 6: Submission
- [ ] [both] README, setup from clean checkout
- [ ] [both] Final report with tables + screenshots
- [ ] [both] Tag `v1.0`
