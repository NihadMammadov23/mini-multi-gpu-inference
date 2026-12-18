# Benchmarks (Phase 5, Huseyn Aliyev)

Planned sweep (same prompt, same generation length, greedy decoding):

| Dimension | Values |
|---|---|
| GPUs (TP size) | 1, 2, 4 |
| Batch size | 1, 4, 16, 32 |
| Prompt length | 128, 512 |
| New tokens | 128 |

Metrics come from the engine's output lines (`prefill_tokens_per_s`,
`decode_ms_per_token`, see `docs/ARCHITECTURE.md` section 5).

- `results/*.csv`: summarized results (commit these)
- `results/raw/`: raw logs (git-ignored)
- Always record the GPU model, driver, CUDA version and `nvidia-smi topo -m` output with results.
