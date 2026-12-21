# Mini Multi-GPU GPT-2 Inference

GPT-2 Small (124M) inference written from scratch in CUDA C++, scaled from 1 to
2 to 4 GPUs with Megatron-style tensor parallelism over NCCL.

- **Matrix multiplies:** cuBLAS
- **Custom kernels:** embedding, layer norm, causal softmax, GELU, sampling
- **Decoding:** prefill + token-by-token generation with a KV cache
- **Correctness:** token-by-token comparison against Hugging Face `transformers`
- **Multi-GPU:** attention heads + MLP split across GPUs, 2 `ncclAllReduce` per layer
- **Evaluation:** prefill throughput and per-token latency on 1/2/4 GPUs, Nsight Systems profiles

| Team member | Role |
|---|---|
| Nihad Mammadov | CUDA kernels, single-GPU engine, KV cache (plan tasks A1–A4) |
| Huseyn Aliyev | HF reference, weight conversion, tensor parallelism, benchmarking (plan tasks B1–B5) |

## Status

See [docs/ROADMAP.md](docs/ROADMAP.md) for the phase checklist and the midterm-demo scope.

## Repository layout

```text
include/      shared headers: the interface contract between A and B
src/          engine sources (main, model, weights, kv cache, distributed)
src/kernels/  custom CUDA kernels (one file per kernel)
scripts/      Python tooling: download, convert weights, HF reference, tokenizer
tests/        kernel unit tests (CUDA), end-to-end HF comparison (Python), NCCL smoke test
benchmarks/   benchmark scripts and summarized results
profiling/    Nsight Systems instructions and screenshots
gui/          browser playground: run the engine, compare with HF, run tests
docs/         architecture, roadmap, contribution workflow
report/       final report
```

## Setup (on the GPU node)

Requirements: CUDA toolkit (11.8+), cuBLAS, NCCL, Python 3.9+.

```bash
# 1. Python tooling (only used for reference + conversion, not for inference)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Download GPT-2 small and export weights to our binary format
python scripts/download_model.py
python scripts/convert_weights.py --out models/gpt2_124M.bin

# 3. Build (set GPU_ARCH to match your GPU: sm_70 V100, sm_75 T4, sm_80 A100, sm_86 RTX 30xx/A40, sm_89 L4/RTX 40xx)
make GPU_ARCH=sm_80

# 4. Sanity checks
./build/nccl_smoke 4          # all 4 GPUs visible and AllReduce works
./build/test_kernels          # custom kernels vs CPU reference
```

## Running

The engine takes token IDs (the tokenizer lives in Python):

```bash
IDS=$(python scripts/tokenizer_tool.py encode "The meaning of life is")
./build/gpt2 --weights models/gpt2_124M.bin --tokens "$IDS" --max-new-tokens 20
# the engine prints a line: "generated: <id> <id> ..."
python scripts/tokenizer_tool.py decode "<ids printed above>"
```

Compare against Hugging Face:

```bash
python scripts/reference_hf.py --prompt "The meaning of life is" --max-new-tokens 20
python tests/test_correctness.py --weights models/gpt2_124M.bin
```

## Web GUI

```bash
python gui/server.py   # http://127.0.0.1:8765
```

Prompt in, engine output vs Hugging Face token by token, timings, and one-click
tests. For running it on VALAR through an SSH tunnel, see [gui/README.md](gui/README.md).

## Contributing

Read [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md) before your first push.
Short version: never commit to `main`, one feature branch per task, Conventional
Commit messages, every PR reviewed by the other teammate.
