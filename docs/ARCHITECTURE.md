# Architecture & Interface Contract

This document is the agreement between Nihad Mammadov (single-GPU engine) and
Huseyn Aliyev (validation, tensor parallelism). **Change it only through a PR that
both of you approve**: code on both sides depends on it.

## 1. Model dimensions (GPT-2 Small)

| Symbol | Meaning | Value |
|---|---|---:|
| `L` | layers | 12 |
| `NH` | attention heads | 12 |
| `C` | hidden size (`n_embd`) | 768 |
| `HD` | head dim = C / NH | 64 |
| `4C` | MLP hidden size | 3072 |
| `V` | vocab size | 50257 |
| `Tmax` | max positions | 1024 |

All tensors are **fp32, row-major**. `B` = batch, `T` = sequence length.

## 2. Weight file format (`models/gpt2_124M.bin`)

Produced by `scripts/convert_weights.py`, read by `src/weights.cu`.

```
header: 256 x int32
  [0] magic   = 0x47505432  ("GPT2")
  [1] version = 1
  [2] max_seq_len (1024)
  [3] vocab_size  (50257)
  [4] n_layer     (12)
  [5] n_head      (12)
  [6] n_embd      (768)
  [7..255] 0
body: fp32 tensors, back to back, in exactly this order
  wte                 [V, C]
  wpe                 [Tmax, C]
  for l in 0..L-1:                         (layer-major)
    ln_1.weight       [C]
    ln_1.bias         [C]
    attn.c_attn.weight  [C, 3C]   columns = [ Q | K | V ], each C wide
    attn.c_attn.bias    [3C]
    attn.c_proj.weight  [C, C]
    attn.c_proj.bias    [C]
    ln_2.weight       [C]
    ln_2.bias         [C]
    mlp.c_fc.weight   [C, 4C]
    mlp.c_fc.bias     [4C]
    mlp.c_proj.weight [4C, C]
    mlp.c_proj.bias   [C]
  ln_f.weight         [C]
  ln_f.bias           [C]
```

The LM head is **tied** to `wte` (logits = h · wteᵀ), so it is not stored.

Linear weights keep Hugging Face's `Conv1D` layout `[in, out]`, so a layer is
`Y[N, out] = X[N, in] · W[in, out] + b`.

### Calling cuBLAS on row-major data

cuBLAS is column-major. A row-major `[r, c]` matrix is the same memory as a
column-major `[c, r]` matrix (its transpose). So compute `Yᵀ = Wᵀ Xᵀ` without
any transposes:

```c
// Y[N,out] = X[N,in] @ W[in,out]   (all row-major)
cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
            out, N, in,
            &one,  W, out,
                   X, in,
            &zero, Y, out);
```

The tied LM head `logits[N,V] = h[N,C] @ wteᵀ` uses `CUBLAS_OP_T` on `wte`
(`m=V, n=N, k=C, A=wte, lda=C`).

## 3. Forward pass (single GPU)

```
x = wte[tokens] + wpe[pos]                       embedding kernel
for each layer:
    h   = layernorm(x)                           layernorm kernel
    qkv = h @ c_attn.W + b                       cuBLAS + bias kernel
    write K,V of new tokens into KV cache        kv cache kernel
    att = softmax_causal(Q Kᵀ / sqrt(HD))        cuBLAS (batched) + causal softmax kernel
    y   = att @ V                                cuBLAS (batched)
    x  += y @ c_proj.W + b                       cuBLAS + bias/residual kernel
    h   = layernorm(x)
    u   = gelu(h @ c_fc.W + b)                   cuBLAS + GELU kernel
    x  += u @ mlp.c_proj.W + b                   cuBLAS + bias/residual kernel
x = layernorm_f(x)
logits = x[last position] @ wteᵀ                 cuBLAS
next  = argmax / sample(logits)                  sampling kernel
```

* **Prefill:** all `T` prompt tokens at once, `q_offset = 0`.
* **Decode:** 1 token per step, `q_offset = current cache length`.
* GELU is GPT-2's tanh approximation (`gelu_new` in HF).

## 4. KV cache layout

Per GPU: `k_cache`, `v_cache`, each `[L, B, NH_local, Tmax, HD]`.
`NH_local = NH / world_size` (12, 6 or 3). Each GPU stores **only its own
heads**, which is what the project brief requires for tensor parallelism.

## 5. Engine I/O protocol (what tests and benchmarks rely on)

`./build/gpt2` prints these exact line prefixes on stdout (other output goes to stderr):

```
generated: <id> <id> ...        one line per batch element
prefill_ms: <float>
decode_ms_per_token: <float>
prefill_tokens_per_s: <float>
```

`tests/test_correctness.py` and the benchmark scripts parse these lines, so do
not change them without updating those scripts.

## 6. Tensor parallelism plan (Phase 3–4, Huseyn Aliyev)

**Process model:** one process, one host thread per GPU, communicators made
with `ncclCommInitAll`. This avoids needing MPI on the cluster. Every thread
runs the same forward pass on its own shard.

Per layer, rank `r` of `W` GPUs:

| Weight | Split | What rank r holds |
|---|---|---|
| `c_attn` `[C, 3C]` | column (by head) | Q, K and V columns for heads `r·NH/W … (r+1)·NH/W - 1`, i.e. `[C, 3·C/W]` |
| `attn.c_proj` `[C, C]` | row | rows for the same heads, `[C/W, C]` |
| `c_fc` `[C, 4C]` | column | `[C, 4C/W]` |
| `mlp.c_proj` `[4C, C]` | row | `[4C/W, C]` |
| LayerNorms, embeddings, LM head | replicated | full copy |

```
x (replicated) ─ LN ─ local heads attention ─ local c_proj (partial sum) ─ AllReduce ─ +bias ─ + x
x (replicated) ─ LN ─ local c_fc ─ GELU ─ local mlp.c_proj (partial sum) ─ AllReduce ─ +bias ─ + x
```

* Row-parallel biases (`attn.c_proj.bias`, `mlp.c_proj.bias`) are added **once, after** the AllReduce
  (or on rank 0 only), not on every rank.
* `c_attn` columns are `[Q|K|V]`. Rank r's slice is three separate column blocks
  (one from each of Q, K, V), so the loader does a strided copy. Column slices
  of row-major matrices are not contiguous.
* That gives **2 AllReduces per layer, 24 per forward pass**, each `B·T·C` floats.
* `world_size = 1` must run the exact same code path, which makes it the single-GPU engine.
  This is why `model.h` and the loader already take `tp_rank` / `tp_world`.
