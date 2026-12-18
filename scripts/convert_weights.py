"""Export Hugging Face GPT-2 weights to our binary format (docs/ARCHITECTURE.md section 2).

    python scripts/convert_weights.py --out models/gpt2_124M.bin
    python scripts/convert_weights.py --out models/gpt2_124M.bin --verify-only

The file is a 256-int32 header followed by fp32 tensors in a fixed,
layer-major order. Linear weights keep HF's Conv1D [in, out] layout. After
writing, the file is read back and every tensor is compared bit-for-bit with
the HF state dict.
"""
import argparse
import os

import numpy as np
import torch
from transformers import GPT2LMHeadModel

MAGIC = 0x47505432  # "GPT2"
VERSION = 1
HEADER_INTS = 256


def tensor_order(cfg):
    """(state_dict key, expected shape) in file order. Must match src/weights.cu."""
    C, V, T, L = cfg.n_embd, cfg.vocab_size, cfg.n_positions, cfg.n_layer
    order = [("transformer.wte.weight", (V, C)),
             ("transformer.wpe.weight", (T, C))]
    for l in range(L):
        h = f"transformer.h.{l}."
        order += [
            (h + "ln_1.weight", (C,)),
            (h + "ln_1.bias", (C,)),
            (h + "attn.c_attn.weight", (C, 3 * C)),
            (h + "attn.c_attn.bias", (3 * C,)),
            (h + "attn.c_proj.weight", (C, C)),
            (h + "attn.c_proj.bias", (C,)),
            (h + "ln_2.weight", (C,)),
            (h + "ln_2.bias", (C,)),
            (h + "mlp.c_fc.weight", (C, 4 * C)),
            (h + "mlp.c_fc.bias", (4 * C,)),
            (h + "mlp.c_proj.weight", (4 * C, C)),
            (h + "mlp.c_proj.bias", (C,)),
        ]
    order += [("transformer.ln_f.weight", (C,)),
              ("transformer.ln_f.bias", (C,))]
    return order


def make_header(cfg):
    header = np.zeros(HEADER_INTS, dtype=np.int32)
    header[:7] = [MAGIC, VERSION, cfg.n_positions, cfg.vocab_size,
                  cfg.n_layer, cfg.n_head, cfg.n_embd]
    return header


def to_numpy(t):
    return t.detach().cpu().to(torch.float32).numpy()


def write(path, sd, cfg):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        f.write(make_header(cfg).tobytes())
        for name, shape in tensor_order(cfg):
            arr = to_numpy(sd[name])
            if arr.shape != shape:
                raise ValueError(f"{name}: expected shape {shape}, got {arr.shape}")
            f.write(np.ascontiguousarray(arr).tobytes())


def verify(path, sd, cfg):
    raw = np.fromfile(path, dtype=np.int32, count=HEADER_INTS)
    if not np.array_equal(raw, make_header(cfg)):
        raise ValueError(f"header mismatch: {raw[:7]}")
    body = np.fromfile(path, dtype=np.float32, offset=HEADER_INTS * 4)

    order = tensor_order(cfg)
    expected = sum(int(np.prod(s)) for _, s in order)
    if body.size != expected:
        raise ValueError(f"file has {body.size} floats, expected {expected}")

    off = 0
    for name, shape in order:
        n = int(np.prod(shape))
        if not np.array_equal(body[off:off + n].reshape(shape), to_numpy(sd[name])):
            raise ValueError(f"tensor {name} differs from the HF state dict")
        off += n
    return expected


def main():
    p = argparse.ArgumentParser(description="Export GPT-2 weights for the CUDA engine")
    p.add_argument("--model", default="gpt2", help="HF id or local dir (models/gpt2)")
    p.add_argument("--out", default="models/gpt2_124M.bin")
    p.add_argument("--verify-only", action="store_true",
                   help="check an existing file instead of writing")
    args = p.parse_args()

    model = GPT2LMHeadModel.from_pretrained(args.model, torch_dtype=torch.float32)
    sd, cfg = model.state_dict(), model.config

    if cfg.activation_function != "gelu_new":
        raise ValueError(f"engine implements tanh GELU, model uses {cfg.activation_function}")
    if not torch.equal(sd["lm_head.weight"], sd["transformer.wte.weight"]):
        raise ValueError("lm_head is not tied to wte; the engine assumes it is")

    if not args.verify_only:
        write(args.out, sd, cfg)
        print(f"wrote {args.out}")

    n = verify(args.out, sd, cfg)
    size_mb = os.path.getsize(args.out) / 1e6
    print(f"verified {args.out}: {n:,d} params, {size_mb:.1f} MB, all "
          f"{len(tensor_order(cfg))} tensors bit-identical to HF")
    print(f"config: L={cfg.n_layer} NH={cfg.n_head} C={cfg.n_embd} "
          f"V={cfg.vocab_size} Tmax={cfg.n_positions}")


if __name__ == "__main__":
    main()
