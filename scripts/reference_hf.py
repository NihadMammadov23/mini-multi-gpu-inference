"""Hugging Face GPT-2 reference: the ground truth our CUDA engine must match.

Runs greedy decoding the same way our engine does (prefill, then one token at a
time with a KV cache) in fp32, and writes the expected token ids to JSON.

    python scripts/reference_hf.py --prompt "The meaning of life is" --max-new-tokens 20
    python scripts/reference_hf.py --tokens "464 3616 286 1204 318" --out golden/life.json
    python scripts/reference_hf.py --prompt "Hello" --dump-activations golden/hello_acts

--dump-activations saves intermediate tensors of the PREFILL pass as .npy, for
locating the first layer where our engine diverges:
    hidden_00.npy          embeddings (wte + wpe)               [T, C]
    hidden_{i:02d}.npy     output of block i-1, i = 1..11       [T, C]
    hidden_12.npy          ln_f(output of block 11)             [T, C]
    logits_last.npy        logits for the last prompt position  [V]
"""
import argparse
import json
import os

import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast


def load(model_name="gpt2"):
    model = GPT2LMHeadModel.from_pretrained(model_name, torch_dtype=torch.float32).eval()
    tok = GPT2TokenizerFast.from_pretrained(model_name)
    return model, tok


@torch.no_grad()
def greedy_reference(model, input_ids, max_new_tokens, dump_dir=None):
    """Greedy decode with KV cache. Returns generated ids and, per step, the gap
    between the top-2 logits (tiny gaps = fp32 differences may legitimately
    flip the choice, worth knowing when a comparison fails)."""
    ids = torch.tensor([input_ids], dtype=torch.long)
    out = model(ids, use_cache=True, output_hidden_states=dump_dir is not None)

    if dump_dir:
        os.makedirs(dump_dir, exist_ok=True)
        for i, h in enumerate(out.hidden_states):
            np.save(os.path.join(dump_dir, f"hidden_{i:02d}.npy"), h[0].numpy())
        np.save(os.path.join(dump_dir, "logits_last.npy"), out.logits[0, -1].numpy())

    generated, gaps = [], []
    for _ in range(max_new_tokens):
        logits = out.logits[0, -1]
        top2 = torch.topk(logits, 2).values
        gaps.append(float(top2[0] - top2[1]))
        nxt = int(torch.argmax(logits))
        generated.append(nxt)
        out = model(torch.tensor([[nxt]]), past_key_values=out.past_key_values, use_cache=True)
    return generated, gaps


def main():
    p = argparse.ArgumentParser(description="Hugging Face GPT-2 greedy reference")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--prompt", help="prompt text")
    src.add_argument("--tokens", help="prompt as space-separated token ids")
    p.add_argument("--max-new-tokens", type=int, default=20)
    p.add_argument("--model", default="gpt2", help="HF id or local dir (models/gpt2)")
    p.add_argument("--out", default="golden/reference.json")
    p.add_argument("--dump-activations", metavar="DIR")
    args = p.parse_args()

    model, tok = load(args.model)
    input_ids = tok.encode(args.prompt) if args.prompt else [int(t) for t in args.tokens.split()]
    generated, gaps = greedy_reference(model, input_ids, args.max_new_tokens,
                                       args.dump_activations)

    result = {
        "model": args.model,
        "prompt": tok.decode(input_ids),
        "input_ids": input_ids,
        "generated_ids": generated,
        "generated_text": tok.decode(generated),
        "top2_logit_gap": gaps,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    print(f"prompt ids : {' '.join(map(str, input_ids))}")
    print(f"generated  : {' '.join(map(str, generated))}")
    print(f"text       : {result['prompt']}{result['generated_text']}")
    print(f"min top-2 logit gap: {min(gaps):.4f}")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
