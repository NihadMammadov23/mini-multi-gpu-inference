"""Download GPT-2 small from Hugging Face into models/gpt2 and print its parameters.

Saving a local copy lets the other scripts run on compute nodes without
internet access (pass --model models/gpt2 to them).

    python scripts/download_model.py [--out models/gpt2]
"""
import argparse

from transformers import GPT2LMHeadModel, GPT2TokenizerFast


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--name", default="gpt2", help="Hugging Face model id")
    p.add_argument("--out", default="models/gpt2", help="local directory to save into")
    args = p.parse_args()

    model = GPT2LMHeadModel.from_pretrained(args.name)
    tok = GPT2TokenizerFast.from_pretrained(args.name)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)

    cfg = model.config
    print(f"saved {args.name} to {args.out}")
    print(f"config: n_layer={cfg.n_layer} n_head={cfg.n_head} n_embd={cfg.n_embd} "
          f"vocab_size={cfg.vocab_size} n_positions={cfg.n_positions} "
          f"activation={cfg.activation_function} eps={cfg.layer_norm_epsilon}")

    print(f"\n{'parameter':45s} {'shape':>16s} {'numel':>12s}")
    total = 0
    for name, t in model.state_dict().items():
        if name == "lm_head.weight":
            continue  # tied to transformer.wte.weight
        if t.dtype != model.dtype:
            continue  # skip non-parameter buffers (e.g. old causal-mask "attn.bias")
        total += t.numel()
        if ".h." in name and not name.startswith("transformer.h.0."):
            continue  # print layer 0 only; the other 11 are identical in shape
        print(f"{name:45s} {str(tuple(t.shape)):>16s} {t.numel():>12,d}")
    print(f"\ntotal parameters (lm_head tied): {total:,d}")


if __name__ == "__main__":
    main()
