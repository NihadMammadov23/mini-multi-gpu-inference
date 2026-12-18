"""GPT-2 tokenizer helper. The CUDA engine works on token ids only.

    python scripts/tokenizer_tool.py encode "The meaning of life is"
    -> 464 3616 286 1204 318
    python scripts/tokenizer_tool.py decode "464 3616 286 1204 318"
    -> The meaning of life is
"""
import argparse

from transformers import GPT2TokenizerFast


def main():
    p = argparse.ArgumentParser(description="GPT-2 tokenizer helper")
    p.add_argument("mode", choices=["encode", "decode"])
    p.add_argument("text", help="text to encode, or space-separated ids to decode")
    p.add_argument("--model", default="gpt2", help="HF id or local dir (models/gpt2)")
    args = p.parse_args()

    tok = GPT2TokenizerFast.from_pretrained(args.model)
    if args.mode == "encode":
        print(" ".join(str(i) for i in tok.encode(args.text)))
    else:
        print(tok.decode([int(i) for i in args.text.split()]))


if __name__ == "__main__":
    main()
