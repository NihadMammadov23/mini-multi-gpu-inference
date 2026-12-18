"""End-to-end correctness: our CUDA engine vs Hugging Face, token by token.

    python tests/test_correctness.py --weights models/gpt2_124M.bin
    python tests/test_correctness.py --weights models/gpt2_124M.bin --max-new-tokens 64

Runs every prompt through the HF reference (greedy, fp32) and through
./build/gpt2, then compares the generated token ids. On a mismatch it reports
the first diverging step and the HF top-2 logit gap there: a gap near 0 is
an fp32 rounding tie, a large gap is a real bug.
"""
import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from reference_hf import greedy_reference, load  # noqa: E402

PROMPTS = [
    "The meaning of life is",
    "In a shocking finding, scientists discovered a herd of unicorns living in",
    "def fibonacci(n):",
    "Koç University is located in",
    "Hello",  # 1-token prompt: prefill and decode paths meet immediately
]


def run_engine(binary, weights, input_ids, max_new_tokens, extra_args):
    cmd = [binary, "--weights", weights, "--tokens", " ".join(map(str, input_ids)),
           "--max-new-tokens", str(max_new_tokens), *extra_args]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"engine exited with {proc.returncode}:\n{proc.stderr.strip()}")
    for line in proc.stdout.splitlines():
        if line.startswith("generated:"):
            return [int(t) for t in line.split()[1:]]
    raise RuntimeError(f"no 'generated:' line in engine output:\n{proc.stdout}")


def main():
    p = argparse.ArgumentParser(description="Compare CUDA engine with Hugging Face")
    p.add_argument("--weights", default="models/gpt2_124M.bin")
    p.add_argument("--binary", default="./build/gpt2")
    p.add_argument("--model", default="gpt2", help="HF id or local dir (models/gpt2)")
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("engine_args", nargs="*", help="extra args for the engine, after --")
    args = p.parse_args()

    model, tok = load(args.model)
    failures = 0
    for prompt in PROMPTS:
        ids = tok.encode(prompt)
        expected, gaps = greedy_reference(model, ids, args.max_new_tokens)
        try:
            got = run_engine(args.binary, args.weights, ids, args.max_new_tokens,
                             args.engine_args)
        except RuntimeError as e:
            failures += 1
            print(f"ERROR {prompt!r}\n  {e}")
            continue

        if got == expected:
            print(f"PASS  {prompt!r} ({len(expected)} tokens)")
            continue
        failures += 1
        k = next((i for i, (a, b) in enumerate(zip(got, expected)) if a != b),
                 min(len(got), len(expected)))
        print(f"FAIL  {prompt!r}: first mismatch at step {k}")
        print(f"  expected: {expected[k:k + 8]}  {tok.decode(expected[:k + 1])!r}")
        print(f"  got     : {got[k:k + 8]}  {tok.decode(got[:k + 1])!r}")
        if k < len(gaps):
            print(f"  HF top-2 logit gap at step {k}: {gaps[k]:.4f}")

    print(f"\n{len(PROMPTS) - failures}/{len(PROMPTS)} prompts match")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
