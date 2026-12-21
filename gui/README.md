# Web GUI

A browser playground for the engine: type a prompt, run `./build/gpt2`, and see
the output next to the Hugging Face reference, token by token.

- **Generate**: prompt or raw token ids, max new tokens, batch, temperature, seed.
  Shows prefill / decode timings, the generated text with every token colored
  green (matches HF) or red (differs), the first mismatch with the HF top-2 logit
  gap (near 0 = fp32 tie, large = real bug), a step-by-step table, and the raw
  engine output.
- **Tests & tools**: one-click `test_kernels`, `--load-only`, `nccl_smoke`,
  `tests/test_correctness.py`, `nvidia-smi`, with PASS/FAIL highlighted.
- **Run history**: timings of every run in the session, for quick comparisons.

`gui/server.py` uses only the Python standard library plus the `transformers`
already in `requirements.txt`, so the project venv is enough. Without a built
engine, weights, or `transformers`, the page still opens and says what is missing.

## Local

```bash
python gui/server.py            # then open http://127.0.0.1:8765
```

## On VALAR (engine on the GPU node, browser on your laptop)

1. Get a GPU shell and start the server on the compute node:

   ```bash
   cd /scratch/$USER/p4/mini-multi-gpu-inference
   source scripts/valar/env.sh && source ../venv/bin/activate
   srun -p t4_ai -A comx29 --qos=comx29 --gres=gpu:1 -c 4 --mem=16G -t 01:00:00 --pty bash
   hostname                        # e.g. ai03
   python gui/server.py --host 0.0.0.0 --port 8765
   ```

2. On your laptop, tunnel through the login node to that compute node
   (replace `ai03` and the username):

   ```bash
   ssh -N -L 8765:ai03:8765 nmammadov23@login.valar.ku.edu.tr
   ```

3. Open http://127.0.0.1:8765 in your browser.

`--host 0.0.0.0` makes the page reachable by anyone on the cluster network while
it runs (it can only run the fixed commands above, but still): stop it with
Ctrl+C when you are done. The first HF comparison loads the model (~10 s); later
ones are fast.

Options: `--build DIR`, `--weights FILE`, `--model gpt2|models/gpt2`, `--port N`.
