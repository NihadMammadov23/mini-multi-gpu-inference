"""Web GUI for the GPT-2 CUDA engine: type a prompt, run ./build/gpt2, compare with HF.

Standard library only (plus the transformers/torch the project already needs for
the tokenizer and reference). Run it where the engine runs, from the repo root:

    python gui/server.py                       # http://127.0.0.1:8765
    python gui/server.py --port 9000 --host 0.0.0.0

On VALAR the server runs inside a GPU job; open it from your laptop through an
SSH tunnel (see gui/README.md).

Without a built engine the page still works in "reference only" mode: the HF
side runs and the engine side reports what is missing.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GUI_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

EXE = ".exe" if os.name == "nt" else ""
TOOLS = {
    # name: (description, command builder, timeout seconds)
    "test_kernels": ("Kernel unit tests vs CPU reference",
                     lambda cfg: [cfg.bin("test_kernels")], 300),
    "load_only": ("Load all weights onto the GPU (--load-only)",
                  lambda cfg: [cfg.bin("gpt2"), "--weights", cfg.weights, "--load-only"], 120),
    "nccl_smoke": ("NCCL AllReduce smoke test on all visible GPUs",
                   lambda cfg: [cfg.bin("nccl_smoke"), str(max(1, gpu_count()))], 120),
    "test_correctness": ("End-to-end engine vs HF on 5 prompts",
                         lambda cfg: [sys.executable, os.path.join(ROOT, "tests", "test_correctness.py"),
                                      "--weights", cfg.weights, "--binary", cfg.bin("gpt2"),
                                      "--model", cfg.model, "--max-new-tokens", "32"], 900),
    "nvidia_smi": ("GPU overview (nvidia-smi)", lambda cfg: ["nvidia-smi"], 30),
}


class Config:
    def __init__(self, args):
        self.build = os.path.abspath(args.build)
        self.weights = os.path.abspath(args.weights)
        self.model = args.model

    def bin(self, name):
        return os.path.join(self.build, name + EXE)


CFG = None
_hf_lock = threading.Lock()
_hf = {"model": None, "tok": None, "error": None}
_gpu_lock = threading.Lock()  # one engine/test run at a time: they share the GPU


# ---------------------------------------------------------------- HF side

def hf_available():
    try:
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False


def tokenizer():
    with _hf_lock:
        if _hf["tok"] is None:
            from transformers import GPT2TokenizerFast
            _hf["tok"] = GPT2TokenizerFast.from_pretrained(CFG.model)
        return _hf["tok"]


def hf_model():
    with _hf_lock:
        if _hf["model"] is None:
            from reference_hf import load
            _hf["model"], _hf["tok"] = load(CFG.model)
        return _hf["model"]


def hf_reference(ids, n):
    from reference_hf import greedy_reference
    model = hf_model()
    t0 = time.perf_counter()
    generated, gaps = greedy_reference(model, ids, n)
    return generated, gaps, (time.perf_counter() - t0) * 1000


# ---------------------------------------------------------------- engine side

def gpu_count():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10)
        return len([l for l in out.stdout.splitlines() if l.startswith("GPU ")])
    except (OSError, subprocess.TimeoutExpired):
        return 0


def gpu_info():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return []
    gpus = []
    for line in out.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 5:
            gpus.append({"index": parts[0], "name": parts[1], "mem_used_mb": parts[2],
                         "mem_total_mb": parts[3], "util_pct": parts[4]})
    return gpus


def parse_engine_stdout(stdout):
    """Parse the protocol in docs/ARCHITECTURE.md section 5."""
    res = {"generated": [], "metrics": {}}
    for line in stdout.splitlines():
        if line.startswith("generated:"):
            res["generated"].append([int(t) for t in line.split()[1:]])
        else:
            m = re.match(r"^(prefill_ms|decode_ms_per_token|prefill_tokens_per_s):\s*([-\d.eE+]+)", line)
            if m:
                res["metrics"][m.group(1)] = float(m.group(2))
    return res


def parse_engine_stderr(stderr):
    info = {}
    for key, pat in [("gpu", r"\[gpt2\] GPU \d+: (.+)"),
                     ("config", r"\[gpt2\] config: (.+)"),
                     ("params", r"\[gpt2\] parameters on GPU: (.+)"),
                     ("gpu_mem", r"\[gpt2\] GPU memory used: (.+)"),
                     ("stopped", r"\[gpt2\] stopped: (.+)")]:
        m = re.search(pat, stderr)
        if m:
            info[key] = m.group(1).strip()
    return info


def run_engine(ids, n, temperature, seed, batch):
    binary = CFG.bin("gpt2")
    if not os.path.isfile(binary):
        return {"ok": False, "error": f"engine not built: {binary} missing (run make)"}
    if not os.path.isfile(CFG.weights):
        return {"ok": False, "error": f"weights missing: {CFG.weights} (run scripts/convert_weights.py)"}
    cmd = [binary, "--weights", CFG.weights, "--tokens", " ".join(map(str, ids)),
           "--max-new-tokens", str(n), "--batch", str(batch),
           "--temperature", str(temperature), "--seed", str(seed)]
    t0 = time.perf_counter()
    try:
        with _gpu_lock:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, cwd=ROOT)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "engine timed out after 300 s", "cmd": cmd}
    wall_ms = (time.perf_counter() - t0) * 1000
    parsed = parse_engine_stdout(proc.stdout)
    res = {"ok": proc.returncode == 0 and bool(parsed["generated"]),
           "returncode": proc.returncode, "cmd": " ".join(cmd), "wall_ms": wall_ms,
           "stdout": proc.stdout, "stderr": proc.stderr,
           "info": parse_engine_stderr(proc.stderr), **parsed}
    if not res["ok"]:
        res["error"] = res["info"].get("stopped") or (
            f"engine exited with {proc.returncode}" if proc.returncode else "no 'generated:' line")
    return res


# ---------------------------------------------------------------- API

def api_status():
    tools = {name: {"desc": d} for name, (d, _, _) in TOOLS.items()}
    return {
        "root": ROOT,
        "engine": {"path": CFG.bin("gpt2"), "built": os.path.isfile(CFG.bin("gpt2"))},
        "test_kernels_built": os.path.isfile(CFG.bin("test_kernels")),
        "nccl_smoke_built": os.path.isfile(CFG.bin("nccl_smoke")),
        "weights": {"path": CFG.weights, "present": os.path.isfile(CFG.weights),
                    "mb": round(os.path.getsize(CFG.weights) / 1e6, 1)
                    if os.path.isfile(CFG.weights) else None},
        "python": sys.executable,
        "hf": {"available": hf_available(), "model": CFG.model,
               "loaded": _hf["model"] is not None},
        "nvidia_smi": shutil.which("nvidia-smi") is not None,
        "gpus": gpu_info(),
        "tools": tools,
    }


def api_tokenize(body):
    text = body.get("text", "")
    tok = tokenizer()
    ids = tok.encode(text)
    return {"ids": ids, "pieces": [tok.decode([i]) for i in ids]}


def api_generate(body):
    n = max(1, min(int(body.get("max_new_tokens", 20)), 512))
    temperature = float(body.get("temperature", 0))
    seed = int(body.get("seed", 42))
    batch = max(1, min(int(body.get("batch", 1)), 64))
    compare = bool(body.get("compare_hf", True))
    run_eng = bool(body.get("run_engine", True))

    out = {"hf_available": hf_available()}
    if body.get("tokens", "").strip():
        ids = [int(t) for t in body["tokens"].split()]
    elif out["hf_available"]:
        ids = tokenizer().encode(body.get("prompt", ""))
    else:
        return {"error": "transformers is not installed in the Python running this server "
                         f"({sys.executable}), so text cannot be tokenized: type token ids instead, "
                         "or install it and restart the server (see the banner above)"}
    if not ids:
        return {"error": "empty prompt"}
    if len(ids) + n > 1024:
        return {"error": f"prompt ({len(ids)}) + new tokens ({n}) exceeds GPT-2's 1024 positions"}
    out["input_ids"] = ids

    decode = None
    if out["hf_available"]:
        tok = tokenizer()
        decode = lambda xs: [tok.decode([i]) for i in xs]  # noqa: E731
        out["input_pieces"] = decode(ids)

    if run_eng:
        eng = run_engine(ids, n, temperature, seed, batch)
        if decode:
            eng["pieces"] = [decode(g) for g in eng.get("generated", [])]
        out["engine"] = eng

    if compare and out["hf_available"]:
        try:
            gen, gaps, ms = hf_reference(ids, n)
            out["hf"] = {"ok": True, "generated": gen, "gaps": gaps, "wall_ms": ms,
                         "pieces": decode(gen)}
        except Exception as e:  # surface any HF failure in the page
            out["hf"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        if temperature > 0:
            out["hf"]["note"] = "HF reference is greedy; with temperature > 0 a mismatch is expected"
    return out


def api_run(body):
    name = body.get("tool")
    if name not in TOOLS:
        return {"error": f"unknown tool {name!r}"}
    _, build_cmd, timeout = TOOLS[name]
    cmd = build_cmd(CFG)
    if cmd[0] != sys.executable and os.path.isabs(cmd[0]) and not os.path.isfile(cmd[0]):
        return {"ok": False, "cmd": " ".join(cmd), "output": f"{cmd[0]} not found: build it with make"}
    t0 = time.perf_counter()
    try:
        with _gpu_lock:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=ROOT)
    except FileNotFoundError:
        return {"ok": False, "cmd": " ".join(cmd), "output": f"{cmd[0]}: command not found"}
    except subprocess.TimeoutExpired:
        return {"ok": False, "cmd": " ".join(cmd), "output": f"timed out after {timeout} s"}
    output = proc.stdout + (("\n--- stderr ---\n" + proc.stderr) if proc.stderr.strip() else "")
    return {"ok": proc.returncode == 0, "returncode": proc.returncode, "cmd": " ".join(cmd),
            "output": output, "wall_ms": (time.perf_counter() - t0) * 1000}


ROUTES = {"/api/tokenize": api_tokenize, "/api/generate": api_generate, "/api/run": api_run}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *a):
        sys.stderr.write("[gui] " + (fmt % a) + "\n")

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(os.path.join(GUI_DIR, "index.html"), "rb") as f:
                return self._send(200, f.read(), "text/html; charset=utf-8")
        if self.path == "/api/status":
            return self._send(200, api_status())
        self._send(404, {"error": "not found"})

    def do_POST(self):
        fn = ROUTES.get(self.path)
        if fn is None:
            return self._send(404, {"error": "not found"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            self._send(200, fn(body))
        except Exception as e:
            self._send(500, {"error": f"{type(e).__name__}: {e}"})


def main():
    global CFG
    p = argparse.ArgumentParser(description="Web GUI for the GPT-2 CUDA engine")
    p.add_argument("--host", default="127.0.0.1",
                   help="0.0.0.0 to reach it from another machine (e.g. via an SSH tunnel to a compute node)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--build", default=os.path.join(ROOT, "build"), help="directory with gpt2, test_kernels, ...")
    p.add_argument("--weights", default=os.path.join(ROOT, "models", "gpt2_124M.bin"))
    p.add_argument("--model", default="gpt2", help="HF id or local dir for tokenizer + reference")
    args = p.parse_args()
    CFG = Config(args)

    # On Windows SO_REUSEADDR lets a second server bind a port already in use and
    # silently lose every request to the first one: fail loudly instead.
    ThreadingHTTPServer.allow_reuse_address = os.name != "nt"
    try:
        srv = ThreadingHTTPServer((args.host, args.port), Handler)
    except OSError as e:
        sys.exit(f"[gui] cannot listen on {args.host}:{args.port} ({e}). "
                 f"Is the GUI already running? Try --port {args.port + 1}")
    host = "127.0.0.1" if args.host in ("0.0.0.0", "") else args.host
    print(f"[gui] engine : {CFG.bin('gpt2')} ({'found' if os.path.isfile(CFG.bin('gpt2')) else 'NOT BUILT'})")
    print(f"[gui] weights: {CFG.weights} ({'found' if os.path.isfile(CFG.weights) else 'MISSING'})")
    print(f"[gui] HF     : {'transformers available' if hf_available() else 'transformers NOT installed'}")
    print(f"[gui] open http://{host}:{args.port}  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
