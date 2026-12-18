# Running on VALAR (Koç University HPC)

## What our accounts can use

Checked on 18 December 2026 with `sinfo`, `scontrol show partition` and `sacctmgr`:

| | |
|---|---|
| Account / QoS | `comx29` |
| Partition | `t4_ai` (nodes ai01–ai08, 8 × Tesla T4 each, 8 h max per job) |
| Limit | **1 T4 GPU per user** at a time |
| Software | `cuda/12.9.1`, `nccl/2.28.9-cuda12.9` modules; conda Python 3.10 |

**This is enough for all single-GPU work, but not for 2 or 4 GPUs.** The
multi-GPU phases need the course staff to raise the limit (4 GPUs on one
node). Nodes with 4+ GPUs exist (ai01–ai08 have 8 T4s each), but our QoS
caps us at one.

## One-time setup

```bash
ssh nmammadov23@login.valar.ku.edu.tr     # or your own username; Koç VPN when off campus
cd /scratch/$USER && mkdir -p p4 && cd p4
# get the code (no git on the login node: copy it, or `module avail git`)
/opt/ohpc/pub/compiler/conda3/latest/bin/python3 -m venv venv
source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "transformers>=4.35,<5" numpy
```

Jobs must run from `/scratch/$USER`. Keep weights (`models/`) and the Hugging
Face cache there too (`scripts/valar/env.sh` sets `HF_HOME`).

## Every session

```bash
cd /scratch/$USER/p4/mini-multi-gpu-inference
source scripts/valar/env.sh            # CUDA + NCCL modules, GPU_ARCH=sm_75
source ../venv/bin/activate            # only for the Python scripts

# interactive GPU shell (1 T4, up to 8 h; ask for less so you get it sooner)
srun -p t4_ai -A comx29 --qos=comx29 --gres=gpu:1 -c 4 --mem=16G -t 01:00:00 --pty bash

# or a one-shot check: build + tests + environment record
srun -p t4_ai -A comx29 --qos=comx29 --gres=gpu:1 -c 4 --mem=16G -t 00:30:00 \
     bash scripts/valar/check_node.sh
```

Never run builds, tests or weight conversion on the login node.

## Useful commands

| Command | What it does |
|---|---|
| `squeue -u $USER` | your jobs |
| `scancel <jobid>` | cancel a job |
| `valar-nodes` | node and GPU overview |
| `nvidia-smi topo -m` | GPU interconnect on the current node (PCIe vs NVLink) |
