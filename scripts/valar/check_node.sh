#!/bin/bash
# Run INSIDE a GPU allocation, from the repository root:
#   srun -p t4_ai -A comx29 --qos=comx29 --gres=gpu:1 -c 4 --mem=16G -t 00:30:00 \
#        bash scripts/valar/check_node.sh
#
# Records the node's GPUs, interconnect and toolchain, builds the project and
# runs the tests that work on the available GPUs. The environment summary is
# saved to benchmarks/results/env_<node>.txt (small; worth committing).
set -u
cd "$(dirname "$0")/../.."
source scripts/valar/env.sh

mkdir -p benchmarks/results
ENV_FILE="benchmarks/results/env_$(hostname -s).txt"
{
    echo "date:   $(date -Is)"
    echo "node:   $(hostname)"
    echo "job:    ${SLURM_JOB_ID:-none}   CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
    echo
    nvidia-smi --query-gpu=index,name,memory.total,driver_version,compute_cap --format=csv
    echo
    echo "# GPU interconnect (NV# = NVLink; PIX/PXB = same PCIe switch; PHB/NODE/SYS = through the CPU)"
    nvidia-smi topo -m
    echo
    nvcc --version | tail -2
    echo "NCCL_HOME=$NCCL_HOME"
} | tee "$ENV_FILE"

echo
echo "==== build (GPU_ARCH=$GPU_ARCH) ===="
make -j4 GPU_ARCH="$GPU_ARCH" || { echo "BUILD FAILED"; exit 1; }

echo
echo "==== kernel unit tests ===="
./build/test_kernels

N_GPUS=$(nvidia-smi -L | wc -l)
if [ "$N_GPUS" -ge 2 ]; then
    echo
    echo "==== NCCL smoke test on $N_GPUS GPUs ===="
    ./build/nccl_smoke "$N_GPUS"
else
    echo
    echo "(only 1 GPU allocated: skipping nccl_smoke)"
fi
