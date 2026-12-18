# Load the VALAR software environment for this project.
#   source scripts/valar/env.sh
#
# CUDA 12.9 + the matching NCCL module (which sets NCCL_HOME for the Makefile).
# GPU_ARCH defaults to the T4 (sm_75), the GPU our course account (comx29)
# can use in the t4_ai partition. Override it on other nodes:
#   V100 sm_70 · A100 sm_80 · A40 / RTX A6000 sm_86 · L40S sm_89

module purge > /dev/null 2>&1
module load cuda/12.9.1 nccl/2.28.9-cuda12.9

export GPU_ARCH="${GPU_ARCH:-sm_75}"
export P4_SCRATCH="/scratch/$USER/p4"
export HF_HOME="$P4_SCRATCH/hf_cache"   # keep Hugging Face downloads out of /home
mkdir -p "$HF_HOME"
