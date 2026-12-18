# Mini Multi-GPU GPT-2 Inference: Final Report

## 1. Introduction
## 2. Single-GPU engine
### 2.1 Kernels
### 2.2 KV cache
### 2.3 Correctness vs Hugging Face
## 3. Tensor parallelism
### 3.1 Sharding scheme
### 3.2 Communication (2 AllReduces / layer)
## 4. Evaluation
### 4.1 Setup (GPUs, interconnect, software versions)
### 4.2 Prefill throughput
### 4.3 Decode latency
### 4.4 Nsight Systems: AllReduce share of a decode step
## 5. Where tensor parallelism stops helping
## 6. Conclusion
