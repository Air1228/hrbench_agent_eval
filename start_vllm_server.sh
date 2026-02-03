#!/usr/bin/env bash
#
# Start VLLM Server for HRBench Agentic Evaluation
# Configured for 2x 48GB GPUs (tensor parallel)
#
set -euo pipefail

# Configuration
MODEL_PATH="/data/models/Qwen/Qwen3-VL-8B-Instruct"
MODEL_NAME="Qwen3-VL-8B-Instruct"
PORT=8000
HOST="0.0.0.0"

# GPU Configuration (2x 48GB GPUs)
export CUDA_VISIBLE_DEVICES=0,1
TENSOR_PARALLEL_SIZE=2
MAX_MODEL_LEN=65536           # Higher with 96GB total VRAM
GPU_MEMORY_UTILIZATION=0.90
MAX_NUM_SEQS=16

# VLLM Configuration
export VLLM_WORKER_MULTIPROC_METHOD=spawn

echo "============================================================"
echo "Starting VLLM Server for HRBench Agentic Evaluation"
echo "============================================================"
echo "Model: ${MODEL_PATH}"
echo "Served as: ${MODEL_NAME}"
echo "Host: ${HOST}:${PORT}"
echo "GPUs: ${CUDA_VISIBLE_DEVICES} (TP=${TENSOR_PARALLEL_SIZE})"
echo "Max Model Length: ${MAX_MODEL_LEN}"
echo "GPU Memory Utilization: ${GPU_MEMORY_UTILIZATION}"
echo "============================================================"

# Activate conda environment if needed
if command -v conda &> /dev/null; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate hrbench 2>/dev/null || true
fi

# Start VLLM server
python -m vllm.entrypoints.openai.api_server \
    --model "${MODEL_PATH}" \
    --served-model-name "${MODEL_NAME}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
    --max-num-seqs "${MAX_NUM_SEQS}" \
    --trust-remote-code \
    --enable-auto-tool-choice \
    --tool-call-parser hermes

echo "VLLM server stopped"
