#!/usr/bin/env bash
#
# Setup Script for HRBench Agentic Evaluation
# Creates isolated conda environment and installs dependencies
#
set -euo pipefail

# unset http_proxy
# unset https_proxy

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="hrbench_agent"

echo "============================================================"
echo "HRBench Agentic Evaluation - Environment Setup"
echo "============================================================"

# Check if conda is available
if ! command -v conda &> /dev/null; then
    echo "ERROR: conda is not installed or not in PATH"
    exit 1
fi

source "$(conda info --base)/etc/profile.d/conda.sh"

# Create new conda environment (isolated from existing hrbench env)
echo "[1/5] Creating conda environment: ${ENV_NAME}"
if conda env list | grep -q "^${ENV_NAME} "; then
    echo "Environment ${ENV_NAME} already exists. Updating..."
    conda activate "${ENV_NAME}"
else
    conda create -n "${ENV_NAME}" python=3.10 -y
    conda activate "${ENV_NAME}"
fi

# Install PyTorch with CUDA
echo "[2/5] Installing PyTorch with CUDA support"
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 -i https://pypi.tuna.tsinghua.edu.cn/simple

# Install VLLM
echo "[3/5] Installing VLLM"
pip install vllm -i https://pypi.tuna.tsinghua.edu.cn/simple

# Install Qwen-Agent
echo "[4/5] Installing Qwen-Agent"
cd "${SCRIPT_DIR}/Qwen-Agent"
pip install -e .

# Install additional dependencies
echo "[5/5] Installing additional dependencies"
pip install Pillow requests tqdm python-dateutil

# Create output directory
mkdir -p "${SCRIPT_DIR}/outputs"

# Make scripts executable
chmod +x "${SCRIPT_DIR}/start_vllm_server.sh"
chmod +x "${SCRIPT_DIR}/run_eval.py"

echo ""
echo "============================================================"
echo "Setup Complete!"
echo "============================================================"
echo ""
echo "Environment: ${ENV_NAME}"
echo ""
echo "Next steps:"
echo "  1. Activate environment:"
echo "     conda activate ${ENV_NAME}"
echo ""
echo "  2. Start VLLM server (in a separate terminal):"
echo "     cd ${SCRIPT_DIR}"
echo "     bash start_vllm_server.sh"
echo ""
echo "  3. Run evaluation (after server is ready):"
echo "     python run_eval.py --dataset HRBench4K"
echo "     python run_eval.py --dataset HRBench8K"
echo "     python run_eval.py --dataset all"
echo ""
echo "============================================================"
