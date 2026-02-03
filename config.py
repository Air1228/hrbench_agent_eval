"""
HRBench Agentic Evaluation Configuration
For Qwen3-VL-8B-Instruct with image_zoom_in_tool

Based on official Qwen cookbook: cookbook_think_with_images.ipynb
Reference: https://arxiv.org/pdf/2511.21631

Target: 2x 48GB GPUs
"""

import os

# =============================================================================
# Model Configuration
# =============================================================================
MODEL_PATH = "/data/models/Qwen/Qwen3-VL-8B-Instruct"
MODEL_NAME = "Qwen3-VL-8B-Instruct"

# VLLM Server Configuration (for 2x 48GB GPUs)
VLLM_CONFIG = {
    "host": "0.0.0.0",
    "port": 8000,
    "model": MODEL_PATH,
    "served_model_name": MODEL_NAME,
    "tensor_parallel_size": 2,          # Use both GPUs
    "max_model_len": 65536,             # Higher limit with 96GB total VRAM
    "gpu_memory_utilization": 0.90,
    "trust_remote_code": True,
    "max_num_seqs": 16,                 # Higher batch size with more memory
    "enforce_eager": False,             # Enable CUDA graphs for speed
}

# Qwen-Agent LLM Configuration (matching official cookbook exactly)
LLM_CONFIG = {
    "model_type": "qwenvl_oai",
    "model": MODEL_NAME,
    "model_server": f"http://localhost:{VLLM_CONFIG['port']}/v1",
    "api_key": "EMPTY",
    "generate_cfg": {
        "top_p": 0.8,
        "top_k": 20,
        "temperature": 0.7,
        "repetition_penalty": 1.0,
        "presence_penalty": 1.5,
    }
}

# =============================================================================
# Dataset Configuration
# =============================================================================
DATA_ROOT = os.environ.get("LMUData", "/data/VLM_Dataset/VLMEvalKitData")

DATASETS = {
    "HRBench4K": {
        "tsv_path": os.path.join(DATA_ROOT, "HRBench4K_local.tsv"),
        "image_root": os.path.join(DATA_ROOT, "images", "HRBench4K"),
    },
    "HRBench8K": {
        "tsv_path": os.path.join(DATA_ROOT, "HRBench8K_local.tsv"),
        "image_root": os.path.join(DATA_ROOT, "images", "HRBench8K"),
    },
}

# =============================================================================
# Agent Configuration
# =============================================================================
AGENT_CONFIG = {
    "tools": ["image_zoom_in_tool"],
    "max_rounds": 16,                   # Maximum tool calling rounds
    "work_dir": "/tmp/hrbench_agent_workdir",
}

# System prompt for agentic evaluation
# From official Qwen cookbook: cookbook_think_with_images.ipynb
# Note: Tool schema is NOT included here - Qwen-Agent injects it automatically
SYSTEM_PROMPT = """Your role is that of a research assistant specializing in visual information. Answer questions about images by looking at them closely and then using research tools. Please follow this structured thinking process and show your work.

Start an iterative loop for each question:

- **First, look closely:** Begin with a detailed description of the image, paying attention to the user's question. List what you can tell just by looking, and what you'll need to look up.
- **Next, find information:** Use a tool to research the things you need to find out.
- **Then, review the findings:** Carefully analyze what the tool tells you and decide on your next action.

Continue this loop until your research is complete.

To finish, bring everything together in a clear, synthesized answer that fully responds to the user's question."""

# =============================================================================
# Output Configuration
# =============================================================================
OUTPUT_DIR = "/home/lxz/hrbench/hrbench_agent_eval/outputs"
LOG_LEVEL = "INFO"

# =============================================================================
# Evaluation Settings
# =============================================================================
EVAL_CONFIG = {
    "save_trajectories": False,         # Disabled - causes huge checkpoint files
    "save_intermediate": True,          # Save intermediate results
    "resume_from_checkpoint": True,     # Enable resuming from last checkpoint
    "num_workers": 1,                   # Sequential for agentic evaluation
}
