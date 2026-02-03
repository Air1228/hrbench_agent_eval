# HRBench Agentic Evaluation

Agentic evaluation framework for reproducing the **HRBench experiments with `image_zoom_in_tool`** as described in the Qwen3-VL Technical Report.

## References

- [Qwen3-VL Technical Report (arXiv:2511.21631)](https://arxiv.org/pdf/2511.21631)
- [Official Qwen Cookbook: Think with Images](https://github.com/QwenLM/Qwen-Agent/blob/main/examples/cookbook_think_with_images.ipynb)
- [HR-Bench Paper (AAAI 2025)](https://github.com/DreamMr/HR-Bench)

## Results

Evaluation results with Qwen3-VL-8B-Instruct:

| Dataset | Accuracy | Samples |
|---------|----------|---------|
| HRBench4K | **80.00%** | 800 |
| HRBench8K | **73.25%** | 800 |

Per-category breakdown:

| Dataset | Single | Cross |
|---------|--------|-------|
| HRBench4K | 85.25% | 74.75% |
| HRBench8K | 78.88% | 67.63% |

## Overview

Unlike standard HRBench evaluation which processes images in a single pass, this agentic approach allows the model to:

1. Analyze the high-resolution image
2. Decide if zooming into specific regions would help
3. Call `image_zoom_in_tool` to crop and examine regions
4. Iterate until confident in the answer

This measures both **accuracy** and **tool usage efficiency**.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        run_eval.py                          │
│                    (Evaluation Script)                      │
└─────────────────────────┬───────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│                       Qwen-Agent                            │
│                      (Assistant)                            │
│  ┌─────────────────┐    ┌─────────────────────────────┐    │
│  │ Agent Loop      │    │ image_zoom_in_tool          │    │
│  │ - Think         │───►│ - Crop by bounding box      │    │
│  │ - Act (tool)    │    │ - Smart resize              │    │
│  │ - Observe       │    │ - Return zoomed image       │    │
│  └────────┬────────┘    └─────────────────────────────┘    │
└───────────┼─────────────────────────────────────────────────┘
            │ OpenAI-compatible API
            ▼
┌─────────────────────────────────────────────────────────────┐
│                     VLLM Server                             │
│  ┌───────────────────────────────────────────────────────┐ │
│  │              Qwen3-VL-8B-Instruct                     │ │
│  │              (Tensor Parallel: 2 GPUs)                │ │
│  └───────────────────────────────────────────────────────┘ │
│  Port: 8000 | Max Length: 65536 | Memory: 90%              │
└─────────────────────────────────────────────────────────────┘
```

## File Structure

```
hrbench_agent_eval/
├── README.md                 # This document
├── config.py                 # All configuration parameters
├── setup.sh                  # Environment setup script
├── start_vllm_server.sh      # VLLM server startup script
├── run_eval.py               # Main evaluation script
├── reparse_results.py        # Re-parse results with improved extraction
├── test_single.py            # Quick test script
├── requirements.txt          # Pip dependencies
├── environment.yml           # Conda environment export
├── outputs/                  # Evaluation results
└── Qwen-Agent/               # Qwen-Agent framework (cloned)
```

## Hardware Requirements

| Component | Requirement |
|-----------|-------------|
| GPU | 2x 48GB (e.g., A6000, L40, RTX 6000 Ada) |
| VRAM Total | 96GB |
| System RAM | 64GB recommended |
| Storage | ~50GB for model + datasets |

## Quick Start

### 1. Clone and Setup

```bash
git clone <this-repo>
cd hrbench_agent_eval

# Create conda environment
bash setup.sh
conda activate hrbench_agent
```

### 2. Install Qwen-Agent

```bash
git clone https://github.com/QwenLM/Qwen-Agent.git
cd Qwen-Agent && pip install -e . && cd ..
```

### 3. Start VLLM Server

In a **separate terminal**:

```bash
conda activate hrbench_agent
bash start_vllm_server.sh
```

Wait until you see:
```
INFO:     Uvicorn running on http://0.0.0.0:8000
```

### 4. Run Evaluation

```bash
# Test single sample first
python test_single.py

# Run full evaluation
python run_eval.py --dataset HRBench4K
python run_eval.py --dataset HRBench8K

# Or both
python run_eval.py --dataset all
```

## Configuration

### VLLM Server (`config.py`)

| Parameter | Value | Description |
|-----------|-------|-------------|
| `tensor_parallel_size` | 2 | Uses both GPUs |
| `max_model_len` | 65536 | Context length |
| `gpu_memory_utilization` | 0.90 | 90% GPU memory |
| `port` | 8000 | API endpoint port |

### Agent Parameters (Matching Official Cookbook)

| Parameter | Value | Source |
|-----------|-------|--------|
| `temperature` | 0.7 | Official cookbook |
| `top_p` | 0.8 | Official cookbook |
| `top_k` | 20 | Official cookbook |
| `repetition_penalty` | 1.0 | Official cookbook |
| `presence_penalty` | 1.5 | Official cookbook |
| `max_rounds` | 16 | Max tool iterations |

## Output Files

Results are saved in `outputs/`:

| File | Content |
|------|---------|
| `*_results_*.json` | Full results with responses |
| `*_metrics_*.json` | Accuracy and statistics |
| `*_reparsed.json` | Results with improved answer extraction |

## Re-parsing Results

If you need to re-extract answers with improved parsing:

```bash
python reparse_results.py outputs/HRBench4K_*.json
```

This fixes common parsing issues without re-running evaluation.

## Environment Dependencies

Key packages:

| Package | Version | Purpose |
|---------|---------|---------|
| `qwen-agent` | 0.0.32 | Agent framework |
| `vllm` | 0.14.1 | Model serving |
| `torch` | 2.9.1 | Deep learning |
| `transformers` | 4.57.6 | Model loading |
| `openai` | 2.15.0 | API client |

Full dependencies in `requirements.txt` and `environment.yml`.

## Troubleshooting

### VLLM Server Won't Start

```bash
# Check GPU memory
nvidia-smi

# Reduce context length if needed
# Edit start_vllm_server.sh: --max-model-len 32768
```

### Agent Fails to Call Tools

1. Verify VLLM has `--enable-auto-tool-choice` flag
2. Run `test_single.py` for debugging
3. Check VLLM logs for errors

### Out of Memory

Reduce in `config.py`:
- `max_model_len`: 32768
- `max_num_seqs`: 8
- `gpu_memory_utilization`: 0.85

### Resume Interrupted Evaluation

Just re-run the command - it resumes from checkpoint automatically:
```bash
python run_eval.py --dataset HRBench4K
```

## Comparison: Standard vs Agentic

| Aspect | Standard (VLMEvalKit) | Agentic (This Setup) |
|--------|----------------------|---------------------|
| Processing | Single pass | Multi-turn with tools |
| Tool Use | None | `image_zoom_in_tool` |
| Infrastructure | Direct model call | VLLM API + Qwen-Agent |
| Speed | Faster | Slower (iterative) |
| HR Accuracy | Lower | Higher (can zoom) |

## License

This code is for research purposes. See individual components for their licenses:
- Qwen-Agent: Apache 2.0
- VLLM: Apache 2.0
- HR-Bench: MIT

## Citation

If you use this code, please cite:

```bibtex
@article{qwen3vl2025,
  title={Qwen3-VL Technical Report},
  author={Qwen Team},
  journal={arXiv preprint arXiv:2511.21631},
  year={2025}
}

@inproceedings{hrbench2025,
  title={HR-Bench: A Benchmark for High-Resolution Image Understanding},
  author={...},
  booktitle={AAAI},
  year={2025}
}
```
