#!/usr/bin/env python3
"""
HRBench Agentic Evaluation Script
Uses Qwen-Agent with image_zoom_in_tool to evaluate Qwen3-VL on HRBench

Usage:
    python run_eval.py --dataset HRBench4K
    python run_eval.py --dataset HRBench8K
    python run_eval.py --dataset all
"""

import argparse
import csv
import json
import logging
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

# Add Qwen-Agent to path
sys.path.insert(0, str(Path(__file__).parent / "Qwen-Agent"))

from qwen_agent.agents import Assistant
from qwen_agent.llm.schema import ContentItem, Message

import config


def setup_logging():
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, config.LOG_LEVEL),
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(
                os.path.join(config.OUTPUT_DIR, "eval.log"), mode="a"
            ),
        ],
    )
    return logging.getLogger(__name__)


def load_dataset(dataset_name: str) -> list[dict]:
    """Load HRBench dataset from TSV file."""
    dataset_config = config.DATASETS.get(dataset_name)
    if not dataset_config:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    tsv_path = dataset_config["tsv_path"]
    if not os.path.exists(tsv_path):
        raise FileNotFoundError(f"Dataset file not found: {tsv_path}")

    samples = []
    with open(tsv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            samples.append(row)

    return samples


def create_agent() -> Assistant:
    """Create Qwen-Agent with image_zoom_in_tool.

    Uses Assistant class as per official Qwen cookbook:
    cookbook_think_with_images.ipynb
    """
    # Ensure work directory exists
    os.makedirs(config.AGENT_CONFIG["work_dir"], exist_ok=True)

    agent = Assistant(
        llm=config.LLM_CONFIG,
        function_list=config.AGENT_CONFIG["tools"],
        system_message=config.SYSTEM_PROMPT,
    )
    return agent


def format_question(sample: dict) -> str:
    """Format HRBench question with options."""
    question = sample["question"]
    options = []
    for letter in ["A", "B", "C", "D"]:
        if letter in sample and sample[letter]:
            options.append(f"{letter}. {sample[letter]}")

    formatted = f"{question}\n\nOptions:\n" + "\n".join(options)
    formatted += "\n\nPlease analyze the image carefully and select the correct answer (A, B, C, or D)."
    return formatted


def extract_answer(response: str) -> Optional[str]:
    """Extract answer letter from model response."""
    # Try to find explicit answer pattern
    response_text = response.strip()
    lines = response_text.split('\n')

    # Pattern 1: "answer is: X." or "answer is X" (most reliable - explicit answer statement)
    match = re.search(r'answer\s+is[:\s]*\**([A-Da-d])\**', response_text, re.IGNORECASE)
    if match:
        return match.group(1).upper()

    # Pattern 2: "Answer: X." format
    match = re.search(r'answer[:\s]*\**([A-Da-d])\**\s*[.\)]', response_text, re.IGNORECASE)
    if match:
        return match.group(1).upper()

    # Pattern 3: Standalone "X. content" on last few lines (final answer line)
    for line in reversed(lines[-5:]):
        line = line.strip()
        if line and len(line) < 100:
            match = re.match(r'^\**([A-Da-d])\**\s*[.\):]', line)
            if match:
                return match.group(1).upper()

    # Pattern 4: "Therefore/Thus X" or "Therefore, the answer is X"
    match = re.search(r'(?:therefore|thus)[,:\s]+(?:the\s+)?(?:(?:correct\s+)?answer\s+is\s+)?([A-Da-d])\b', response_text, re.IGNORECASE)
    if match:
        return match.group(1).upper()

    # Fallback: Last "X. " pattern in the response (take the LAST one)
    choices = re.findall(r'\b([A-Da-d])\s*[.\)]', response_text[-500:])
    if choices:
        return choices[-1].upper()

    return None


def run_single_evaluation(
    agent: Assistant,
    sample: dict,
    logger: logging.Logger,
) -> dict:
    """Run evaluation on a single sample."""
    image_path = sample["image_path"]
    question = format_question(sample)
    ground_truth = sample["answer"]

    # Create message with image and question
    messages = [
        {
            "role": "user",
            "content": [
                {"image": image_path},
                {"text": question},
            ],
        }
    ]

    start_time = time.time()
    tool_call_count = 0
    full_trajectory = []

    try:
        # Run agent
        responses = list(agent.run(messages=messages))

        # Process responses to count tool calls and get final answer
        for response in responses:
            full_trajectory.append(response)
            if isinstance(response, list):
                for msg in response:
                    if isinstance(msg, dict):
                        if msg.get("role") == "assistant":
                            content = msg.get("content", "")
                            if "function_call" in str(msg) or "tool_call" in str(content):
                                tool_call_count += 1

        # Get final response
        final_response = responses[-1] if responses else []
        if isinstance(final_response, list) and final_response:
            final_msg = final_response[-1]
            if isinstance(final_msg, dict):
                content = final_msg.get("content", "")
                # Content can be a list of content items
                if isinstance(content, list):
                    # Extract text from content items
                    text_parts = []
                    for item in content:
                        if isinstance(item, dict) and "text" in item:
                            text_parts.append(item["text"])
                        elif isinstance(item, str):
                            text_parts.append(item)
                    final_text = " ".join(text_parts)
                else:
                    final_text = str(content)
            else:
                final_text = str(final_msg)
        else:
            final_text = str(final_response)

        # Extract predicted answer
        predicted = extract_answer(final_text)
        is_correct = predicted == ground_truth if predicted else False

    except Exception as e:
        logger.error(f"Error evaluating sample {sample['index']}: {e}")
        final_text = f"ERROR: {str(e)}"
        predicted = None
        is_correct = False

    elapsed_time = time.time() - start_time

    result = {
        "index": sample["index"],
        "question": sample["question"],
        "ground_truth": ground_truth,
        "predicted": predicted,
        "is_correct": is_correct,
        "tool_call_count": tool_call_count,
        "elapsed_time": elapsed_time,
        "response": final_text,
        "category": sample.get("category", ""),
        "cycle_category": sample.get("cycle_category", ""),
    }

    if config.EVAL_CONFIG["save_trajectories"]:
        result["trajectory"] = full_trajectory

    return result


def compute_metrics(results: list[dict]) -> dict:
    """Compute evaluation metrics."""
    total = len(results)
    correct = sum(1 for r in results if r["is_correct"])
    total_tool_calls = sum(r["tool_call_count"] for r in results)

    metrics = {
        "total_samples": total,
        "correct": correct,
        "accuracy": correct / total if total > 0 else 0,
        "total_tool_calls": total_tool_calls,
        "avg_tool_calls": total_tool_calls / total if total > 0 else 0,
    }

    # Per-category metrics
    categories = set(r["category"] for r in results if r["category"])
    for cat in categories:
        cat_results = [r for r in results if r["category"] == cat]
        cat_correct = sum(1 for r in cat_results if r["is_correct"])
        metrics[f"accuracy_{cat}"] = cat_correct / len(cat_results) if cat_results else 0

    return metrics


def save_results(
    results: list[dict],
    metrics: dict,
    dataset_name: str,
    output_dir: str,
):
    """Save evaluation results."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Save detailed results
    results_file = os.path.join(
        output_dir, f"{dataset_name}_{config.MODEL_NAME}_results_{timestamp}.json"
    )
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # Save metrics
    metrics_file = os.path.join(
        output_dir, f"{dataset_name}_{config.MODEL_NAME}_metrics_{timestamp}.json"
    )
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Save summary CSV
    summary_file = os.path.join(
        output_dir, f"{dataset_name}_{config.MODEL_NAME}_summary_{timestamp}.csv"
    )
    with open(summary_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "ground_truth", "predicted", "is_correct", "tool_calls", "category"])
        for r in results:
            writer.writerow([
                r["index"],
                r["ground_truth"],
                r["predicted"],
                r["is_correct"],
                r["tool_call_count"],
                r["category"],
            ])

    return results_file, metrics_file, summary_file


def load_checkpoint(dataset_name: str, output_dir: str) -> tuple[list[dict], set]:
    """Load checkpoint if exists."""
    checkpoint_file = os.path.join(output_dir, f"{dataset_name}_checkpoint.json")
    if os.path.exists(checkpoint_file):
        with open(checkpoint_file, "r") as f:
            data = json.load(f)
            results = data.get("results", [])
            completed = set(data.get("completed_indices", []))
            return results, completed
    return [], set()


def save_checkpoint(
    results: list[dict],
    completed_indices: set,
    dataset_name: str,
    output_dir: str,
):
    """Save checkpoint for resuming."""
    checkpoint_file = os.path.join(output_dir, f"{dataset_name}_checkpoint.json")
    with open(checkpoint_file, "w") as f:
        json.dump({
            "results": results,
            "completed_indices": list(completed_indices),
            "timestamp": datetime.now().isoformat(),
        }, f)


def run_evaluation(dataset_name: str, logger: logging.Logger):
    """Run full evaluation on a dataset."""
    logger.info(f"Starting evaluation on {dataset_name}")

    # Create output directory
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    # Load dataset
    samples = load_dataset(dataset_name)
    logger.info(f"Loaded {len(samples)} samples from {dataset_name}")

    # Load checkpoint if resuming
    results = []
    completed_indices = set()
    if config.EVAL_CONFIG["resume_from_checkpoint"]:
        results, completed_indices = load_checkpoint(dataset_name, config.OUTPUT_DIR)
        if completed_indices:
            logger.info(f"Resuming from checkpoint: {len(completed_indices)} samples completed")

    # Create agent
    agent = create_agent()
    logger.info("Agent created successfully")

    # Run evaluation
    for i, sample in enumerate(samples):
        idx = sample["index"]
        if idx in completed_indices:
            continue

        logger.info(f"Evaluating sample {i+1}/{len(samples)} (index={idx})")

        result = run_single_evaluation(agent, sample, logger)
        results.append(result)
        completed_indices.add(idx)

        # Log progress
        if result["is_correct"]:
            logger.info(f"  Correct! (tool_calls={result['tool_call_count']})")
        else:
            logger.info(
                f"  Incorrect: predicted={result['predicted']}, "
                f"ground_truth={result['ground_truth']} (tool_calls={result['tool_call_count']})"
            )

        # Save checkpoint periodically
        if config.EVAL_CONFIG["save_intermediate"] and (i + 1) % 10 == 0:
            save_checkpoint(results, completed_indices, dataset_name, config.OUTPUT_DIR)
            logger.info(f"Checkpoint saved at {i+1} samples")

    # Compute metrics
    metrics = compute_metrics(results)
    logger.info(f"\n{'='*60}")
    logger.info(f"Evaluation Results for {dataset_name}")
    logger.info(f"{'='*60}")
    logger.info(f"Total Samples: {metrics['total_samples']}")
    logger.info(f"Accuracy: {metrics['accuracy']*100:.2f}%")
    logger.info(f"Avg Tool Calls: {metrics['avg_tool_calls']:.2f}")
    for key, value in metrics.items():
        if key.startswith("accuracy_"):
            cat = key.replace("accuracy_", "")
            logger.info(f"Accuracy ({cat}): {value*100:.2f}%")
    logger.info(f"{'='*60}\n")

    # Save results
    results_file, metrics_file, summary_file = save_results(
        results, metrics, dataset_name, config.OUTPUT_DIR
    )
    logger.info(f"Results saved to: {results_file}")
    logger.info(f"Metrics saved to: {metrics_file}")
    logger.info(f"Summary saved to: {summary_file}")

    # Clean up checkpoint
    checkpoint_file = os.path.join(config.OUTPUT_DIR, f"{dataset_name}_checkpoint.json")
    if os.path.exists(checkpoint_file):
        os.remove(checkpoint_file)

    return metrics


def main():
    parser = argparse.ArgumentParser(description="HRBench Agentic Evaluation")
    parser.add_argument(
        "--dataset",
        type=str,
        default="HRBench4K",
        choices=["HRBench4K", "HRBench8K", "all"],
        help="Dataset to evaluate",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Run on a subset of samples (for testing)",
    )
    args = parser.parse_args()

    # Setup
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    logger = setup_logging()

    logger.info("=" * 60)
    logger.info("HRBench Agentic Evaluation")
    logger.info(f"Model: {config.MODEL_NAME}")
    logger.info(f"Dataset: {args.dataset}")
    logger.info("=" * 60)

    # Check VLLM server
    import requests
    try:
        resp = requests.get(f"http://localhost:{config.VLLM_CONFIG['port']}/v1/models", timeout=5)
        if resp.status_code != 200:
            logger.error("VLLM server is not running! Please start it first.")
            logger.error("Run: bash start_vllm_server.sh")
            sys.exit(1)
        logger.info("VLLM server is running")
    except requests.exceptions.RequestException:
        logger.error("VLLM server is not running! Please start it first.")
        logger.error("Run: bash start_vllm_server.sh")
        sys.exit(1)

    # Run evaluation
    datasets = ["HRBench4K", "HRBench8K"] if args.dataset == "all" else [args.dataset]

    all_metrics = {}
    for dataset_name in datasets:
        metrics = run_evaluation(dataset_name, logger)
        all_metrics[dataset_name] = metrics

    # Print final summary
    logger.info("\n" + "=" * 60)
    logger.info("FINAL SUMMARY")
    logger.info("=" * 60)
    for dataset_name, metrics in all_metrics.items():
        logger.info(f"{dataset_name}: Accuracy={metrics['accuracy']*100:.2f}%, "
                   f"Avg Tool Calls={metrics['avg_tool_calls']:.2f}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
