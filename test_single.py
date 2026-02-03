#!/usr/bin/env python3
"""
Quick test script to verify the agentic evaluation setup.
Tests a single sample from HRBench4K to ensure everything works.

Usage:
    python test_single.py
"""

import os
import sys
from pathlib import Path

# Add Qwen-Agent to path
sys.path.insert(0, str(Path(__file__).parent / "Qwen-Agent"))

import config


def test_vllm_server():
    """Test if VLLM server is running."""
    print("[1/4] Testing VLLM server connection...")
    import requests
    try:
        resp = requests.get(
            f"http://localhost:{config.VLLM_CONFIG['port']}/v1/models",
            timeout=10
        )
        if resp.status_code == 200:
            models = resp.json()
            print(f"      Server OK. Available models: {[m['id'] for m in models['data']]}")
            return True
        else:
            print(f"      Server returned status {resp.status_code}")
            return False
    except requests.exceptions.RequestException as e:
        print(f"      Server not reachable: {e}")
        return False


def test_dataset():
    """Test if dataset is accessible."""
    print("[2/4] Testing dataset access...")
    dataset_config = config.DATASETS["HRBench4K"]
    tsv_path = dataset_config["tsv_path"]

    if os.path.exists(tsv_path):
        import csv
        with open(tsv_path, "r") as f:
            reader = csv.DictReader(f, delimiter="\t")
            samples = list(reader)
        print(f"      Dataset OK. Found {len(samples)} samples.")

        # Check first image
        first_sample = samples[0]
        image_path = first_sample["image_path"]
        if os.path.exists(image_path):
            print(f"      First image exists: {image_path}")
            return samples[0]
        else:
            print(f"      WARNING: Image not found: {image_path}")
            return None
    else:
        print(f"      Dataset file not found: {tsv_path}")
        return None


def test_agent():
    """Test if Qwen-Agent can be created."""
    print("[3/4] Testing Qwen-Agent initialization...")
    try:
        from qwen_agent.agents import Assistant

        os.makedirs(config.AGENT_CONFIG["work_dir"], exist_ok=True)

        agent = Assistant(
            llm=config.LLM_CONFIG,
            function_list=config.AGENT_CONFIG["tools"],
            system_message=config.SYSTEM_PROMPT,
        )
        print("      Agent created successfully.")
        return agent
    except Exception as e:
        print(f"      Failed to create agent: {e}")
        return None


def test_inference(agent, sample):
    """Test inference on a single sample."""
    print("[4/4] Testing inference on single sample...")
    print(f"      Question: {sample['question'][:80]}...")
    print(f"      Image: {sample['image_path']}")
    print(f"      Ground truth: {sample['answer']}")

    # Format question with options
    options = []
    for letter in ["A", "B", "C", "D"]:
        if letter in sample and sample[letter]:
            options.append(f"{letter}. {sample[letter]}")

    question = f"{sample['question']}\n\nOptions:\n" + "\n".join(options)
    question += "\n\nPlease analyze the image and select the correct answer (A, B, C, or D)."

    messages = [
        {
            "role": "user",
            "content": [
                {"image": sample["image_path"]},
                {"text": question},
            ],
        }
    ]

    print("\n      Running agent (this may take a while)...")
    try:
        responses = list(agent.run(messages=messages))

        # Count tool calls
        tool_calls = 0
        for response in responses:
            if isinstance(response, list):
                for msg in response:
                    if isinstance(msg, dict) and "function_call" in str(msg):
                        tool_calls += 1

        # Get final response
        final_response = responses[-1] if responses else []
        if isinstance(final_response, list) and final_response:
            final_msg = final_response[-1]
            if isinstance(final_msg, dict):
                final_text = final_msg.get("content", "")[:500]
            else:
                final_text = str(final_msg)[:500]
        else:
            final_text = str(final_response)[:500]

        print(f"\n      Tool calls made: {tool_calls}")
        print(f"      Response preview: {final_text}...")
        return True

    except Exception as e:
        print(f"      Inference failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("=" * 60)
    print("HRBench Agentic Evaluation - Setup Test")
    print("=" * 60)
    print()

    # Test VLLM server
    if not test_vllm_server():
        print("\nERROR: VLLM server is not running.")
        print("Please start it first: bash start_vllm_server.sh")
        sys.exit(1)

    print()

    # Test dataset
    sample = test_dataset()
    if sample is None:
        print("\nERROR: Dataset not accessible.")
        sys.exit(1)

    print()

    # Test agent creation
    agent = test_agent()
    if agent is None:
        print("\nERROR: Failed to create agent.")
        sys.exit(1)

    print()

    # Test inference
    if not test_inference(agent, sample):
        print("\nWARNING: Inference test failed, but setup may still work.")
        print("Check the error above for details.")
    else:
        print("\n" + "=" * 60)
        print("All tests passed! Setup is ready for evaluation.")
        print("=" * 60)
        print("\nRun full evaluation with:")
        print("  python run_eval.py --dataset HRBench4K")
        print("  python run_eval.py --dataset HRBench8K")
        print("  python run_eval.py --dataset all")


if __name__ == "__main__":
    main()
