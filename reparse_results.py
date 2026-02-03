#!/usr/bin/env python3
"""Re-parse existing results with improved answer extraction."""

import json
import re
import sys
from pathlib import Path


def extract_answer(response: str) -> str | None:
    """Extract answer letter (A/B/C/D) from model response - improved version."""
    if not response:
        return None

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


def reparse_results(input_file: str) -> None:
    """Re-parse results file with improved answer extraction."""
    input_path = Path(input_file)

    with open(input_path) as f:
        results = json.load(f)

    # Track changes
    changed = 0
    correct_before = sum(1 for r in results if r.get("is_correct"))

    for r in results:
        old_pred = r.get("predicted")
        new_pred = extract_answer(r.get("response", ""))
        ground_truth = r.get("ground_truth")

        if old_pred != new_pred:
            changed += 1
            r["predicted"] = new_pred
            r["is_correct"] = (new_pred == ground_truth) if new_pred else False

    correct_after = sum(1 for r in results if r.get("is_correct"))
    total = len(results)

    print(f"Results reparsed:")
    print(f"  Changed predictions: {changed}")
    print(f"  Accuracy before: {correct_before}/{total} = {100*correct_before/total:.2f}%")
    print(f"  Accuracy after:  {correct_after}/{total} = {100*correct_after/total:.2f}%")

    # Save reparsed results
    output_path = input_path.with_name(input_path.stem + "_reparsed.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to: {output_path}")

    # Show some examples of changes
    print("\nExamples of changed predictions:")
    count = 0
    for r in results:
        if count >= 5:
            break
        old_pred = r.get("_old_predicted")  # We didn't save this, show from response
        response = r.get("response", "")[-300:]
        gt = r.get("ground_truth")
        pred = r.get("predicted")
        if r.get("is_correct"):
            continue  # Show fixed ones
        print(f"\n  Sample {r.get('index')}: GT={gt}, Pred={pred}")
        print(f"  Response end: ...{response[-200:]}")
        count += 1


if __name__ == "__main__":
    if len(sys.argv) < 2:
        # Default to most recent results
        output_dir = Path("/home/lxz/hrbench/hrbench_agent_eval/outputs")
        files = sorted(output_dir.glob("*_results_*.json"))
        if files:
            input_file = str(files[-1])
            print(f"Using most recent: {input_file}")
        else:
            print("Usage: python reparse_results.py <results_file.json>")
            sys.exit(1)
    else:
        input_file = sys.argv[1]

    reparse_results(input_file)
