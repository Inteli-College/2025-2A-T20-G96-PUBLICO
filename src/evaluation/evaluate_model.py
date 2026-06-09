"""
Model Evaluation for Extract-0
==============================

Evaluates an extraction model on the 1,000 held-out benchmark tasks and
optionally compares it against baselines (GPT-4.1, o3, GPT-4.1-2025).

Reported metrics:
  - Mean reward (field-level semantic similarity, Section 2.5)
  - JSON validity rate
  - Relative improvement over the base model

Reference results (Extract-0, Table 1):
  Base model (DeepSeek-R1-Distill-Qwen-7B): 0.232 reward, 42.7% JSON valid
  Base + SFT:                               0.507 reward, 79.9% JSON valid (+118.5%)
  Base + SFT + GRPO (Extract-0):            0.573 reward, 89.0% JSON valid (+147.0%)

  GPT-4.1: 0.457 | o3: 0.464 | GPT-4.1-2025: 0.459
"""

from __future__ import annotations

import json
import argparse
from dataclasses import dataclass
from typing import Callable, Dict, List


REFERENCE_BASELINES = {
    "GPT-4.1": 0.457,
    "o3": 0.464,
    "GPT-4.1-2025": 0.459,
}

REFERENCE_STAGES = {
    "Base Model": {"reward": 0.232, "json_validity": 0.427},
    "Base + SFT": {"reward": 0.507, "json_validity": 0.799},
    "Base + SFT + GRPO": {"reward": 0.573, "json_validity": 0.890},
}


@dataclass
class EvalResult:
    model_name: str
    mean_reward: float
    json_validity: float
    n_tasks: int

    def relative_improvement(self, baseline_reward: float) -> float:
        if baseline_reward == 0:
            return float("inf")
        return (self.mean_reward - baseline_reward) / baseline_reward

    def to_dict(self) -> dict:
        return {
            "model": self.model_name,
            "mean_reward": round(self.mean_reward, 4),
            "json_validity": round(self.json_validity, 4),
            "n_tasks": self.n_tasks,
        }


def evaluate(generate_fn: Callable, reward_fn: Callable,
             benchmark: List[Dict], model_name: str = "model") -> EvalResult:
    """
    Run a model over the benchmark.

    generate_fn(prompt) -> output_text
    reward_fn(output_text, gold) -> float in [0, 1]
    benchmark: list of {"prompt": str, "output": dict}
    """
    rewards, valid = [], 0
    for task in benchmark:
        out = generate_fn(task["prompt"])
        try:
            json.loads(out)
            valid += 1
        except (json.JSONDecodeError, TypeError):
            pass
        rewards.append(reward_fn(out, task["output"]))

    n = len(benchmark)
    return EvalResult(
        model_name=model_name,
        mean_reward=sum(rewards) / n if n else 0.0,
        json_validity=valid / n if n else 0.0,
        n_tasks=n,
    )


def print_comparison(result: EvalResult):
    print(f"\n{'='*60}")
    print(f"EVALUATION: {result.model_name}")
    print(f"{'='*60}")
    print(f"  Mean reward:    {result.mean_reward:.4f}")
    print(f"  JSON validity:  {result.json_validity:.1%}")
    print(f"  Benchmark tasks: {result.n_tasks}")

    print(f"\n  vs reference baselines:")
    for name, reward in sorted(REFERENCE_BASELINES.items(), key=lambda x: -x[1]):
        delta = result.relative_improvement(reward)
        marker = "(beats)" if result.mean_reward > reward else "(below)"
        print(f"    {name:<16} {reward:.3f}  -> {delta:+.1%} {marker}")


def print_reference_table():
    print(f"\n{'='*70}")
    print("EXTRACT-0 TRAINING STAGE PROGRESSION (Table 1)")
    print(f"{'='*70}")
    print(f"{'Stage':<22} {'Mean Reward':<14} {'JSON Validity':<16} {'Improvement'}")
    print("-" * 70)
    base = REFERENCE_STAGES["Base Model"]["reward"]
    for stage, vals in REFERENCE_STAGES.items():
        imp = (vals["reward"] - base) / base if stage != "Base Model" else 0.0
        imp_str = "baseline" if stage == "Base Model" else f"+{imp:.1%}"
        print(f"{stage:<22} {vals['reward']:<14.3f} {vals['json_validity']:<16.1%} {imp_str}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract-0 evaluation")
    parser.add_argument("--model", default=None, help="Path to model checkpoint")
    parser.add_argument("--compare", action="store_true", help="Show reference comparison table")
    args = parser.parse_args()

    if args.compare or not args.model:
        print_reference_table()
        print(f"\nReference baselines: {REFERENCE_BASELINES}")
        print("\nProvide generate_fn + reward_fn + benchmark to evaluate(...) for a live run.")
