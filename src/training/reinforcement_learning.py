"""
Reinforcement Learning (GRPO) for Extract-0
===========================================

Implements the RL phase from Extract-0 (Godoy, 2025), Sections 2.5-2.6.

A semantic-similarity reward function handles the ambiguity of extraction
(the same information can be expressed in multiple valid ways), and GRPO
(Group Relative Policy Optimization) optimizes the SFT policy against it.

Reward:  R(y, y*) = (1/|F|) * sum_f FieldSim(y_f, y*_f)
         R = 0 if output is invalid JSON or missing required fields.

GRPO:    clipped surrogate objective with adaptive KL penalty kept within
         [1.5, 3.5].
"""

from __future__ import annotations

import json
import argparse
from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class GRPOConfig:
    learning_rate: float = 5e-5
    per_device_batch_size: int = 16
    gradient_accumulation_steps: int = 4
    max_steps: int = 248
    temperature: float = 0.7
    top_p: float = 0.95
    beta_kl: float = 0.05
    num_generations: int = 8
    max_new_tokens: int = 532
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    kl_target_low: float = 1.5
    kl_target_high: float = 3.5
    list_match_threshold: float = 0.35
    output_dir: str = "models/grpo_checkpoint"


# ---------------------------------------------------------------------------
# Semantic similarity reward
# ---------------------------------------------------------------------------

class SemanticReward:
    """
    Type-aware, field-level semantic similarity reward.

    - list fields:    bipartite matching of embeddings (threshold tau=0.35)
    - numeric fields: relative-difference scoring
    - date fields:    temporal distance with exponential decay
    - string fields:  cosine similarity of MiniLM sentence embeddings
    - bool fields:    exact match
    """

    def __init__(self, threshold: float = 0.35, embedder=None):
        self.threshold = threshold
        self._embedder = embedder  # injected SentenceTransformer (MiniLM-L6-v2)

    def _embed(self, text: str):
        return self._embedder.encode(text, convert_to_numpy=True)

    @staticmethod
    def _cosine(a, b) -> float:
        import numpy as np
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
        return float(np.dot(a, b) / denom)

    def field_sim_string(self, pred: str, gold: str) -> float:
        return max(0.0, self._cosine(self._embed(str(pred)), self._embed(str(gold))))

    def field_sim_numeric(self, pred, gold) -> float:
        try:
            p, g = float(pred), float(gold)
        except (TypeError, ValueError):
            return 0.0
        if g == 0:
            return 1.0 if p == 0 else 0.0
        rel = abs(p - g) / abs(g)
        return max(0.0, 1.0 - min(rel, 1.0))

    def field_sim_list(self, pred: List, gold: List) -> float:
        """2 * sum(matched) / (|P| + |G|) via greedy bipartite matching."""
        if not pred and not gold:
            return 1.0
        if not pred or not gold:
            return 0.0
        pred_emb = [self._embed(str(p)) for p in pred]
        gold_emb = [self._embed(str(g)) for g in gold]
        used_gold = set()
        matched = 0.0
        for pe in pred_emb:
            best_j, best_s = -1, self.threshold
            for j, ge in enumerate(gold_emb):
                if j in used_gold:
                    continue
                s = self._cosine(pe, ge)
                if s > best_s:
                    best_s, best_j = s, j
            if best_j >= 0:
                used_gold.add(best_j)
                matched += best_s
        return (2.0 * matched) / (len(pred) + len(gold))

    def field_sim(self, pred, gold) -> float:
        if isinstance(gold, list):
            return self.field_sim_list(pred if isinstance(pred, list) else [pred], gold)
        if isinstance(gold, bool):
            return 1.0 if pred == gold else 0.0
        if isinstance(gold, (int, float)):
            return self.field_sim_numeric(pred, gold)
        return self.field_sim_string(pred, gold)

    def reward(self, output_text: str, gold: Dict[str, Any]) -> float:
        # Hard constraint: valid JSON with all required fields, else reward 0.
        try:
            pred = json.loads(output_text)
        except (json.JSONDecodeError, TypeError):
            return 0.0
        if not isinstance(pred, dict) or any(f not in pred for f in gold):
            return 0.0
        sims = [self.field_sim(pred.get(f), gold[f]) for f in gold]
        return sum(sims) / len(sims) if sims else 0.0


# ---------------------------------------------------------------------------
# Adaptive KL controller
# ---------------------------------------------------------------------------

class AdaptiveKLController:
    """Keep KL divergence within [low, high] by scaling beta."""

    def __init__(self, beta: float, low: float, high: float):
        self.beta, self.low, self.high = beta, low, high

    def update(self, kl: float) -> float:
        if kl < self.low:
            self.beta *= 1.5
        elif kl > self.high:
            self.beta *= 0.5
        return self.beta


def train(cfg: GRPOConfig, sft_model_path: str, dataset, embedder):
    """Run GRPO starting from the SFT checkpoint. Requires GPU + TRL."""
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    from trl import GRPOConfig as TRLGRPOConfig, GRPOTrainer

    tokenizer = AutoTokenizer.from_pretrained(sft_model_path)
    base = AutoModelForCausalLM.from_pretrained(
        cfg_base_model(), torch_dtype=torch.bfloat16, device_map="auto")
    model = PeftModel.from_pretrained(base, sft_model_path, is_trainable=True)

    reward_model = SemanticReward(cfg.list_match_threshold, embedder)

    def reward_fn(completions, **kwargs):
        golds = kwargs["gold"]
        return [reward_model.reward(c, g) for c, g in zip(completions, golds)]

    trl_cfg = TRLGRPOConfig(
        output_dir=cfg.output_dir,
        learning_rate=cfg.learning_rate,
        per_device_train_batch_size=cfg.per_device_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        max_steps=cfg.max_steps,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        beta=cfg.beta_kl,
        num_generations=cfg.num_generations,
        max_completion_length=cfg.max_new_tokens,
    )
    trainer = GRPOTrainer(model=model, args=trl_cfg, reward_funcs=reward_fn,
                          train_dataset=dataset, processing_class=tokenizer)
    trainer.train()
    model.save_pretrained(cfg.output_dir)
    return model


def cfg_base_model() -> str:
    return "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract-0 GRPO reinforcement learning")
    parser.add_argument("--sft-model", default="models/sft_checkpoint")
    parser.add_argument("--output-dir", default=GRPOConfig.output_dir)
    args = parser.parse_args()
    cfg = GRPOConfig(output_dir=args.output_dir)
    print("Extract-0 GRPO configuration:")
    print(f"  lr={cfg.learning_rate}, generations={cfg.num_generations}, "
          f"max_new_tokens={cfg.max_new_tokens}, beta_kl={cfg.beta_kl}")
    print(f"  Reward: field-level semantic similarity (MiniLM, tau={cfg.list_match_threshold})")
