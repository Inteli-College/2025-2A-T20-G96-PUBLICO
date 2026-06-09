# Module 3 — Reinforcement Learning (GRPO)

> **Sprints 11-15**
> Goal: push beyond the SFT baseline with a semantic-similarity reward and
> Group Relative Policy Optimization, handling the inherent ambiguity of
> extraction.

The central challenge of RL for extraction is the reward function. Exact
string matching is inadequate because the same information can be validly
expressed in many ways ("John Smith" vs "Smith, John"). Module 3 designs a
type-aware, field-level semantic reward and optimizes against it with GRPO.

## Sprint 11 — Reward Function Design
- Defined the reward as the mean of field-wise similarities:
  `R(y, y*) = (1/|F|) · Σ_f FieldSim(y_f, y*_f)`.
- Hard structural constraint: reward = 0 if the output is not valid JSON or
  is missing required fields (structure is non-negotiable, not weighted).

## Sprint 12 — Type-Aware Field Similarity
- **Lists**: bipartite matching `2·Σ s_ij / (|P| + |G|)` with threshold
  `tau = 0.35`; pairwise similarity via cosine of MiniLM sentence embeddings.
- **Numbers**: relative-difference scoring.
- **Dates**: temporal distance with exponential decay (half-life 365 days).
- **Strings**: embedding cosine similarity (MiniLM-L6-v2).
- **Booleans**: exact match.

## Sprint 13 — GRPO Architecture
- Clipped surrogate objective:
  `L = E[min(r_t · Â_t, clip(r_t, 1-ε, 1+ε) · Â_t)]`, `ε = 0.2`.
- Generalized Advantage Estimation, `λ_GAE = 0.95`.
- Per-device batch 16 × 4 accumulation = effective batch 64; LR `5e-5`
  (no warmup, since SFT already preconditioned the policy).

## Sprint 14 — Adaptive KL Control
- Dynamically adjust the KL penalty `β` to keep `D_KL ∈ [1.5, 3.5]`:
  scale up by 1.5 when too low, down by 0.5 when too high.
- Balances exploration against divergence from the SFT baseline.

## Sprint 15 — RL Training & Reward Evolution
- 248 steps, 8 generations per prompt, max 532 new tokens.
- Reward improves **35.4%** from 0.488 → 0.661 peak, stabilizing ~0.58-0.59.
- Three phases: exploration (0-50), exploitation (50-150), convergence (150-248).
- **Result (Extract-0): 0.573 mean reward, 89.0% JSON validity (+147.0% over base)**.

## Artifacts
- [`src/training/reinforcement_learning.py`](../src/training/reinforcement_learning.py) — GRPO + semantic reward

## Key Result

| Stage | Mean Reward | JSON Validity | Improvement |
|-------|-------------|---------------|-------------|
| Base + SFT | 0.507 | 79.9% | +118.5% |
| **Base + SFT + GRPO** | **0.573** | **89.0%** | **+147.0%** |
