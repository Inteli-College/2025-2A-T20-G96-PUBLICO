# Module 2 — Supervised Fine-Tuning

> **Sprints 6-10**
> Goal: adapt DeepSeek-R1-Distill-Qwen-7B to the extraction task using
> parameter-efficient LoRA, reaching a strong supervised baseline before RL.

The SFT phase teaches the base model the *shape* of the task: given a schema
and a document, produce schema-compliant JSON. The objective is parameter
efficiency — adapt the smallest possible fraction of weights while maximizing
extraction quality.

## Sprint 6 — Document Collection Infrastructure
- Built the multi-source ingestion across arXiv, PubMed Central, Wikipedia,
  and FDA databases to guarantee domain and structural diversity.
- Standardized documents into the chunking format (2000-char chunks,
  200-char overlap).

## Sprint 7 — Memory-Preserving Generation at Scale
- Scaled the sequential extraction with accumulated memory to the full corpus.
- Verified entity consistency across chunk boundaries on long documents.

## Sprint 8 — Augmentation & Token Optimization
- Finalized the augmentation strategy producing 281,128 examples.
- Token-count function `T(s, o, C)` enforces the 532-1900 window so every
  example fits the context budget during SFT.
- Schema combination preserves hierarchy:
  `S_combined = {type: object, properties: ∪ S_i}`.

## Sprint 9 — LoRA Configuration
- LoRA with `r = 16`, `alpha = 32`, targeting attention **and** MLP layers
  (`q/k/v/o_proj`, `up/down/gate_proj`).
- `W' = W_0 + (alpha/r) · B @ A` → **40.4M trainable / 7.66B total = 0.53%**.
- Label masking: gradients only from the assistant response
  (`labels_i = token_i if i >= start_assistant else -100`).
- bfloat16 + gradient checkpointing keep memory < 4GB/device at 2048 tokens.

## Sprint 10 — SFT Training & Convergence
- Constant LR `1e-4` with 8% warmup, batch size 16, 5 epochs.
- DeepSeek-7B variants converge by ~15k steps; large config reaches ~0.2 loss.
- **Result: 0.507 mean reward, 79.9% JSON validity (+118.5% over base)**.

## Artifacts
- [`src/training/supervised_finetuning.py`](../src/training/supervised_finetuning.py) — SFT + LoRA implementation

## Key Result

| Stage | Mean Reward | JSON Validity | Improvement |
|-------|-------------|---------------|-------------|
| Base Model | 0.232 | 42.7% | baseline |
| **Base + SFT** | **0.507** | **79.9%** | **+118.5%** |
