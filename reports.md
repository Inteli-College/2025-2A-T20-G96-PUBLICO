# Sprint Timeline — Extract-0

The project ran as **4 modules of 5 sprints each (20 sprints total)**, building
from problem definition to a published paper with released code. Detailed
module logs live in [`docs/`](docs/).

---

## Module 1 — Foundations & Synthetic Data (Sprints 1-5)

- **Sprint 1** — 15/08 — "TAPI" and "Plano de Projeto" submitted. Research
  question and success metrics defined.
- **Sprint 2** — 29/08 — Literature review on
  [related_papers](logs/related_papers.md); preliminary RL training loop run
  on an NVIDIA A4000 to understand generation-during-training.
- **Sprint 3** — 12/09 — First synthetic data + SFT + GRPO pipeline; four
  document sources established (arXiv, PubMed Central, Wikipedia, FDA);
  validated end-to-end on rented H100s.
- **Sprint 4** — 26/09 — After early SFT + GRPO runs, returned to the data
  stage to improve quality; introduced the memory-preserving architecture
  (`M_i = M_{i-1} ∪ E(c_i)`) and hybrid parallel-sequential processing.
- **Sprint 5** — 10/10 — Multi-dimensional reward/quality framework (fidelity,
  diversity, validity, utility); token-optimized augmentation produced
  **281,128 examples** (1,000 held out → 280,128 for training).

## Module 2 — Supervised Fine-Tuning (Sprints 6-10)

- **Sprint 6** — Multi-source document collection infrastructure; standardized
  chunking (2000 chars, 200 overlap).
- **Sprint 7** — Memory-preserving generation scaled to the full corpus;
  entity consistency verified across chunk boundaries.
- **Sprint 8** — Finalized augmentation; token-count function enforces the
  532-1900 window; hierarchical schema combination.
- **Sprint 9** — LoRA configuration (r=16, α=32) on attention + MLP layers →
  40.4M trainable / 7.66B (0.53%); assistant-only label masking.
- **Sprint 10** — SFT training (lr 1e-4, 8% warmup, batch 16, 5 epochs);
  convergence by ~15k steps. **Result: 0.507 reward, 79.9% JSON validity.**

## Module 3 — Reinforcement Learning (Sprints 11-15)

- **Sprint 11** — Semantic-similarity reward design; structural validity as a
  hard constraint (reward 0 for invalid JSON).
- **Sprint 12** — Type-aware field similarity: bipartite list matching
  (τ=0.35), numeric relative difference, date temporal decay, MiniLM string
  embeddings, boolean exact match.
- **Sprint 13** — GRPO architecture: clipped surrogate (ε=0.2), GAE (λ=0.95),
  effective batch 64, lr 5e-5.
- **Sprint 14** — Adaptive KL controller keeping `D_KL ∈ [1.5, 3.5]`.
- **Sprint 15** — GRPO training over 248 steps; reward +35.4% (0.488→0.661
  peak). **Result: 0.573 reward, 89.0% JSON validity.**

## Module 4 — Evaluation & Dissemination (Sprints 16-20)

- **Sprint 16** — Benchmark of 1,000 held-out tasks (carved out pre-training).
- **Sprint 17** — Comparative evaluation: Extract-0 (0.573) beats GPT-4.1
  (0.457), o3 (0.464), GPT-4.1-2025 (0.459).
- **Sprint 18** — Stage ablation quantifying SFT and GRPO contributions.
- **Sprint 19** — Academic paper written ([`paper.tex`](paper.tex), arXiv:2509.22906).
- **Sprint 20** — Code release (data pipeline, SFT, GRPO, evaluation); total
  training cost **$196** on a single H100.
