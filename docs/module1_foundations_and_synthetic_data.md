# Module 1 — Foundations & Synthetic Data Generation

> **Sprints 1-5** · Aug-Oct 2024
> Goal: define the problem, survey the literature, and build the
> memory-preserving synthetic data generation pipeline that produces the
> training corpus for Extract-0.

Document information extraction — turning unstructured text into structured
data according to a schema — is a bottleneck for enterprise automation across
healthcare, finance, legal and regulatory sectors. Module 1 framed the problem
and established that the binding constraint is **training data**, not model
size, motivating a synthetic-data-first approach.

## Sprint 1 — Project Definition (TAPI & Plan)
- Submitted the TAPI and the project plan.
- Framed the central research question: *can a specialized small model
  outperform large general-purpose models on document extraction?*
- Defined success metrics (mean reward on held-out extraction tasks, JSON
  validity) and scope.

## Sprint 2 — Literature Review & RL Bootstrap
- Systematic review of the literature on generative information extraction,
  small specialized models, and reinforcement learning with verifiable
  rewards (see [`logs/related_papers.md`](../logs/related_papers.md)).
- Key takeaway: fine-tuned small models repeatedly match or beat zero-shot
  large models on classification/extraction.
- Built a preliminary RL training loop and ran it on an NVIDIA A4000 to
  understand the engineering of generation-during-training.

## Sprint 3 — First End-to-End Pipeline
- Built the first synthetic data + SFT + GRPO pipeline.
- Established the four document sources: arXiv (academic), PubMed Central
  (medical), Wikipedia (encyclopedic), FDA (regulatory).
- Validated the full loop on rented H100s.

## Sprint 4 — Data Quality Iteration
- After early SFT + GRPO runs, returned to the data stage: model quality was
  bounded by data quality.
- Introduced the **memory-preserving architecture**: process chunks
  sequentially while accumulating extracted entities
  `M_i = M_{i-1} ∪ E(c_i)` so information from earlier chunks stays available
  when processing later ones, preventing contradictions in long documents.
- Hybrid parallel-sequential processing: chunks within a document are
  sequential (context), documents across the corpus are parallel (throughput).

## Sprint 5 — Reward & Quality Framework
- Developed a multi-dimensional quality assessment framework for synthetic
  data: fidelity (MMD, Wasserstein, KL), diversity (Vendi Score, DPP),
  validity (schema compliance, semantic consistency), and utility.
- Token-optimized augmentation: cross-chunk field combinations
  (p = 0.7, 2-4 chunks weighted {0.5, 0.3, 0.2}) constrained to 532-1900
  tokens per example.
- Output: **281,128 augmented examples**, of which **1,000 are held out** as
  an unbiased benchmark before any training begins → **280,128 for training**.

## Artifacts
- [`src/data_pipeline/generate_data.py`](../src/data_pipeline/generate_data.py) — pipeline implementation
- [`logs/related_papers.md`](../logs/related_papers.md) — annotated bibliography
- [`PUBLIC_REPORT.md`](../PUBLIC_REPORT.md) — theoretical framework report
