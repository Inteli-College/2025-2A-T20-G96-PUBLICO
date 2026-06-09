# Module 4 — Evaluation & Dissemination

> **Sprints 16-20**
> Goal: rigorously evaluate Extract-0 against state-of-the-art models, run
> ablations across training stages, and publish the paper + code.

Module 4 closes the loop: the benchmark was carved out *before* any training,
so evaluation is unbiased. The final result is a 7B specialized model that
beats much larger general-purpose systems at a total training cost of **$196**.

## Sprint 16 — Benchmark Construction
- 1,000 extraction tasks held out from the synthetic pipeline before training.
- Coverage across the four document domains and complexity levels.
- Guarantees no train/test leakage.

## Sprint 17 — Comparative Evaluation
- Evaluated Extract-0 against GPT-4.1, o3, and GPT-4.1-2025 on identical tasks.
- **Extract-0: 0.573** vs GPT-4.1 (0.457), o3 (0.464), GPT-4.1-2025 (0.459)
  — a ~25% improvement over GPT-4.1 with orders of magnitude fewer parameters.

## Sprint 18 — Stage Ablation
- Quantified the contribution of each training stage on the held-out set:

  | Configuration | Mean Reward | JSON Validity | Improvement |
  |---------------|-------------|---------------|-------------|
  | Base Model | 0.232 | 42.7% | baseline |
  | Base + SFT | 0.507 | 79.9% | +118.5% |
  | Base + SFT + GRPO | 0.573 | 89.0% | +147.0% |

- Both stages contribute: SFT drives the largest jump, GRPO adds robustness
  and structural compliance (JSON validity 79.9% → 89.0%).

## Sprint 19 — Paper Writing
- Wrote the academic paper ([`paper.tex`](../paper.tex)), arXiv:2509.22906.
- Documented methodology, results, limitations, and broader implications of
  specialized vs general-purpose models.

## Sprint 20 — Code Release & Finalization
- Published reference implementations for the full pipeline:
  data generation, SFT, GRPO, and evaluation.
- Total training cost breakdown: synthetic data $42, SFT $98, RL $56 = **$196**
  on a single H100.

## Artifacts
- [`paper.tex`](../paper.tex) — the Extract-0 paper
- [`src/evaluation/evaluate_model.py`](../src/evaluation/evaluate_model.py) — evaluation + baseline comparison
- [`data_extract_0 (1).pdf`](../data_extract_0%20(1).pdf) — compiled paper

## Limitations & Future Work
- English-only training data; multilingual extraction needs adaptation.
- Semantic reward can miss legally significant nuances (e.g. middle initials).
- Documents processed independently — no cross-document entity resolution yet.
