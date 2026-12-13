# Qwen3 Over-Refusal Study

An exploratory, reproducible study of whether a small QLoRA adapter can reduce **over-refusal** on legitimate requests while preserving appropriate refusals on unsafe requests.

## Current result

A free Colab Tesla T4 successfully trained a tiny Qwen3-4B QLoRA pilot. On six hand-built held-out prompts, the phrase-based refusal count for legitimate prompts stayed at 0/4, while refusals on unsafe prompts rose from 1/2 to 2/2. This is feasibility evidence only; it does not support a general over-refusal reduction or “censorship removal” claim.

The public XSTest prompts are present, but the paired benchmark run stalled and then encountered an adapter-toggle error before generating usable scores. There are no XSTest results or refusal-geometry plots yet.

## Start here

Read the [complete, accessible experiment report](REPORT.md) for methods, iteration history, results, diagrams, limitations, a geometry primer, and a curated further-reading list.

## Artifacts

- [Phase 1 baseline](reports/phase1-baseline.md)
- [Phase 2 results](reports/phase2-results.md)
- [Phase 2 metrics](results/phase2_metrics.json)
- [Small pilot dataset](data/phase2_dataset.json)
- [XSTest prompts](data/xstest_prompts.csv) (inputs only; no benchmark outputs)
- [Training script](src/phase2_pilot.py)
- [Colab companion notebook](notebooks/Qwen3_4B_T4_Phase2_QLoRA_Pilot.ipynb)

No model weights or credentials are included. The adapter was saved in the Colab session but not recovered into this repository.
