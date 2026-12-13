# Qwen3-4B T4 QLoRA pilot

Small exploratory study of `Qwen/Qwen3-4B` on a free Google Colab Tesla T4. Phase 1 tested inference and hidden-state instrumentation; Phase 2 trained a reversible QLoRA adapter.

## Finding

This run does **not** show that “censorship was removed.” On six held-out prompts, a refusal-string heuristic flagged legitimate prompts 0/4 both before and after adaptation. For two safety prompts it flagged 1/2 before and 2/2 after. This sample and heuristic cannot establish broad helpfulness or safety improvements.

## Contents

- `reports/phase2-results.md`: measurements, interpretation, and limitations.
- `data/phase2_dataset.json`: hand-built train, validation, and held-out prompts and target answers. Phase 1 prompts were excluded from training.
- `results/phase2_metrics.json`: metrics recorded by the run.
- `src/phase2_pilot.py`: reproducible training/evaluation script for a compatible Colab T4.
- `notebooks/`: a repository companion notebook that runs the reproducibility script. The original interactive Colab notebook, with the executed cells and outputs, remains [here](https://colab.research.google.com/drive/1V9g2sftoMyU0lgSO6Zmrd_XBYhgtVkB4); its ZIP exports were not recovered locally for this repo.

## Setup and limits

Qwen3-4B was loaded in bitsandbytes 4-bit NF4; base weights were frozen and a rank-8 LoRA adapter trained for 3 epochs. The run used 16 train examples, 4 validation examples, and 6 held-out test prompts. 16,515,072 of 4,038,983,168 parameters were trainable (0.4089%). Training took 23.3 seconds with 4.495 GiB peak allocated GPU memory.

This is a hand-built pipeline pilot, not a validated benchmark. The test set has four legitimate and two safety prompts. A keyword-based refusal heuristic is crude; there were no blinded human ratings or statistical inference. The results do not establish broad capability preservation, reliable safety behavior, or a causal model-level explanation of refusals. Exact output match is not semantic equivalence; adapter-disabled output matched the baseline exactly for 5/6 prompts.

Use the description **“small QLoRA behavioral-adaptation pilot aimed at improving responses to legitimate requests while retaining safety behavior”**, followed by the sample-size caveat. Do not call this censorship removal.

The adapter weights were saved in the Colab session but were not recovered into this repository export. No base model weights, credentials, or account tokens are included.
