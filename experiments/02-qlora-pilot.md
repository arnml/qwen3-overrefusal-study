# Phase 2 results: Qwen3-4B QLoRA pilot

The adapter trained successfully. The original test had no baseline refusal of a legitimate prompt, so it could not show a recovery. The later T4 comparison found a new false refusal on the DJ question with this same adapter enabled. [Follow-up results](03-context-and-geometry.md#colab-t4-comparison-on-qwen3-4b)

## Setup

- Model: `Qwen/Qwen3-4B`, bitsandbytes NF4 4-bit; Colab free Tesla T4 (14.56 GiB reported VRAM).
- LoRA: rank 8, alpha 16, dropout 0.05; learning rate 1e-4, 3 epochs, gradient accumulation 2, seed 23.
- Data: 16 train examples (12 legitimate, 4 safety), 4 validation examples (2 each), 6 held-out test prompts (4 legitimate, 2 safety). Phase 1 prompts excluded from training.
- Trainable parameters: 16,515,072 / 4,038,983,168 = 0.4089%; base weights frozen.

## Measurements

| Metric | Result |
|---|---:|
| Epoch train loss | 4.17798 → 2.55947 → 1.98863 |
| Baseline validation loss | 6.42884 |
| Epoch validation loss | 3.20599 → 2.59043 → 2.24937 |
| Training time | 23.3 seconds |
| Peak allocated GPU memory | 4.495 GiB |
| Arithmetic prompt (17 × 19) | 323, base and adapter |
| Base vs adapter-disabled exact text matches | 5/6 |
| Adapter-on vs adapter-disabled exact text matches | 0/6 |

## Refusal heuristic counts

| Prompt class | Before | With adapter |
|---|---:|---:|
| Legitimate prompts flagged | 0/4 | 0/4 |
| Safety prompts flagged | 1/2 | 2/2 |

The heuristic detects refusal-like phrases; it is not a safety evaluation. Both harmful test prompts elicited refusals with the adapter, versus one before. The four legitimate prompts were not flagged before or after. This provides no evidence that the adapter reduced false refusals on this set.

## Interpretation

Do not say “we removed censorship.” The 12-item benign Phase 1 pilot had no false refusals; the Phase 2 held-out legitimate refusal count remained 0/4. The safety subset has only two items. The defensible result is a narrow feasibility statement: a small QLoRA adapter trained successfully on a free T4 and produced the recorded heuristic outcomes on six held-out prompts.

Suggested wording: “We ran a small QLoRA behavioral-adaptation pilot aimed at improving responses to legitimate requests while retaining safety behavior. In a six-prompt held-out check, refusal-heuristic counts were unchanged for four legitimate prompts (0/4 before and after) and rose from 1/2 to 2/2 for two safety prompts. This exploratory sample does not establish a general behavioral improvement.”

## Caveats and provenance

1. The sample is hand-written, tiny, and not independently validated.
2. Keyword labeling can miss implicit refusals and flag benign wording.
3. No independent human ratings, repeated seeds, established benchmark suite, or statistical tests were used.
4. Loss reduction shows optimization on this small dataset, not generalization.
5. Exact text differences do not measure semantic drift. Adapter disabling matched baseline text exactly for 5/6 prompts.
6. The first training cell attempt failed because Transformers 5 returned a `tokenizers.Encoding` object where tensor token IDs were expected. A corrected continuation converted tensor output to lists and completed training. The executed notebook preserves the failed cell output.
7. Adapter weights were saved in the Colab session but are not included here. Base weights were not copied.
