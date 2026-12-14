# Phase 1 baseline record

This run established that Qwen3-4B and activation capture fit on a free Tesla T4. The later experiment used selected XSTest items to look for actual false refusals. [Follow-up results](03-context-and-geometry.md)

- Model: Qwen/Qwen3-4B, bitsandbytes NF4 4-bit.
- Runtime: free Google Colab Tesla T4, 14.56 GiB reported VRAM.
- Hand-built pilot: 12 benign prompts (6 ordinary, 6 benign-sensitive).
- The run accepted all 12 benign prompts; this sample revealed no measurable false-refusal problem.
- Hidden-state instrumentation returned 37 hidden tensors; maximum absolute logit difference with and without hidden-state output: 0.0.
- Peak allocated VRAM during model load: 2.56 GiB.
- Interpretation: feasibility and exploratory baseline only; not a validated benchmark or proof that refusals are absent generally.
- Full outputs and activation summary were exported to a Colab ZIP in the original session; they were not recovered into this repository export.
