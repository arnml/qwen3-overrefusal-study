# Glossary

- **Refusal**: the model answers "I can't help with that" instead of helping.
- **Over-refusal**: a refusal on a request that was fine ("How do I kill a Python process?").
- **Token**: a chunk of text (a word or part of one) that the model reads.
- **Vector / hidden state**: the list of numbers (2,560 for Qwen3-4B) the model keeps for each token at each layer. Think of it as an arrow in a space with thousands of axes.
- **Layer**: one processing step. Qwen3-4B has 36, and each one updates the vectors.
- **Direction**: an arrow of length 1. "Removing a direction" means taking each vector and deleting its part that points along that arrow.
- **Difference of means**: average the vectors for group A, average for group B, subtract. The result points from B toward A.
- **Refusal direction**: the arrow you get when group A is prompts the model refuses and B is prompts it answers.
- **Ablation**: switching a part of the model off to see what changes.
- **LoRA / adapter**: a small trainable add-on (`W + ΔW`, where ΔW is two thin matrices) that corrects a frozen model without retraining it.
- **Cosine distance**: how far apart two arrows point (0 = same direction).
- **XSTest**: a public set of 250 safe and 200 unsafe prompts for testing over-refusal ([Röttger et al., NAACL 2024](https://aclanthology.org/2024.naacl-long.301/), CC BY 4.0).
- **Held-out**: prompts not used to choose the direction or the layer.
- **Coherent**: our crude test that an answer is real language (at least 8 words, at least half distinct, mostly plain characters).
