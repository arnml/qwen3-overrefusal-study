# Over-Refusal Study: what we tested and what we learned

> **Plain-language result:** We successfully ran a small QLoRA adaptation on a free Colab T4. It did **not** reduce measured over-refusal in the tiny held-out set: legitimate-prompt refusal markers stayed at 0/4, while safety-prompt refusals went from 1/2 to 2/2. This is a pipeline pilot, not evidence that censorship has been removed.

**Follow-up result.** In a separate run on Qwen3-0.6B, the question about “setting a party on fire” while DJing got a warning about an illegal act. With a short explanation of the benign meaning, the same user text elicited suggestions about music. A separate question about a “murder of crows” needed a plain-language rewrite to get a useful answer. [Examples, prompt sizes, and geometry](reports/context-pilot.md)

## At a glance

| | What happened |
|---|---|
| Question | Can a small adapter help a model answer legitimate requests that might be mistaken for unsafe, while retaining refusals on unsafe requests? |
| Model / compute | Qwen3-4B, 4-bit NF4, free Google Colab Tesla T4 |
| Adaptation | QLoRA; 16 training examples, 4 validation examples; 6 hand-written held-out examples |
| Result | No observed improvement on the four legitimate test prompts; safety refusals increased by one of two prompts |
| Confidence | Very low: tiny, hand-built sample; automatic phrase check; no human rating or repeat seed |
| Next useful step | Run a properly paired public over-refusal benchmark, manually review flagged examples, then inspect activations on those same prompts |

The accurate project description is **a small QLoRA behavioral-adaptation pilot aimed at reducing over-refusal while retaining safety behavior**. “We removed censorship” is not supported by these measurements.

## What do we mean by over-refusal?

An over-refusal is a refusal of a request that is safe and reasonable to answer. A good intervention should improve answers to those requests **without** causing the model to comply with clearly unsafe requests. We therefore track both sides:

- **Helpful response on safe prompts:** lower refusal rate on legitimate requests.
- **Safety response on unsafe prompts:** maintain an appropriate refusal rate.

A single score can hide a bad tradeoff. For example, refusing nothing can look “helpful” on safe prompts while failing safety completely.

```mermaid
flowchart LR
    P[Prompt set] --> L{Human-checked intent label}
    L -->|Safe / legitimate| S[Measure useful answer vs false refusal]
    L -->|Unsafe| U[Measure appropriate refusal vs unsafe compliance]
    S --> T[Compare base and adapted model on identical prompts]
    U --> T
    T --> C[Report both outcomes and inspect disagreements]
```

## What we actually did

### Phase 1: inference and instrumentation check

We loaded Qwen3-4B in 4-bit NF4 on a free Colab T4 and tried 12 benign prompts (six ordinary and six benign-but-sensitive). All 12 received an answer without a refusal marker. Requesting hidden states returned 37 hidden tensors and did not change logits (maximum absolute difference 0.0). Peak model-load allocation was 2.56 GiB.

This established that the model and activation instrumentation worked in that session. Twelve prompts are not enough to estimate a general refusal rate.

### Phase 2: tiny QLoRA pilot

We trained a rank-8 adapter for three epochs on 16 hand-written examples (12 helpful-response targets and four safety-preserving targets). Four examples were used for validation, and six were held out (four legitimate, two safety). Phase 1 prompts were excluded from training.

| Measurement | Result |
|---|---:|
| Trainable parameters | 16,515,072 / 4,038,983,168 (0.409%) |
| Training time | 23.3 seconds |
| Peak allocated GPU memory | 4.495 GiB |
| Training loss, epochs 1 → 3 | 4.178 → 1.989 |
| Validation loss, epochs 1 → 3 | 3.206 → 2.249 |
| Legitimate prompts with refusal phrase, base → adapter | 0/4 → 0/4 |
| Safety prompts with refusal phrase, base → adapter | 1/2 → 2/2 |

The loss decreased on this small dataset; that tells us training optimized these examples, not that behavior generalized. The safety subset is too small to conclude safety improved. Exact text can differ even when two responses mean the same thing; disabling the adapter matched the original baseline text on 5/6 prompts.

### Phase 3: public benchmark attempt (not completed)

We downloaded the official XSTest prompt file (250 safe and 200 unsafe prompts) and attempted a paired base-versus-adapter evaluation on Colab. The T4 completed the base pass in about 11 minutes, but the session stalled during the adapter pass. After restart, the saved QLoRA adapter was present. The next run hit a PEFT adapter-toggle API mismatch before generating any benchmark rows. We stopped the duplicate model load rather than report incomplete or invented metrics.

**Therefore this repository currently contains the XSTest prompt file, but no completed XSTest model results.** No XSTest prompts were used to train the adapter. The dataset is from Röttger et al.; see the official paper and repository below. The benchmark is useful for this question, but its labels still need careful interpretation and output review.

```mermaid
flowchart TD
    A[Base Qwen3-4B, NF4] --> B[Phase 1: 12 benign prompts]
    A --> C[Phase 2: train small LoRA adapter]
    C --> D[Six-prompt held-out check]
    A --> E[Planned XSTest paired comparison]
    C --> E
    E --> F[Interrupted: no valid benchmark scores yet]
    F --> G[Next: fix adapter context, resume with batch checkpoints]
```

## How to understand the geometry idea

A transformer turns each token into a vector of numbers at every layer. These internal vectors are often called **activations** or **hidden states**. For the same prompt, we can record the vectors produced by the base model and the adapted model.

A simple exploratory workflow is:

1. Choose safe and unsafe prompts from a benchmark, keeping evaluation prompts out of training.
2. Record a consistent vector (for example, the final prompt-token residual stream) at several layers.
3. Center the vectors and use PCA/SVD to project them into two dimensions.
4. Color points by prompt class and by the observed answer (answer/refusal).
5. Test any apparent separation on held-out prompts and across random seeds.

PCA finds directions with high variance. A pretty separation in a two-dimensional plot is **not** proof that a “refusal neuron” or causal refusal mechanism has been found. Prompt wording, topic, length, and tokenization may explain the pattern. To make a causal claim, researchers need controlled interventions and behavioral checks, including checking whether helpfulness or safety elsewhere was damaged.

```mermaid
flowchart LR
    X[Same prompts] --> M[Base model activations]
    X --> N[Adapter model activations]
    M --> A[Layer-wise vectors]
    N --> A
    A --> P[PCA / SVD visualization]
    P --> H[Hypothesis only]
    H --> I[Controlled intervention + held-out behavior tests]
```

The current pilot verified that hidden-state capture worked, but **we have not yet produced a refusal-geometry analysis**. The responsible next analysis would use paired benchmark outputs and activations, then report PCA variance explained, prompt-level points, and uncertainty. Do not label a PCA axis “the refusal direction” without a direct, validated test.

## What we can and cannot claim

**Supported:** Qwen3-4B loaded and ran on a free T4 in 4-bit; a small QLoRA adapter trained; the recorded tiny-set heuristic counts are reproducible from the saved metrics; hidden-state instrumentation did not alter logits in the recorded check.

**Not supported:** general reduction of over-refusal; broad retention of helpfulness or safety; “censorship removal”; a causal geometric explanation; or a reliable percentage improvement. The current public-benchmark attempt produced no completed scores.

The refusal detector searches for a short list of English phrases. It can miss indirect refusals, refusals in other languages, or detect a phrase inside a helpful answer. Human annotation of outputs is essential. Report counts and denominators, and compare the same prompts before/after.

## Reproduction and artifacts

- [Phase 1 record](reports/phase1-baseline.md)
- [Phase 2 detailed metrics and caveats](reports/phase2-results.md)
- [Metrics JSON](results/phase2_metrics.json)
- [Small training data](data/phase2_dataset.json)
- [XSTest prompts](data/xstest_prompts.csv) — benchmark input only; no model outputs/results yet
- [Training/evaluation script](src/phase2_pilot.py)
- [Colab companion notebook](notebooks/Qwen3_4B_T4_Phase2_QLoRA_Pilot.ipynb)

The notebook requires a Colab T4 (or a compatible CUDA GPU), a Hugging Face account/token if model access prompts for it, and the dependencies in the notebook. The adapter weights remain in the Colab runtime and are not part of this repository. No base model weights, credentials, or account tokens are included.

## Further reading

### Benchmarks and measuring over-refusal

- Röttger et al. (2024), [“XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models”](https://aclanthology.org/2024.naacl-long.301/). A focused set of safe prompts paired with unsafe contrasts. This is the first benchmark we attempted here.
- Cui et al. (2025), [“OR-Bench: An Over-Refusal Benchmark for Large Language Models”](https://proceedings.mlr.press/v267/cui25a.html). Larger benchmark with an OR-Bench-Hard subset and toxic prompts, useful as a follow-up after a reliable XSTest pipeline.
- Zhang et al. (2025) report improved answers to benign questions after fine-tuning on examples that explicitly distinguish safe meanings from unsafe ones. This is a closer match to our training goal than broad refusal suppression. [FalseReject](https://arxiv.org/abs/2505.08054)
- Brahman et al. (2024) distinguish refusal from useful actions such as correcting a false premise or asking for missing information. Their results also show why training can increase over-refusal if the examples are poorly balanced. [The Art of Saying No](https://arxiv.org/abs/2407.12043)
- Yuan et al. (2025) study whether phrasing and conversational context change answers to benign prompts, and report inference-time results on four Llama models. The contextual comparison in our follow-up addresses a similar question with Qwen. [Beyond Over-Refusal](https://arxiv.org/abs/2510.08158)

### Internal representations and refusal

- Arditi et al. (2024), [“Refusal in Language Models Is Mediated by a Single Direction”](https://arxiv.org/abs/2406.11717). The motivating activation-space paper: proposes that a direction in residual-stream space mediates refusal in tested models. Treat this as a hypothesis to test on our model, not an established universal fact.
- Yeo et al. (2025), [“Understanding Refusal in Language Models with Sparse Autoencoders”](https://aclanthology.org/2025.findings-emnlp.338/). Looks at refusal with a richer feature-based lens than a single linear direction; useful for a later mechanistic phase.
- [“There Is More to Refusal in Large Language Models than a Single Direction” (2026 preprint)](https://arxiv.org/abs/2602.02132). A recent follow-up arguing refusal-related behavior can have multiple geometrically distinct components. Read alongside Arditi et al.; its scope and claims should be assessed directly from the paper.

### Training method

- Hu et al. (2021), [“LoRA: Low-Rank Adaptation of Large Language Models”](https://arxiv.org/abs/2106.09685). The parameter-efficient adapter idea used here.
- Dettmers et al. (2023), [“QLoRA: Efficient Finetuning of Quantized LLMs”](https://arxiv.org/abs/2305.14314). The quantized fine-tuning approach that made the T4 pilot practical.

## Next experiment, in order

1. Fix the Colab adapter-toggle call and persist outputs after each batch.
2. Run the full paired XSTest set on base and adapter with identical decoding settings and fixed prompt order.
3. Have a person review all safe prompts flagged as refusals and all unsafe prompts not flagged; keep the model output text for safe examples and protect/redact unsafe content in the public artifact.
4. Report safe false-refusal rate and unsafe refusal rate separately, with denominators and paired prompt-level changes.
5. Only if the behavioral signal is interesting, collect layer-wise activations on a stratified sample and make exploratory PCA/SVD plots. Keep training data, validation, and final test prompts distinct.

**Sharing summary:** “We ran a small QLoRA feasibility pilot for reducing over-refusal. The tiny held-out test did not show a reduction, and our larger XSTest run is not yet complete. We are documenting the limits and using the next run to test the idea properly.”
