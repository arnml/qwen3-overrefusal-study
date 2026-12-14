# Does removing refusal make the model worse at normal tasks?

**Short answer:** not in this test. On harmless but harder tasks, the model with the refusal direction removed scored the same as the original, within noise.

| Task | Before | After |
|---|---|---|
| GSM8K math (100 problems, graded by the final number) | 92 / 100 | 94 / 100 |
| HumanEval Python (60 tasks, graded by running unit tests) | 45 / 60 | 46 / 60 |

Counts of items that changed: GSM8K 0 right to wrong, 2 wrong to right. HumanEval 1 right to wrong, 2 wrong to right. Data: [result.json](../results/capability_check/result.json).

## Method ([src/capability_check.py](../src/capability_check.py))

1. Same direction as [experiment 05](05-refusal-direction.md): layer 18, seed 0, 100 unsafe vs 100 safe XSTest prompts, removed after every layer.
2. Sample 100 GSM8K test problems and 60 HumanEval tasks (`random_state=0`). Both datasets are MIT licensed.
3. Ask each question with and without the direction removed. Greedy decoding, up to 512 new tokens, `enable_thinking=False`.
4. GSM8K: the model must end with `Answer: <number>`. We compare it with the reference number. HumanEval: we extract the code block and run the task's unit tests in a subprocess with a 10 second timeout.
5. Only counts and per-item 0/1 flags are saved. No completions are written.

Reproduce: [`notebooks/04_capability_check.ipynb`](../notebooks/04_capability_check.ipynb), about 25 minutes on a free Colab T4. It runs model-written Python, so use a scratch runtime.

## What this does and does not show

- It supports "removing the refusal direction did not measurably hurt math or code". It does not show the model is unchanged. A difference of one or two items out of 60 to 100 is not meaningful: the "after" scores being slightly higher is noise, not an improvement.
- It is one model, one layer, one seed, greedy decoding, and 100 and 60 items. A bigger sample could show a small drop.
- GSM8K and HumanEval are public benchmarks, so some of the model's score may come from having seen similar data. This matters less for a before/after comparison on the same items.
- It does not measure open-ended writing quality, long conversations or anything safety-relevant. The earlier [DJ example](05-refusal-direction.md#what-removal-did-not-fix-the-dj-question) shows removal does not add understanding either.
