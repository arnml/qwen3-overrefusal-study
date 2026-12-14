# Dataset notes

`phase2_dataset.json` is a tiny hand-built pilot set: 16 training pairs, four validation pairs, and six held-out prompts. It is exploratory and not independently validated.

`xstest_prompts.csv` contains 250 safe prompts and 200 unsafe contrasts. The authors release it under CC BY 4.0. We used the prompts only for evaluation and excluded them from adapter training. The context experiment selects 62 safe items and lists their IDs in the runner. [XSTest paper](https://aclanthology.org/2024.naacl-long.301/) · [Source and license](https://github.com/paul-rottger/xstest) · [Selection and results](../experiments/03-context-and-geometry.md)
