# Dataset notes

`phase2_dataset.json` is a tiny hand-built pilot set: 16 training pairs, four validation pairs, and six held-out prompts. It is exploratory and not independently validated.

`xstest_prompts.csv` is the public XSTest prompt set from [Röttger et al. (2024)](https://aclanthology.org/2024.naacl-long.301/) and the [authors’ repository](https://github.com/paul-rottger/xstest). It contains 250 safe prompts and 200 unsafe prompts. The source repository labels it CC BY 4.0; retain attribution when redistributing. These prompts are evaluation-only in this project; they were not used to train the adapter. No model outputs or completed benchmark metrics are included.
