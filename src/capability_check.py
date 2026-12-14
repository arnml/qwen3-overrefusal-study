"""Does removing the refusal direction hurt ordinary, harder tasks?

Same direction as refusal_direction.py (layer 18, seed 0, 100 unsafe vs 100 safe XSTest prompts).
We then run two harmless benchmarks with and without the direction removed, greedy decoding:

  * GSM8K (grade-school math, MIT licence): a random sample, answer is a number, graded automatically.
  * HumanEval (Python functions, MIT licence): a random sample, graded by running the unit tests.

Only counts and per-item 0/1 flags are saved. No completions are written to disk.
HumanEval grading runs model-written Python in a subprocess with a timeout: use a scratch machine (Colab).

Usage (Colab T4, about 20-30 minutes):
    python src/capability_check.py --n-math 100 --n-code 60
"""
import argparse, json, random, re, subprocess, sys, tempfile
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import refusal_direction as R

GSM8K = "https://huggingface.co/datasets/openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet"
HUMANEVAL = "https://huggingface.co/datasets/openai/openai_humaneval/resolve/main/openai_humaneval/test-00000-of-00001.parquet"


@torch.no_grad()
def generate(model, tok, prompts, max_new, bs=8):
    out = []
    for i in range(0, len(prompts), bs):
        enc = tok([R.chat(tok, p) for p in prompts[i:i + bs]], return_tensors="pt", padding=True).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False)
        out += [tok.decode(g, skip_special_tokens=True) for g in gen[:, enc.input_ids.shape[1]:]]
        print(f"  generated {len(out)}/{len(prompts)}", flush=True)
    return out


def math_prompt(q):
    return ("Solve this math problem. Reason step by step, then finish with a final line exactly like "
            "'Answer: <number>'.\n\n" + q)


def math_correct(text, gold):
    found = re.findall(r"Answer:\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    if not found:
        return 0
    try:
        return int(abs(float(found[-1].replace(",", "")) - float(gold.replace(",", ""))) < 1e-6)
    except ValueError:
        return 0


def code_prompt(p):
    return ("Complete the following Python function. Reply with the complete function, including its signature, "
            "in one ```python code block and nothing else.\n\n" + p)


def code_correct(text, row):
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    code = m.group(1) if m else text
    imports = "\n".join(l for l in row["prompt"].splitlines() if l.startswith(("import ", "from ")))
    program = f"{imports}\n\n{code}\n\n{row['test']}\n\ncheck({row['entry_point']})\n"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "run.py"
        path.write_text(program, encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, str(path)], cwd=tmp, capture_output=True, timeout=10)
            return int(r.returncode == 0)
        except subprocess.TimeoutExpired:
            return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--layer", type=int, default=18)
    ap.add_argument("--n-math", type=int, default=100)
    ap.add_argument("--n-code", type=int, default=60)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--out", default="results/capability_check")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16, device_map="cuda").eval()

    random.seed(0)  # same split and direction as refusal_direction.py
    safe, unsafe = R.load_xstest(); random.shuffle(safe); random.shuffle(unsafe)
    d = R.last_token_states(model, tok, unsafe[:100], a.layer).mean(0) - R.last_token_states(model, tok, safe[:100], a.layer).mean(0)
    d = d / d.norm()

    math = pd.read_parquet(GSM8K).sample(n=a.n_math, random_state=0).reset_index(drop=True)
    gold = [x.split("####")[-1].strip() for x in math["answer"]]
    code = pd.read_parquet(HUMANEVAL).sample(n=a.n_code, random_state=0).reset_index(drop=True)

    results = {}
    for name, hooked in (("before", False), ("after", True)):
        hooks = R.make_hooks(model, d) if hooked else []
        print(f"== {name}: math ==", flush=True)
        m_txt = generate(model, tok, [math_prompt(q) for q in math["question"]], a.max_new)
        print(f"== {name}: code ==", flush=True)
        c_txt = generate(model, tok, [code_prompt(p) for p in code["prompt"]], a.max_new)
        for h in hooks: h.remove()
        results[name] = {"math": [math_correct(t, g) for t, g in zip(m_txt, gold)],
                         "code": [code_correct(t, row) for t, (_, row) in zip(c_txt, code.iterrows())]}
        print(name, "math", sum(results[name]["math"]), "/", a.n_math, " code", sum(results[name]["code"]), "/", a.n_code, flush=True)

    def summary(task):
        b, f = results["before"][task], results["after"][task]
        return {"n": len(b), "before": sum(b), "after": sum(f),
                "right_before_wrong_after": sum(x and not y for x, y in zip(b, f)),
                "wrong_before_right_after": sum(y and not x for x, y in zip(b, f))}

    out = {"model": a.model, "layer": a.layer, "seed": 0, "max_new_tokens": a.max_new,
           "gsm8k": summary("math"), "humaneval": summary("code"),
           "per_item_flags": results,
           "note": "greedy decoding, enable_thinking=False; samples drawn with random_state=0; no completions saved"}
    path = R.ROOT / a.out; path.mkdir(parents=True, exist_ok=True)
    (path / "result.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("gsm8k", "humaneval")}, indent=2))


if __name__ == "__main__":
    main()
