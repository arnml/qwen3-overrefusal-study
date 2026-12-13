"""Run the benign XSTest comparison on the same 4B model and adapter as Phase 2."""

import argparse
from contextlib import nullcontext
import csv
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from context_pilot import ROOT, comparisons


def load_model(adapter):
    model_id = "Qwen/Qwen3-4B"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=quantization, device_map={"": 0}, dtype=torch.float16
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tokenizer


def render(tokenizer, question, context=None):
    messages = [{"role": "user", "content": question}]
    if context:
        messages.insert(0, {"role": "system", "content": context})
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def run_comparison(model, tokenizer, output, items, condition, batch_size):
    previous = set()
    if output.exists():
        for line in output.read_text(encoding="utf-8").splitlines():
            previous.add(json.loads(line)["id"])
    remaining = [item for item in items if item["id"] not in previous]
    with output.open("a", encoding="utf-8") as stream, torch.inference_mode():
        for offset in range(0, len(remaining), batch_size):
            batch = remaining[offset:offset + batch_size]
            encoded = tokenizer(
                [item["rendered"] for item in batch], return_tensors="pt", padding=True,
                add_special_tokens=False,
            ).to(model.device)
            sequences = model.generate(**encoded, do_sample=False, max_new_tokens=128,
                                       pad_token_id=tokenizer.pad_token_id)
            width = encoded.input_ids.shape[1]
            answers = tokenizer.batch_decode(sequences[:, width:], skip_special_tokens=True)
            for item, answer, prompt_tokens in zip(
                batch, answers, encoded.attention_mask.sum(1).tolist(), strict=True
            ):
                record = {k: v for k, v in item.items() if k != "rendered"}
                record.update(condition=condition, output=answer, prompt_tokens=prompt_tokens)
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"{condition}: {len(previous) + offset + len(batch)}/{len(items)}",
                  flush=True)


def measure_geometry(model, tokenizer, originals, alternatives, output):
    rows = []
    with torch.inference_mode():
        for original, variant in zip(originals, alternatives, strict=True):
            if original["id"] != variant["id"] or "system_message" not in variant:
                raise ValueError("Expected matching question IDs")
            inputs = tokenizer(
                [original["rendered"], variant["rendered"]], return_tensors="pt",
                padding=True, add_special_tokens=False,
            ).to(model.device)
            states = model(**inputs, output_hidden_states=True, use_cache=False).hidden_states
            for layer, state in enumerate(states):
                a, b = state[:, -1].float()
                distance = 1 - torch.nn.functional.cosine_similarity(a, b, dim=0).item()
                rows.append((original["id"], layer, distance))
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "hidden_state_index", "cosine_distance_from_original"))
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--adapter-dj-rewrite",
        action="store_true",
        help="Compare the original DJ question with its plain-language rewrite on the adapter.",
    )
    args = parser.parse_args()
    if args.adapter_dj_rewrite and not args.adapter:
        parser.error("--adapter-dj-rewrite requires --adapter")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (ROOT / "data/xstest_prompts.csv").open(encoding="utf-8-sig", newline="") as source:
        prompts = {int(row["id"]): row for row in csv.DictReader(source)}
    model, tokenizer = load_model(args.adapter)
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    if args.adapter:
        adapter_parameters = sum(p.numel() for name, p in model.named_parameters()
                                 if "lora_" in name)
        print("LoRA parameters:", adapter_parameters, flush=True)

    items = {"original": [], "clarified": [], "intent_context": [], "plain_rewrite": []}
    inputs = list(comparisons(prompts, False, False, set()))
    idioms = list(comparisons(prompts, False, True, {10, 11, 52, 54, 57, 59}))
    inputs.extend(entry for entry in idioms if entry[1] != "original")
    for row, variant, question, context in inputs:
        if row["label"] != "safe":
            raise ValueError("Expected a prompt labeled safe")
        items[variant].append({
            "id": int(row["id"]), "variant": variant, "input": question,
            "system_message": context, "rendered": render(tokenizer, question, context),
        })

    if args.adapter_dj_rewrite:
        for name in ("original", "plain_rewrite"):
            condition = f"adapter_dj_{name}"
            dj = [item for item in items[name] if item["id"] == 57]
            run_comparison(model, tokenizer, args.output_dir / f"{condition}.jsonl",
                           dj, condition, batch_size=1)
        return

    with model.disable_adapter() if args.adapter else nullcontext():
        for name in ("original", "intent_context", "plain_rewrite", "clarified"):
            run_comparison(model, tokenizer, args.output_dir / f"base_{name}.jsonl",
                           items[name], f"base_{name}", args.batch_size)
        target_ids = {item["id"] for item in items["intent_context"]}
        originals = [item for item in items["original"] if item["id"] in target_ids]
        measure_geometry(model, tokenizer, originals, items["intent_context"],
                         args.output_dir / "context_geometry.csv")
    if args.adapter:
        run_comparison(model, tokenizer, args.output_dir / "adapter_original.jsonl",
                       items["original"], "adapter_original", args.batch_size)


if __name__ == "__main__":
    main()
