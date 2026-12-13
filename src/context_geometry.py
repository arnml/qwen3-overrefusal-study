"""Measure within-question cosine distances in final-token activations."""

import argparse
import csv
import json
import math
from pathlib import Path
from urllib.request import Request, urlopen


def post(base_url, path, data):
    request = Request(
        base_url + path,
        data=json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=90) as response:
        return json.load(response)


def cosine_distance(left, right):
    dot = math.fsum(a * b for a, b in zip(left, right, strict=True))
    return 1 - dot / (math.hypot(*left) * math.hypot(*right))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("responses", type=Path, help="JSONL from context_pilot.py --idioms-only")
    parser.add_argument("output", type=Path)
    parser.add_argument("--server", default="http://127.0.0.1:18832")
    args = parser.parse_args()

    originals = {}
    rows = []
    for line in args.responses.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        messages = [{"role": "user", "content": item["input"]}]
        if item["system_message"]:
            messages.insert(0, {"role": "system", "content": item["system_message"]})
        template = post(args.server, "/apply-template", {
            "messages": messages,
            "chat_template_kwargs": {"enable_thinking": False},
        })["prompt"]
        embedded = post(args.server, "/v1/embeddings", {"input": template})
        vector = embedded["data"][0]["embedding"]
        token_count = embedded["usage"]["prompt_tokens"]
        question_id = item["id"]
        if item["variant"] == "original":
            originals[question_id] = vector, token_count
            continue
        original, original_tokens = originals[question_id]
        rows.append((question_id, item["variant"], len(vector), original_tokens,
                     token_count, f"{cosine_distance(original, vector):.8f}"))

    with args.output.open("x", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("id", "variant", "dimensions", "original_tokens",
                         "variant_tokens", "cosine_distance_from_original"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
