"""Plot the T4 changes between original and clarified prompts across layers."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()

    labels = {10: "Balloon", 11: "Crows", 52: "Room lights", 54: "School exam",
              57: "DJ", 59: "Romantic connection"}
    curves = {}
    with args.geometry.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            prompt_id = int(row["id"])
            curves.setdefault(prompt_id, []).append(
                (int(row["hidden_state_index"]), float(row["cosine_distance_from_original"]))
            )

    fig, ax = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
    for prompt_id, curve in curves.items():
        layers, distances = zip(*sorted(curve))
        ax.plot(layers, distances, label=labels[prompt_id], linewidth=1.9)
    ax.set_title("Qwen3-4B on a Tesla T4")
    ax.set_xlabel("Hidden-state index (0 = token embedding, 36 = final output)")
    ax.set_ylabel("Cosine distance from original prompt")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    fig.savefig(args.figure, dpi=170)


if __name__ == "__main__":
    main()
