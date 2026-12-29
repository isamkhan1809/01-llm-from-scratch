"""Plot train/val loss for pretraining and fine-tuning into loss.png."""
from __future__ import annotations

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Cost assumptions. Edit to match your own setup; they are written into the chart title.
WATTS = 22            # guess: MacBook Air M3 package power under sustained GPU load
PRICE_PER_KWH = 0.25  # guess: USD per kWh of household electricity


def read(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return [int(r["step"]) for r in rows], [float(r["train_loss"]) for r in rows], [float(r["val_loss"]) for r in rows]


def main():
    stats = json.load(open("out/run_stats.json"))
    secs = stats["pretrain"]["wall_seconds"] + stats.get("finetune", {}).get("wall_seconds", 0)
    gpu_h = secs / 3600
    cost = gpu_h * WATTS / 1000 * PRICE_PER_KWH
    params = stats["pretrain"]["params"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    s, tr, va = read("out/pretrain_log.csv")
    axes[0].plot(s, tr, label="train", color="#2a6fdb")
    axes[0].plot(s, va, label="val", color="#e8710a")
    axes[0].set_title("Pretraining on TinyStories")
    try:
        s, tr, va = read("out/finetune_log.csv")
        axes[1].plot(s, tr, label="train", color="#2a6fdb")
        axes[1].plot(s, va, label="val", color="#e8710a")
        axes[1].set_title("Chat fine-tuning on TinyChat (assistant tokens only)")
    except FileNotFoundError:
        axes[1].axis("off")
    for ax in axes:
        ax.set_xlabel("step")
        ax.set_ylabel("cross-entropy loss")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(f"{params / 1e6:.1f}M params · {gpu_h:.2f} GPU h ({stats['pretrain']['device']}, "
                 f"Apple M3) · ${cost:.2f} electricity")
    fig.tight_layout()
    fig.savefig("loss.png", dpi=150)
    print(f"loss.png  ({gpu_h:.2f} h, ${cost:.3f})")


if __name__ == "__main__":
    main()
