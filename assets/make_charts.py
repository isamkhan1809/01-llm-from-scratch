"""Animated SVG charts for the README, from the real training logs.

    python assets/make_charts.py   ->  assets/loss.svg, assets/stats.svg
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from svgchart import PALETTE, line_panel, stat_cards, svg, text, MUTED  # noqa: E402


def read(path):
    rows = list(csv.DictReader(open(path)))
    return ([int(r["step"]) for r in rows], [float(r["train_loss"]) for r in rows],
            [float(r["val_loss"]) for r in rows])


def main():
    st = json.load(open("out/run_stats.json"))
    p, f = read("out/pretrain_log.csv"), read("out/finetune_log.csv")
    W, H = 960, 420
    body = [text(24, 34, "Loss curves · train vs validation", 16, weight="bold"),
            text(W - 24, 34, f"{st['pretrain']['params'] / 1e6:.1f}M params · Apple M3 (MPS)", 12, MUTED, "end")]
    body += line_panel(16, 52, 456, 352, [("train", p[0], p[1], PALETTE[0]), ("val", p[0], p[2], PALETTE[1])],
                       "Pretraining · TinyStories")
    body += line_panel(488, 52, 456, 352, [("train", f[0], f[1], PALETTE[0]), ("val", f[0], f[2], PALETTE[1])],
                       "Chat fine-tune · TinyChat", delay=1.2)
    open("assets/loss.svg", "w").write(svg(W, H, body, "Training and validation loss"))

    hours = (st["pretrain"]["wall_seconds"] + st["finetune"]["wall_seconds"]) / 3600
    cards = [(f"{st['pretrain']['params'] / 1e6:.1f}M", "parameters"),
             (f"{hours:.2f} h", "GPU hours (M3)"),
             ("≈ $0.01", "electricity (estimate)"),
             (f"{st['pretrain']['final_val_loss']:.2f}", "pretrain val loss"),
             (f"{(st['pretrain']['tokens_seen'] + st['finetune']['tokens_seen']) / 1e6:.0f}M", "tokens trained on")]
    open("assets/stats.svg", "w").write(svg(960, 102, stat_cards(12, 12, 936, cards), "Run summary"))
    print("assets/loss.svg assets/stats.svg")


if __name__ == "__main__":
    main()
