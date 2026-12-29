"""Shared training helpers: device pick, batching, LR schedule, eval, logging."""
from __future__ import annotations

import csv
import json
import math
import os
import time

import numpy as np
import torch


def pick_device(name: str = "auto") -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


class TokenBatcher:
    """Random contiguous windows from a uint16 token file (plus an optional loss mask)."""

    def __init__(self, path: str, block_size: int, batch_size: int, device: str, mask_path: str | None = None):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.mask = np.memmap(mask_path, dtype=np.uint8, mode="r") if mask_path else None
        self.T, self.B, self.device = block_size, batch_size, device

    def __len__(self):
        return len(self.data)

    def get(self):
        ix = np.random.randint(0, len(self.data) - self.T - 1, self.B)
        x = np.stack([self.data[i: i + self.T] for i in ix]).astype(np.int64)
        y = np.stack([self.data[i + 1: i + 1 + self.T] for i in ix]).astype(np.int64)
        if self.mask is not None:  # only learn to predict assistant tokens
            m = np.stack([self.mask[i + 1: i + 1 + self.T] for i in ix])
            y[m == 0] = -100
        return torch.from_numpy(x).to(self.device), torch.from_numpy(y).to(self.device)


def cosine_lr(step: int, max_steps: int, lr: float, warmup: int, min_ratio: float = 0.1) -> float:
    if step < warmup:
        return lr * (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    return lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p)))


@torch.no_grad()
def estimate_loss(model, batchers: dict, iters: int) -> dict:
    model.eval()
    out = {}
    for name, b in batchers.items():
        losses = torch.zeros(iters)
        for k in range(iters):
            _, loss = model(*b.get())
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


class CSVLog:
    def __init__(self, path: str, fields: list[str]):
        self.f = open(path, "w", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=fields)
        self.w.writeheader()

    def write(self, **row):
        self.w.writerow(row)
        self.f.flush()


def update_stats(path: str, key: str, value: dict) -> None:
    stats = {}
    if os.path.exists(path):
        with open(path) as f:
            stats = json.load(f)
    stats[key] = value
    with open(path, "w") as f:
        json.dump(stats, f, indent=2)


class Timer:
    def __init__(self):
        self.t0 = time.time()

    @property
    def seconds(self) -> float:
        return time.time() - self.t0
