"""Pretrain the GPT on TinyStories.

    python pretrain.py                      # defaults sized for a MacBook Air M3 (MPS)
    python pretrain.py --device cuda --batch_size 64 --max_steps 10000    # e.g. Colab T4

Writes out/pretrain_log.csv, out/pretrain.pt and a "pretrain" entry in out/run_stats.json.
"""
from __future__ import annotations

import argparse
import os
import platform

import torch

from llm.model import GPT, GPTConfig
from llm.tokenizer import BPETokenizer
from llm.train_utils import CSVLog, Timer, TokenBatcher, cosine_lr, estimate_loss, pick_device, sync, update_stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n_layer", type=int, default=6)
    ap.add_argument("--n_head", type=int, default=6)
    ap.add_argument("--d_model", type=int, default=384)
    ap.add_argument("--block_size", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_steps", type=int, default=5000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--eval_iters", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    tok = BPETokenizer.load("data/tokenizer.json")
    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=args.block_size, n_layer=args.n_layer,
                    n_head=args.n_head, d_model=args.d_model, dropout=args.dropout)
    model = GPT(cfg).to(device)
    opt = model.configure_optimizer(args.lr)
    n_params = model.num_params()
    train = TokenBatcher("data/train.bin", cfg.block_size, args.batch_size, device)
    val = TokenBatcher("data/val.bin", cfg.block_size, args.batch_size, device)
    tokens_per_step = args.batch_size * cfg.block_size
    print(f"device={device}  params={n_params / 1e6:.2f}M  train tokens={len(train):,}  "
          f"tokens/step={tokens_per_step:,}  total={tokens_per_step * args.max_steps / 1e6:.0f}M")

    os.makedirs("out", exist_ok=True)
    log = CSVLog("out/pretrain_log.csv", ["step", "train_loss", "val_loss", "lr", "elapsed_s"])
    timer, train_seconds = Timer(), 0.0
    for step in range(args.max_steps + 1):
        if step % args.eval_every == 0 or step == args.max_steps:
            sync(device)
            losses = estimate_loss(model, {"train": train, "val": val}, args.eval_iters)
            log.write(step=step, train_loss=round(losses["train"], 4), val_loss=round(losses["val"], 4),
                      lr=f"{cosine_lr(step, args.max_steps, args.lr, args.warmup):.2e}",
                      elapsed_s=round(timer.seconds, 1))
            print(f"step {step:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} | "
                  f"{timer.seconds / 60:.1f} min")
        if step == args.max_steps:
            break
        for g in opt.param_groups:
            g["lr"] = cosine_lr(step, args.max_steps, args.lr, args.warmup)
        x, y = train.get()
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    sync(device)
    wall = timer.seconds
    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__}, "out/pretrain.pt")
    update_stats("out/run_stats.json", "pretrain", {
        "device": device, "machine": platform.machine(), "processor": platform.processor(),
        "params": n_params, "steps": args.max_steps, "batch_size": args.batch_size,
        "block_size": cfg.block_size, "tokens_seen": tokens_per_step * args.max_steps,
        "wall_seconds": round(wall, 1), "final_train_loss": losses["train"], "final_val_loss": losses["val"],
        "config": {k: v for k, v in vars(args).items()},
    })
    print(f"done in {wall / 60:.1f} min -> out/pretrain.pt")

    model.eval()
    prompt = torch.tensor([tok.encode("Once upon a time")], device=device)
    print(tok.decode(model.generate(prompt, 120, stop_ids=(tok.special["<|endoftext|>"],))[0].tolist()))


if __name__ == "__main__":
    main()
