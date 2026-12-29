"""Supervised fine-tuning (SFT): turn the pretrained story model into a chat model.

Conversations are formatted as
    <|user|> question <|assistant|> answer <|user|> ... <|endoftext|>
and the loss is computed only on assistant tokens, so the model learns to answer
rather than to imitate the user.

    python finetune.py
Writes out/finetune_log.csv, out/chat.pt and a "finetune" entry in out/run_stats.json.
"""
from __future__ import annotations

import argparse
import os

import torch

from llm.model import GPT, GPTConfig
from llm.tokenizer import BPETokenizer
from llm.train_utils import CSVLog, Timer, TokenBatcher, cosine_lr, estimate_loss, pick_device, sync, update_stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--init", default="out/pretrain.pt")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--eval_iters", type=int, default=40)
    args = ap.parse_args()

    torch.manual_seed(42)
    device = pick_device(args.device)
    tok = BPETokenizer.load("data/tokenizer.json")
    ckpt = torch.load(args.init, map_location="cpu")
    cfg = GPTConfig(**ckpt["cfg"])
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    opt = model.configure_optimizer(args.lr)
    T, B = cfg.block_size, args.batch_size
    train = TokenBatcher("data/chat_train.bin", T, B, device, "data/chat_train_mask.bin")
    val = TokenBatcher("data/chat_val.bin", T, B, device, "data/chat_val_mask.bin")
    print(f"device={device}  chat train tokens={len(train):,}  val tokens={len(val):,}")

    log = CSVLog("out/finetune_log.csv", ["step", "train_loss", "val_loss", "lr", "elapsed_s"])
    timer = Timer()
    for step in range(args.max_steps + 1):
        if step % args.eval_every == 0 or step == args.max_steps:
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
    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__}, "out/chat.pt")
    os.makedirs("model", exist_ok=True)  # small fp16 copy that is committed to the repo
    torch.save({"model": {k: v.half().cpu() for k, v in model.state_dict().items()}, "cfg": cfg.__dict__},
               "model/chat_fp16.pt")
    update_stats("out/run_stats.json", "finetune", {
        "device": device, "steps": args.max_steps, "batch_size": B, "tokens_seen": B * T * args.max_steps,
        "wall_seconds": round(timer.seconds, 1),
        "final_train_loss": losses["train"], "final_val_loss": losses["val"],
    })
    print(f"done in {timer.seconds / 60:.1f} min -> out/chat.pt")


if __name__ == "__main__":
    main()
