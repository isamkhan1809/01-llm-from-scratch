"""Talk to the fine-tuned model.

    python chat.py                       # interactive
    python chat.py --ask "Hi, how are you today?"   # one question, prints the answer
"""
from __future__ import annotations

import argparse
import os

import torch

from llm.model import GPT, GPTConfig
from llm.tokenizer import BPETokenizer
from llm.train_utils import pick_device


class Chat:
    def __init__(self, ckpt="out/chat.pt", device="auto", temperature=0.7, top_k=40):
        self.device = pick_device(device)
        self.tok = BPETokenizer.load("data/tokenizer.json")
        c = torch.load(ckpt, map_location="cpu")
        self.model = GPT(GPTConfig(**c["cfg"]))
        self.model.load_state_dict({k: v.float() for k, v in c["model"].items()})
        self.model.to(self.device).eval()
        self.temperature, self.top_k = temperature, top_k
        s = self.tok.special
        self.U, self.A, self.E = s["<|user|>"], s["<|assistant|>"], s["<|endoftext|>"]
        self.history: list[int] = []

    def reply(self, text: str, max_new_tokens: int = 80) -> str:
        self.history += [self.U] + self.tok.encode(text.strip(), allow_special=False) + [self.A]
        ctx = self.history[-(self.model.cfg.block_size - max_new_tokens):]
        idx = torch.tensor([ctx], device=self.device)
        out = self.model.generate(idx, max_new_tokens, self.temperature, self.top_k,
                                  stop_ids=(self.U, self.E))[0, len(ctx):].tolist()
        if out and out[-1] in (self.U, self.E):
            out = out[:-1]
        self.history += out
        return self.tok.decode(out).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="out/chat.pt" if os.path.exists("out/chat.pt") else "model/chat_fp16.pt")
    ap.add_argument("--ask", nargs="*")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    bot = Chat(args.ckpt, temperature=args.temperature)
    if args.ask:
        for q in args.ask:
            print(f"you: {q}\nbot: {bot.reply(q)}\n")
        return
    print("Chat with your from-scratch model. Ctrl-C to quit, /reset to clear history.")
    while True:
        try:
            q = input("you: ")
        except (EOFError, KeyboardInterrupt):
            break
        if q.strip() == "/reset":
            bot.history = []
            continue
        print(f"bot: {bot.reply(q)}")


if __name__ == "__main__":
    main()
