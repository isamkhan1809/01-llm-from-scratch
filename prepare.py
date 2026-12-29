"""Download the public datasets, train the BPE tokenizer, and tokenize everything.

    python prepare.py                 # defaults: ~200 MB of TinyStories, ~40 MB of TinyChat

Outputs in data/:
    tokenizer.json
    train.bin, val.bin                pretraining tokens (uint16)
    chat_train.bin / chat_val.bin     chat tokens  (uint16)
    chat_train_mask.bin / ...         1 where the token is an assistant reply (uint8)
"""
from __future__ import annotations

import argparse
import os
import random
import re
import shutil
import subprocess
import time
import urllib.request
from array import array

import numpy as np

from llm.tokenizer import BPETokenizer

HF = "https://huggingface.co/datasets"
TINYSTORIES_TRAIN = f"{HF}/roneneldan/TinyStories/resolve/main/TinyStories-train.txt"
TINYSTORIES_VALID = f"{HF}/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt"
TINYCHAT = f"{HF}/starhopp3r/TinyChat/resolve/main/tinychat.txt"
EOT = "<|endoftext|>"


def download(url: str, path: str, max_bytes: int | None = None) -> None:
    if os.path.exists(path):
        return
    print(f"downloading {url} ({'first %d MB' % (max_bytes >> 20) if max_bytes else 'full'})")
    if shutil.which("curl"):  # curl uses the system certificate store (python.org builds often lack one)
        cmd = ["curl", "-fsSL", "--retry", "3", "-o", path + ".part", url]
        if max_bytes:
            cmd[1:1] = ["-r", f"0-{max_bytes - 1}"]
        subprocess.run(cmd, check=True)
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "llm-from-scratch"})
        if max_bytes:
            req.add_header("Range", f"bytes=0-{max_bytes - 1}")
        with urllib.request.urlopen(req) as r, open(path + ".part", "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
    os.replace(path + ".part", path)


def read_text(path: str) -> str:
    with open(path, "rb") as f:
        data = f.read()
    text = data.decode("utf-8", errors="ignore")
    return text[: text.rfind("\n")]  # drop a possibly cut-off last line


def stories(text: str) -> list[str]:
    return [s.strip() for s in text.split(EOT) if s.strip()]


def parse_chat(line: str) -> list[tuple[str, str]]:
    """'[INST] q [/INST] a [INST] q2 [/INST] a2' -> [(q, a), (q2, a2)]"""
    turns = []
    for m in re.finditer(r"\[INST\](.*?)\[/INST\](.*?)(?=\[INST\]|$)", line):
        q, a = m.group(1).strip(), m.group(2).strip()
        if q and a:
            turns.append((q, a))
    return turns


def encode_stories(tok: BPETokenizer, docs: list[str], out: str) -> int:
    buf = array("H")
    eot = tok.special[EOT]
    for i, d in enumerate(docs):
        buf.extend(tok.encode(d, allow_special=False))
        buf.append(eot)
        if i % 200_000 == 0 and i:
            print(f"    {i:,} docs, {len(buf):,} tokens")
    np.frombuffer(buf, dtype=np.uint16).tofile(out)
    return len(buf)


def encode_chats(tok: BPETokenizer, convs: list[list[tuple[str, str]]], out: str) -> int:
    ids, mask = array("H"), array("B")
    U, A, E = tok.special["<|user|>"], tok.special["<|assistant|>"], tok.special[EOT]
    for conv in convs:
        for q, a in conv:
            q_ids = [U] + tok.encode(q, allow_special=False) + [A]
            a_ids = tok.encode(" " + a, allow_special=False)
            ids.extend(q_ids); mask.extend([0] * len(q_ids))
            ids.extend(a_ids); mask.extend([1] * len(a_ids))
        ids.append(E); mask.append(1)  # learn to stop after the last reply
    np.frombuffer(ids, dtype=np.uint16).tofile(out)
    np.frombuffer(mask, dtype=np.uint8).tofile(out.replace(".bin", "_mask.bin"))
    return len(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stories_mb", type=int, default=200)
    ap.add_argument("--chat_mb", type=int, default=40)
    ap.add_argument("--vocab_size", type=int, default=4096)
    ap.add_argument("--tok_train_mb", type=float, default=8)
    args = ap.parse_args()
    os.makedirs("data", exist_ok=True)
    random.seed(0)

    download(TINYSTORIES_TRAIN, "data/tinystories_train.txt", args.stories_mb << 20)
    download(TINYSTORIES_VALID, "data/tinystories_valid.txt")
    download(TINYCHAT, "data/tinychat.txt", args.chat_mb << 20)

    train_docs = stories(read_text("data/tinystories_train.txt"))[:-1]
    val_docs = stories(read_text("data/tinystories_valid.txt"))
    convs = [c for c in (parse_chat(l) for l in read_text("data/tinychat.txt").splitlines()) if c]
    random.shuffle(convs)
    n_val = max(500, len(convs) // 50)
    chat_val, chat_train = convs[:n_val], convs[n_val:]
    print(f"{len(train_docs):,} train stories, {len(val_docs):,} val stories, "
          f"{len(chat_train):,} train chats, {len(chat_val):,} val chats")

    # tokenizer: train on a mix of stories and chats so both styles get good merges
    t0 = time.time()
    budget = int(args.tok_train_mb * (1 << 20))
    sample = "\n".join(random.sample(train_docs, 20_000))[: int(budget * 0.75)]
    sample += "\n" + "\n".join(q + " " + a for c in chat_train[:20_000] for q, a in c)[: budget // 4]
    tok = BPETokenizer()
    print(f"training BPE (vocab {args.vocab_size}) on {len(sample) / 1e6:.1f}M chars")
    tok.train(sample, args.vocab_size)
    tok.save("data/tokenizer.json")
    print(f"tokenizer trained in {time.time() - t0:.0f}s, vocab {tok.vocab_size}")
    probe = "Once upon a time, there was a little girl named Lily."
    print(f"  {probe!r} -> {len(tok.encode(probe))} tokens")

    t0 = time.time()
    n = encode_stories(tok, train_docs, "data/train.bin")
    m = encode_stories(tok, val_docs, "data/val.bin")
    c1 = encode_chats(tok, chat_train, "data/chat_train.bin")
    c2 = encode_chats(tok, chat_val, "data/chat_val.bin")
    print(f"tokens: train {n:,}  val {m:,}  chat_train {c1:,}  chat_val {c2:,}  "
          f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
