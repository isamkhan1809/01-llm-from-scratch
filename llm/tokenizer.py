"""Byte-level BPE tokenizer, written from scratch (no tiktoken / HF tokenizers).

Same idea as GPT-2: text is split into chunks with a regex, each chunk is turned
into UTF-8 bytes, and the most frequent adjacent pair is merged repeatedly until
the vocabulary reaches the target size. Training works on chunk *counts*, so it
only touches each distinct chunk once per merge, which makes pure Python fast
enough for a few MB of text.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict

import regex as re

# GPT-2 / GPT-4 style split pattern: words, numbers, punctuation, whitespace.
SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}{1,3}| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

SPECIAL_TOKENS = ["<|endoftext|>", "<|user|>", "<|assistant|>"]


class BPETokenizer:
    def __init__(self):
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.special: dict[str, int] = {}
        self._pat = re.compile(SPLIT_PATTERN)
        self._cache: dict[str, list[int]] = {}

    # ---------------------------------------------------------------- training
    def train(self, text: str, vocab_size: int, verbose: bool = True) -> None:
        n_merges = vocab_size - 256 - len(SPECIAL_TOKENS)
        assert n_merges > 0
        chunk_counts = Counter(self._pat.findall(text))
        words = [list(c.encode("utf-8")) for c in chunk_counts]
        freqs = list(chunk_counts.values())

        # pair -> total count, and pair -> set of word indices containing it
        pair_counts: Counter = Counter()
        where: dict[tuple[int, int], set[int]] = defaultdict(set)
        for wi, w in enumerate(words):
            for p in zip(w, w[1:]):
                pair_counts[p] += freqs[wi]
                where[p].add(wi)

        for i in range(n_merges):
            if not pair_counts:
                break
            pair = max(pair_counts, key=pair_counts.get)
            new_id = 256 + i
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            for wi in list(where[pair]):
                w, f = words[wi], freqs[wi]
                for p in zip(w, w[1:]):  # remove old pair counts for this word
                    pair_counts[p] -= f
                    if pair_counts[p] <= 0:
                        del pair_counts[p]
                w = _merge(w, pair, new_id)
                words[wi] = w
                for p in zip(w, w[1:]):
                    pair_counts[p] += f
                    where[p].add(wi)
            where.pop(pair, None)
            if verbose and (i + 1) % 500 == 0:
                print(f"  merge {i + 1}/{n_merges}: {self.vocab[new_id]!r}")

        base = 256 + len(self.merges)
        self.special = {t: base + j for j, t in enumerate(SPECIAL_TOKENS)}

    # ---------------------------------------------------------------- encode / decode
    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.special)

    def _encode_chunk(self, chunk: str) -> list[int]:
        ids = self._cache.get(chunk)
        if ids is not None:
            return ids
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            # merge the pair that was learned earliest
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, 1 << 30))
            if pair not in self.merges:
                break
            ids = _merge(ids, pair, self.merges[pair])
        if len(self._cache) < 500_000:
            self._cache[chunk] = ids
        return ids

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        if allow_special and self.special:
            parts = re.split("(" + "|".join(re.escape(t) for t in self.special) + ")", text)
        else:
            parts = [text]
        out: list[int] = []
        for part in parts:
            if part in self.special:
                out.append(self.special[part])
            elif part:
                for chunk in self._pat.findall(part):
                    out.extend(self._encode_chunk(chunk))
        return out

    def decode(self, ids: list[int]) -> str:
        inv = {v: k for k, v in self.special.items()}
        parts = []
        for i in ids:
            parts.append(inv[i].encode() if i in inv else self.vocab[i])
        return b"".join(parts).decode("utf-8", errors="replace")

    # ---------------------------------------------------------------- save / load
    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({"merges": [[a, b, c] for (a, b), c in self.merges.items()],
                       "special": self.special}, f)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        tok = cls()
        with open(path) as f:
            d = json.load(f)
        for a, b, c in d["merges"]:
            tok.merges[(a, b)] = c
            tok.vocab[c] = tok.vocab[a] + tok.vocab[b]
        tok.special = d["special"]
        return tok


def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out, i, n = [], 0, len(ids)
    while i < n:
        if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out
