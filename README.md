<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&height=220&text=LLM+From+Scratch&fontAlign=50&fontAlignY=40&color=timeGradient&customColorList=6,8,12,14,20&fontColor=ffffff&fontSize=40&animation=fadeIn&desc=01+%C2%B7+tokenizer+%E2%86%92+GPT+%E2%86%92+pretrain+%E2%86%92+chat&descAlignY=62&descSize=16" width="100%" />
</p>

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=22&pause=1000&color=9333EA&center=true&vCenter=true&multiline=true&repeat=true&width=720&height=120&lines=A+12M-parameter+GPT+built+from+nothing+but+PyTorch;Own+BPE+tokenizer+%E2%80%A2+own+transformer+%E2%80%A2+own+training+loop;Pretrained+on+TinyStories%2C+fine-tuned+to+chat;1.49+GPU+hours+on+a+MacBook+Air+M3+%E2%80%A2+%E2%89%88+%240.01" alt="Typing SVG" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-9333ea?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-2.6-9333ea?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Apple_M3-MPS-9333ea?style=for-the-badge&logo=apple&logoColor=white" />
  <img src="https://img.shields.io/badge/Hugging_Face-Datasets-9333ea?style=for-the-badge&logo=huggingface&logoColor=white" />
  <img src="https://img.shields.io/badge/Params-12.2M-9333ea?style=for-the-badge" />
  <img src="https://img.shields.io/badge/GPU_hours-1.49-9333ea?style=for-the-badge" />
</p>

<p align="center">
  <img src="assets/stats.svg" width="100%" alt="12.2M parameters, 1.49 GPU hours, about $0.01, val loss 1.80, 61M tokens" />
</p>

---

## Overview

A **GPT-style language model trained from scratch**, end to end, on a laptop. No pretrained
weights and no tokenizer library: a byte-level BPE tokenizer written by hand, a 6-layer
transformer written by hand, a training loop that pretrains it on **TinyStories**, and a
supervised fine-tune on **TinyChat** that turns the story writer into something you can talk to.

Everything ran on a **MacBook Air M3 (24 GB) GPU through PyTorch MPS** in 1.49 hours.

---

## Loss curves

<p align="center">
  <img src="assets/loss.svg" width="100%" alt="Animated train and validation loss for pretraining and chat fine-tuning" />
</p>

Train and validation loss stay together the whole way down (no overfitting): pretraining goes
**8.39 → 1.80** val loss, and the chat fine-tune goes **5.02 → 2.18** on assistant tokens.

---

## Features

| Feature | Details |
|---|---|
| **BPE tokenizer from scratch** | Byte-level, GPT-style regex pre-split, incremental pair counts, 4,096 vocab, special tokens `<\|user\|>` `<\|assistant\|>` `<\|endoftext\|>` |
| **GPT from scratch** | Token + position embeddings, 6 pre-norm blocks (causal self-attention + GELU MLP), weight tying, GPT-2 init |
| **Pretraining** | AdamW, warmup + cosine LR, gradient clipping, train/val loss every 250 steps to CSV |
| **Chat fine-tuning (SFT)** | Loss masked to assistant tokens only, so it learns to *answer* rather than continue the user |
| **Chat CLI** | Multi-turn chat with top-k sampling, stops on its own end-of-turn token |
| **Cost tracking** | Wall-clock GPU hours and an electricity estimate written to `out/run_stats.json` and the charts |
| **Ships weights** | 28 MB fp16 checkpoint in `model/` so you can chat without training |

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                         LLM from scratch                             │
│                                                                      │
│  TinyStories (200 MB) ──┐        TinyChat (40 MB)                    │
│                         ▼              │                             │
│              llm/tokenizer.py          │                             │
│        byte-level BPE · 4,096 tokens   │                             │
│                         │              │                             │
│                         ▼              ▼                             │
│              data/train.bin       data/chat_train.bin (+ loss mask)  │
│                   52.6M tokens         8.9M tokens                   │
│                         │              │                             │
│                         ▼              │                             │
│   llm/model.py  ┌──────────────────┐   │                             │
│                 │ embed 4096 × 384 │   │                             │
│                 │ 6 × [attn → MLP] │   │                             │
│                 │ 6 heads · ctx 256│   │                             │
│                 └────────┬─────────┘   │                             │
│                          ▼             ▼                             │
│              pretrain.py (70.6 min) ─▶ finetune.py (18.8 min)        │
│                                              │                       │
│                                              ▼                       │
│                                  chat.py  ·  plot.py → charts        │
└──────────────────────────────────────────────────────────────────────┘
```

---

## It chats

```
you: Hi! How are you today?
bot: I am feeling happy too, thank you for asking. What is your day going. I am having a great day. ...
you: What is your favorite food?
bot: I am enjoying fruit like chocolate, it is a great choice.
you: What should I do this weekend?
bot: Maybe you could bring some snacks for a sweet snack.
you: Do you like dogs?
bot: Yes, I enjoy dogs and play, sometimes they do not leave a nice sight.
```

It takes turns, stays on topic for a sentence and stops on its own. It has no real knowledge:
12M parameters of simple English is enough for grammar and the shape of a conversation, not facts.

The pretrained model on its own, prompted with *"Once upon a time"*:

> Once upon a time, there was a little girl named Lily. She loved to collect pretty things. One day,
> her mommy said, "Lily, we are going to the grocery now." ...

---

## Quick Start

### Option 1: chat with the shipped weights

```bash
git clone https://github.com/isamkhan1809/01-llm-from-scratch.git
cd 01-llm-from-scratch
pip install -r requirements.txt
python chat.py                 # uses model/chat_fp16.pt + data/tokenizer.json
```

### Option 2: train it yourself (MacBook M-series)

```bash
python prepare.py              # ~1 min: download, train the tokenizer, tokenize 66M tokens
python pretrain.py             # ~70 min on an M3 MacBook Air
python finetune.py             # ~19 min
python plot.py                 # loss.png
python assets/make_charts.py   # animated README charts
python chat.py
```

### Option 3: free Colab / Kaggle GPU

```bash
!git clone https://github.com/isamkhan1809/01-llm-from-scratch
%cd 01-llm-from-scratch
!pip install regex
!python prepare.py && python pretrain.py --device cuda --batch_size 64 --max_steps 6000 && python finetune.py --device cuda
```

(Not run on Colab for this README. I'd expect a T4 to land in the same range as the M3; that is a guess.)

---

## Project Structure

```
01-llm-from-scratch/
├── llm/
│   ├── tokenizer.py          # byte-level BPE, trained from scratch
│   ├── model.py              # the GPT
│   └── train_utils.py        # batching, LR schedule, eval, logging
├── prepare.py                # download datasets, train tokenizer, tokenize
├── pretrain.py               # pretraining on TinyStories
├── finetune.py               # chat SFT on TinyChat (assistant-only loss)
├── chat.py                   # talk to it
├── plot.py                   # static loss.png
├── assets/                   # animated SVG charts + generator
├── model/chat_fp16.pt        # fine-tuned weights (28 MB)
├── data/tokenizer.json       # trained tokenizer
└── out/                      # logs, loss CSVs, run_stats.json, chat samples
```

---

## Configuration

| Flag | Default | Description |
|---|---|---|
| `--n_layer` / `--n_head` / `--d_model` | `6` / `6` / `384` | model size |
| `--block_size` | `256` | context length in tokens |
| `--batch_size` | `32` | sequences per step (8,192 tokens) |
| `--max_steps` | `6000` pretrain · `1500` fine-tune | training length |
| `--lr` | `1e-3` pretrain · `3e-4` fine-tune | peak learning rate (cosine decay) |
| `--device` | `auto` | `mps`, `cuda` or `cpu` |

---

## Results

| | |
|---|---|
| Parameters | **12.2M** (6 layers, 6 heads, d_model 384, context 256, vocab 4,096) |
| Pretraining | 6,000 steps × 8,192 tokens = 49M tokens · **70.6 min** |
| Chat fine-tuning | 1,500 steps × 8,192 tokens = 12M tokens · **18.8 min** |
| **GPU hours** | **1.49 h** on an Apple M3 GPU (MPS) |
| **Cost** | **≈ $0.01** of electricity (guess: 22 W × 1.49 h × $0.25/kWh) · $0 on a free Colab T4 |
| Pretraining loss | train 8.39 → **1.75** · val 8.39 → **1.80** |
| Chat loss (assistant tokens) | train 5.0 → **2.10** · val 5.0 → **2.18** |

- GPU hours are wall-clock time of the training scripts (`out/run_stats.json`). About 10 minutes
  of pretraining overlapped with other GPU work on the same Mac, so a clean run is a bit faster.
- The cost is an estimate, not a meter reading: the 22 W and $0.25/kWh are guesses (edit them in `plot.py`).
- For scale, the guide quotes Karpathy's nanochat (about GPT-2 level) at ~2 h on a rented 8×H100
  node, about $48. This model is ~10× smaller than GPT-2 small and saw far less data.

**Data:** [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (CDLA-Sharing-1.0) ·
[TinyChat](https://huggingface.co/datasets/starhopp3r/TinyChat) (CC BY-NC 4.0, non-commercial).
Built following Karpathy's ["Let's build GPT"](https://karpathy.ai/zero-to-hero.html).

---

<p align="center">
  <b>Part of a series of three hard AI projects</b><br/>
  <a href="https://github.com/isamkhan1809/01-llm-from-scratch">01 · LLM from scratch</a> ·
  <a href="https://github.com/isamkhan1809/02-ai-code-reviewer">02 · AI code reviewer</a> ·
  <a href="https://github.com/isamkhan1809/03-voice-agent">03 · real-time voice agent</a>
</p>

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&height=120&section=footer&color=timeGradient&customColorList=6,8,12,14,20&animation=fadeIn" width="100%" />
</p>
