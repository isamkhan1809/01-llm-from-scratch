# 01 · Train an LLM from scratch

![loss curves](loss.png)

A 12.2M-parameter GPT, built from nothing but PyTorch: my own byte-level BPE tokenizer, my own
transformer, pretrained on TinyStories and then fine-tuned into a chat model on TinyChat.
Everything ran on a **MacBook Air M3 (24 GB) GPU through PyTorch MPS**.

## The numbers

| | |
|---|---|
| Parameters | **12.2M** (6 layers, 6 heads, d_model 384, context 256, vocab 4,096) |
| Pretraining | 6,000 steps × 8,192 tokens = 49M tokens of TinyStories · **70.6 min** |
| Chat fine-tuning | 1,500 steps × 8,192 tokens = 12M tokens of TinyChat · **18.8 min** |
| **GPU hours** | **1.49 h** on an Apple M3 GPU (MPS) |
| **Cost** | **≈ $0.01** of electricity (guess: 22 W × 1.49 h × $0.25/kWh). $0 on a free Colab T4 |
| Pretraining loss | train 8.39 → **1.75**, val 8.39 → **1.80** |
| Chat loss (assistant tokens) | train 5.0 → **2.10**, val 5.0 → **2.18** |

Notes on the numbers:
- GPU hours are wall-clock time of the training scripts on the laptop GPU (`out/run_stats.json`).
  About 10 minutes of the pretraining overlapped with other GPU work on the same Mac, so a clean
  run should be a little faster.
- The cost is an estimate, not a meter reading. The 22 W draw and the $0.25/kWh price are guesses;
  change them at the top of `plot.py` and the chart title updates.
- For scale: the guide quotes Karpathy's nanochat (about GPT-2 level) at ~2 h on a rented 8×H100
  node, about $48. This model is ~45× smaller than GPT-2 small and trained on ~100× less data.

## It chats

From `python chat.py --ask ...` (also in `out/chat_samples.txt`):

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
12M parameters trained on simple English is enough for grammar and conversation shape, not facts.

And the pretrained model alone, prompted with "Once upon a time":

> Once upon a time, there was a little girl named Lily. She loved to collect pretty things. One day,
> her mommy said, "Lily, we are going to the grocery now." ...

## How it works

```
prepare.py      download TinyStories (first 200 MB) + TinyChat (first 40 MB), train the BPE
                tokenizer on an 8 MB sample, tokenize everything into uint16 .bin files
llm/tokenizer.py   byte-level BPE from scratch: GPT-style regex pre-split, incremental pair counts,
                special tokens <|endoftext|> <|user|> <|assistant|>
llm/model.py    GPT: token + position embeddings, 6 pre-norm blocks (causal self-attention + GELU MLP),
                weight tying, GPT-2 init, top-k sampling
pretrain.py     AdamW, warmup + cosine LR, grad clipping, train/val loss every 250 steps -> CSV
finetune.py     supervised fine-tuning on <|user|> ... <|assistant|> ... turns; the loss is masked
                so the model only learns to write the assistant's replies
chat.py         multi-turn chat in the terminal
plot.py         loss.png with params, GPU hours and cost in the title
```

## Run it

```bash
pip install -r requirements.txt
python prepare.py        # ~1 min: downloads ~260 MB, trains the tokenizer, tokenizes 66M tokens
python pretrain.py       # ~70 min on an M3 MacBook Air
python finetune.py       # ~19 min
python plot.py           # loss.png
python chat.py           # talk to it
```

To skip training, `python chat.py` uses the committed fp16 weights in `model/chat_fp16.pt`
(28 MB) and the tokenizer in `data/tokenizer.json`.

**Free Colab / Kaggle GPU:** open a notebook with a T4, then

```bash
!git clone https://github.com/isamkhan1809/01-llm-from-scratch
%cd 01-llm-from-scratch
!pip install regex
!python prepare.py && python pretrain.py --device cuda --batch_size 64 --max_steps 6000 && python finetune.py --device cuda
```

(Not run on Colab for this README; I'd expect a T4 to be in the same range as the M3, and a
larger batch size uses it better. Treat that as a guess.)

## Data and licences

- [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories): CDLA-Sharing-1.0
- [TinyChat](https://huggingface.co/datasets/starhopp3r/TinyChat): CC BY-NC 4.0 (non-commercial use)

## What I learned / next steps

- The tokenizer matters more than expected: 4,096 merges trained on the target text get ~4 chars per
  token on these stories, so a 256-token context holds a whole short story.
- Masking the user turns during fine-tuning is what makes it *answer* rather than continue the user.
- Next: scale to ~50M params with a longer context, add RoPE and RMSNorm, and compare val loss at
  equal compute (a small scaling-law plot).

Built following Karpathy's ["Let's build GPT"](https://karpathy.ai/zero-to-hero.html) and the
khaliladib11 "3 hard AI projects" guide.

---

Part of a series of three hard AI projects: [01 · LLM from scratch](https://github.com/isamkhan1809/01-llm-from-scratch) · [02 · AI code reviewer](https://github.com/isamkhan1809/02-ai-code-reviewer) · [03 · real-time voice agent](https://github.com/isamkhan1809/03-voice-agent)
