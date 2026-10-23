# wubby-talks-ai
Youtube: https://www.youtube.com/@wubbytalksAI

Animations for the channel, made with [3b1b's manim](https://github.com/3b1b/manim) (`manimgl`).

## Setup (macOS)

```bash
brew install ffmpeg python@3.11 dvisvgm   # plus a TeX install (MacTeX / BasicTeX) for Tex()
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

`custom_config.yml` (picked up when you run from the repo root) sets a black background,
writes output to `media/`, and uses the `basic` TeX template so BasicTeX works without `dsfont`.

## Videos

### How do vision-language models generally work? — `videos/vlm/vlm_overview.py`

A toy LLaVA-style VLM (12×12 image, patch 4, vision dim 5, language dim 6, vocab 32):

| Scene | What it shows |
| --- | --- |
| `TitleCard` | image + prompt → VLM → caption |
| `ImageToPatches` | 12×12 image → 3×3 patches → (9, 16) matrix |
| `VisionEncoder` | CLIP ViT → (10, 5) with CLS → MLP connector → (10, 6) |
| `TextEmbedding` | "Describe this Image" → token ids → embedding lookup → (3, 6) |
| `ContextWindow` | concat into X (13, 6); everything in context = more rows |
| `DecoderAndHead` | decoder blocks → H · Eᵀ = logits (13, 32) → softmax → "a" |
| `AutoregressiveGeneration` | append the word, repeat until `<eos>` |
| `FullPipeline` | zoomed-out recap |

```bash
# interactive preview window
.venv/bin/manimgl videos/vlm/vlm_overview.py ImageToPatches
# low-quality mp4 / last frame png
.venv/bin/manimgl videos/vlm/vlm_overview.py ImageToPatches -w -l
.venv/bin/manimgl videos/vlm/vlm_overview.py ImageToPatches -s -w
# every scene in 1080p
.venv/bin/manimgl videos/vlm/vlm_overview.py -a -w --hd
```

To use your own picture for the pixel grid, save it as `videos/vlm/assets/painting.png`.

### Transformer: the basic principles — `videos/transformer/transformer_basics.py`

Follows pages 2–14 of the study notes in `images/`. All example numbers are computed with numpy
(the X → Q, K, V → attention example is one continuous calculation for the tokens "I love AI").

| Scene | What it shows |
| --- | --- |
| `TransformerTitle` | title + roadmap |
| `WhyTransformer` | RNN step-by-step vs. all-to-all attention in parallel |
| `TokensAndEmbeddings` | text → tokens → ids → embedding lookup |
| `PositionalEncoding` | order-blindness, sin/cos curves → PE table, embedding + PE |
| `QueriesKeysValues` | Q = XW_Q, K = XW_K, V = XW_V with one entry worked out |
| `ScaledDotProductAttention` | QKᵀ → ÷√d_k → softmax → × V |
| `AttentionAsLines` | weights as connections, output as weighted sum of values |
| `MultiHeadAttention` | h heads → concat → W^O, BERT-base 768 = 12 × 64 |
| `CausalMask` | −∞ mask → lower-triangular attention |
| `TransformerLayer` | MHA → Add & Norm → FFN (768 → 3072 → 768) → Add & Norm, × N |
| `EncoderVsDecoder` | cross-attention; encoder-only / decoder-only / encoder–decoder |
| `TrainingObjective` | shifted targets, −log p, cross-entropy loss |
| `InferenceDecoding` | softmax, greedy / top-k / top-p, append & repeat |
| `KVCache` | recompute (21) vs. cached (6) K, V computations |

```bash
.venv/bin/manimgl videos/transformer/transformer_basics.py -a -w --hd
```
