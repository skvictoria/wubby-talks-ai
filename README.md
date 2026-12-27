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

▶️ YouTube: https://youtu.be/5n5uHjw5Qj0

A toy LLaVA-style VLM (12×12 image, patch 4, vision dim 5, language dim 6, vocab 32):

| Scene | What it shows |
| --- | --- |
| `TitleCard` | image + prompt → VLM → caption |
| `ImageToPatches` | 12×12 image → 3×3 patches → (9, 16) matrix |
| `VisionEncoder` | CLS token + patches → CLIP ViT → (10, 5); what CLS is; LLaVA drops it → (9, 5) → MLP connector → (9, 6) |
| `TextEmbedding` | "Describe this Image" → token ids → embedding lookup → (3, 6) |
| `ContextWindow` | concat into X (12, 6); each context item (prompt, tools, image, PDF…) is vision or text rows of X |
| `DecoderAndHead` | 32 decoder blocks; inside one: masked self-attention (3 example rows) → H · Eᵀ = logits (12, 32) → softmax → "a" |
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

Narration for the full-length cut (~3:25): `videos/vlm/LONG_SCRIPT.md`.

To use your own picture for the pixel grid, save it as `videos/vlm/assets/image.png` (default: a 12×12 pixel-art cat).

**Short cut (~1:45, Korean narration):** every scene has a `...Short` variant (fewer details, shorter pauses).
Narration script and timings: `videos/vlm/SHORT_SCRIPT.md`.

```bash
for s in TitleCard ImageToPatches VisionEncoder TextEmbedding ContextWindow \
         DecoderAndHead AutoregressiveGeneration FullPipeline; do
  .venv/bin/manimgl videos/vlm/vlm_overview.py ${s}Short -w --hd
done
videos/vlm/concat_short.sh   # → media/VLMShort.mp4
```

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

### IntenDiff (WACV 2027 oral, 4 min) — `videos/intendiff/intendiff_wacv.py`

Clips for the talk on *Intent Makes the Difference: Intention Diffusion for Action Anticipation*.
Narration and timings are in `videos/intendiff/TALK_SCRIPT.md`; frames in `videos/intendiff/assets/` are cropped from Fig. 1 of the paper.

| Scene | What it shows |
| --- | --- |
| `IntenDiffTitle` | title, authors |
| `TwoUncertainties` | partial video → future; prior stochastic samples drift to other intentions |
| `SubIntentionHierarchy` | G → sub-intentions I₀…I_T → actions, Eq. (1) |
| `IntentionDiffusion` | G → noise → reverse chain with CATT(I, G) → S trajectories, L_global |
| `VLMAlignment` | VLM anchors μ_ℓ, time-wise contrastive alignment, L_vlm, L_intent |
| `IntentionSpace` | S_G, residuals, tangent vs normal, γ-anchored tokens, Eq. (2)(6)(7)(9) |
| `ActionDiffusion` | tokens → MLP → m̄_ℓ → causal attention → denoise the future, L_act |
| `SampleComparison` | GTD samples drift vs IntenDiff samples stay "making coffee" |
| `MainResults` | mean MoC over all (α, β), six benchmarks |
| `AblationLadder` | component ablation + label-free vs human labels |
| `IntenDiffRecap` | whole pipeline |

```bash
.venv/bin/manimgl videos/intendiff/intendiff_wacv.py -a -w --hd
```

### One token to summarize them all (CLS lineage) — `videos/cls_lineage/cls_lineage.py`

BERT → ViT → CLIP → LLaVA → SigLIP: how to squash N tokens into one vector, and when not to.
Scene plan and Korean narration notes: `videos/cls_lineage/PLAN.md`.

| Scene | What it shows |
| --- | --- |
| `WubbyRewind` | 7 s intro: wubby watches the VLM short (sped up for us), pauses on the CLS token and wonders "CLS?" |
| `LineageTitle` | the CLS bar lifts off the paused video into the title; timeline BERT → ViT → CLIP → LLaVA → SigLIP with where each keeps its summary; "N tokens → 1 vector: how? …and when shouldn't we?" |
| `WhyOneVector` | "I love AI" → H (3, 4); tasks want one (1, d) vector while N varies; mean pooling worked out; every token weighs 1/N → "what if the model learned its own summary?" → CLS |
| `BertCLS` | `[CLS]` put in front; attention → C → classifier; NSP: `[CLS] A [SEP] B [SEP]`, IsNext / NotNext from C only, the error flows back through C to both sentences; twist: RoBERTa drops NSP, Sentence-BERT uses the mean |
| `ViTCLS` | same layout as `BertCLS` with the VLM cat cut into 9 patch tokens; C → classification head → cat; ViT appendix: mean of the patch outputs (GAP) is about as accurate → CLS is a convention |
| `CLIPContrastive` | image vector = first token (CLS), text vector = last token (EOS); no mask vs causal mask matrices explain why; 3 images × 3 captions similarity matrix computed live from a toy 2-D space as the vectors align |
| `LLaVADropsCLS` | "What is to the LEFT of the cat?": one CLS vector knows what, not where; LLaVA drops CLS and passes all 9 patch tokens in order → "A tree."; real size 336/14 = 24, 24×24 = 576 tokens; when to summarize vs keep every token |
| `SigLIPAttnPool` | no CLS: a learned query outside the sequence attends to every output once (MAP head), weights and v = Σ αᵢ hᵢ; CLS vs attention pooling side by side; the name: sigmoid loss vs CLIP's softmax |
| `LineageRecap` | family tree: N tokens → 1 vector? → [CLS] / last token / mean / attention pooling / no summary; "It became a choice."; wubby returns: "Got it!" |

```bash
.venv/bin/python videos/cls_lineage/make_wubby.py    # wubby cut out of the channel banner → assets/wubby*.png
.venv/bin/python videos/cls_lineage/make_rewind.py   # frames of media/VLMShort.mp4 up to 22 s → assets/rewind/
.venv/bin/manimgl videos/cls_lineage/cls_lineage.py WubbyRewind LineageTitle WhyOneVector BertCLS ViTCLS CLIPContrastive LLaVADropsCLS SigLIPAttnPool LineageRecap -w --hd
```
