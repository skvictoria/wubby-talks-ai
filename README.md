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

### What is CLS token? (CLS lineage) — `videos/cls_lineage/cls_lineage.py`

▶️ YouTube: https://youtu.be/i0TK7uJrDwY

BERT → ViT → CLIP → LLaVA → SigLIP: how to squash N tokens into one vector, and when not to.
On-screen text is kept to titles and labels; the narration explains.
Narration (Korean, timed to the joined video): `videos/cls_lineage/SCRIPT.md`. Scene plan: `videos/cls_lineage/PLAN.md`.

| Scene | What it shows |
| --- | --- |
| `LineageTitle` | "What is CLS token?" + timeline BERT → ViT → CLIP → LLaVA → SigLIP, with where each keeps its summary |
| `WhyOneVector` | "I love AI" → H (3, 4); a (1, d) slot for classify / search while N varies 3 → 7 → 512; mean pooling worked out; × 1/3 on every row → a CLS token appears |
| `BertCLS` | `[CLS]` put in front; attention → C → W → positive; NSP: `[CLS] A [SEP] B [SEP]`, IsNext ✓; random B → wrong ✗, the error flows back through C to both sentences → ✓ |
| `ViTCLS` | same layout as `BertCLS` with the VLM cat cut into 9 patch tokens; C → W → cat |
| `CLIPContrastive` | image vector from the first token (CLS), text vector from the last (EOS); no mask vs causal mask; 3 images × 3 captions similarity matrix computed live as the vectors align |
| `LLaVADropsCLS` | "What is to the LEFT of the cat?": one CLS vector → "...somewhere?"; LLaVA drops CLS, passes all 9 patch tokens in order → "A tree." |
| `SigLIPAttnPool` | no CLS: a learned query q outside the sequence pools every output once (MAP head); CLS vs attention pooling side by side |
| `LineageRecap` | the opening timeline returns and its glyphs regroup into a tree of five answers: [CLS] / last token / mean / attention pooling / no summary |

`WubbyRewind` (wubby fast-forwards the VLM short and asks "CLS?") is kept in the file but not used in the video.

```bash
.venv/bin/manimgl videos/cls_lineage/cls_lineage.py LineageTitle WhyOneVector BertCLS ViTCLS \
    CLIPContrastive LLaVADropsCLS SigLIPAttnPool LineageRecap -w --hd
videos/cls_lineage/concat.sh   # → media/CLSLineage.mp4 (~2:07)
# only for WubbyRewind:
.venv/bin/python videos/cls_lineage/make_wubby.py    # wubby cut out of the channel banner → assets/wubby*.png
.venv/bin/python videos/cls_lineage/make_rewind.py   # frames of media/VLMShort.mp4 up to 22 s → assets/rewind/
```

### How do images get into an LLM? (vision bridge) — `videos/vision_bridge/vision_bridge.py`

▶️ YouTube: https://youtu.be/wDtWPz5lrgY

Flamingo → BLIP-2 → LLaVA → LLaVA-NeXT → Qwen2-VL, compared on two axes: *where* the image goes
(inside the LLM layers vs. the input) and *how many* image tokens (64 → 32 → 576 → 2,880 → depends on the image).
On-screen text is kept to titles and labels; the narration explains.
Narration (Korean, timed to the joined video): `videos/vision_bridge/SCRIPT.md`. Scene plan: `videos/vision_bridge/PLAN.md`.

| Scene | What it shows |
| --- | --- |
| `BridgeTitle` | "How do images get into an LLM?" + timeline of the five models with a glyph for each |
| `TheGap` | patch tokens (dim 5) vs text tokens (dim 6): a vision vector bounces off the LLM; two arrows ask *inside the layers* or *in front of the input*, and the count "9" asks *how many* |
| `FlamingoXAttn` | frozen LLM tower; Perceiver Resampler latents read the patches (64); gated xattn layers slide in between; text climbs with the gate closed, then open |
| `BLIP2QFormer` | frozen image encoder and LLM; Q-Former queries compress the patches (32) → linear → in front of the text; the dropped patches fade (256 → 32) |
| `LLaVAProject` | every patch token → MLP → in front of the text (576, LLaVA-1.5 numbers); rows compared: Flamingo 0 / BLIP-2 32 / LLaVA 576 |
| `AnyResTiles` | a big picture → 2×2 tiles + one shrunk view → the same encoder → tokens counted up to 2,880 |
| `NativeResolution` | wide and tall pictures keep their own shape; (row, col) positions; 2×2 neighbours merge into one token; the two rows have different lengths |
| `BridgeRecap` | the timeline returns and the models land on a map: inside layers / input × image tokens (log scale), Qwen2-VL as a variable span |

```bash
.venv/bin/manimgl videos/vision_bridge/vision_bridge.py BridgeTitle TheGap FlamingoXAttn BLIP2QFormer \
    LLaVAProject AnyResTiles NativeResolution BridgeRecap -w --hd
videos/vision_bridge/concat.sh   # → media/VisionBridge.mp4 (~2:15)
```

### How does a token know its position? (position-encoding lineage) — `videos/pos_lineage/pos_lineage.py`

▶️ YouTube: https://youtu.be/tkGI1qUh2HI

Transformer → BERT / ViT → T5 → RoPE → Qwen2-VL → Qwen3-VL, compared on two axes: *what* is given
(absolute position vs. relative distance) and *where* it goes (added to the input vs. inside attention).
One picture runs through the video: each (sin, cos) pair is a clock hand, fast to slow; RoPE turns q and k by those clocks,
M-RoPE splits them into t / h / w, and Qwen3-VL interleaves them.
On-screen text is kept to titles and labels; the narration explains.
Narration (Korean, timed to the joined video): `videos/pos_lineage/SCRIPT.md`. Scene plan: `videos/pos_lineage/PLAN.md`.

| Scene | What it shows |
| --- | --- |
| `PosTitle` | "How does a token know its position?" + timeline of the six steps with a glyph for each |
| `OrderBlind` | "I love AI" and "AI love I" through one attention layer (computed with numpy): the outputs are the same vectors, only shuffled; a position tag 0, 1, 2 and two places it could go |
| `Sinusoidal` | four sine waves, fast to slow; PE(pos) read off them; each (sin, cos) pair as a clock hand turning with the position; embedding + PE at the input |
| `LearnedPos` | BERT's learned table (rows 0–511), position 512 has no row; ViT flattens 3×3 patches to 0–8, yet the learned rows' similarity shows the grid (toy version of ViT Fig. 7) |
| `RelativeBias` | T5: no PE on the input; a bias per distance j − i added to q·k before softmax (diagonal stripes); shift to positions 100–104 and nothing changes; far distances share a bucket |
| `RotaryRoPE` | q at m and k at n turned by mθ and nθ; q·k computed live stays the same when both move, changes when only k moves; two clocks (fast / slow); applied to q and k in every layer, not v |
| `MRoPE` | flattened, the patch above the centre is 3 away but the left one 1; three clocks t / h / w; image tokens get (0, row, col), text tokens (n, n, n) = plain RoPE |
| `InterleavedMRoPE` | 12 clocks fast → slow; Qwen2-VL hands them out in blocks (w gets only slow clocks, a step in w barely moves); Qwen3-VL interleaves t h w so every axis has fast and slow clocks |
| `PosRecap` | the timeline returns and the methods land on a map: added to input / inside attention × absolute / relative, RoPE with an arrow from absolute up to relative |

```bash
.venv/bin/manimgl videos/pos_lineage/pos_lineage.py PosTitle OrderBlind Sinusoidal LearnedPos \
    RelativeBias RotaryRoPE MRoPE InterleavedMRoPE PosRecap -w --hd
videos/pos_lineage/concat.sh   # → media/PosLineage.mp4 (~2:34)
```

### How do we use fewer image tokens? (token-reduction lineage) — `videos/token_reduction/token_reduction.py`

▶️ YouTube: https://youtu.be/Smp0AuDrkvY

BLIP-2 → Qwen2-VL · InternVL → ToMe → FastV → VisionZip, compared on two axes: *where* tokens are cut
(vision encoder / bridge / inside the LLM) and *how* (merge similar tokens vs. drop unimportant ones).
One toy runs through the video: the 12×12 cat cut into 4×4 = 16 patch tokens; on-screen counts use the papers' real numbers.
On-screen text is kept to titles and labels; the narration explains.
Narration (Korean, timed to the joined video): `videos/token_reduction/SCRIPT.md`. Scene plan and checked facts: `videos/token_reduction/PLAN.md`.

| Scene | What it shows |
| --- | --- |
| `ReduceTitle` | "How do we use fewer image tokens?" + timeline of the five steps with a glyph for each |
| `TokenCost` | cat → 576 image tokens vs. a question → ~10 text tokens (LLaVA-1.5); AnyRes tiles → 2,880 (LLaVA-NeXT); 5× the tokens → ~25× the attention; three places to cut: encoder, bridge, LLM |
| `FixedQueries` | BLIP-2: 32 learned queries read all 256 patches; a picture with 4× the patches still gives 32 |
| `MergeNeighbors` | Qwen2-VL: 2×2 neighbours concatenated → MLP → one token (16 → 4); InternVL's pixel shuffle (4×4×C → 2×2×4C) is the same thing |
| `TokenMerging` | ToMe: per encoder layer, split into A / B, merge the r most similar pairs (computed on the patch pixels), 16 → 12 → 8 → 4; the background collapses into one token, no training |
| `FastVPrune` | FastV: attention each image token receives, layer 1 → 2 → almost none from layer 3; after layer 2 the half with the least attention is dropped, layers 3–6 get shorter (−50%) |
| `VisionZip` | VisionZip: CLS attention picks 3 dominant tokens; the other 13 merge into one contextual token (16 → 4) |
| `ReduceRecap` | the timeline returns and the methods land on a map: encoder / bridge / LLM × drop / merge, bridge · merge highlighted |

```bash
.venv/bin/manimgl videos/token_reduction/token_reduction.py ReduceTitle TokenCost FixedQueries MergeNeighbors \
    TokenMerging FastVPrune VisionZip ReduceRecap -w --hd
videos/token_reduction/concat.sh   # → media/TokenReduction.mp4 (~1:59)
```

### How does RL work for an LLM? (RL series, part 1) — `videos/rl_intro/rl_intro.py`

▶️ YouTube: https://youtu.be/MxwDH58xUM8

First video of a per-topic RL series that builds toward RL post-training papers (RLVR, GRPO and what to do when a group gives no signal);
roadmap in `BRAINSTORM.md`. General RL is covered in one quick scene; the rest maps every RL word onto an LLM, token by token:
state = text so far, action = next token, policy = π_θ, episode = rollout, reward = 1 / 0 from a checker at the end.
One problem runs through the video: "3 + 4 × 2 = ?" (right answer 11, the left-to-right slip gives 14); probabilities are toy numbers.
On-screen text is kept to titles and labels; the narration explains.
Narration (Korean, timed to the joined video): `videos/rl_intro/SCRIPT.md`. Scene plan and checked facts: `videos/rl_intro/PLAN.md`.

| Scene | What it shows |
| --- | --- |
| `RLTitle` | "How does RL work for an LLM?"; problem → LLM → 11 ✓ 1 / 14 ✗ 0, the reward flows back into the LLM |
| `RLInOneLoop` | general RL on a 4×4 grid: agent, environment, state, action, reward tape, policy arrows, a sampled episode to the star; the rewarded path's arrows get thicker |
| `LLMAsAgent` | state = prompt + text so far; the LLM (weights θ) gives probabilities over ~150,000 tokens (Qwen2.5: 151,643); top 5 = π_θ(· \| state); changing θ changes the bars; the sampled token is appended (action) |
| `TextEnvironment` | while writing, the environment only appends the token and gives 0; no surprises (unlike a slippery grid); at `<eos>` a checker gives the one real reward, 1 |
| `AnswerProbability` | π_θ(answer) = product of the 12 token probabilities (0.044); log turns it into a sum (−3.13); raising one token raises the answer |
| `Rollouts` | four answers sampled for the same problem (different lengths); the checker reads only `\boxed{}` → 1, 0, 1, 0; per token the reward is 0 … 0, 1; 4 rollouts |
| `RaiseTheGood` | scores minus their mean 0.5 → ±0.5, tokens up / down; two answers share "3 +" and split at "8" vs "4"; θ updates the fork 0.35 / 0.45 → 0.60 / 0.20; resampling gives 11 more often |
| `SFTvsRL` | SFT: given answer, every token × 1; RL: own answers × reward; both "raise log π_θ(tokens)"; the chain θ → probabilities → die → answer → checker → 1 is cut twice, so loss = − reward × log π_θ(answer) |
| `TrainingLoop` | sample (4 answers per problem) → score (5 / 12) → update θ → the updated model samples the next batch (8 / 12) |
| `RLRecap` | table RL → LLM; two open questions: how much to raise? and all four wrong → what to raise? |

```bash
.venv/bin/manimgl videos/rl_intro/rl_intro.py RLTitle RLInOneLoop LLMAsAgent TextEnvironment \
    AnswerProbability Rollouts RaiseTheGood SFTvsRL TrainingLoop RLRecap -w --hd
videos/rl_intro/concat.sh   # → media/RLIntro.mp4 (~2:35)
```

### Return, value, advantage (RL series, part 2) — `videos/rl_value/rl_value.py`

▶️ YouTube: https://youtu.be/konsyL9KZdY

Second video of the per-topic RL series: how much did each token of an answer contribute? Every idea is shown inside an LLM:
the return is the final score for every token, the value is "the chance of getting it right if you keep writing from here",
Q(s, a) = V(s + a) because the environment only appends, and the advantage is V(after) − V(before), large only at the fork token.
Then where V comes from in practice: Monte Carlo rollouts, a value model (critic, PPO), or the group mean (GRPO).
The video stands alone (no references to part 1); the toy is the same: "3 + 4 × 2 = ?" (right 11, the left-to-right slip 14), toy values.
On-screen text is kept to titles and labels; the narration explains.
Narration (Korean, timed to the joined video): `videos/rl_value/SCRIPT.md`. Scene plan and checked facts: `videos/rl_value/PLAN.md`.

| Scene | What it shows |
| --- | --- |
| `ValueTitle` | "Return, value, advantage"; the setting: the LLM writes "3 + 8 = \boxed{11}" token by token (state, action), the checker gives 1; an equal ↑ under every token, then a "?" over each |
| `ReturnInLLM` | rewards 0, …, 0, 1; from each token a brace to the end sums to G = 1 (all 0 for the wrong answer); the shared "3 +" gets 1 and 0, the deciding "8" the same 1 as "=" |
| `ValueOfPrefix` | from the state "3 +" keep writing 20 times, 8 end in \boxed{11} → V = 0.4; the same way: prompt only 0.5, "3 + 8" 0.95 |
| `ValueCurve` | V traced token by token: right answer 0.5 → 0.4 → 0.4 → 0.95 → 0.95 → 1, wrong answer drops to 0.05 at "4"; a dashed line at the fork |
| `QIsNextV` | from "3 +": candidates "8" / "4" / "…" with π 0.35 / 0.45 / 0.20 are appended; the new states' values are the Q's (0.95 / 0.05 / 0.20); Q(s, a) = V(s + a); the π-weighted average gives back V = 0.4 |
| `AdvantagePerToken` | A = Q − V = V(after) − V(before); bars per token: "8" +0.55, "4" −0.35, "3" −0.10, the rest ≈ 0; next to the returns (all 1 / all 0) |
| `ThreeWaysToV` | three panels: Monte Carlo (6 × 20 = 120 rollouts, costly) / value model (a critic gives every V in one pass, an extra model) / group mean (scores 1, 0, 1, 0 → V(prompt) = 0.5, one V per problem) |
| `GroupMeanVsCritic` | four answers, minus the mean 0.5 → ±0.5; on the right answer the group mean gives every token +0.5, a value model only "8" a big bar; A = G − mean vs. A = V(after) − V(before) |
| `ValueRecap` | table RL → LLM for return / value / Q / advantage; two questions: A → gradient? and all wrong → mean 0 → A = 0 |

```bash
.venv/bin/manimgl videos/rl_value/rl_value.py ValueTitle ReturnInLLM ValueOfPrefix ValueCurve \
    QIsNextV AdvantagePerToken ThreeWaysToV GroupMeanVsCritic ValueRecap -w --hd
videos/rl_value/concat.sh   # → media/RLValue.mp4 (~2:22)
```
