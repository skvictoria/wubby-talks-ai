# IntenDiff: 4-minute WACV oral, narration script

One clip per slide, rendered from `intendiff_wacv.py` (`media/<Scene>.mp4`).
The clips add up to about 3:35; each ends on a still frame, so the rest of the 4 minutes is spent talking over those frames.
Target: about 570 words, roughly 4:00 at 140 words per minute. Lines marked *(cut)* can go if time runs short.

| # | Clip | Speaking time | Clip length |
|---|------|------|------|
| 1 | `IntenDiffTitle` | 0:00–0:10 | 9.5 s |
| 2 | `TwoUncertainties` | 0:10–1:00 | 44.4 s |
| 3 | `SubIntentionHierarchy` | 1:00–1:20 | 35.0 s |
| 4 | `IntentionDiffusion` | 1:20–1:45 | 32.5 s |
| 5 | `VLMAlignmentLinked` | 1:45–2:05 | 25.2 s |
| 6 | `IntentionSpaceLinked` | 2:05–2:38 | 36.5 s |
| 7 | `ActionDiffusionLinked` | 2:38–3:03 | 29.1 s |
| 8 | `SampleComparison` | 3:03–3:15 | 12.0 s |
| 9 | `MainResults` | 3:15–3:35 | 11.7 s |
| 10 | `AblationLadder` | 3:35–3:52 | 8.5 s |
| 11 | `IntenDiffRecap` | 3:52–4:00 | 11.0 s |

---

**1 · Title**
Hi, I'm Seulgi Kim from Georgia Tech. I'll present IntenDiff: Intention Diffusion for Action Anticipation.

**2 · Two uncertainties**
Action anticipation means watching part of a video and predicting what comes next.
The model faces two kinds of uncertainty.
Observation-level: what am I seeing? Is this a coffee packet, or a snack bag?
Intention-level: why is the person doing this? Even if we see the same frame clearly, is the goal coffee, dishes, or pancakes?
One is uncertainty in the frames; the other is beyond them.
Here, the person is clearly making coffee, so every action should be about coffee.
But look at the action sequences GTD, a stochastic model, samples across the video. The first is fine. The second adds flour and loads the dishwasher; the third mixes pancake ingredients.
These have no place in this video. GTD predicts them because it samples actions without the intention.

**3 · Sub-intentions**
So, why don't we model the intention?
From the frames, we can infer the global intention G: making coffee. But an intention is not static. Under G, each moment has its own sub-intention: preparing to make coffee, using the coffee maker, getting ready to pour. These sub-intentions, I-zero to I-T, continue into the future, and the actions are predicted from them, so they stay with making coffee.
This splits the problem into two diffusion stages: Intention Diffusion samples the sub-intentions, and Action Diffusion predicts actions conditioned on them. *(cut)* The sub-intentions are sampled; we never annotate them.

**4 · Intention Diffusion**
First, the right-hand factor: Intention Diffusion, the step from G to the sub-intentions.
G is the CLIP text embedding of "making coffee". We have no sub-intention labels, so the forward process starts from G itself and adds Gaussian noise.
In the reverse chain, G is injected at every step through self-conditioning and causal attention. Each run gives a different sub-intention trajectory, so we draw S of them. A cosine loss keeps every sub-intention close to G.

**5 · VLM alignment**
To give these embeddings meaning, we fine-tune a vision-language model with DoRA, jointly with the diffusion model. At each time step, the VLM produces a language anchor, mu-ell.
A contrastive loss pulls each sub-intention toward the anchor at the same time step and pushes it away from anchors at other time steps. *(cut)* Decoding through the VLM head gives phrases like "possibly preparing to make coffee," but we use them only for visualization.

**6 · Geometry**
Here is the geometric view. Around the anchor lies an intention-consistent space, S-G. Each sample's residual from the anchor splits in two. The tangential part is consistent variation. The normal part is drift away from the intention.
We define intention-level uncertainty as the spread along the tangent space. Each conditioning token interpolates between the anchor and a sample using a learnable gamma, so the uncertainty becomes one-minus-gamma squared times U. The normal component is what we treat as drift.

**7 · Action Diffusion**
In Action Diffusion, an MLP aggregates the S tokens at each time step, and the result enters the denoiser through causal attention. Time steps where the sub-intentions drift off S-G get lower attention weight. On DARai, attention weight and drift correlate at up to minus 0.70.
The denoiser then recovers the future actions from noise. Both stages are trained jointly.

**8 · Samples**
So our samples still vary, but they all stay within "making coffee."

**9 · Results**
Averaged over every observation and prediction setting, IntenDiff beats the best prior stochastic method on all six benchmarks. The largest gain is on UTKinect, and the smallest is on Breakfast.

**10 · Ablation**
Every component helps: the global intention, sub-intention diffusion, and VLM alignment. Our label-free sub-intentions even beat training with human-annotated ones.

**11 · Recap**
In short: to anticipate actions, model the intention, not just the observation. Thank you.

---

## Q&A notes (numbers from the paper)

- **Breakfast:** the 0.8-point average gain hides two losses. At α=0.2, MixANT beats us at β=0.1 (29.60 vs 27.40) and β=0.2 (26.30 vs 25.38). We win every α=0.3 setting.
- **NTU RGB+D:** the deterministic R3D beats us at β=0.1 (21.98 vs 19.08 at α=0.2; 23.17 vs 18.00 at α=0.3). The bar chart compares stochastic methods only.
- **Where G comes from:** at test time, G can be inferred instead of using the ground truth. On Breakfast at α=0.2, β=0.1: inferred 26.44 vs GT 27.40. Atomic-action datasets use the fixed prompt "a person is going to perform an activity."
- **Why 3B beats 7B on DARai-coarse:** likely overfitting under coarse supervision (Table 4c).
- **Fine-tuning the VLM projector** hurts (31.52 vs 33.41), likely because training becomes unstable.
- **Correlations:** γ vs U^m is about 0.87–0.88 (Table 1). Attention vs drift ranges from −0.24 to −0.70 (Table 2).
- **Evaluation:** 25 samples; mean MoC and Top-1 MoC.
