# IntenDiff: 4-minute WACV oral, narration script

One clip per slide, rendered from `intendiff_wacv.py` (`media/<Scene>.mp4`).
The clips add up to about 3:07; each ends on a still frame, so the rest of the 4 minutes is spent talking over those frames.
Target: about 560 words, roughly 4:00 at 140 words per minute. Lines marked *(cut)* can go if time runs short.

| # | Clip | Speaking time | Clip length |
|---|------|------|------|
| 1 | `IntenDiffTitle` | 0:00–0:10 | 9.5 s |
| 2 | `TwoUncertainties` | 0:10–0:45 | 18.3 s |
| 3 | `SubIntentionHierarchy` | 0:45–1:10 | 21.7 s |
| 4 | `IntentionDiffusion` | 1:10–1:38 | 22.5 s |
| 5 | `VLMAlignment` | 1:38–2:03 | 24.3 s |
| 6 | `IntentionSpace` | 2:03–2:38 | 26.0 s |
| 7 | `ActionDiffusion` | 2:38–3:03 | 21.7 s |
| 8 | `SampleComparison` | 3:03–3:15 | 12.0 s |
| 9 | `MainResults` | 3:15–3:35 | 11.7 s |
| 10 | `AblationLadder` | 3:35–3:52 | 8.5 s |
| 11 | `IntenDiffRecap` | 3:52–4:00 | 11.0 s |

---

**1 · Title**
Hi, I'm Seulgi Kim from Georgia Tech. I'll present IntenDiff: Intention Diffusion for Action Anticipation.

**2 · Two uncertainties**
Action anticipation means predicting future actions from a partially observed video. Here, someone picks up a cup and opens a coffee packet. What happens next?
There are two kinds of uncertainty. The first is observation-level: the frames are partial and noisy. The second is intention-level: the same frames can point to different intentions.
Stochastic diffusion models like GTD sample many futures, but they model only the first kind. So their samples drift to "cleaning dishes" or "making a pancake." *(cut)* Intention-based methods take the other route: they predict one static global intention and treat it as certain.

**3 · Sub-intentions**
Our key observation is that intentions change over time. "Making coffee" unfolds into sub-intentions: preparing to make coffee, using the coffee maker, getting ready to pour.
So we place a sequence of sub-intentions, I-zero to I-T, between the global intention G and the future actions. This splits the problem into two diffusion stages. Intention Diffusion samples the sub-intentions. Action Diffusion predicts actions conditioned on them. The sub-intentions are sampled; we never annotate them.

**4 · Intention Diffusion**
The global intention G is a CLIP text embedding. We have no sub-intention labels, so the forward process starts from G itself and adds Gaussian noise.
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
