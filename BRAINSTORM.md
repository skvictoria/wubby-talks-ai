# 영상 아이디어 브레인스토밍

## 모델끼리 비교: "같은 일을 서로 다르게 푸는 법"
계기: VLM 영상의 CLS 토큰 장면. CLIP이 왜 CLS를 쓰고 LLaVA는 왜 버리는지 설명하다가 나온 아이디어 (2026-12-23).

### A. "요약 토큰 하나" 계보: BERT → ViT → CLIP → LLaVA
→ 다음 영상으로 결정 (2026-12-25). 장면 구성: `videos/cls_lineage/PLAN.md`
- BERT: 문장 분류용으로 `[CLS]`를 처음 씀 (텍스트 전용 인코더, VLM은 아님)
- ViT: CLS를 이미지에 그대로 가져옴 (논문에서는 평균 pooling도 비슷한 성능이라고 함)
- CLIP: CLS 출력 = 이미지 벡터 → 캡션 벡터와 contrastive 학습. 텍스트 쪽은 CLS 대신 문장 끝(EOT) 토큰을 씀
- LLaVA: CLS를 버리고 패치 토큰을 전부 LLM에 넘김 (세부 정보가 필요해서)
- SigLIP: CLS 대신 attention pooling
- 핵심 질문: "토큰 여러 개를 벡터 하나로 어떻게 줄일까?" 그리고 "언제 줄이면 안 될까?"
- 기존 씬 재사용: `VisionEncoder`의 CLS attention 장면, transformer 영상의 attention 장면

### B. VLM 아키텍처 비교: 이미지를 LLM에 어떻게 넣을까?
→ 다음 영상으로 결정 (2026-12-27). 계보: Flamingo → BLIP-2 → LLaVA → LLaVA-NeXT → Qwen2-VL. 장면 구성: `videos/vision_bridge/PLAN.md`
- CLIP: 인코더 두 개, 생성은 못 함 (검색, 분류용)
- LLaVA: 패치 토큰 → MLP 커넥터 → LLM 입력 앞에 붙임 (지금 영상)
- BLIP-2: Q-Former가 learnable query 32개로 이미지 정보를 압축해서 넘김
- Flamingo: LLM 층 사이에 cross-attention을 끼워 넣음 (입력에 붙이지 않음)
- 비교 축: 이미지 토큰 수, 어디에 넣는지(입력 vs 층 사이), 무엇을 학습하고 무엇을 고정하는지
- 기존 씬 재사용: `ContextWindow`(입력에 붙이기), transformer 영상의 `EncoderVsDecoder`(cross-attention)

### C. 위치 인코딩 계보: 토큰은 자기 자리를 어떻게 알까?
→ 완성·업로드 (2026-12-29): https://youtu.be/tkGI1qUh2HI. 계보: Transformer → BERT / ViT → T5 → RoPE → Qwen2-VL (M-RoPE) → Qwen3-VL (interleaved). 장면 구성: `videos/pos_lineage/PLAN.md`
- 계기: vision bridge 영상에서 Qwen2-VL의 행·열 위치(M-RoPE)를 한 문장으로 넘김
- 비교 축: 무엇을 알려주나(절대 위치 vs 상대 거리), 어디에 넣나(입력에 더하기 vs 어텐션 안)

### 다른 후보 (2026-12-28 브레인스토밍)
- 이미지 토큰 줄이기 계보: Q-Former → 2×2 합치기 → pixel shuffle → ToMe → FastV
  → 완성·업로드 (2026-12-30): https://youtu.be/Smp0AuDrkvY. VisionZip(2025) 추가. 장면 구성: `videos/token_reduction/PLAN.md`
- 대조 학습 계보: CLIP → ALIGN → SigLIP → SigLIP 2 (softmax vs sigmoid, 배치 크기)
- 이미지가 LLM에서 나오는 계보: VQ-VAE → DALL·E → Parti → Chameleon

### 다른 후보 (2026-12-30 브레인스토밍)
계기: 토큰 줄이기 영상 Q&A (LLM 안 어텐션의 위치 편향, 어텐션 싱크, ViT registers, modality imbalance)
- 어텐션 싱크 계보: StreamingLLM attention sink (2023) → ViT Registers (2023) → Massive Activations (2024) → Gated Attention (2025). "볼 게 없을 때 어텐션은 어디로 가나?"
  → 장면 구성까지 짬 (2026-12-30): `videos/attention_sink/PLAN.md`. softmax + 1 · gpt-oss 추가. **보류**: 목표 논문들과 직접 관련이 없어서, 아래 로드맵을 먼저 진행하고 나중에 쉬어 가는 영상으로
- RoPE 늘리기 계보: Position Interpolation → NTK-aware → YaRN → 큰 base (Llama 3, Qwen2). "학습한 길이보다 긴 글을 어떻게 읽나?"
- KV cache 계보: MHA → MQA → GQA → MLA (DeepSeek-V2). "토큰마다 기억할 걸 어떻게 줄이나?"
- 언어 쏠림(hallucination) 계보: POPE → VCD → OPERA → … "모델은 왜 사진에 없는 걸 말하나?"
- 영상 토큰: 프레임 → 시간 축 2프레임 패치(Qwen2-VL) → 프레임 줄이기

## 지금 VLM 영상에서 남은 아이디어
- (VLM 영상에서는 뺌) CLIP이 CLS 벡터를 캡션 벡터와 맞추도록 학습된다는 내용은 아이디어 A 영상에서 다루기
- (VLM 영상에서는 뺌) CLIP 단독 영상에서 다루기: 336×336 입력, 패치 14 → 336/14 × 336/14 = 576 토큰

## 목표 논문 로드맵 (2026-12-30)

### 목표
- 최종 목표: Kai Wei (Amazon, [Google Scholar](https://scholar.google.com/citations?user=GyTt_8QAAAAJ&hl=en))의 2026년 논문들을 이해하고 **후속 논문 쓰기**
- 채널 영상은 이 논문들을 이해하는 데 필요한 순서로 만들기. 재미있는 곁가지(어텐션 싱크 등)는 가끔만
- 진행 방식 (2026-12-30 결정): 특정 논문 하나를 고르기 전에 **공통 기반부터 차례로**. RL이 거의 처음이라 계보 형식 대신 **항목별로 자세히** (아래 1부 → 2부 → 3부)
- Kai Wei 프로필: Amazon. 관심 분야 Conversational AI, agentic AI, post-training, LLM, RL
- 핵심 공저자 그룹: Yuning Wu, Ke Wang, Haoran Liu, Chaoqun (Enzo) Jia, Devin Chen, Kai Wei

### 2026년 논문 (arXiv 초록·방법 부분 확인, 2026-12-30)

#### 1) HAPO: Hindsight-Anchored Policy Optimization
- arXiv 2603.11321 (v1 2026-03-11, v3 2026-09-14). ICLR 2026 CAO Workshop. 정식 제목: "Hindsight-Anchored Policy Optimization: Learning Through Hindsight with Thompson Sampling-Inspired Adaptive Gating"
- 저자: Yuning Wu, Ke Wang, Haoran Liu, Chaoqun Jia, Devin Chen, Kai Wei
- 문제: 보상이 드문(sparse) RLVR은 처음에 성공이 거의 없어서 학습이 안 됨(cold start). teacher 데이터를 섞는 mixed-policy 방법(LUFFY, SRFT, TRAPO)은 도움이 되지만, 계속 남는 off-policy 기울기가 학습을 불안정하게 만들 수 있음
- 방법:
  - Synthetic Success Injection: 게이트가 열린 그룹에서 가장 낮은 보상의 rollout을 검증된 teacher 풀이로 바꿔 넣음 → 그룹에 "성공 하나"가 생김
  - Beta-Binomial 게이트: 문제별 확신도 c = (1 + 성공 수) / (2 + N), Beta(1,1) 사전분포의 사후 평균. c < γ일 때만 넣음. 기본값은 N개가 전부 실패했을 때만
  - 점점 줄이기: γ를 sigmoid로 낮춰서, 결국 가능한 최소 확신도보다 아래로 → 게이트가 닫히면 다시 안 열림. off-policy 노출이 유한하게 묶임
  - 기존 방법(LUFFY, SRFT, TRAPO) 위에 얹는 add-on
- 실험: Qwen2.5-3B / 7B base. 학습 MATH level 3–5, teacher 풀이는 gpt-oss-120b(요약에서만 확인). 평가 MATH-500, OlympiadBench, Minerva, AIME24, AMC, AIME25
- 결과(평균 정확도): 3B LUFFY 26.15 → 27.66, SRFT 25.88 → 26.96, TRAPO 24.87 → 28.90. 7B LUFFY 35.71 → 36.58, SRFT 33.70 → 38.22, TRAPO 33.37 → 36.08
- 비교 대상: GRPO, SFT, SFT → GRPO, LUFFY, SRFT, TRAPO. 관련 연구로 PPO, hindsight experience replay
- 필요한 배경: RLVR, GRPO의 그룹 상대 advantage(전부 실패 그룹 = 기울기 0), PPO clip과 중요도 비율, off-policy teacher 데이터, SFT 후 RL, Beta-Binomial, Thompson sampling
- 미확인: ablation 숫자(요약과 표가 안 맞음)

#### 2) PGPO: Physics-Guided Policy Optimization with Self-Distillation
- arXiv 2606.03620 (2026-06-02)
- 저자: Ke Wang, Yuning Wu, Haoran Liu, Chaoqun Jia, Devin Chen, Kai Wei
- 문제: 자기증류 방법 SDPO(Hübotter et al. 2026, arXiv 2601.20802 "Reinforcement learning via self-distillation")는 모델이 피드백을 본 자기 자신(teacher)을 따라 하도록 학습함. 그런데 어떤 배치에선 피드백이 유익하고 어떤 배치에선 오히려 헷갈리게 해서, step 크기에 민감함
- 방법:
  - 정보량 I = (피드백 없이 본 학생의 엔트로피) − (피드백을 본 teacher의 엔트로피)의 배치 평균 ≈ mutual information
  - 업데이트 θ ← θ − η · ρ(I) · g, ρ = min(exp(α · I), ρ_max). 정보가 많은 배치는 보폭을 키움
  - 점성 유체(viscous fluid)에서 착안. SGD를 SDE로 근사했을 때 order-1 weak approximation을 유지한다는 이론 (수렴 속도 보장은 아니라고 명시)
- 실험: Qwen3-8B, Science QA(화학, 물리, 생물, 재료), avg@16
- 결과: 화학 72.57 → 76.02, 물리 77.05 → 77.56, 생물 61.62 → 61.25, 재료 74.14 → 78.65 (4개 중 3개에서 SDPO보다 좋음)
- 비교 대상: SDPO 하나
- 필요한 배경: on-policy distillation, SDPO, KL divergence와 stop-gradient, SGD와 SDE 근사(Euler–Maruyama, weak convergence), mutual information과 조건부 엔트로피

#### 3) APIVIS: Improving Math Reasoning through Value-guided Informative Search
- arXiv 2610.01080 (2026-10-01)
- 저자: Shaohuai Liu (Amazon, Texas A&M), Yuning Wu, Haoran Liu, Enzo (Chaoqun) Jia, Devin Chen, Kai Wei
- 문제: 탐색으로 풀이를 다양하게 만들어도, 그 탐색 정책이 지금 정책보다 낫다는 보장이 없음. 그룹 보상이 전부 같으면 GRPO가 아무것도 못 배움
- 방법:
  - 풀이를 chunk(가변 길이 추론 덩어리) 단위 MDP로 봄. 보상은 마지막 정답 여부 0/1뿐
  - value-guided Gumbel sequential halving: 정책이 chunk 후보 C개를 내고, 고정된 value 모델이 점수를 매겨 반씩 걸러 가장 좋은 chunk를 채택
  - 섞인 그룹: GRPO 그룹 6개 중 3개는 그냥 생성, 3개는 탐색으로 생성 → 탐색이 좋아지면 보상 차이가 생김
  - Selective InfoSFT: L = L_GRPO + w · L_InfoSFT. 탐색으로 value가 좋아진 chunk의 토큰에만 SFT → 전부 성공/전부 실패 그룹에서도 신호가 남음
  - 정리 1: value 추정 오차 ε 아래에서 정책 개선 보장(V^μ ≥ V^π − 2Kε)
- 실험: Qwen3-1.7B / 4B base, 학습 Open-RS, 평가 MATH-500, AIME-2024, AIME-2025, OlympiadBench, Avg@16
- 결과: 4B GRPO 36.82, LATR 36.54, TS-LLM 36.15, APIVIS 40.02. 1.7B GRPO 25.26, LATR 22.59, MCTS-alpha + GRPO 25.10, APIVIS 27.79. ablation(4B): MCTS-alpha 36.29 → Gumbel 39.32 → + InfoSFT 40.02
- 비교 대상: GRPO, LATR + GRPO, MCTS-alpha + GRPO, TS-LLM. 관련 연구로 PRM(Lightman et al.), value-guided search, ReST-MCTS*
- 필요한 배경: RLVR과 GRPO, MCTS, PRM, Gumbel-Max와 Gumbel MuZero의 sequential halving, Q 값과 performance-difference lemma, Avg@k
- 미확인(요약에서만): C = 4, 시뮬레이션 8, 탐색 chunk K = 10, InfoSFT 가중치 0.1, value 모델 VGS-AI/DeepSeek-VM-1.5B

#### 4) GAUGE: When Not to Trust LLM-as-a-Judge in User-Simulated Evaluation of Task-Oriented Agents
- arXiv 2609.12191 (2026-09-10). EMNLP 2026 Industry Track
- 저자: Umesh Bodhwani, Thanh Tran, Kai Wei
- 내용: 페르소나 user simulator가 후보 에이전트들과 대화 → LLM 판정이 점수 → 1등을 배포하는 오프라인 선발 과정을 검증하는 프로토콜. 6개 회사의 에이전트 25개, τ²-bench와 SimulatorArena
- 발견: 만족 평가는 실제 과제 성공과 거의 무관(만족으로 평가된 대화의 57.5%가 실패). 실력이 비슷한 에이전트끼리는 순위가 흔들림(보상 차이가 큰 쌍은 결정 불일치 1% 미만, 가까운 쌍은 31%)
- 제안: "calibrate-then-trust" 주기, 판정 없이 쓰는 완료 여부 비트를 경보로
- 미확인: 방법 세부(HTML 본문은 안 읽음)

#### 그 밖의 최근 목록 (Scholar)
- AgenTwin (COLM 2026 workshop), MobiTwin / TIMO (2025): 모바일 사용자의 에이전트 트윈
- Multi-Objective Preference Optimization with Behavioral Hierarchies for Persona-Aware AI (2025)
- Scholar 페이지에 오류 배너가 있어서 목록이 일부만 보였을 수 있음

### 공통 줄기
- 앞의 세 논문(HAPO, PGPO, APIVIS)은 같은 그룹이 같은 문제를 다르게 푼 것
- 바탕: 수학 문제 RLVR(정답 검사로 보상) + GRPO(한 문제에 여러 풀이를 뽑아 서로 비교)
- 문제: 그룹이 전부 실패하거나 전부 성공하면 비교할 게 없어서 학습 신호 0
- 해결: 바깥에서 신호를 가져옴 → teacher 풀이(HAPO) / 탐색(APIVIS) / 피드백을 본 자기 자신(PGPO)
- GAUGE는 다른 줄기(에이전트 평가)

### 영상 순서 (2026-12-30 수정: 계보 대신 항목별로 자세히)
- RL은 거의 처음이라서, 이 줄은 계보로 묶지 않고 **개념 하나씩 자세히** 다룸. 앞 영상이 뒤 영상의 바탕이 되게 차례로
- 형식은 그대로: 16:9, 한국어 내레이션, 화면은 제목과 최소 라벨. 숫자는 논문으로 확인
- 토이: 짧은 수학 문제 하나(예: 덧셈 문제와 풀이 몇 개)를 처음부터 끝까지 같이 씀
- 짧은 항목은 합쳐도 됨

**1부. RL 기초**
| # | 영상 | 다룰 것 |
| --- | --- | --- |
| 1 | RL이 뭔가 | agent, environment, state, action, reward, policy. LLM에선 토큰 = action, 풀이 하나 = episode, 정답 여부 = reward → 장면 구성: `videos/rl_intro/PLAN.md`. **완성·업로드 (2027-01-01)** https://youtu.be/MxwDH58xUM8 |
| 2 | return, value, advantage | 앞으로 받을 보상의 합, V(s), Q(s, a), A = Q − V. "평균보다 얼마나 나았나". LLM 관점 → 장면 구성: `videos/rl_value/PLAN.md`. **완성·업로드 (2027-01-01)** https://youtu.be/konsyL9KZdY |
| 3 | policy gradient (REINFORCE) | 좋은 풀이의 확률은 올리고 나쁜 풀이는 내림. log 확률 × 보상 |
| 4 | baseline과 분산 | 보상에서 평균을 빼면 같은 방향인데 덜 흔들림 → advantage를 쓰는 이유 |
| 5 | on-policy vs off-policy, 중요도 샘플링 | 다른 정책이 만든 데이터로 배울 때 비율 π / μ로 보정 |
| 6 | PPO | 한 번에 너무 많이 바꾸지 않게 clip. actor–critic, value 모델(critic) |
| 7 | KL penalty와 reference model | 원래 모델에서 너무 멀어지지 않게 |

**2부. LLM 후속학습**
| # | 영상 | 다룰 것 |
| --- | --- | --- |
| 8 | SFT vs RL | 정답 풀이 따라 하기 vs 보상으로 배우기. 둘의 장단점. (1편 `SFTvsRL` 장면에서 "같은 연산, 다른 답·가중치"와 loss = − reward × log π는 이미 다룸 → 여기선 장단점 위주로 짧게, 또는 다른 편에 합치기) |
| 9 | RLHF | 사람 선호 → 보상 모델 → PPO (InstructGPT) |
| 10 | (선택) DPO | 보상 모델 없이 선호로 바로 학습 |
| 11 | RLVR | 정답 검사기로 보상. 드문 보상(sparse reward) |
| 12 | GRPO | 한 문제에 풀이 여러 개 → 그룹 평균과 비교한 advantage, value 모델 없음 (DeepSeekMath, DeepSeek-R1) |
| 13 | 신호 0 문제 | 그룹이 전부 실패 / 전부 성공 → advantage 0 → 못 배움. 세 논문의 출발점 |

**3부. 논문별로 (배경 → 논문 해설)**
| # | 영상 | 다룰 것 | 논문 |
| --- | --- | --- | --- |
| 14 | teacher 데이터 섞기 | mixed-policy RL, LUFFY / SRFT / TRAPO, off-policy 기울기가 왜 불안정한가 | HAPO |
| 15 | Beta-Binomial과 Thompson sampling | 성공 횟수로 확신도 추정, 사후 평균 (1 + S) / (2 + N) | HAPO |
| 16 | HAPO 해설 | 성공 끼워 넣기, 게이트, 점점 줄이기 | HAPO |
| 17 | MCTS와 AlphaZero | 트리 탐색, 정책 + value로 탐색 | APIVIS |
| 18 | PRM과 value-guided search | 풀이 중간 단계에 점수 매기기 | APIVIS |
| 19 | Gumbel trick과 sequential halving | Gumbel-Max로 뽑기, 후보를 반씩 걸러내기 (Gumbel MuZero) | APIVIS |
| 20 | APIVIS 해설 | chunk 단위 탐색, 섞인 그룹, Selective InfoSFT, 개선 보장 | APIVIS |
| 21 | 엔트로피, KL, mutual information | 정보량을 재는 세 가지 | PGPO |
| 22 | 증류 → on-policy distillation → SDPO | teacher 따라 하기, 피드백을 본 자기 자신이 teacher | PGPO |
| 23 | SGD를 SDE로 보기 | 학습률 = 보폭, 잡음, 연속 시간 근사 | PGPO |
| 24 | PGPO 해설 | 정보가 많을 때 보폭 키우기 | PGPO |
| 25 | LLM-as-a-judge와 user simulator | 판정 모델, 가짜 사용자로 평가하기 | GAUGE |
| 26 | GAUGE 해설 | 만족도 vs 과제 성공, 비슷한 에이전트끼리 순위 흔들림 | GAUGE |

### 후속 연구 거리 (논문들이 스스로 밝힌 한계에서)
- APIVIS: value 모델을 학습 중 고정함. 모든 실험이 학습 seed 1개
- PGPO: SDPO 하나와만 비교. α를 도메인마다 골라서 비교가 PGPO에 유리함. 생물 도메인은 오히려 낮아짐. 이론은 수렴 속도 보장이 아님
- HAPO: 게이트가 한 번 닫히면 다시 안 열림(나중에 다시 어려워지는 문제는?). teacher(gpt-oss-120b) 풀이가 있어야 함
- 공통: 세 방법 모두 "신호 0 그룹"을 다르게 메움 → 셋을 같은 틀에서 비교하거나 합치는 방향
