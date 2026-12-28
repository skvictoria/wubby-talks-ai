# 요약 토큰 계보: BERT → ViT → CLIP → LLaVA → SigLIP (장면 구성안)

핵심 질문: **"토큰 N개를 벡터 하나로 어떻게 줄일까? 그리고 언제는 줄이면 안 될까?"**
형식: 16:9, 한국어 내레이션(본인 목소리), 화면 텍스트는 영어. 롱컷(~4분) + `...Short` 서브클래스(~2분).
토이 숫자는 VLM 영상과 맞춤: 패치 9개, 비전 차원 5, 텍스트 예시는 transformer 영상의 "I love AI".

---

## v2 편집 (2026-12-27): 글자는 빼고 애니메이션만

지금 영상에 맞는 내레이션은 `SCRIPT.md`에 있어요. 아래 장면별 "내레이션(초안)"은 v1 기준이라 잘린 내용이 섞여 있어요.

설명은 내레이션으로 하고, 화면에는 제목과 꼭 필요한 라벨만 남김. 아래 장면별 표(v1)에 적힌 설명 문장, 단계별 제목 중 상당수는 지금 영상에서 빠졌음.

| 순서 | 장면 | 길이 | v1에서 바뀐 점 |
| --- | --- | --- | --- |
| – | `WubbyRewind` | – | **영상에서 안 씀** (코드는 남김) |
| 1 | `LineageTitle` | 7.9초 | 검은 화면에서 바로 시작. 제목 **"What is CLS token?"**(CLS만 파랑) → 타임라인. "N tokens → 1 vector: how?", "...and when shouldn't we?", LLaVA 강조 삭제 |
| 2 | `WhyOneVector` | 17.7초 | 단계별 제목 5개, "N changes with the sentence. d doesn't." 삭제 (N이 3 → 7 → 512로 바뀌는 애니메이션은 남김) |
| 3 | `BertCLS` | 24.7초 | 제목 **BERT (2018)** 하나만. 설명 문장 전부 삭제, 인코더 라벨은 "Encoder", W의 차원 표기 삭제, 문장 라벨은 A / B만. 정답은 ✓ / ✗ 표시로만. **Twist 부분 삭제** |
| 4 | `ViTCLS` | 10.9초 | 제목 **ViT (2020)**, 설명 문장과 "classification head" 라벨 삭제, 인코더 라벨 "Encoder". **"Do we even need [CLS]?"(GAP) 부분 삭제** |
| 5 | `CLIPContrastive` | 24.6초 | 제목 **CLIP (2021)** 하나만. 인코더 라벨은 "image encoder", "text encoder". first/last token 라벨, "Why?", 마스크 설명은 "no mask" / "causal mask" 라벨과 ✓ / ✗만 남김. 범례 외 설명 문장 삭제 |
| 6 | `LLaVADropsCLS` | 14.3초 | **"Real size"(576 토큰)부터 끝까지 삭제** ("A tree."에서 끝). 제목 **LLaVA (2023)**, 경로 설명·"knows WHAT, not WHERE"·"token order = patch position" 삭제. 질문과 LLM의 두 답("...somewhere?", "A tree.")은 남김 |
| 7 | `SigLIPAttnPool` | 16.0초 | 제목 **SigLIP (2023)**, "no [CLS]"·"learned query" 설명·수식·"one vector"·MAP head 각주 삭제 (q 표시와 가중치 숫자는 남김), 인코더 라벨 "Encoder". 비교 패널은 "[CLS]" / "attention pooling" 라벨만. **"And the name?"(sigmoid loss) 부분 삭제** |
| 8 | `LineageRecap` | 11.4초 | **wubby 삭제**. "One question, five answers", "N tokens → 1 vector?"(뿌리는 노란 점으로), 괄호 라벨, 마지막 문장 삭제 (괄호는 남김). 처음에 오프닝의 타임라인이 다시 나오고, 각 모델 그림이 계보도의 칸으로 날아가 모임 (BERT, ViT → [CLS] / CLIP → [CLS] + last token / LLaVA → no summary / SigLIP → attention pooling / mean은 새로 등장) |

## 0 · `WubbyRewind` (7초, 인트로)

wubby가 VLM 영상을 보다가 CLS 장면에서 멈추고 "CLS가 뭐지?" 하고 궁금해하는 장면.
(우리 눈에는 빨리 지나가지만 wubby는 보통 속도로 보는 중이라 배속 배지는 없음)

| 시간 | 화면 | 소리 |
| --- | --- | --- |
| 0.0–0.3 | 왼쪽에 큰 화면(wubby 노트북 화면), 오른쪽 아래에 노트북 앞의 wubby(웃는 포즈) | |
| 0.3–2.5 | VLMShort 0~22초가 빠르게 지나감, 아래 진행 바가 차오름 | |
| 2.5–3.0 | CLS 프레임에서 멈춤: 왼쪽 위에 `❚❚`, CLS 막대에 노란 테두리가 깜빡임 | "탁" |
| 3.0–3.6 | 궁금해하는 wubby로 바뀌며 크게 다가옴 (그림 속 분홍 `?`) | |
| 3.6–7.0 | 말풍선 **"CLS?"** (화면 텍스트는 영어), wubby가 살짝 들썩이며 오래 머묾 | 내레이션: "어? 잠깐, CLS가 뭐지?" |

- 그림: `assets/wubby.png`(배너에서 잘라냄), `assets/노트북 영상을 궁금히 보는 워비.png`. 두 그림 모두 노트북이 왼쪽에 있어서 wubby는 오른쪽, 화면은 왼쪽에 둠.
- 프레임 소스: `media/VLMShort.mp4` → `make_rewind.py`. 마지막 프레임(CLS 막대)이 1번 장면으로 이어짐.

## 1 · `LineageTitle`: 계보 타임라인 (11.5초, 구현 완료)

| 시간 | 화면 |
| --- | --- |
| 0.0 | 인트로 마지막 프레임 그대로 (끊김 없이 이어짐) |
| 0.0–0.8 | 노란 테두리의 CLS 막대만 남고 화면, 말풍선, wubby는 사라짐 |
| 0.8–2.5 | CLS 막대가 위로 올라가 칩이 되고, 옆에 제목 *"One token to summarize them all"*(가제)이 써짐 |
| 2.5–6.9 | 타임라인 화살표 → BERT 2018, ViT 2020, CLIP 2021, LLaVA 2023, SigLIP 2023이 차례로 나타남. 각 모델 아래에 "요약이 어디 있나" 작은 그림 + 한 줄 설명 |
| 6.9–8.7 | 아래에 토큰 5개 → 토큰 1개 그림과 *"N tokens → 1 vector: how?"* |
| 8.7–11.5 | *"...and when shouldn't we?"* + LLaVA만 밝아지고 나머지는 흐려짐 |

작은 그림(본편 내용 미리보기):
- BERT: `[CLS]`(파랑, 노란 테두리) + 텍스트 토큰(주황)
- ViT: CLS + 패치 토큰(진파랑)
- CLIP: 이미지 줄은 맨 앞 CLS, 텍스트 줄은 맨 끝 EOS가 요약
- LLaVA: CLS에 빨간 X, 패치 토큰 전부에 노란 테두리(전부 넘김)
- SigLIP: CLS 없음, 줄 밖의 초록 query 하나가 모든 토큰에 선을 그음

내레이션(초안, ~11초): "CLS는 '요약 토큰'이에요. 토큰 여러 개를 벡터 하나로 줄이는 자리죠. 이 토큰 하나는 BERT에서 시작해서 ViT, CLIP을 거치고, LLaVA에서는 버려지고, SigLIP에서는 다른 모습으로 바뀌어요. 오늘은 그 계보를 따라가면서, 어떻게 줄이는지, 그리고 언제는 줄이면 안 되는지 볼게요."

## 2 · `WhyOneVector`: 왜 벡터 하나가 필요할까 (18.6초, 구현 완료)

토이 숫자: "I love AI" → H (3, 4). 열마다 합이 3의 배수라 평균이 깔끔함 → h̄ = [0.5, 0.1, 0.4, 0.1]

| 시간 | 제목 | 화면 |
| --- | --- | --- |
| 0–3.6 | *A transformer gives one vector per token* | `I` `love` `AI` → Transformer → 행 3개짜리 H, `(N, d) = (3, 4)` |
| 3.6–5.7 | *...but many tasks want ONE vector* | 오른쪽에 빈 칸 `(1, d) = (1, 4)` + 아래 `classify`(positive / negative?), `search`(similar sentences?) |
| 5.7–8.2 | | *"N changes with the sentence. d doesn't."*, N이 3 → 7 → 512로 바뀜 |
| 8.2–13.3 | *Easiest answer: take the average* | 행 3개가 아래로 내려와 하나로 합쳐짐, 수식 h̄ = (1/N) Σ hᵢ, 첫 열 계산 (0.2+0.8+0.5)/3 = 0.5, 결과가 빈 칸에 쏙 들어감 ✓ |
| 13.3–15.9 | *...but every token counts the same* | 행마다 `× 1/3`, `I`와 `love`가 같이 깜빡임 ("I"도 "love"만큼 중요하다고 치는 셈) |
| 15.9–18.6 | *What if the model learned its own summary?* | 평균은 흐려지고, `I` 위에 파란 토큰 `?`가 생겼다가 `CLS`로 바뀜 → 3번 장면으로 |

내레이션(초안, ~18초): "트랜스포머는 토큰마다 벡터를 하나씩 내놔요. 그런데 문장이 긍정인지 부정인지 분류하거나, 비슷한 문장을 찾으려면 벡터 하나가 필요하죠. 게다가 문장 길이 N은 매번 달라도, 벡터 크기는 항상 같아야 해요. 가장 쉬운 방법은 평균이에요. 열마다 더해서 N으로 나누면 끝. 그런데 평균은 모든 토큰을 똑같이 1/N로 쳐요. 'I'도 'love'만큼 중요하다고 보는 거죠. 그럼, 무엇을 요약할지 모델이 직접 배우게 하면 어떨까요?"

## 3 · `BertCLS`: CLS의 탄생 (구현 완료)

- `[CLS] I love AI [SEP]`: 맨 앞에 내용 없는 토큰을 하나 붙임
- 셀프 어텐션: 층을 지날수록 CLS가 모든 토큰에서 정보를 모음 (transformer 영상의 `AttentionAsLines` 재사용)
- 마지막 층의 CLS 벡터 → 분류기 → `positive 😊`
- 학습 신호: 사전학습 때 **NSP(Next Sentence Prediction)**에 CLS를 씀 → 그래서 CLS가 "요약"을 배움
  - **NSP가 뭔지:** 문장 두 개를 한 입력에 넣음 `[CLS] A [SEP] B [SEP]`. 절반은 B가 A의 실제 다음 문장(IsNext), 절반은 아무 데서나 가져온 문장(NotNext). 모델은 둘 중 어느 쪽인지 맞혀야 함
  - **CLS를 쓰는 법:** 마지막 층의 CLS 출력 벡터 C(768차원) 하나만 꺼내서 → 선형층(768 → 2) → softmax → `IsNext / NotNext`. 다른 토큰의 출력은 이 문제에 쓰지 않음
  - **그래서 CLS가 요약을 배움:** CLS 자리에는 원래 내용이 없어서, 답을 맞히려면 어텐션으로 A와 B를 모두 봐야 함. 틀리면 오차가 CLS를 통해서만 거꾸로 흘러가서(역전파), CLS가 "두 문장 전체를 보고 정리하는 자리"로 학습됨
  - (같은 시간에 나머지 토큰 자리에서는 MLM, 즉 `[MASK]` 단어 맞히기를 함. 두 손실을 더해서 같이 학습)
  - **애니메이션 구성:**
    1. 쌍 ①: A = `I love AI .` B = `It is fun .` → 두 문장이 `[CLS] … [SEP] … [SEP]`로 이어 붙음. 아래에 segment 색(A 주황 / B 초록)이 깔림
    2. 인코더 통과: CLS에서 모든 토큰으로 어텐션 선이 뻗음 (A, B 양쪽 다)
    3. CLS 출력 벡터만 위로 뽑혀 나옴 → `W (2×768)` 상자 → 막대그래프 `IsNext 0.92 / NotNext 0.08` ✔
    4. 쌍 ②: B만 `The cat sat down .`(무작위 문장)으로 바뀜 → 다시 통과 → 막대가 뒤집힘 `NotNext 0.85` ✔
    5. 학습 장면: 막대가 틀린 쪽으로 기운 상태 → 정답 라벨에서 빨간 화살표(오차)가 W를 지나 **CLS 하나로만** 되돌아감 → 그 화살표가 어텐션 선을 타고 A, B 토큰 쪽으로 퍼짐. 자막 *"the only way to get this right is to read both sentences"*
- 덧붙일 사실: 나중에 RoBERTa(2019)가 NSP를 빼도 성능이 떨어지지 않는다는 걸 보임 → 아래 반전과 이어짐
- 반전 한 줄: 파인튜닝 없이 쓰면 BERT의 CLS는 문장 임베딩으로 썩 좋지 않음. Sentence-BERT는 오히려 평균을 씀 (→ "요약 토큰은 요약하도록 학습시켜야 요약이 된다")

### 구현 (29.9초)

| 시간 | 제목 | 화면 |
| --- | --- | --- |
| 0–3.3 | *BERT (2018): put an empty token in front* | `I love AI` 위로 파란 `[CLS]`가 떨어져 맨 앞에 붙고, 끝에 `[SEP]`. *"[CLS] = classification: no word, no meaning of its own (learned)"* |
| 3.3–7.0 | | BERT encoder(×12 layers) 상자, CLS에서 모든 토큰으로 어텐션 선 → 토큰마다 출력, CLS 출력 = **C** |
| 7.0–10.6 | | *"fine-tune: only C goes to the classifier"*: 다른 출력은 흐려지고 C → W → `positive 0.94 / negative 0.06` |
| 10.6–14.0 | *But how does C learn to summarize? Next Sentence Prediction* | 입력이 `[CLS] I love AI . [SEP] It is fun . [SEP]`로 늘어남, 문장 A(주황)/B(초록) 괄호. 질문 *"Is B the sentence that really comes after A?"*, `W ∈ R^(2×768)` |
| 14.0–16.5 | | 어텐션 → `IsNext 0.92` → *answer: IsNext ✓* |
| 16.5–20.0 | | B가 `The cat sat .`으로 바뀜 *(half the time, B is a random sentence)*. 학습 초반이라 `IsNext 0.70`으로 틀림 ✗, *answer: NotNext* |
| 20.0–22.2 | | 빨간 오차가 막대 → W → C → 인코더로 흘러감 *"the error flows back only through C"*, CLS의 어텐션 선이 빨개지며 A, B 토큰 전부 깜빡임 → *"...so C must read both sentences to get it right"* |
| 22.2–25.1 | | 학습 후: 어텐션이 A와 B에 고루 퍼지고 `NotNext 0.88` ✓. 하단 *"(the other positions learn at the same time: fill in [MASK] words, MLM)"* |
| 25.1–29.9 | *Twist* | 카드 두 장: RoBERTa (2019) "Dropped NSP altogether. Results did not get worse." / Sentence-BERT (2019) "Raw [CLS], without fine-tuning, makes a weak sentence vector. It takes the mean instead." → *"A summary token only summarizes what it is trained to."* |

내레이션(초안, ~30초): "BERT는 문장 맨 앞에 CLS라는 빈 토큰을 하나 붙여요. 단어도 아니고 뜻도 없는, 학습으로 채워지는 자리예요. 인코더를 지나면서 CLS는 어텐션으로 모든 토큰을 보고, 분류할 때는 이 CLS의 출력 C 하나만 분류기에 넣어요. 그런데 C는 어떻게 요약하는 법을 배울까요? 사전학습의 NSP, 다음 문장 맞히기 덕분이에요. 문장 두 개를 이어 붙이고, B가 정말 A 다음 문장인지 맞히게 해요. 절반은 아무 문장이나 가져오죠. 이 문제도 C 하나로만 답해요. 그래서 틀리면 오차가 C를 통해서만 거꾸로 흘러가고, C는 두 문장을 다 읽어야만 맞힐 수 있게 돼요. 그런데 반전이 있어요. 나중에 RoBERTa는 NSP를 아예 빼도 성능이 떨어지지 않았고, 파인튜닝 없이 CLS를 그대로 쓰면 문장 벡터로 별로라서, Sentence-BERT는 오히려 평균을 썼어요. 요약 토큰은 요약하도록 학습시킨 만큼만 요약해요."

## 4 · `ViTCLS`: 이미지로 이사 간 CLS (구현 완료)

- VLM 영상의 패치 9개 + CLS 장면을 그대로 재사용 (`VisionEncoder`): 문장 대신 패치를 넣었을 뿐 구조는 똑같음
- CLS → 분류 헤드 → `cat`
- 각주: ViT 논문 부록에서는 평균 pooling도 학습률만 맞추면 비슷하게 잘 됨 → "CLS가 꼭 필요한 건 아니다"라는 복선

### 구현 (17.1초)

BertCLS와 레이아웃이 같아요(토큰 줄, 인코더 상자, 출력, W, 막대). 단어 자리에 패치만 들어가서 "구조는 그대로"가 눈으로 보임.

| 시간 | 제목 | 화면 |
| --- | --- | --- |
| 0–1.4 | *ViT (2020): the same trick, on image patches* | VLM 영상의 12×12 고양이 → 3×3으로 자르는 선 |
| 1.4–4.3 | | 패치 9개가 차례로 날아와 토큰 칸에 들어감, `[CLS]`가 BERT 때처럼 맨 앞에 떨어짐. *"BERT: words → tokens. ViT: 9 patches → tokens. [CLS] stays in front."* |
| 4.3–6.7 | | ViT encoder(×12 layers), CLS 어텐션, 출력, C |
| 6.7–9.6 | | *"only C goes to the head (same as BERT)"* → classification head W → `cat 0.93 / dog 0.07` |
| 9.6–14.4 | *Do we even need [CLS]?* | 패치 출력 9개가 하나로 모임 → *global average pooling (GAP)*, *"≈ about as accurate as [CLS]"*, *"ViT paper, appendix: both work, they just need different learning rates"* |
| 14.4–17.1 | | *"[CLS] here is a convention carried over from BERT, not a necessity"* |

내레이션(초안, ~17초): "ViT는 이 방법을 이미지에 그대로 가져왔어요. 이미지를 패치로 잘라서 단어 대신 토큰으로 쓰고, 맨 앞에는 똑같이 CLS를 붙여요. 나머지는 BERT와 같아요. CLS의 출력 C 하나로 이미지가 무엇인지 분류하죠. 그런데 ViT 논문 부록을 보면, CLS 없이 패치 출력을 평균만 내도 학습률만 잘 맞추면 거의 비슷하게 잘 돼요. 그러니까 여기서 CLS는 꼭 필요해서라기보다, BERT에서 물려받은 관례에 가까워요."

## 5 · `CLIPContrastive`: 이미지 벡터와 문장 벡터 맞추기 (구현 완료)

- 이미지 쪽: ViT의 CLS 출력 → 이미지 벡터
- 텍스트 쪽: **CLS가 아니라 마지막 EOT 토큰**을 씀. 왜? 텍스트 인코더에 causal mask가 있어서, 모든 토큰을 보는 건 마지막 토큰뿐이기 때문 (transformer 영상의 `CausalMask` 재사용: 하삼각 행렬에서 마지막 행만 꽉 찬 것 강조) 
  - **어느 모델에 causal mask가 있나?** CLIP 텍스트 인코더만 있는 건 아님. 나뉘는 기준은 "인코더형이냐, GPT형이냐"

    | 모델 | causal mask | 요약 토큰 위치 |
    | --- | --- | --- |
    | BERT (인코더) | 없음: 모든 토큰이 서로를 봄 | 맨 앞 `[CLS]` |
    | ViT / CLIP 이미지 인코더 | 없음 | 맨 앞 CLS |
    | **CLIP 텍스트 인코더** | **있음** (GPT-2식 구조) | 맨 끝 `[EOS]` |
    | GPT, LLaMA (LLaVA의 언어 모델) | 있음 | (요약할 때는) 맨 끝 토큰 |

  - CLIP 텍스트 인코더에 mask를 넣은 이유: 논문에 따르면 나중에 사전학습된 언어 모델로 초기화하거나 언어 모델 학습을 보조 목표로 붙일 수 있게 하려고. 즉 GPT형 구조를 그대로 가져온 것
  - 핵심: mask가 없으면 요약 토큰은 어디 있어도 다 볼 수 있어서 관례상 맨 앞에 둠. mask가 있으면 맨 앞 토큰은 자기 자신밖에 못 보니까, 모두를 볼 수 있는 **맨 끝**에 둬야 함
  - **애니메이션:** 어텐션 마스크 행렬 두 개를 나란히 놓음. 왼쪽(BERT/ViT)은 꽉 찬 행렬이고, 첫 행(CLS)이 전부 켜짐. 오른쪽(CLIP 텍스트)은 하삼각 행렬이고, 첫 행은 칸 하나만 켜지고 마지막 행(EOS)만 전부 켜짐 → 요약 토큰 표시가 맨 앞에서 맨 끝으로 미끄러져 이동
- 이미지 3장 × 캡션 3개 → 3×3 유사도 행렬 → 대각선은 올리고 나머지는 내림 (contrastive 학습)
- VLM 영상에서 빼뒀던 "CLS 벡터를 캡션 벡터와 맞춘다"는 내용을 여기서 다룸

### 구현 (24.6초)

| 시간 | 제목 | 화면 |
| --- | --- | --- |
| 0–6.3 | *CLIP (2021): two encoders, one shared space* | 위: 고양이 → image encoder (ViT) → CLS p1…p4, **첫 토큰(CLS)** → image vector. 아래: "a pink cat" → text encoder → SOS a pink cat EOS, **마지막 토큰(EOS)** → text vector. *"Image: the FIRST token. Text: the LAST one. Why?"* |
| 6.3–15.0 | *The text encoder has a causal mask* | 마스크 행렬 두 개. 왼쪽 *no mask* (BERT, ViT, CLIP image encoder): 첫 행이 다 켜짐 → *sees all 5 ✓*. 오른쪽 *causal mask* (CLIP text encoder, GPT): 첫 행 → *sees only itself ✗*, 노란 테두리가 마지막 행으로 내려가 *sees all 5 ✓*. *"so the summary goes where the token can see everything: the end"* + 각주 (GPT식 구조를 유지해서 언어 모델을 붙일 수 있게) |
| 15.0–21.6 | *Training: match each image to its caption* | 이미지 3장(고양이, 나무, 해) × 캡션 3개 유사도 행렬 + 오른쪽 2-D 공간(실선 = 이미지, 점선 = 캡션). 행렬 값은 벡터 각도의 cos로 실시간 계산됨. 처음엔 cat-cat이 −1.00. *"pull the matching pairs together (diagonal ↑), push the rest apart (↓)"* → 화살표가 짝끼리 겹치고 대각선 +1.00, 나머지 −0.50 |
| 21.6–24.6 | | cat-cat 칸 강조, *"the image's CLS vector now lands next to its caption's vector"* |

- 나무, 해 픽셀 아트는 `TREE_PIXELS`, `SUN_PIXELS`(12×12)로 새로 그림. 고양이는 VLM 영상 것을 그대로 씀
- 토이에서는 cos 값을 그대로 보여줌 (실제 CLIP은 cos에 온도를 곱하고 행/열마다 softmax로 손실을 계산. 영상에서는 생략)

내레이션(초안, ~25초): "CLIP은 인코더가 두 개예요. 이미지 쪽은 ViT라서 첫 토큰인 CLS를 이미지 벡터로 쓰는데, 텍스트 쪽은 마지막 토큰 EOS를 써요. 왜 그럴까요? 텍스트 인코더에는 causal mask가 있어서 각 토큰이 자기 앞쪽만 볼 수 있어요. 그러면 첫 토큰은 자기 자신밖에 못 보고, 모두를 보는 건 마지막 토큰뿐이죠. 그래서 요약은 맨 끝에 둬요. 학습은 이렇게 해요. 이미지와 캡션을 짝지어 놓고, 맞는 짝은 가까이, 나머지는 멀리 밀어내요. 그러면 고양이 사진의 CLS 벡터가 'a pink cat'이라는 문장 벡터 바로 옆에 오게 돼요."

## 6 · `LLaVADropsCLS`: 요약을 버린 이유 (구현 완료)

- 질문: "고양이 **왼쪽**에 뭐가 있어?" → 요약 벡터 하나로는 위치 정보가 사라져서 답하기 어려움
- LLaVA는 CLS를 버리고 패치 토큰을 전부 LLM에 넘김 (VLM 영상 `VisionEncoder`의 "drop CLS" 장면 재사용)
- 실제 크기: 336×336 이미지, 패치 14 → 24 × 24 = **576 토큰** (VLM 영상에서 빼뒀던 내용)
- 정리: 검색, 분류에는 요약이 좋고, 대화나 세부 질문에는 요약하면 안 됨

### 구현 (24.5초)

토이 사진: 3×3 패치가 각각 그림 한 장(하늘, 하늘, 해 / 나무, 고양이, 하늘 / 풀×3)이라 패치 토큰마다 뜻이 분명함. 고양이 왼쪽 = 나무.

| 시간 | 제목 | 화면 |
| --- | --- | --- |
| 0–2.1 | *LLaVA (2023): a question one vector can't answer* | 사진 + *"Q: What is to the LEFT of the cat?"*, 오른쪽에 키 큰 LLM 상자 |
| 2.1–6.9 | | 경로 1 *one summary vector (CLS)*: 패치 9개가 CLS 칸 하나로 빨려 들어감 → *cat, tree, sun, sky, grass* → LLM → *"...somewhere?"* / *knows WHAT, not WHERE* |
| 6.9–13.4 | | CLS에 빨간 X, 경로 1은 흐려짐. 경로 2 *LLaVA: drop CLS, keep all 9 patch tokens*: 패치가 순서대로 토큰 1~9가 됨 → MLP → LLM. 4번(나무)과 5번(고양이)이 사진과 토큰 줄에서 같이 강조, *"token order = patch position: 4 (tree) sits just left of 5 (cat)"* → *"A tree."* |
| 13.4–19.9 | *Real size (LLaVA-1.5): 576 image tokens* | 같은 사진 위에 24×24 격자 → 336×336 image, patch 14 ⇒ 336/14 = 24, **24×24 = 576 tokens**, *vs. 1 summary vector (CLS)* |
| 19.9–24.5 | *When to summarize, when not to* | 카드: *search, classify* → summarize: 1 vector (CLIP) / *chat, detailed questions* → keep every token (LLaVA) → *"A summary tells you WHAT. Details need WHERE."* |

내레이션(초안, ~24초): "이번엔 이런 질문을 해볼게요. 고양이 왼쪽에 뭐가 있어? 이미지를 CLS 벡터 하나로 요약하면, 사진에 고양이, 나무, 해가 있다는 건 알아도, 어디에 있는지는 사라져요. 그래서 LLaVA는 CLS를 버리고 패치 토큰을 전부 LLM에 넘겨요. 토큰 순서가 곧 패치 위치라서, 4번 나무가 5번 고양이 바로 왼쪽이라는 걸 알 수 있죠. 실제로는 336 픽셀 이미지를 14 픽셀 패치로 잘라서, 벡터 하나 대신 576개의 토큰을 넘겨요. 검색이나 분류에는 요약 하나면 충분하지만, 대화나 세부 질문에는 모든 토큰이 필요해요."

## 7 · `SigLIPAttnPool`: 시퀀스 밖으로 나간 요약 (구현 완료)

- SigLIP 비전 인코더에는 CLS 토큰이 없음. 대신 마지막에 **attention pooling(MAP head)**을 씀: 학습되는 query 하나가 모든 출력 토큰을 한 번 보고 요약함
- CLS와 비교하는 그림:
  - CLS: 시퀀스 안에서 모든 층에 참여함 (다른 패치 토큰도 CLS를 봄)
  - Attention pooling: 시퀀스 밖에서 마지막에 한 번만 봄 (패치 토큰은 영향을 받지 않음)
- 짧게: SigLIP의 이름은 softmax 대신 sigmoid loss를 쓰는 데서 왔음 (자세한 건 생략)

### 구현 (19.1초)

| 시간 | 제목 | 화면 |
| --- | --- | --- |
| 0–3.2 | *SigLIP (2023): no [CLS] token at all* | ViTCLS와 같은 레이아웃: 고양이 패치 토큰 9개, 맨 앞은 점선 빈칸 *no [CLS]*, ViT encoder, 출력 9개 |
| 3.2–9.9 | *Attention pooling: a learned query reads the outputs* | 출력 위에 초록 **learned query q** *(not one of the tokens)*, 출력마다 선(굵기 = 가중치)과 가중치 0.05…0.30…0.08(합 1), 수식 v = Σ αᵢ hᵢ, α = softmax(q·kᵢ), 출력이 모여 *one vector*. 하단 *"SigLIP calls this a MAP head (multihead attention pooling)"* |
| 9.9–15.5 | *Same goal, different place* | 왼쪽 [CLS] (BERT, ViT, CLIP): 인코더 안, CLS와 패치가 서로 연결된 호 / • inside the sequence • mixes in at every layer • patches also look at CLS. 오른쪽 attention pooling (SigLIP): 인코더 밖 q로 선이 모임 / • outside the sequence • reads once, at the end • patches never see q |
| 15.5–19.1 | *And the name?* | *SigLIP = Sigmoid loss for Language-Image Pre-training* / CLIP: softmax over the whole batch / SigLIP: each image-caption pair on its own (yes or no?) |

- 인코더 층 수는 적지 않음 (SigLIP 모델마다 다름. So400m은 27층)

내레이션(초안, ~19초): "SigLIP의 이미지 인코더에는 CLS 토큰이 아예 없어요. 대신 인코더가 끝난 뒤, 토큰이 아닌 학습되는 query 하나가 모든 출력을 한 번 보고 가중 평균을 내요. 이걸 attention pooling이라고 해요. CLS와 목표는 같지만 자리가 달라요. CLS는 시퀀스 안에서 모든 층에 참여하고 다른 토큰들도 CLS를 보지만, query는 시퀀스 밖에서 마지막에 한 번만 읽어요. 참고로 SigLIP이라는 이름은, CLIP처럼 배치 전체에 softmax를 쓰지 않고 짝마다 맞다 아니다를 sigmoid로 따로 판단하는 손실에서 왔어요."

## 8 · `LineageRecap`: 계보도 (구현 완료)

- 가계도처럼 정리. 같은 질문에 대한 4가지 답:

| 방법 | 누가 | 어디서 요약? |
| --- | --- | --- |
| CLS 토큰 | BERT, ViT, CLIP(이미지) | 시퀀스 맨 앞, 모든 층 |
| 마지막 토큰 | CLIP(텍스트), GPT 계열 임베딩 | causal mask의 끝 |
| 평균 | Sentence-BERT, ViT(GAP) | 출력 전체 |
| Attention pooling | SigLIP | 시퀀스 밖, 마지막에 한 번 |
| **요약 안 함** | LLaVA | 토큰 전부 넘김 |

- 마무리 멘트: "요약 토큰 하나는 사라진 게 아니라, 언제 요약하고 언제 다 넘길지를 고르는 문제로 바뀌었어요." 다음 계보 예고 (위치 인코딩?)

---

### 구현 (12.9초)

| 시간 | 제목 | 화면 |
| --- | --- | --- |
| 0–4.6 | *One question, five answers* | 맨 위 노란 상자 *N tokens → 1 vector?*에서 가지 5개: **[CLS] token** (BERT, ViT, CLIP image / in front, every layer), **last token** (CLIP text, GPT-style / end of a causal mask), **mean** (Sentence-BERT, ViT (GAP) / all outputs, equal weight), **attention pooling** (SigLIP / outside, once at the end), **no summary** (LLaVA / pass all N tokens on). 각 칸에 작은 그림 |
| 4.6–7.0 | | 앞 4개에 괄호 *summarize into 1 vector: search, classify*, LLaVA에 *keep all N: chat, details* |
| 7.0–12.9 | | *"The summary token didn't disappear. It became a choice."* → 인트로의 wubby가 웃는 얼굴로 돌아와 **"Got it!"** (인트로의 "CLS?"와 짝) |

내레이션(초안, ~13초): "정리하면, 토큰 N개를 벡터 하나로 줄이는 방법은 이렇게 갈라져요. 맨 앞 CLS, 맨 끝 토큰, 평균, 그리고 attention pooling. 그리고 아예 요약하지 않는 LLaVA까지요. 요약 토큰은 사라진 게 아니라, 언제 요약하고 언제 다 넘길지 고르는 문제가 된 거예요."

## 숏컷 (~2분) 압축안
0 (5초) → 1 → 3 (NSP 반전 생략) → 4 (한 문장) → 5 (EOT 이유만) → 6 → 8. 2번과 7번은 롱컷에만 넣기.

## 확인할 것
- [x] wubby 투명 PNG: 배너에서 잘라 배경 제거 (`make_wubby.py` → `assets/wubby.png`, 좌우 반전 `wubby_r.png`)
- [x] 빨리 감기 소스: `media/VLMShort.mp4` (유튜브 업로드 버전) → `make_rewind.py`
- [ ] 멈추는 시점: 22.0초 (CLS 막대 등장). 대안은 26초 ("CLS looks at all 9 patches")
- [ ] 제목 확정
