# 어텐션 싱크 계보: StreamingLLM → Massive Activations → ViT Registers → softmax + 1 / gpt-oss → Gated Attention (장면 구성안)

핵심 질문: **"볼 게 없을 때, 어텐션은 어디로 갈까?"**
softmax는 합이 항상 1이라서, 볼 게 없는 헤드도 어텐션을 어딘가에 줘야 해요. 그 "남는 어텐션"이 어디에 버려지는지, 그리고 그걸 어떻게 다루게 됐는지 따라가요.
비교 축은 두 가지예요.
- **어디서** 생기나: LLM(텍스트, causal) vs ViT(이미지, 양방향)
- **어떻게** 다루나: 우연히 생긴 쓰레기통(발견) → 쓰레기통 자리를 따로 만들어 줌 → 쓰레기통이 필요 없게 만듦

형식: 16:9, 한국어 내레이션(본인 목소리), 화면 텍스트는 영어. 화면에는 장면 제목과 꼭 필요한 라벨만 두고 설명은 내레이션으로 해요.
목표 길이: 본편 약 2분 20초, 8장면.

앞 영상과의 연결:
- 토큰 줄이기 영상의 Q&A에서 나온 이야기예요. FastV는 "받은 어텐션"으로 토큰을 고르는데, 그 점수에는 싱크가 섞여 있어요. VisionZip은 CLS 어텐션으로 고르는데, CLS는 배경의 아티팩트 패치를 볼 때가 있어요.
- CLS 영상: CLS 어텐션 지도. 이번엔 그 지도에 생기는 "튀는 점"을 다뤄요.
- transformer 영상: softmax, causal mask 장면을 다시 써요.

토이 설정:
- LLM 쪽: 문장 `<s> The cat is cute .` 6토큰. causal 어텐션 6×6 히트맵.
- ViT 쪽: 늘 쓰던 12×12 고양이, 패치 3 → 4×4 = 16 패치 + CLS. 하늘 배경 패치 1–2칸이 아티팩트가 돼요.
- 색:
  - 어텐션: 노랑(HIGHLIGHT) 밝기
  - 싱크 / 아티팩트: 빨강 계열로 튀게
  - 텍스트 토큰: 주황(TEXT_COLOR), 이미지 패치: 패치 픽셀 그대로, CLS: `cls_chip`
  - 레지스터 / 싱크 자리: 회색 빈 칸(GREY)
- 실제 숫자(5.40 vs 5,158, 2,622 vs 0.2, 46.7% → 4.8% 등)는 작은 라벨로만 써요. 출처 모델은 왼쪽 아래에 작게 표시해요(토큰 줄이기 영상의 `source_tag`).

---

## 장면 목록

| 순서 | 장면 | 길이 | 내용 |
| --- | --- | --- | --- |
| 1 | `SinkTitle` | ~8초 | 제목 + 계보 타임라인 |
| 2 | `MustSumToOne` | ~18초 | softmax 합 = 1. 볼 게 없는 헤드도 어딘가엔 줘야 함. causal에서 모두가 볼 수 있는 건 첫 토큰뿐 |
| 3 | `StreamingSink` | ~22초 | StreamingLLM: 첫 토큰 열이 밝음. 첫 토큰을 빼면 붕괴(5,158), 4개만 남기면 회복(5.40). "\n"로 바꿔도 됨 |
| 4 | `MassiveActivations` | ~18초 | 첫 토큰 안의 숫자 몇 개가 2,622 (보통은 0.2). 0으로 지우면 붕괴, 평균으로 바꾸면 그대로 → 고정된 bias |
| 5 | `ViTRegisters` | ~22초 | ViT엔 첫 토큰이 없음 → 하늘 패치가 쓰레기통. 노름 ~10배, ~2%. 레지스터 토큰 4개를 넣으면 깨끗해짐 |
| 6 | `SinkSlot` | ~16초 | 쓰레기통 자리를 식에 넣기: softmax 분모에 + 1 (2023), gpt-oss의 헤드별 학습된 싱크 (2025) → 합이 1보다 작아도 됨 |
| 7 | `GatedAttention` | ~16초 | 어텐션 출력에 sigmoid 문 → 문을 닫으면 되니까 싱크가 필요 없음. 첫 토큰 46.7% → 4.8% |
| 8 | `SinkRecap` | ~12초 | 타임라인 → 2×3 지도: LLM / ViT × 우연한 쓰레기통 / 자리 만들어 주기 / 필요 없게 |

순서는 이야기 흐름이에요. 현상 발견(LLM) → 원인(안쪽 숫자) → 같은 현상(ViT) → 자리 주기 → 없애기. Registers(2023)가 Massive Activations(2024)보다 먼저 나왔지만, Massive Activations가 "왜 첫 토큰인가"를 설명하고 ViT로 넘어가는 다리 역할도 해서 앞에 둬요. 타임라인에는 연도를 그대로 적어요.

---

## 1 · `SinkTitle`: 계보 타임라인 (~8초)

| 시간 | 화면 |
| --- | --- |
| 0.0–1.5 | 제목 **"Where does leftover attention go?"** (leftover는 노랑) |
| 1.5–2.5 | 타임라인 축이 자라남 (화살표 없는 선) |
| 2.5–7.0 | StreamingLLM 2023, Massive Activations 2024, ViT Registers 2023, softmax + 1 · gpt-oss 2023–25, Gated Attention 2025 |
| 7.0–8.0 | 정지 |

작은 그림(본편 미리보기):
- StreamingLLM: 히트맵에서 첫 열만 밝음
- Massive Activations: 막대 여러 개 중 하나만 하늘로 솟음
- ViT Registers: 4×4 격자 + 옆에 회색 빈 칸 몇 개
- softmax + 1 · gpt-oss: 막대들 + 끝에 빈 칸 하나("nothing")
- Gated Attention: 출력 화살표 위의 밸브

- 제목 후보: "Where does leftover attention go?" / "Where does attention go when there's nothing to see?" (길면 앞의 것)
- `videos/token_reduction/token_reduction.py`의 `lineage_timeline()` 구조를 그대로 가져와요.

내레이션(초안): "어텐션은 볼 게 없을 때 어디로 갈까요? 지난 영상에서 어텐션 점수로 토큰을 고르다 보면 엉뚱한 토큰이 뽑힐 수 있다고 했죠. 그 이유 중 하나인 어텐션 싱크의 계보를 따라가 볼게요."

## 2 · `MustSumToOne`: 합은 항상 1 (~18초)

| 시간 | 화면 |
| --- | --- |
| 0.0–1.0 | 제목 **softmax always sums to 1** |
| 1.0–5.0 | 한 query의 점수 6개 → softmax → 막대 6개, 옆에 "= 1" |
| 5.0–9.0 | 점수가 전부 낮아짐(볼 게 없음) → 그래도 막대 합은 1. 막대가 고르게 퍼짐 |
| 9.0–13.0 | 6×6 causal 마스크(위 삼각형 회색). 첫 열만 모든 행에서 보임 → 첫 열 테두리 노랑 |
| 13.0–18.0 | 남는 어텐션이 첫 열로 몰림 → 첫 토큰 열이 밝아짐. 첫 토큰의 value는 거의 0 → 출력은 거의 그대로 |

- 라벨: "= 1", "causal", `<s>`만 써요.
- 숫자는 numpy로 실제 softmax 계산.
- value ≈ 0은 "쓰레기통에 버리면 출력에 아무것도 안 더해진다"는 뜻으로 작은 0 칸으로만 보여요.

내레이션(초안): "어텐션의 마지막 단계는 softmax예요. softmax는 합이 항상 1이에요. 그래서 지금 볼 게 하나도 없는 헤드도, 어텐션을 어딘가에 나눠 줘야 해요. 아무 데나 주면 출력이 흐트러지니까, 줘도 티가 안 나는 쓰레기통이 필요해요. LLM은 앞만 볼 수 있는데, 모든 토큰이 볼 수 있는 자리는 맨 첫 토큰 하나뿐이에요. 그래서 첫 토큰이 쓰레기통이 돼요."

## 3 · `StreamingSink`: 첫 토큰을 빼면 무너진다 (~22초)

| 시간 | 화면 |
| --- | --- |
| 0.0–1.0 | 제목 **StreamingLLM (2023)** |
| 1.0–5.0 | 층 막대 여러 개 옆에 히트맵. 아래 두 층은 고르게, 그 위 층은 첫 열만 밝음 |
| 5.0–10.0 | 긴 토큰 줄 위로 창(window)이 미끄러짐. 첫 토큰이 창 밖으로 나가는 순간 → 빨간 "5,158" |
| 10.0–15.0 | 앞의 4칸을 고정해 두고 창만 미끄러짐 → "5.40" (4 + 1020) |
| 15.0–19.0 | 앞 4칸이 "\n"으로 바뀜 → "5.60". 내용이 아니라 자리가 중요 |
| 19.0–22.0 | 맨 앞에 회색 "sink" 칸 하나(학습 때 넣는 전용 토큰) → 정지 |

- 라벨: "5,158", "5.40", "5.60", "4 + 1020", "sink"만 써요. 출처 `Llama-2-13B (PG19)` 왼쪽 아래.
- 4백만 토큰, 22.2배 속도는 내레이션에서만.

내레이션(초안): "2023년 StreamingLLM 논문은 LLM의 어텐션 지도를 그려 봤어요. 아래 두 층을 빼면, 거의 모든 층과 헤드가 첫 토큰을 엄청 봐요. 이걸 어텐션 싱크라고 불렀어요. 긴 글을 읽으려고 최근 토큰만 창으로 남기면, 첫 토큰이 밀려나는 순간 모델이 무너져요. 그런데 맨 앞 네 토큰만 남겨 두면 다시 멀쩡해요. 그 네 토큰을 줄바꿈으로 바꿔도 괜찮아요. 내용이 아니라 맨 앞이라는 자리가 중요한 거예요. 이렇게 4백만 토큰까지 읽었어요."

## 4 · `MassiveActivations`: 첫 토큰 안의 거대한 숫자 (~18초)

| 시간 | 화면 |
| --- | --- |
| 0.0–1.0 | 제목 **Massive Activations (2024)** |
| 1.0–5.0 | 토큰 6개의 hidden state를 세로 막대 그래프로. `<s>`와 "." 칸에서 특정 차원 하나가 위로 솟음 "2,622" (나머지 "0.2") |
| 5.0–9.0 | 층을 따라가면 층 2에서 갑자기 생기고 끝까지 거의 같은 값 |
| 9.0–13.0 | 그 숫자를 0으로 → 빨간 X, "68.9 → 36.8". 평균값으로 → "68.9" 그대로 |
| 13.0–18.0 | 그 숫자가 첫 토큰의 key를 특별하게 만들고 → 모든 query의 어텐션이 그쪽으로 (2장의 첫 열이 다시 밝아짐) |

- 라벨: "2,622", "0.2", "→ 0", "→ mean", 숫자 두 개. 출처 `LLaMA2-7B` 왼쪽 아래.
- "입력과 상관없이 고정된 bias"가 핵심. 막대는 입력 문장을 바꿔도 같은 높이.

내레이션(초안): "2024년 Massive Activations 논문은 그 첫 토큰 안을 들여다봤어요. 보통 값은 0.2 정도인데, 몇몇 차원만 2천이 넘어요. 첫 토큰과 마침표 같은 곳에서, 두 번째 층부터 갑자기 생겨서 끝까지 거의 그대로예요. 이 숫자 네 개를 0으로 지우면 모델이 무너지고, 평균값으로 바꾸면 멀쩡해요. 입력과 상관없는 고정된 값, 일종의 bias라는 거죠. 이 거대한 값이 첫 토큰을 어텐션의 쓰레기통으로 만들어요."

## 5 · `ViTRegisters`: 이미지에선 하늘이 쓰레기통 (~22초)

| 시간 | 화면 |
| --- | --- |
| 0.0–1.0 | 제목 **ViT Registers (2023)** |
| 1.0–5.0 | 고양이 4×4 패치 + CLS. CLS 어텐션 지도: 얼굴이 밝은데, 하늘 패치 1칸이 이상하게 튐 (빨강) |
| 5.0–9.0 | 패치마다 노름 막대 → 그 칸만 10배 "~2%" "> 150" |
| 9.0–13.0 | 그 칸이 아는 것: 이미지 전체(분류 ✓), 자기 위치·픽셀(✗) |
| 13.0–18.0 | 입력 줄 끝에 회색 빈 칸 4개 "registers" → 다시 계산 → 튀던 칸이 사라지고 지도가 깨끗해짐. 회색 칸이 대신 밝아짐 |
| 18.0–22.0 | 출력에서 레지스터 4칸은 버려짐 → 정지 |

- 라벨: "~2%", "10×", "registers", "4"만 써요. 출처 `DINOv2` 왼쪽 아래.
- ViT는 양방향이라 "모두가 보는 첫 토큰"이 없어요. 그래서 정보가 적은 배경 패치를 쓰레기통 겸 메모장으로 써요.
- 큰 모델(ViT-L 이상), 학습 1/3 이후, 중간 층에서 생긴다는 건 내레이션 한 줄.

내레이션(초안): "이미지에서도 같은 일이 생겨요. 2023년 이 논문은 DINOv2, CLIP 같은 큰 ViT의 어텐션 지도에 이상한 점이 튀는 걸 발견했어요. 대부분 하늘 같은 배경 패치예요. 이 패치들은 다른 패치보다 값이 열 배쯤 크고, 전체의 2% 정도예요. ViT에는 모두가 보는 첫 토큰이 없으니까, 정보가 별로 없는 배경 패치를 쓰레기통 겸 메모장으로 쓰는 거예요. 그래서 논문은 빈 토큰 네 개를 따로 넣어 줬어요. 레지스터예요. 그러면 모델이 그 칸을 대신 쓰고, 어텐션 지도가 깨끗해져요. 레지스터는 출력에서 그냥 버려요."

## 6 · `SinkSlot`: 쓰레기통 자리를 식에 넣기 (~16초)

| 시간 | 화면 |
| --- | --- |
| 0.0–1.0 | 제목 **softmax + 1 (2023) · gpt-oss (2025)** |
| 1.0–5.0 | 2장의 softmax 막대 6개 "= 1". 분모에 "+ 1"이 붙음 |
| 5.0–10.0 | 점수가 모두 낮아지면 → 막대가 전부 거의 0까지 내려감 "< 1". 남는 몫은 오른쪽의 빈 칸 "nothing"으로 |
| 10.0–16.0 | gpt-oss: 헤드마다 다른 높이의 빈 칸(학습된 싱크). 첫 토큰 열이 더는 밝지 않음 |

- 라벨: "+ 1", "= 1", "< 1", "nothing"만 써요. 출처 2023은 Evan Miller 블로그 "Attention Is Off By One", 2025는 gpt-oss model card.
- StreamingLLM의 sink 토큰, Massive Activations의 명시적 bias(k′, v′), ViT 레지스터도 다 같은 생각("쓰레기통 자리를 따로 주기")이라고 내레이션으로 묶어요.

내레이션(초안): "그렇다면 쓰레기통을 아예 식에 넣으면 어떨까요? 2023년 한 블로그 글은 softmax 분모에 1만 더하자고 했어요. 그러면 볼 게 없을 때 합이 1보다 작아져도 돼요. 아무것도 안 보는 게 가능해지는 거죠. 2025년 gpt-oss는 헤드마다 이 몫을 학습해요. 앞에서 본 싱크 토큰, 레지스터도 사실 같은 생각이에요. 쓰레기통 자리를 따로 만들어 주는 거예요."

## 7 · `GatedAttention`: 문을 닫으면 된다 (~16초)

| 시간 | 화면 |
| --- | --- |
| 0.0–1.0 | 제목 **Gated Attention (2025)** |
| 1.0–5.0 | 어텐션 블록: softmax → × V → 출력. 출력 화살표 위에 밸브(sigmoid gate) |
| 5.0–9.0 | 볼 게 없는 헤드: 밸브가 닫힘 → 출력 0. 어텐션 막대는 굳이 첫 토큰에 몰리지 않음 |
| 9.0–14.0 | 히트맵 비교: 첫 열 "46.7%" → "4.8%" |
| 14.0–16.0 | 정지 |

- 라벨: "gate", "46.7%", "4.8%"만 써요. 출처 `1.7B dense · 15B MoE, 3.5T tokens` 왼쪽 아래.
- 긴 문맥 성능이 좋아진 건(RULER +10점 이상) 내레이션 한 줄.

내레이션(초안): "2025년 Qwen 팀은 다른 길을 택했어요. 어텐션 출력에 헤드마다 문을 하나 달았어요. 볼 게 없으면 문을 닫으면 되니까, 쓰레기통이 필요 없어요. 실제로 첫 토큰에 가던 어텐션이 46.7%에서 4.8%로 줄었고, 긴 글도 더 잘 읽게 됐어요."

## 8 · `SinkRecap`: 어디서, 어떻게 (~12초)

| 시간 | 화면 |
| --- | --- |
| 0.0–2.0 | 오프닝 타임라인이 다시 나타남 |
| 2.0–3.6 | 2×3 지도: 세로 "LLM", "ViT". 가로 "accidental sink", "a seat for it", "no sink needed" |
| 3.6–7.5 | 그림이 자리로: StreamingLLM · Massive Activations (LLM · accidental) / sink 토큰 · softmax + 1 · gpt-oss (LLM · seat) / Gated Attention (LLM · none) / 배경 패치 아티팩트 (ViT · accidental) / Registers (ViT · seat) |
| 7.5–12.0 | ViT · none 칸은 비어 있음 → 물음표. 정지 |

내레이션(초안): "정리하면, softmax는 합이 1이라서 남는 어텐션이 어딘가로 가야 해요. 처음엔 첫 토큰이나 배경 패치가 우연히 쓰레기통이 됐고, 그다음엔 자리를 따로 만들어 줬고, 이제는 쓰레기통이 필요 없게 만들고 있어요. 이미지 쪽은 아직 레지스터까지 왔어요. 그러니까 어텐션 점수가 높다고 꼭 중요한 건 아니에요."

---

## 재사용할 것
- `videos/token_reduction/token_reduction.py`: `lineage_timeline()` 구조, `scene_title`, `source_tag`, `thumb`, `cat_patch_pixels`
- `videos/cls_lineage/cls_lineage.py`: `token`, `cls_chip`, `vlm_cat_colors`, 색 상수
- `videos/transformer/transformer_basics.py`: `CausalMask`의 마스크 그림, softmax 장면

## 확인한 사실 (논문 본문, 2026-12-30)
- ✅ StreamingLLM (arXiv 2309.17453): "a surprisingly large amount of attention score is allocated to the initial tokens, irrespective of their relevance". 원인 "Softmax operation, which requires attention scores to sum up to one", 첫 토큰은 "visible to almost all subsequent tokens". "Beyond the bottom two layers, the model heavily attends to the initial token across all layers and heads" (Llama-2-7B). Llama-2-13B PG19: window 0 + 1024 → PPL 5,158.07, 4 + 1020 → 5.40, 4 "\n" + 1020 → 5.60. "four initial tokens ... suffices". 최대 4백만 토큰, 22.2배 속도. 학습 때 "a single sink token" 하나로 충분(160M 모델)
- ✅ Massive Activations (arXiv 2402.17762, COLM 2024): "e.g., 100,000 times larger" (초록). LLaMA2-7B 표: 최대 2,622, 중앙값 0.2. 차원 1415, 2533. 첫 토큰과 첫 "." 또는 "\n". "first appear in layer 2 and remain nearly constant values until layer 30". 네 개를 0으로 → 평균 68.95% → 36.75%, PPL inf. 평균값으로 → 68.94%. "fixed but crucial bias terms". 명시적 attention bias(k′, v′)를 넣으면 사라짐(GPT-2 실험)
- ✅ ViT Registers (arXiv 2309.16588): 배경의 high-norm 토큰, "around 2%", "roughly 10x higher norm", 노름 150 기준. DeiT-III, OpenCLIP, DINOv2에서 보이고 DINO(v1)엔 없음. ViT-L 이상, 학습 1/3 이후, 중간 층. 위치 정확도 41.7 → 22.8, 분류 65.8 → 69.0 (전역 정보는 있고 지역 정보는 없음). 레지스터는 끝에서 버림, 아티팩트 사라짐, 지도 매끄러움. DINOv2 물체 찾기(LOST) 35.3 → 55.4. "one register is sufficient to remove artefacts"
- ✅ Evan Miller "Attention Is Off By One" (2023.7): 분모에 1을 더함, "lets the vector as a whole tend to zero"
- ✅ gpt-oss model card (2025.8): "Each attention head has a learned bias in the denominator of the softmax", "pay no attention to any tokens"
- ✅ Gated Attention (arXiv 2505.06708, 2025.5): SDPA 뒤 헤드별 sigmoid gate. 첫 토큰 어텐션 평균 46.7% → 4.8%. 1.7B dense, 15B MoE(2.54B 활성), 3.5T 토큰. 긴 문맥 RULER 10점 이상 향상

## 확인해야 할 사실
- 레지스터 개수 "4" (HTML 렌더링이 "44"로 깨져 보였음. 요약에는 4)
- StreamingLLM, Registers의 학회(ICLR 2024)와 Registers의 상, Gated Attention의 NeurIPS 2025 상 (화면에는 arXiv 연도만 써서 영상엔 필요 없음)
- Massive Activations의 ViT 부분(CLIP ViT-L, DINOv2-reg에서 레지스터에 생긴다는 내용): 4장이나 5장에서 한 줄 쓸 때만 확인
- Gated Attention의 massive activation 감소 숫자(1053 → 94): 쓸 때만 확인

## 일부러 뺀 것 (곁가지)
- 양자화(quantization)와 이상치(outlier) 문제: massive activation이 양자화를 어렵게 하는 이야기
- KV cache 압축 방법들 (H2O 등 heavy hitter)
- 싱크가 왜 하필 그 차원인지에 대한 이론적 분석들
- 비전 쪽 후속 연구(레지스터 없이 학습 후 고치기 등)
