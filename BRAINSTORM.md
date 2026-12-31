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
- RoPE 늘리기 계보: Position Interpolation → NTK-aware → YaRN → 큰 base (Llama 3, Qwen2). "학습한 길이보다 긴 글을 어떻게 읽나?"
- KV cache 계보: MHA → MQA → GQA → MLA (DeepSeek-V2). "토큰마다 기억할 걸 어떻게 줄이나?"
- 언어 쏠림(hallucination) 계보: POPE → VCD → OPERA → … "모델은 왜 사진에 없는 걸 말하나?"
- 영상 토큰: 프레임 → 시간 축 2프레임 패치(Qwen2-VL) → 프레임 줄이기

## 지금 VLM 영상에서 남은 아이디어
- (VLM 영상에서는 뺌) CLIP이 CLS 벡터를 캡션 벡터와 맞추도록 학습된다는 내용은 아이디어 A 영상에서 다루기
- (VLM 영상에서는 뺌) CLIP 단독 영상에서 다루기: 336×336 입력, 패치 14 → 336/14 × 336/14 = 576 토큰
