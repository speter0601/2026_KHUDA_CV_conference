# 개발 파이프라인 · 모델 선택

목표: 셀카 얼굴의 기하 특징으로 "왼얼/오얼 중 어느 쪽이 더 잘 나오는가"를 수치로 판단하고,
최종적으로 사람별 최적 각도를 실시간으로 안내한다.

## 1. 모델 · 오픈소스 선택

| 역할 | 선택 | 이유 | 대안(비교용) |
|---|---|---|---|
| 얼굴 랜드마크 + 머리 자세 | **MediaPipe Face Landmarker** (478개 3D 점 + 4x4 변환행렬) | 맥 CPU 실시간, 설치 `pip` 한 줄, 아이폰(서비스)에도 같은 모델 있음, Apache-2.0 | 6DRepNet(자세 전용, 더 정확), InsightFace 2D106, dlib 68 |
| 자세 검증 | BIWI 정답(yaw/pitch/roll) | 이미 받아 둠 | AFLW2000-3D (보류) |
| 정답 점수(매력도) | SCUT-FBP5500, MEBeauty 사람 평점 | 사람 점수가 이미 있음 | 미학 모델 점수(LAION aesthetic 등) → 일부 설문으로 검증 |
| 채점 함수 | 선형 혼합효과 모델 (`statsmodels` MixedLM) | 해석 가능 + 사람별 차이(랜덤효과) 분리 | Ridge/GAM, LightGBM(성능 상한 비교용) |
| 데모 | OpenCV 창 + Pillow(한글) | VS Code에서 바로 실행 | Streamlit/웹 |

BIWI 2명 24장 사전 확인 (2026-12-20): 검출 22/24, yaw MAE 2.5°, pitch 4.0°, roll 3.2°, 왼얼/오얼 방향 19/19 정답.
전체 검증은 `python scripts/eval_pose_biwi.py --step 10`.

## 2. 용어 · 부호 규칙
- **왼얼** = 본인 기준 왼쪽 뺨이 카메라에 더 보이는 사진 (고개를 본인 오른쪽으로 돌림). yaw > 0.
- **오얼** = 반대. yaw < 0. |yaw| < 7°는 정면.
- 각도 구간(임시): 정면 <7°, 살짝 7–20°, 중간 20–35°, 많이 ≥35°. 3단계에서 데이터로 다시 정함.
- 입력은 반전하지 않은 원본 이미지. 거울 반전 저장된 셀카는 `mirrored=True`.

## 3. 파이프라인

```
① 데이터 수집 → ② 특징 추출 → ③ 정답 점수 → ④ 채점 함수 → ⑤ 검증 → ⑥ 데모/서비스
```

| 단계 | 하는 일 | 입력 → 출력 | 코드 | 상태 |
|---|---|---|---|---|
| ① 수집 | 공개 데이터 + 팀원 셀카(같은 사람, 여러 yaw) | 이미지 | `scripts/download_datasets.py`, 데모 `space` 캡처 | 공개 3종 받음 |
| ② 특징 | yaw/pitch/roll, 얼굴 위치·크기, 비대칭 지수, 눈 크기 L/R, 입꼬리 L−R | 이미지 → CSV | `khuda_cv/face.py`, `scripts/extract_features.py` | ✅ |
| ③ 정답 | **2차 점수 모델: SCUT+MEBeauty** (CLIP ViT-B/16 임베딩 + Ridge). 시험 Pearson SCUT 0.902 · MEBeauty 0.790 · 돌린 얼굴 0.774. 팀 설문(V3(c))으로 추가 검증 예정 | 이미지 → 점수 | `khuda_cv/scorer.py`, `scripts/train_scorer.py` | ✅ 1차 |
| ④ 채점 함수 | `score ~ yaw + yaw² + pitch + asym + asym×yaw + … + (1 + yaw ∣ person)` | 특징+점수 → 계수 | 예정 `scripts/fit_scorer.py` | ⬜ |
| ⑤ 검증 | 미사용 인물로 순위상관(Spearman), 사람별 "좋은 쪽" 맞힘률, 최소 n 실험(1,3,5,10,20장) | 계수 → 지표 | 예정 `scripts/validate.py` | ⬜ |
| ⑥ 데모 | 실시간: 랜드마크 → 각도 → 프레임 점수 → 같은 각도끼리 왼얼 vs 오얼 평균 비교 → **왼얼사/오얼사 판정** | 웹캠 → 화면 | `demo/live_side.py`, `khuda_cv/judge.py` | ✅ 1차(판정) |

### 핵심 연구 질문과 연결 (번호는 연구과정.md와 동일)
- **RQ1 (얼사는 존재하나?)** 사람별 D = 같은 |yaw| 구간에서 왼얼 평균 − 오얼 평균 점수. D ≠ 0인 사람 비율 + 부호 검정. → `scripts/analyze_sides.py`
- **RQ2 (모두 같은 쪽인가, 사람마다인가?)** 혼합효과 `score ~ s + |yaw| + (1 + s ∣ 사람)`: 고정효과 s = 공통 쏠림, 랜덤기울기 분산 = 개인차. → `scripts/analyze_sides.py`
- **RQ3 (무엇이 결정하나?)** `비대칭 × yaw` 상호작용 항 + 미사용 인물로 좋은 쪽 맞히기. → ④ 채점 함수 (예정)
- **RQ4 (내가 믿는 얼사가 맞나?)** 본인 응답 vs 측정 D 부호 일치율. → [capture_protocol.md](capture_protocol.md) 3절

검증 V1~V6과 실제 수치는 [dev_log.md](dev_log.md), 촬영·설문 절차(V2, V3(c), V5)는 [capture_protocol.md](capture_protocol.md).

### 데이터 주의
- SCUT/MEBeauty는 대부분 정면 → 각도 효과(④의 yaw 항)는 **같은 사람 다각도 데이터**(BIWI, K-Face, 팀 셀카)가 필요.
  SCUT/MEBeauty는 비대칭·위치 등 "정면에서의 미학 특징" 학습용.
- 비대칭 지수는 |yaw| < 20°에서만 계산. Face Mesh는 대칭 쪽으로 규제돼 실제보다 작게 나오므로, 정면 사진 한 장으로 사람별 고정값을 만들어 쓰는 방식 권장.
- 데이터 원본·캡처 사진은 git에 올리지 않음 (`datasets/`, `outputs/` 제외).

### 판정 방식 (1차)
- 프레임 점수 = (원본 점수 + 좌우 반전 점수) / 2 → 모델의 좌우 편향 제거, 남는 좌우 차이는 얼굴 비대칭에서만 나옴
- |yaw| 7~35°, |pitch| < 20° 프레임만, 5° 구간마다 왼얼 평균 − 오얼 평균 → 가중 평균 = 차이
- 연속 프레임 상관을 고려해 유효 표본 n/5로 z 계산, |z| < 2 또는 |차이| < 0.05점이면 "차이 거의 없음"
- 한계: SCUT는 거의 정면(|yaw| 95% < 10°) → 돌린 얼굴 점수는 외삽. 다각도 데이터(K-Face, 팀 캡처)와 설문으로 검증 필요

## 4. 다음 할 일 (순서)
1. 맥에서 데모 실행 확인 + `eval_pose_biwi.py` 전체 검증 수치 기록
2. 팀원 5명 × yaw −45°~+45° 캡처 (데모 `space`, 각도 구간별 3장 이상)
3. `extract_features.py`로 SCUT/MEBeauty 특징 CSV
4. 정답 점수 정하기 (사람 평점 vs 미학 모델 vs 설문) → `fit_scorer.py`
