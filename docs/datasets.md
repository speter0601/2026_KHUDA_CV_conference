# 얼굴 데이터셋 목록 (셀카 채점 함수용)

> 2026-12-20 정리 · ⚠️ = 원문 확인 필요 · 전부 **연구/비상업용** 조건이 기본이라 학술제엔 OK, 앱 상용화엔 불가

## 우선순위 요약
| 역할 | 1순위 | 이유 |
|---|---|---|
| 정답 점수 (매력도) | **SCUT-FBP5500 + MEBeauty** | 사람이 매긴 점수가 이미 있음. 동양(SCUT) + 다인종(MEBeauty) |
| 같은 사람 여러 각도 | **BIWI + K-Face(AI Hub)** | 한 사람의 yaw 변화별 비교 → 오얼사/왼얼사 검증에 필수 |
| 포즈·3D 랜드마크 검증 | **AFLW2000-3D / 300W-LP** | yaw/pitch/roll 정답 → 우리 특징 추출기 오차 측정 |
| 실제 셀카 분포 | **UCF Selfie dataset** | 진짜 셀카 + 인기도 점수 |

## A. 이미 "점수"가 측정된 데이터셋 (정답 점수)
| 데이터셋 | 규모 / 구성 | 측정값 | 접근 |
|---|---|---|---|
| SCUT-FBP5500 | 5,500장 (아시아 4,000 / 백인 1,500, 남녀) | 60명이 매긴 1~5점 매력도, 86개 랜드마크 | [GitHub](https://github.com/HCIILAB/SCUT-FBP5500-Database-Release) (Google Drive 링크), [HF 미러](https://huggingface.co/MnLgt/scut-fbp5500) · 비상업 연구용 |
| MEBeauty | 약 2,550장, 6개 인종, in-the-wild | 다수 평가자 매력도 점수 ⚠️규모 | [HF](https://huggingface.co/datasets/dr-irina-lebedeva/MEBeauty) |
| SCUT-FBP | 500장 아시아 여성 | 매력도 1~5점 | [논문](https://arxiv.org/pdf/1511.02459) · 신청 |
| Chicago Face Database | 다인종 수백 명, 정면 | 매력도 등 평가 + 얼굴 측정치 ⚠️ | 공식 사이트 신청, 연구용 무료 |
| CelebA | 202k장, 1만 명 | 40개 속성(“Attractive” 이진), 5 랜드마크 | 공식 Google Drive · 비상업 |

## B. 같은 사람 · 여러 각도 (+포즈 정답)
| 데이터셋 | 규모 / 구성 | 측정값 | 접근 |
|---|---|---|---|
| BIWI Kinect Head Pose | 약 20명, 15k 프레임 | yaw/pitch/roll 정답 | Kaggle/공식 · 연구용 |
| K-Face (AI Hub 한국인 안면 이미지) | 한국인 다수, 각도·조명·표정 변화 ⚠️규모 | 각도 라벨 | [AI Hub](https://aihub.or.kr) 가입 후 신청 (내국인) |
| CAS-PEAL | 중국인 1,000명+, 포즈·조명 | 포즈 구분 | 신청서 제출 ⚠️ |
| Multi-PIE | 337명, 15개 시점 | 시점 라벨 | CMU 유료 라이선스 → 비추천 |

## C. 포즈 · 3D 랜드마크 정답
| 데이터셋 | 측정값 | 비고 |
|---|---|---|
| 300W-LP | 61k 합성 다각도, 3DMM 파라미터·68 랜드마크 | 6DRepNet 등 학습용 표준 |
| AFLW2000-3D | 2,000장, 3D 68 랜드마크 + yaw/pitch/roll | 포즈 평가 표준 |
| WFLW | 10k장, 98 랜드마크 | 2D 랜드마크 정밀도 |

## D. 대규모 in-the-wild (점수 없음 → 미학 모델로 점수 생성)
| 데이터셋 | 특징 | 라이선스 |
|---|---|---|
| UCF Selfie | 46,836장 셀카, 36개 속성 + 인기도 점수 | [공식](https://www.crcv.ucf.edu/research/data-sets/selfie/) · 연구용 |
| FairFace | 108k장, 인종 균형 7그룹 | CC BY 4.0 |
| FFHQ | 70k 고화질 | CC BY-NC-SA |
| UTKFace | 20k장, 나이·성별·인종 | 비상업 연구용 |

## 쓰는 법 (파이프라인 연결)
1. **정답 점수**: SCUT-FBP5500 + MEBeauty 사람 점수로 미학 모델 학습/보정 → 이 모델로 B·D에 점수 부여
2. **특징 추출**: 모든 이미지에 MediaPipe로 yaw/pitch/roll·랜드마크·비대칭 지수 계산 (C로 오차 검증)
3. **오얼사/왼얼사 검증**: B(같은 사람 여러 yaw)에서 비대칭×yaw 상호작용 회귀, 사람 단위 분할
4. **주의**: 셀카 좌우 반전 통일, 데이터셋 간 점수 스케일 정규화(사람·데이터셋별 z-score)
