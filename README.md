# 2026_KHUDA_CV_conference
for khuda_cv conference datasets, and for developers 

## 받아서 쓰기
**Code → Download ZIP** 으로 받아 압축을 풀거나 clone 해서 **OneDrive 밖**(예: `C:\khuda`)에 둔다. 파이썬 3.10 이상이 필요하다.

| 하려는 것 | 윈도우 | 맥 (터미널) |
|---|---|---|
| 프로그램만 보기 | `왼얼오얼 실행.bat` 더블클릭 | `python3 -m http.server 8000 --bind 127.0.0.1` 뒤에 http://localhost:8000/web/ |
| 데이터셋까지 받기 | `데이터셋 받기 (6.4GB).bat` 더블클릭 | `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/python scripts/download_datasets.py all` |

- 데이터셋은 여기에 들어 있지 않고 각자 원래 출처에서 받는다. London, SCUT-FBP5500, BIWI 는 자동이다. MEBeauty 는 본인 계정으로 약관에 동의해야 하고, K-Face 는 AI Hub 에 본인이 신청해야 한다.
- 파이썬 패키지까지 디스크를 약 15GB 쓴다.
- 받은 뒤 검증 다시 하기: `.venv\Scripts\python scripts\validate_london.py turn`, 이어서 `region`, `swap`, `report`

## 구조
| 경로 | 내용 |
|---|---|
| `docs/datasets.md` | 얼굴 데이터셋 후보 목록 (용도·라이선스·접근 방법) |
| `datasets/` | 데이터 원본 위치 (git 제외, README만 포함) |
| `scripts/download_datasets.py` | 데이터셋 다운로드 스크립트 |
| `docs/pipeline.md` | 모델/오픈소스 선택과 전체 개발 파이프라인 |
| `khuda_cv/face.py` | 랜드마크·머리 자세·왼얼/오얼 판별·비대칭 특징 (공용 모듈) |
| `khuda_cv/scorer.py`, `crop.py` | 매력도 점수 모델 (정렬 크롭 → CLIP → 회귀, 좌우 반전 평균) |
| `khuda_cv/judge.py` | 같은 각도끼리 왼얼 vs 오얼 점수 비교 → 왼얼사/오얼사 판정 |
| `scripts/train_scorer.py` | SCUT-FBP5500 평점으로 점수 헤드 학습 |
| `demo/live_side.py` | 실시간 웹캠 왼얼사/오얼사 판정 데모 |
| `demo/side_coach.py` | **판정 프로그램**: 정면 스캔 → 양쪽 돌리기 (+ 고른 셀카) → "당신은 왼얼사입니다" (`docs/side_coach.md`) |
| `demo/fix_light.py`, `khuda_cv/lighting.py` | 셀카 조명 진단 → 라이트룸 프리셋(.xmp) (`docs/lighting.md`) |
| `scripts/exp_light_correction.py` | 옆빛이 점수·왼오 차이에 주는 영향과 보정 효과 실험 |
| `scripts/eval_pose_biwi.py` | BIWI 정답으로 yaw/pitch/roll·좌우 판별 검증 |
| `scripts/extract_features.py` | 이미지 폴더 → 얼굴 특징 CSV |
| `scripts/analyze_sides.py` | 다각도 데이터로 사람별 왼얼/오얼 판정, RQ1·RQ2 예비, 재판정 안정성 |
| `scripts/exp_backbones.py` | 점수 백본 비교 (CLIP vs DINOv2) |
| `scripts/exp_pointnet.py` | 랜드마크 점구름(PointNet) vs 좌표 Ridge vs 기하 특징 |
| `khuda_cv/kface.py` | K-Face 파일 이름 읽기 (사람·착용·조명·표정·카메라). 샘플은 1명 × 착용 6조건 |
| `scripts/run_kface_full.py` | **K-Face 전체 데이터 한 줄 분석** (RQ1·V5·RQ2, 함수 검증, 반쪽 비교) |
| `scripts/halfonly_compare.py`, `retrain_half_heads.py` | 데이터 증강 비교: 반쪽만 vs 반쪽 합성 (재학습 포함) |
| `ios/` | 아이폰 앱: 판정부터 추천 각도 촬영까지 (`ios/README.md`) |
| `scripts/validate_celeb.py`, `validate_celeb_compare.py` | 알려진 왼얼사·오얼사 연예인으로 외부 확인 ([결과](docs/celebrity_check.md)) |
| `scripts/export_ios.py` | 아이폰 앱용 모델·파라미터 내보내기 |
| `docs/scoring_function.md` | **기준 채점 함수**: 판정 식, 이전과 달라진 점, 버전별 적용 상태 |
| `docs/dev_log.md` | 개발 일지 (날짜별 결정·실패·해결·수치) |
| `docs/capture_protocol.md` | 팀 캡처·설문 절차 (V2, V3(c), V5, RQ4) |

## 판정 프로그램 실행

```bash
python demo/side_coach.py                                # 웹캠
python demo/side_coach.py --selfies ~/Pictures/잘나온셀카  # 고른 셀카도 근거로
```
화면 지시(정면 → 왼뺨 → 오른뺨)를 따르면 결과가 나옴. `a` 키로 조명을 바꿔 한 번 더 측정하면 합산. 설명: `docs/side_coach.md`.
필요한 `models/scorer.npz`, `models/side_function.json` 은 들어 있다.

## 윈도우 (PowerShell)

Python 3.11 을 설치한 뒤 리포 폴더에서:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe demo/side_coach.py --pick-camera
```

`--pick-camera` 는 하이픈(-) 두 개. 긴 줄표(—)로 바뀌면 실행되지 않음.

## K-Face 전체 데이터 분석

```bash
python scripts/run_kface_full.py --data datasets/pose/K-Face/full --lights 1,8,15,22,29 --dry-run  # 할 일·예상 시간 확인
python scripts/run_kface_full.py --data datasets/pose/K-Face/full                                  # 전체 (맨얼굴 S001 기본)
```
결과는 `outputs/kface_full/` (`kface_summary.json`: 사람별 왼얼/오얼 판정, 조명 효과, 공통 방향 vs 개인차).

## 실시간 데모 실행 (macOS)
```bash
cd ~/Desktop/2026_KHUDA_CV          # 이 리포를 받은 폴더
source .venv/bin/activate
pip install -r requirements.txt
python demo/live_side.py            # 첫 실행 때 모델(3.7MB)을 models/에 자동 다운로드
```
VS Code: 실행 및 디버그(⇧⌘D) → "실시간 왼얼/오얼 데모" → ▶.
카메라가 안 열리면 시스템 설정 > 개인정보 보호 및 보안 > 카메라에서 VS Code 허용 후 재시작.
점수 모델 헤드(`models/scorer.npz`, CLIP B/16 + SCUT·MEBeauty)는 들어 있다 (웹 앱 `web/model/side_data.json` 과 같은 값). 다시 만들려면 `python scripts/train_scorer.py` (CPU 30분 이상). 1차 모델과 비교: `python demo/live_side.py --head models/scorer_scut_clip_b32.npz`.
사용법: 화면을 보며 고개를 좌우로 천천히(7~35°) 돌리면 양쪽 15프레임 이상 모인 뒤 "판정: 왼얼사/오얼사"가 뜸.
키: `q` 종료, `r` 판정 초기화, `m` 거울 보기, `space` 현재 프레임·특징·점수를 `outputs/captures/`에 저장.
