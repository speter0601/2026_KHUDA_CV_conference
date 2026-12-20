# 2026_KHUDA_CV_conference
for khuda_cv conference datasets, and for developers 

## 구조
| 경로 | 내용 |
|---|---|
| `docs/datasets.md` | 얼굴 데이터셋 후보 목록 (용도·라이선스·접근 방법) |
| `datasets/` | 데이터 원본 위치 (git 제외, README만 포함) |
| `scripts/download_datasets.py` | 데이터셋 다운로드 스크립트 |
| `docs/pipeline.md` | 모델/오픈소스 선택과 전체 개발 파이프라인 |
| `khuda_cv/face.py` | 랜드마크·머리 자세·왼얼/오얼 판별·비대칭 특징 (공용 모듈) |
| `demo/live_side.py` | 실시간 웹캠 왼얼/오얼 데모 |
| `scripts/eval_pose_biwi.py` | BIWI 정답으로 yaw/pitch/roll·좌우 판별 검증 |
| `scripts/extract_features.py` | 이미지 폴더 → 얼굴 특징 CSV |

## 실시간 데모 실행 (macOS)
```bash
cd ~/Desktop/2026_KHUDA_CV          # 이 리포를 받은 폴더
source .venv/bin/activate
pip install -r requirements.txt
python demo/live_side.py            # 첫 실행 때 모델(3.7MB)을 models/에 자동 다운로드
```
VS Code: 실행 및 디버그(⇧⌘D) → "실시간 왼얼/오얼 데모" → ▶.
카메라가 안 열리면 시스템 설정 > 개인정보 보호 및 보안 > 카메라에서 VS Code 허용 후 재시작.
키: `q` 종료, `m` 거울 보기, `space` 현재 프레임과 특징을 `outputs/captures/`에 저장.
