# 왼얼사/오얼사 판정 웹 버전

`demo/side_coach.py` 를 설치 없이 브라우저에서 쓰는 버전. 카메라 영상은 브라우저 안에서만 계산하고 전송하지 않는다.

- 내 컴퓨터에서 열기: 리포 폴더에서 `python -m http.server 8000` → http://localhost:8000/web/ (파일을 더블클릭하면 안 열림)
- 권장: 노트북의 최신 크롬·엣지. WebGPU 가 있으면 빠르고, 없으면 CPU 로 계산 (`?cpu` 를 붙이면 CPU 강제)

| 파일 | 하는 일 |
|---|---|
| `app.js` | 화면, 카메라, 셀카 분석 |
| `face.js` | 각도, 정렬 크롭, 반쪽 합성, 좌우 특징 (`khuda_cv/face.py`, `crop.py`, `halfface.py`) |
| `coach.js` | 단계 진행, 근거 합산, 판정 (`khuda_cv/coach.py`, `judge.py`) |
| `scorer-worker.js` | 점수 모델(CLIP ViT-B/16) 실행 |
| `coi-sw.js` | CPU 여러 코어를 쓰기 위한 헤더 추가 |
| `model/` | `scripts/export_web.py` 가 만든 모델 파일 + MediaPipe 얼굴 모델 |
| `lib/` | onnxruntime-web 1.31.1 (MIT), @mediapipe/tasks-vision 1.5.0 (Apache-2.0) |

## 파이썬 버전과 비교 (BIWI 3명)
- 각도 차이 최대 0.05°, 옆얼굴 27장의 점수는 평균 0.03점 낮고 차이는 최대 0.05점 (모델 압축 때문이며 왼얼·오얼에 똑같이 적용됨)
- 정면 반쪽 비교 10장: 원본과의 차이 평균 0.002점, 최대 0.04점
- 파이썬과 다른 점: 옆얼굴 프레임을 0.12초 간격으로 모으고, 한 각도 구간에 24장이 차면 다른 각도를 요구한다.

모델 값은 SCUT-FBP5500·MEBeauty(비상업 연구용)로 학습했다. 사진·평점 원본은 들어 있지 않다.
