# 아이폰 앱 (`ios/`)

정면 스캔 → 양쪽 돌리기 → 왼얼사/오얼사 판정 → 추천 각도로 자동 촬영까지 아이폰 안에서 한다. iOS 17 이상, Face ID 가 있는 아이폰.

| 폴더 | 내용 |
|---|---|
| `SideCore/` | 판정 계산 (파이썬 `khuda_cv/` 를 Swift 로 옮김). 파이썬 결과와 비교하는 시험 포함 |
| `SelfieSide/` | 앱 화면과 카메라 |
| `MediaPipeVision/` | MediaPipe 1.5.0 얼굴 모델 실행 라이브러리 |

## 설치
1. `ios/SelfieSide/Resources/` 에 파일 세 개를 넣는다 (데이터셋에서 나온 값이라 git 제외, 팀 공유 폴더에서 받거나 `python scripts/export_ios.py`).
   `ScorerEncoder.mlpackage`, `coach_params.json`, `face_landmarker.task`
2. `ios/SelfieSide.xcodeproj` 를 Xcode 16 이상으로 연다.
3. 왼쪽 목록의 SelfieSide → Signing & Capabilities → Team 에서 본인 Apple 계정을 고른다. Bundle Identifier 가 겹친다고 나오면 뒤에 이름을 붙인다.
4. 아이폰을 연결하고 위쪽 기기 목록에서 고른 뒤 ▶. 처음에는 아이폰의 개발자 모드와 개발자 신뢰를 켜야 한다.

무료 계정으로 설치한 앱은 7일 뒤 열리지 않으므로 다시 ▶ 를 눌러 설치한다. ARKit 은 시뮬레이터에서 돌지 않는다.

## 찍은 뒤 조명 보정
- 얼굴 양쪽의 밝기 차이에서 고개 각도 때문에 생기는 몫을 빼고, 남은 옆빛만 앱 안에서 보정한다. 세기를 조절하고 원본과 비교할 수 있다. 차이가 너무 크면 다시 찍도록 안내한다.
- 라이트룸 프리셋(XMP) 내보내기는 선택 기능이다. 휴대폰 라이트룸에서는 마스크가 유료이고, 이 프리셋을 실제 라이트룸에서 열어 보는 확인은 아직 하지 않았다.
- 보정은 사진에만 적용하고 왼/오얼사 판정 점수에는 쓰지 않는다. 계산식은 파이썬 `khuda_cv/lighting.py` (PR #5) 와 같다. 그 파일이 있어야 `light.json` 시험 정답을 다시 만들 수 있다.

## 계산과 시험
- 판정은 파이썬·웹과 같은 기준 식([docs/scoring_function.md](../docs/scoring_function.md))이다. 식을 바꾸면 셋을 함께 바꾸고 시험 정답을 다시 만든다.
- 각도·좌우 특징·판정 결과를 파이썬 정답과 비교한다. `cd ios/SideCore && swift test`
- 시험 정답은 `python scripts/export_ios.py --fixtures` 로 만든다. 공개 사진(NASA)과 가짜 계수만 쓴다.
- 모델 변환은 torch 2.7 과 coremltools 9 로 확인했다 (torch 2.16 에는 `torch.jit.trace` 가 없어 실패).
- 조명 좌우 지수는 빛 경고에만 쓰고 판정에서 빼지 않는다. ARKit 의 빛 방향과 깊이로 잰 좌우 차이는 측정 기록에만 남기며, 판정에는 넣지 않는다.
- 영상의 좌우가 뒤집히면 판정이 반대가 되므로, 앱이 ARKit 이 잰 방향과 계속 비교하고 어긋나면 알린다.
