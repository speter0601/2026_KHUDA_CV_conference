# datasets/

데이터 원본은 **git에 올리지 않습니다** (대부분 비상업 연구용 + 재배포 금지).
각자 `python scripts/download_datasets.py`로 받으세요. 후보 전체 목록과 라이선스는 [docs/datasets.md](../docs/datasets.md).

```
datasets/
├── scores/                 # 사람이 매긴 매력도 점수 (정답 점수)
│   ├── SCUT-FBP5500/       # 5,500장 (아시아 4,000 / 백인 1,500), 1~5점, 86 랜드마크
│   └── MEBeauty/           # 다인종 in-the-wild, 매력도 점수 (HF 약관 동의 필요)
└── pose/                   # 같은 사람 여러 각도, yaw/pitch/roll 정답
    └── BIWI/               # Kinect head pose, 약 20명 (약 5GB)
```

| 데이터셋 | 받는 법 | 상태 (2026-12-20) |
|---|---|---|
| SCUT-FBP5500 | 스크립트 자동 (Google Drive) | 받음 |
| MEBeauty | [HF 페이지](https://huggingface.co/datasets/dr-irina-lebedeva/MEBeauty)에서 약관 동의 → `huggingface-cli login` → 스크립트 | 미수령 |
| BIWI | 스크립트 자동 (ETH 서버) | 미수령 |
| AFLW2000-3D | 공식 서버(cbsr.ia.ac.cn) 접속 불가 | 대체 배포처 찾는 중 |
