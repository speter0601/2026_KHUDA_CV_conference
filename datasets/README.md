# datasets/

데이터 원본은 **git에 올리지 않습니다** (대부분 비상업 연구용 + 재배포 금지).
각자 `python scripts/download_datasets.py all`로 받으세요. 후보 전체 목록과 라이선스는 [docs/datasets.md](../docs/datasets.md).

```
datasets/
├── scores/                 # 사람이 매긴 매력도 점수 (정답 점수)
│   ├── SCUT-FBP5500/       # 5,500장 (아시아 4,000 / 백인 1,500), 1~5점, 86 랜드마크
│   └── MEBeauty/           # 다인종 in-the-wild, 매력도 점수 (HF 약관 동의 필요)
└── pose/                   # 같은 사람 여러 각도, yaw/pitch/roll 정답
    └── BIWI/data/          # Kinect head pose, 24명 15,678 프레임 (*_rgb.png + *_pose.txt), 약 7GB
```

| 데이터셋 | 받는 법 | 상태 (2026-12-20) |
|---|---|---|
| SCUT-FBP5500 | 스크립트 자동 (Google Drive) | 받음 · 5,500장 |
| MEBeauty | [HF 페이지](https://huggingface.co/datasets/dr-irina-lebedeva/MEBeauty)에서 약관 동의 → `hf auth login` → 스크립트 | 받음 · parquet 25개 |
| BIWI | 스크립트 자동 (HF 사본, 공식 ETH 서버는 차단됨) | 받음 · 24명 15,678 프레임 |
| London Set | 스크립트 자동 ([figshare](https://doi.org/10.6084/m9.figshare.5047666), CC BY 4.0) | 102명 × 정면·좌우 3/4 × 무표정·미소 |
| AFLW2000-3D / 300W-LP | 공식 서버(cbsr.ia.ac.cn) 접속 불가, 공개 사본 못 찾음 | 보류 |
| AI Hub K-Face | aihub.or.kr 본인 신청 | 미신청 |

## 확인하는 법
- SCUT: `ls datasets/scores/SCUT-FBP5500/SCUT-FBP5500_v2/Images | wc -l` → 5500
- MEBeauty: `find datasets/scores/MEBeauty/data -name '*.parquet' | wc -l` → 25
- BIWI: `find datasets/pose/BIWI/data -name '*_pose.txt' | wc -l` → 15678
