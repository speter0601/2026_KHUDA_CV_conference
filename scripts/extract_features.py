"""이미지 폴더 → 얼굴 기하 특징 CSV (파이프라인 2단계: 특징 추출).

    python scripts/extract_features.py datasets/scores/SCUT-FBP5500/SCUT-FBP5500_v2/Images \
        --out outputs/features_scut.csv

열: file, yaw, pitch, roll, face_cx, face_cy, face_w, face_h, nose_ratio,
    asym_index, eye_open_ratio_LR, mouth_tilt_LR, side
이 CSV를 정답 점수(SCUT/MEBeauty 평점, 미학 모델 점수)와 file로 조인해서 채점 함수를 학습한다.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from khuda_cv.face import FaceAnalyzer  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mirrored", action="store_true", help="거울 반전 저장된 셀카일 때")
    args = ap.parse_args()

    files = sorted(p for p in args.folder.rglob("*") if p.suffix.lower() in EXTS)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    n_ok = 0
    with FaceAnalyzer(mirrored=args.mirrored) as fa, open(args.out, "w", newline="") as fp:
        w = None
        for i, f in enumerate(files, 1):
            img = cv2.imread(str(f))
            r = fa.analyze(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)) if img is not None else None
            if r is None:
                continue
            row = {"file": str(f.relative_to(args.folder)), **r.features, "side": r.side}
            if w is None:
                w = csv.DictWriter(fp, fieldnames=list(row))
                w.writeheader()
            w.writerow(row)
            n_ok += 1
            if i % 200 == 0:
                print(f"  {i}/{len(files)}", flush=True)
    print(f"얼굴 검출 {n_ok}/{len(files)} → {args.out}")


if __name__ == "__main__":
    main()
