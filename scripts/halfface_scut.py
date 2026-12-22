"""SCUT-FBP5500 전체에 반쪽 얼굴 합성 → 점수 차 D_half + 좌우 차이 특징 표 만들기.

    python scripts/halfface_scut.py --crops data/scut_crops.npz --out outputs/halfface_scut.csv

입력 crops.npz: crops(N,224,224,3) 정렬 크롭, names, scores (scripts 의 크롭 단계 결과).
출력 CSV: name, score(사람 평점), yaw, pitch, roll, score_LL, score_RR, D_half, 특징들.
정면에 가까운 사진(|yaw| <= --max-yaw)만 합성. 돌아간 사진은 반쪽 폭이 원근 때문에 달라져 쓸 수 없음.
--save-examples N : 합성 예시 N장을 outputs/ 에 저장 (얼굴 이미지라 리포에 올리지 말 것).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from khuda_cv.face import FaceAnalyzer  # noqa: E402
from khuda_cv.halfface import FEATURES, composites, side_features  # noqa: E402
from khuda_cv.scorer import BeautyScorer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "halfface_scut.csv"))
    ap.add_argument("--head", default=str(ROOT / "models" / "scorer.npz"))
    ap.add_argument("--max-yaw", type=float, default=8.0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    d = np.load(args.crops)
    crops, names, y = d["crops"], d["names"], d["scores"]
    ok = d["ok"] if "ok" in d else np.ones(len(names), bool)
    idx = np.where(ok)[0][: args.limit or None]
    scorer = BeautyScorer(args.head)
    rows, buf = [], []

    def flush():
        if not buf:
            return
        ims = np.stack([b[1] for b in buf] + [b[2] for b in buf])
        s = scorer.score(ims, flip_avg=False)
        n = len(buf)
        for k, (row, _, _) in enumerate(buf):
            row["score_LL"], row["score_RR"] = float(s[k]), float(s[n + k])
            row["D_half"] = row["score_LL"] - row["score_RR"]
            rows.append(row)
        buf.clear()
        print(f"{len(rows)} 장", flush=True)

    with FaceAnalyzer() as fa:
        for i in idx:
            r = fa.analyze(crops[i])
            if r is None or abs(r.yaw) > args.max_yaw:
                continue
            ll, rr = composites(crops[i], r.landmarks_px)
            row = {"name": str(names[i]), "score": float(y[i]), "yaw": r.yaw, "pitch": r.pitch, "roll": r.roll}
            row.update(side_features(r.landmarks_px, crops[i]))
            buf.append((row, ll, rr))
            if len(buf) == args.batch:
                flush()
        flush()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    keys = ["name", "score", "yaw", "pitch", "roll", "score_LL", "score_RR", "D_half", *FEATURES]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    D = np.array([r["D_half"] for r in rows])
    print(f"저장 {args.out}: {len(rows)}장, D_half 평균 {D.mean():+.3f}, SD {D.std():.3f}")


if __name__ == "__main__":
    main()
