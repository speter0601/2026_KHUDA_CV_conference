"""설명력 올리기: (1) 머리카락·배경을 가린 반쪽 합성 점수 차 D_face, (2) 반쪽 외형 특징.

    python scripts/halfface_appearance.py --crops data/scut_crops.npz --table outputs/halfface_scut.csv \
        --out outputs/halfface_appearance.csv

출력: name, D_face(얼굴 윤곽 밖을 회색으로 덮은 LL−RR 점수 차), 외형 특징 10개(본인 왼쪽 − 오른쪽).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from khuda_cv.face import FaceAnalyzer  # noqa: E402
from khuda_cv.halfface import APPEARANCE, appearance_features, composites, mask_outside_face  # noqa: E402
from khuda_cv.scorer import BeautyScorer  # noqa: E402


def main():
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--max-yaw", type=float, default=5.0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "halfface_appearance.csv"))
    args = ap.parse_args()

    t = pd.read_csv(args.table)
    t = t[t.yaw.abs() <= args.max_yaw]
    d = np.load(args.crops)
    idx = {str(n): i for i, n in enumerate(d["names"])}
    crops = d["crops"]
    scorer = BeautyScorer()
    rows, buf = [], []

    def flush():
        if not buf:
            return
        s = scorer.score(np.stack([b[1] for b in buf] + [b[2] for b in buf]), flip_avg=False)
        n = len(buf)
        for k, (row, _, _) in enumerate(buf):
            row["D_face"] = float(s[k] - s[n + k])
            rows.append(row)
        buf.clear()
        print(len(rows), flush=True)

    with FaceAnalyzer() as fa:
        for name in t.name:
            img = crops[idx[name]]
            r = fa.analyze(img)
            if r is None:
                continue
            lm = r.landmarks_px
            ll, rr = composites(img, lm)
            row = {"name": name}
            row.update(appearance_features(img, lm))
            buf.append((row, mask_outside_face(ll, lm), mask_outside_face(rr, lm)))
            if len(buf) == args.batch:
                flush()
        flush()
    out = pd.DataFrame(rows)[["name", "D_face", *APPEARANCE]]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"저장 {args.out}: {len(out)}명")


if __name__ == "__main__":
    main()
