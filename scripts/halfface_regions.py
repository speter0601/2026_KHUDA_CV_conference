"""반쪽 합성 점수 차(D_half)를 얼굴 부위별로 나누기 + 신뢰도 점검.

    python scripts/halfface_regions.py --crops data/scut_crops.npz --table outputs/halfface_scut.csv \
        --n 800 --out outputs/halfface_regions.csv

부위 기여도: 오른쪽 합성(RR)에서 한 부위만 왼쪽 합성(LL)으로 바꿨을 때 점수 변화와,
LL에서 그 부위만 RR로 바꿨을 때 점수 변화의 평균 (두 순서 평균 = 간이 Shapley 값).
부위: 눈·눈썹 / 코 / 입 / 얼굴 피부·윤곽(나머지 얼굴) / 머리카락·배경(얼굴 밖).

신뢰도: 중심선을 ±2px 옮겨 다시 합성한 D_half 와 원래 D_half 의 상관 (작은 흔들림에 판정이 유지되나).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from khuda_cv.face import FaceAnalyzer  # noqa: E402
from khuda_cv.halfface import composites, midline_x  # noqa: E402
from khuda_cv.scorer import BeautyScorer  # noqa: E402

# MediaPipe 부위 윤곽 (한쪽 기준, 거울상은 합성에서 자동 대칭)
EYES = [[70, 63, 105, 66, 107, 55, 193, 245, 128, 121, 120, 119, 118, 117, 111, 35, 124, 46, 53, 52, 65],
        [300, 293, 334, 296, 336, 285, 417, 465, 357, 350, 349, 348, 347, 346, 340, 265, 353, 276, 283, 282, 295]]
NOSE = [[168, 193, 245, 188, 174, 236, 198, 209, 49, 48, 64, 98, 97, 2, 326, 327, 294, 278, 279, 429, 420, 456, 399, 412, 465, 417]]
MOUTH = [[0, 37, 39, 40, 185, 61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267]]
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
             148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
REGIONS = ["eyes_brows", "nose", "mouth", "skin_contour", "hair_background"]


def poly_mask(shape, lm, polys, dilate=3):
    m = np.zeros(shape[:2], np.uint8)
    for p in polys:
        cv2.fillPoly(m, [cv2.convexHull(lm[p, :2].astype(np.int32))], 1)
    if dilate:
        m = cv2.dilate(m, np.ones((dilate, dilate), np.uint8))
    return m.astype(bool)


def sym(mask, lm):
    """중심선 기준 거울상과 합집합 → 좌우 대칭 마스크."""
    h, w = mask.shape
    mid = midline_x(lm, h)[:, None].astype(np.float32)
    xs = np.arange(w, dtype=np.float32)[None, :].repeat(h, 0)
    ys = np.arange(h, dtype=np.float32)[:, None].repeat(w, 1)
    mir = cv2.remap(mask.astype(np.uint8), (2 * mid - xs).astype(np.float32), ys, cv2.INTER_NEAREST)
    return mask | mir.astype(bool)


def region_masks(shape, lm):
    oval = sym(poly_mask(shape, lm, [FACE_OVAL], 0), lm)
    eyes = sym(poly_mask(shape, lm, EYES), lm) & oval
    nose = sym(poly_mask(shape, lm, NOSE), lm) & oval & ~eyes
    mouth = sym(poly_mask(shape, lm, MOUTH), lm) & oval & ~eyes & ~nose
    skin = oval & ~eyes & ~nose & ~mouth
    return {"eyes_brows": eyes, "nose": nose, "mouth": mouth, "skin_contour": skin, "hair_background": ~oval}


def shifted(rgb, lm, dx):
    lm2 = lm.copy()
    lm2[:, 0] += dx
    return composites(rgb, lm2)


def main():
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True)
    ap.add_argument("--table", required=True, help="halfface_scut.py 결과 CSV")
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--max-yaw", type=float, default=5.0)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "halfface_regions.csv"))
    args = ap.parse_args()

    t = pd.read_csv(args.table)
    t = t[t.yaw.abs() <= args.max_yaw].sample(n=args.n, random_state=0)
    d = np.load(args.crops)
    name_idx = {str(n): i for i, n in enumerate(d["names"])}
    crops = d["crops"]
    scorer = BeautyScorer()
    rows = []
    with FaceAnalyzer() as fa:
        for j, (_, row) in enumerate(t.iterrows()):
            img = crops[name_idx[row["name"]]]
            r = fa.analyze(img)
            if r is None:
                continue
            lm = r.landmarks_px
            ll, rr = composites(img, lm)
            M = region_masks(img.shape, lm)
            ims = [ll, rr]
            for k in REGIONS:
                m = M[k][..., None]
                ims.append(np.where(m, ll, rr))  # RR + 이 부위만 LL
                ims.append(np.where(m, rr, ll))  # LL + 이 부위만 RR
            for dx in (-2, 2):
                ims.extend(shifted(img, lm, dx))
            s = scorer.score(np.stack(ims), flip_avg=False)
            out = {"name": row["name"], "D_half": float(s[0] - s[1])}
            for i, k in enumerate(REGIONS):
                a, b = s[2 + 2 * i], s[3 + 2 * i]
                out[f"c_{k}"] = float(((a - s[1]) + (s[0] - b)) / 2)
            base = 2 + 2 * len(REGIONS)
            out["D_shift_m2"] = float(s[base] - s[base + 1])
            out["D_shift_p2"] = float(s[base + 2] - s[base + 3])
            rows.append(out)
            if j % 100 == 0:
                print(j, flush=True)
    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    c = df[[f"c_{k}" for k in REGIONS]]
    print(f"저장 {args.out}: {len(df)}명")
    print("부위 기여 합 vs D_half 상관:", np.corrcoef(c.sum(1), df.D_half)[0, 1])
    print("부위별 |기여| 평균:", c.abs().mean().round(4).to_dict())
    print("신뢰도 r(±2px):", np.corrcoef(df.D_shift_m2, df.D_shift_p2)[0, 1], np.corrcoef(df.D_half, df.D_shift_p2)[0, 1])


if __name__ == "__main__":
    main()
