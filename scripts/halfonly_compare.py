"""데이터 증강 방식 비교: 반쪽 합성(LL·RR) vs 반쪽만 넣기.

    python scripts/halfonly_compare.py scut  --crops data/scut_crops.npz --table outputs/halfface_scut.csv --n 800
    python scripts/halfonly_compare.py kface --data datasets/pose/K-Face/sample --sides outputs/kface_sides.csv

반쪽만 넣기: 정렬 크롭에서 중심선 반대쪽과 얼굴 윤곽 밖을 회색(128)으로 덮음.
  raw     = 왼쪽 반쪽(화면 오른쪽에 있음) vs 오른쪽 반쪽(화면 왼쪽) 그대로
  aligned = 오른쪽 반쪽 이미지를 좌우반전해 두 반쪽이 화면의 같은 자리에 오게 한 뒤 비교
            (점수 모델의 좌우 위치 편향을 없앰)
합성(기존): LL·RR 대칭 얼굴, 얼굴 밖 회색 (D_face)

비교 기준
  1) 신뢰도: 중심선 ±2px 흔들었을 때 차이 값끼리 상관
  2) 분포: 입력 점수 평균·표준편차가 온전한 얼굴(학습 때)과 얼마나 다른가, 사람 평점과의 상관
  3) 타당도 (K-Face): 정면 한 장으로 만든 차이가 실제로 돌려 찍은 차이 D_turn 을 맞히나
     (사람 안 상관, 조명·사람 통제 회귀)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from khuda_cv.halfface import composites, mask_outside_face, midline_x, region_masks  # noqa: E402


def half_only(img, lm, side: str, gray: int = 128):
    """side='L' 본인 왼쪽(화면 오른쪽)만, 'R' 본인 오른쪽만 남김."""
    h, w = img.shape[:2]
    mid = midline_x(lm, h)[:, None]
    xs = np.arange(w)[None, :]
    keep = (xs >= mid) if side == "L" else (xs <= mid)
    keep = keep & ~region_masks(img.shape, lm)["hair_background"]
    out = np.full_like(img, gray)
    out[keep] = img[keep]
    return out


def variants(img, lm, shifts=(0, -2, 2)):
    """[(shift, kind, image)] : kind ∈ L, R (반쪽만), LL, RR (합성, 얼굴만)."""
    out = []
    for dx in shifts:
        l2 = lm.copy()
        l2[:, 0] += dx
        out += [(dx, "L", half_only(img, l2, "L")), (dx, "R", half_only(img, l2, "R"))]
        if dx == 0:
            ll, rr = composites(img, l2)
            out += [(dx, "LL", mask_outside_face(ll, l2)), (dx, "RR", mask_outside_face(rr, l2))]
    return out


def score_set(sc, img, lm, shifts=(0, -2, 2)):
    from khuda_cv.scorer import embed
    V = variants(img, lm, shifts)
    ims = [v[2] for v in V]
    ims += [cv2.flip(v[2], 1) for v in V if v[1] == "R"]  # aligned 용 오른쪽 반쪽 반전
    e = embed(sc.model, sc.mean, sc.std, sc.device, np.stack(ims))
    s = e @ sc.coef + sc.intercept
    S = {(v[0], v[1]): float(s[i]) for i, v in enumerate(V)}
    k = len(V)
    for v in V:
        if v[1] == "R":
            S[(v[0], "Rflip")] = float(s[k])
            k += 1
    row = {"score_full_crop": None}
    for dx in shifts:
        row[f"D_raw_{dx}"] = S[(dx, "L")] - S[(dx, "R")]
        row[f"D_aligned_{dx}"] = S[(dx, "L")] - S[(dx, "Rflip")]
        row[f"halfscore_{dx}"] = (S[(dx, "L")] + S[(dx, "R")]) / 2
    row["D_chimera_0"] = S[(0, "LL")] - S[(0, "RR")]
    row["chimera_score"] = (S[(0, "LL")] + S[(0, "RR")]) / 2
    return row


def run_scut(args):
    import pandas as pd
    from khuda_cv.face import FaceAnalyzer
    from khuda_cv.scorer import BeautyScorer
    t = pd.read_csv(args.table)
    t = t[t.yaw.abs() <= 5].sample(n=args.n, random_state=1)
    d = np.load(args.crops)
    crops = d["crops"]
    idx = {str(n): i for i, n in enumerate(d["names"])}
    sc = BeautyScorer()
    rows = []
    with FaceAnalyzer() as fa:
        for j, (_, r0) in enumerate(t.iterrows()):
            img = crops[idx[r0["name"]]]
            r = fa.analyze(img)
            if r is None:
                continue
            row = {"name": r0["name"], "human": r0["score"], "yaw": r0.yaw}
            row.update(score_set(sc, img, r.landmarks_px))
            row["score_full_crop"] = float(sc.score(img, flip_avg=False)[0])
            rows.append(row)
            if j % 100 == 0:
                print(j, flush=True)
    pd.DataFrame(rows).to_csv(args.out or ROOT / "outputs" / "halfonly_scut.csv", index=False)


def run_kface(args):
    import pandas as pd
    from khuda_cv.crop import align_crop
    from khuda_cv.face import FaceAnalyzer
    from khuda_cv.halfface import _half_brightness
    from khuda_cv.kface import KEYS, iter_conditions, parse_filters
    from khuda_cv.scorer import BeautyScorer
    sc = BeautyScorer()
    rows = []
    with FaceAnalyzer() as fa:
        for cond, files in iter_conditions(args.data, *parse_filters(args), cams=("C7",)):
            f = files["C7"]
            img = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
            r = fa.analyze(img)
            if r is None:
                continue
            crop = align_crop(img, r.landmarks_px)
            rc = fa.analyze(crop)
            if rc is None:
                continue
            row = dict(cond)
            row.update(score_set(sc, crop, rc.landmarks_px, shifts=(0,)))
            rows.append(row)
    k = pd.DataFrame(rows).astype({"person": str})
    sd = pd.read_csv(args.sides, dtype={"person": str})
    sd["D_turn"] = ((sd.score_C6 - sd.score_C8) + (sd.score_C5 - sd.score_C9)) / 2
    k = k.merge(sd[KEYS + ["brightness", "light_LR", "D_turn"]], on=KEYS)
    k.to_csv(args.out or ROOT / "outputs" / "halfonly_kface.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["scut", "kface"])
    ap.add_argument("--crops")
    ap.add_argument("--table")
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--data")
    ap.add_argument("--sides")
    ap.add_argument("--out", default=None)
    from khuda_cv.kface import cli_filters
    cli_filters(ap)
    args = ap.parse_args()
    run_scut(args) if args.mode == "scut" else run_kface(args)


if __name__ == "__main__":
    main()
