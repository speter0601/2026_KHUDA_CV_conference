"""London Set(102명, 같은 스튜디오)으로 점수 모델·좌우 차이·영역별 우세의 반복성 확인.

    python scripts/download_datasets.py london
    python scripts/validate_london.py turn      # 정면·좌우 3/4 점수 → outputs/london_turn.csv
    python scripts/validate_london.py region    # 정면 반쪽 합성의 부위별 차이 → outputs/london_region.csv
    python scripts/validate_london.py swap      # 돌린 좌우 사진끼리 부위 맞바꾸기 → outputs/london_swap.npz (임베딩)
    python scripts/validate_london.py report    # 위 두 표로 통계

반복성 = 같은 사람의 무표정 사진과 미소 사진에서 좌우 차이가 같은 쪽으로 나오나 (조명·카메라 동일).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DATA, OUT = ROOT / "datasets" / "validation" / "london", ROOT / "outputs"
PARTS = ["eyes_brows", "nose", "mouth", "skin_contour"]


def images(views):
    import cv2

    from khuda_cv.crop import align_crop
    from khuda_cv.face import FaceAnalyzer, imread

    with FaceAnalyzer() as fa:
        for expr in ("neutral", "smiling"):
            for view in views:
                photos = sorted((DATA / f"{expr}_{view}").glob("*.jpg"))
                if not photos:  # 계속 가면 이전 결과를 빈 표로 덮어쓴다
                    sys.exit(f"사진이 없습니다: {DATA / f'{expr}_{view}'}  (받기: python scripts/download_datasets.py london)")
                for p in photos:
                    rgb = cv2.cvtColor(imread(p), cv2.COLOR_BGR2RGB)
                    r = fa.analyze(rgb)
                    if r is None:
                        print("얼굴 없음", p.name, expr, view)
                        continue
                    yield {"id": p.name[:3], "expr": expr, "view": view, "yaw": r.yaw}, align_crop(rgb, r.landmarks_px), fa


def turn():
    from khuda_cv.scorer import BeautyScorer

    sc, rows, crops = BeautyScorer(), [], []
    for row, crop, _ in images(["front", "left_3quarter", "right_3quarter"]):
        rows.append(row)
        crops.append(crop)
    s = np.concatenate([sc.score(np.stack(crops[i:i + 32])) for i in range(0, len(crops), 32)])
    pd.DataFrame(rows).assign(score=s).to_csv(OUT / "london_turn.csv", index=False)


def region():
    from khuda_cv.halfface import _half_brightness, composites, mask_outside_face, region_masks
    from khuda_cv.scorer import BeautyScorer

    sc, rows = BeautyScorer(), []
    for row, crop, fa in images(["front"]):
        r = fa.analyze(crop)
        if r is None:
            continue
        lm = r.landmarks_px
        ll, rr = (mask_outside_face(im, lm) for im in composites(crop, lm))
        M = region_masks(crop.shape, lm)
        ims = [ll, rr]
        for k in PARTS:
            m = M[k][..., None]
            ims += [np.where(m, ll, rr), np.where(m, rr, ll)]
        s = sc.score(np.stack(ims), flip_avg=False)
        row.update(D=s[0] - s[1], light=_half_brightness(crop, lm), crop_yaw=r.yaw)
        # 부위 기여 = 한 부위만 바꿔 끼웠을 때 점수 변화의 평균 (halfface_regions.py 와 같은 계산)
        row.update({k: ((s[2 + 2 * i] - s[1]) + (s[0] - s[3 + 2 * i])) / 2 for i, k in enumerate(PARTS)})
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "london_region.csv", index=False)


def swap():
    from khuda_cv.halfface import turned_swaps
    from khuda_cv.scorer import BeautyScorer, embed

    sc, half, keys, E = BeautyScorer(), {}, [], []
    for row, crop, fa in images(["left_3quarter", "right_3quarter"]):
        r = fa.analyze(crop)
        if r is not None:
            half[row["id"], row["expr"], row["yaw"] > 0] = crop, r.landmarks_px
    for i, e, left in half:
        if left and (i, e, False) in half:
            keys.append((i, e))
            E.append(embed(sc.model, sc.mean, sc.std, sc.device, np.stack(turned_swaps(*half[i, e, True], *half[i, e, False]))))
    np.savez(OUT / "london_swap.npz", id=[k[0] for k in keys], expr=[k[1] for k in keys], E=np.stack(E))


def report():
    from scipy.stats import binomtest, pearsonr, spearmanr

    def rep(name, a, b):
        ok = a.notna() & b.notna()
        a, b = a[ok], b[ok]
        r, p = pearsonr(a, b)
        noise, person = (a - b).std() / 2 ** 0.5, max(a.cov(b), 0) ** 0.5  # 다시 잴 때 흔들리는 폭, 사람마다 다른 폭 (web/coach.js 의 TAU, SD)
        print(f"{name:14s} n={len(a)} 무표정-미소 r={r:+.2f} (p={p:.1e}) 같은 쪽 {np.mean((a > 0) == (b > 0)):.0%}  "
              f"평균 {pd.concat([a, b]).mean():+.3f} SD {pd.concat([a, b]).std():.3f}  잡음 {noise:.3f} 개인차 {person:.3f}")

    t = pd.read_csv(OUT / "london_turn.csv", dtype={"id": str})
    rate = pd.read_csv(DATA / "london_faces_ratings.csv").filter(regex=r"^X\d+$").mean()
    rate.index = rate.index.str[1:]
    f = t[(t.view == "front") & (t.expr == "neutral")].set_index("id").score
    f, h = f.align(rate, join="inner")
    print(f"점수 모델 vs 사람 {len(f)}명: r={pearsonr(f, h)[0]:.2f} rho={spearmanr(f, h)[0]:.2f}")
    print(t.groupby(["expr", "view"])[["yaw", "score"]].agg(["mean", "std"]).round(2))
    side = t[t.view != "front"].copy()
    side["side"] = np.where(side.yaw > 0, "L", "R")
    P = side.pivot_table(index="id", columns=["expr", "side"], values="score")
    D = pd.DataFrame({e: P[e].L - P[e].R for e in ("neutral", "smiling")})
    print("\n[실제로 돌린 사진] D = 왼얼 - 오얼")
    rep("돌린 비교", D.neutral, D.smiling)
    m = D.mean(axis=1).dropna()
    print(f"왼얼이 높은 사람 {np.mean(m > 0):.0%} (이항검정 p={binomtest(int((m > 0).sum()), len(m)).pvalue:.3f})")
    g = pd.read_csv(OUT / "london_region.csv", dtype={"id": str}).pivot(index="id", columns="expr")
    print("\n[정면 반쪽 비교와 부위별]")
    for k in ["D", *PARTS, "light"]:
        rep(k, g[k].neutral, g[k].smiling)
    if (OUT / "london_swap.npz").exists():
        from khuda_cv.halfface import swap_contrib
        from khuda_cv.scorer import DEFAULT_HEAD

        z, head = np.load(OUT / "london_swap.npz"), np.load(DEFAULT_HEAD)
        S = z["E"] @ head["coef"] + float(head["intercept"])
        w = pd.DataFrame({"id": z["id"], "expr": z["expr"], "D": S[:, 0] - S[:, 1], **swap_contrib(S)}).pivot(index="id", columns="expr")
        print("\n[돌린 사진끼리 부위 맞바꾸기]")
        for k in ["D", *PARTS]:
            rep(k, w[k].neutral, w[k].smiling)
        parts = sum(w[k].mean(axis=1) for k in PARTS)
        print(f"부위 합 vs D 상관 {parts.corr(w.D.mean(axis=1)):.2f}")
    both = pd.concat([m.rename("turn"), g.D.mean(axis=1).rename("half"), g.light.mean(axis=1).rename("light")], axis=1).dropna()
    print("\n", both.corr().round(2), sep="")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    {"turn": turn, "region": region, "swap": swap, "report": report}[sys.argv[1]]()
