"""설명력 올리기 2차: 얼굴만 반쪽 합성의 CLIP 임베딩 차 + 부위별 외형 + 화면상 반쪽 폭·면적.

    python scripts/halfface_embed.py --crops data/scut_crops.npz --table outputs/halfface_scut.csv \
        --out outputs/halfface_embed.npz

- 중심선을 −2, 0, +2 px 옮겨 합성 (증강) → 점수 차 3개 평균 = 잡음 줄인 정답 D_face_avg
- 임베딩 차 dE = e(LL) − e(RR) (중심선 0, 정규화 임베딩) → 개념 특징 계산용
- 부위별 외형: 눈·눈썹 / 코 / 입 / 얼굴 피부·윤곽(위·아래) 마다 Lab L·a·b 평균, L 표준편차, 질감 (왼쪽 − 오른쪽)
- 화면상 반쪽: 얼굴 윤곽 마스크의 좌/우 면적 비 로그, 눈·광대·턱 높이의 중심선까지 거리 비 로그 (2D 픽셀)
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
from khuda_cv.halfface import CHEEK, EYE_OUT, JAW, composites, mask_outside_face, midline_x, region_masks  # noqa: E402
from khuda_cv.scorer import BeautyScorer, embed  # noqa: E402

REG_APP = ["eyes_brows", "nose", "mouth", "skin_upper", "skin_lower"]
STATS = ["L", "a", "b", "Lsd", "tex"]


def region_appearance(img, lm):
    h, w = img.shape[:2]
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    L, A, B = lab[..., 0] * 100 / 255, lab[..., 1] - 128, lab[..., 2] - 128
    tex = np.abs(cv2.Laplacian(cv2.GaussianBlur(L, (3, 3), 0), cv2.CV_32F))
    M = region_masks(img.shape, lm)
    nose_y = lm[1, 1]
    ys = np.arange(h)[:, None].repeat(w, 1)
    regs = {"eyes_brows": M["eyes_brows"], "nose": M["nose"], "mouth": M["mouth"],
            "skin_upper": M["skin_contour"] & (ys < nose_y), "skin_lower": M["skin_contour"] & (ys >= nose_y)}
    mid = midline_x(lm, h)[:, None]
    xs = np.arange(w)[None, :]
    out = {}
    for r, m in regs.items():
        lm_, rm_ = m & (xs > mid), m & (xs < mid)
        for s, arr in zip(STATS, [L, A, B, None, tex]):
            if lm_.sum() < 10 or rm_.sum() < 10:
                out[f"{r}_{s}"] = np.nan
                continue
            if s == "Lsd":
                out[f"{r}_{s}"] = float(L[lm_].std() - L[rm_].std())
            else:
                out[f"{r}_{s}"] = float(arr[lm_].mean() - arr[rm_].mean())
    # 화면상 반쪽 크기 (2D)
    face = ~M["hair_background"]
    out["area2d_log"] = float(np.log((face & (xs > mid)).sum() / max((face & (xs < mid)).sum(), 1)))
    midx = lambda i: midline_x(lm, h)[int(np.clip(lm[i, 1], 0, h - 1))]  # noqa: E731
    for nm, (r_idx, l_idx) in {"eye2d_log": ([EYE_OUT[0]], [EYE_OUT[1]]), "cheek2d_log": CHEEK, "jaw2d_log": JAW}.items():
        dl = np.mean([lm[i, 0] - midx(i) for i in l_idx])
        dr = np.mean([midx(i) - lm[i, 0] for i in r_idx])
        out[nm] = float(np.log(max(dl, 1e-3) / max(dr, 1e-3)))
    return out


def main():
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--max-yaw", type=float, default=5.0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "halfface_embed.npz"))
    args = ap.parse_args()

    t = pd.read_csv(args.table)
    t = t[t.yaw.abs() <= args.max_yaw]
    if args.limit:
        t = t.head(args.limit)
    d = np.load(args.crops)
    crops = d["crops"]  # 한 번만 읽기 (npz 는 접근할 때마다 다시 읽음)
    idx = {str(n): i for i, n in enumerate(d["names"])}
    sc = BeautyScorer()
    names, dE, Dsh, feats, buf = [], [], [], [], []

    def flush():
        if not buf:
            return
        ims = np.stack([im for b in buf for im in b[1]])
        e = embed(sc.model, sc.mean, sc.std, sc.device, ims).reshape(len(buf), 6, -1)
        s = e @ sc.coef + sc.intercept
        for k, (row, _) in enumerate(buf):
            names.append(row.pop("name"))
            feats.append(row)
            dE.append((e[k, 0] - e[k, 1]).astype(np.float32))  # 중심선 0
            Dsh.append([s[k, 0] - s[k, 1], s[k, 2] - s[k, 3], s[k, 4] - s[k, 5]])
        buf.clear()
        print(len(names), flush=True)

    with FaceAnalyzer() as fa:
        for name in t.name:
            img = crops[idx[name]]
            r = fa.analyze(img)
            if r is None:
                continue
            lm = r.landmarks_px
            ims = []
            for dx in (0, -2, 2):
                l2 = lm.copy()
                l2[:, 0] += dx
                ll, rr = composites(img, l2)
                ims += [mask_outside_face(ll, l2), mask_outside_face(rr, l2)]
            row = {"name": name}
            row.update(region_appearance(img, lm))
            buf.append((row, ims))
            if len(buf) == args.batch:
                flush()
        flush()
    F = pd.DataFrame(feats)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, names=np.array(names), dE=np.array(dE), D_shift=np.array(Dsh),
             feat=F.values.astype(np.float32), feat_names=np.array(F.columns))
    print(f"저장 {args.out}: {len(names)}명, 특징 {F.shape[1]}개")


if __name__ == "__main__":
    main()
