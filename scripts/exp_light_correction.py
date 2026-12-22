"""조명 보정 실험: 옆빛이 점수와 왼얼/오얼 차이를 얼마나 바꾸고, 보정이 얼마나 되돌리나.

    python scripts/exp_light_correction.py --data datasets/pose/K-Face/sample --out outputs/light_correction.csv
    python scripts/exp_light_correction.py --out outputs/light_correction.csv --report-only

K-Face 의 옆 조명(L16 왼쪽, L28 오른쪽)은 좌우 차가 4~6EV 라 실제 셀카보다 훨씬 세다. 빛은 더해지므로
정면광 사진(L1)과 선형광에서 섞어 정면 카메라 기준 좌우 차 1EV, 2EV 인 사진을 만든다. 기준(정답)은 L1 원본.
노출: auto = 카메라마다 얼굴 밝은 부분을 L1 에 맞춤(폰 자동 노출), fixed = 정면 카메라의 노출을 다른 각도에도 사용.
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FRONT, LEFT, RIGHT = 7, (5, 6), (8, 9)
SIDE_LIGHTS = {"L": 16, "R": 28}
LEVELS = (1, 2)


def build(data: Path):
    """(조건 dict, 224 크롭) 목록."""
    from khuda_cv.crop import align_crop
    from khuda_cv.face import FaceAnalyzer
    from khuda_cv.lighting import apply_correction, diagnose, to_linear, to_srgb

    def read(person, light, expr, cam):
        f = next((data / person / f"L{light}").glob(f"E*{expr}/*_C{cam}.jpg"))
        return cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)

    rows, crops = [], []
    with FaceAnalyzer() as fa:
        for person in sorted(p.name for p in data.iterdir() if p.is_dir()):
            for expr in (1, 2, 3):
                weight, gain = {}, {}
                for cam in (FRONT, *LEFT, *RIGHT):   # 정면이 먼저: 섞는 비율과 노출을 정함
                    ref = read(person, 1, expr, cam)
                    r = fa.analyze(ref)
                    ref_crop = align_crop(ref, r.landmarks_px)
                    q = fa.analyze(ref_crop)
                    lm, ref_lin = q.landmarks_px, to_linear(ref)
                    target = np.quantile(to_linear(ref_crop), 0.95)

                    def crop_mix(x, g=None):
                        if g is None:
                            top = x.max()
                            g = target / max(np.quantile(to_linear(align_crop(to_srgb(x / top), r.landmarks_px)), 0.95) * top, 1e-6)
                        return align_crop(to_srgb(x * g), r.landmarks_px), g

                    conds = {("ref", 0, ex): ref_crop for ex in ("auto", "fixed")}
                    for side, light in SIDE_LIGHTS.items():
                        s_lin = to_linear(read(person, light, expr, cam))
                        for lev in LEVELS:
                            key = (side, lev)
                            if cam == FRONT:
                                lo, hi = -6.0, 3.0
                                for _ in range(14):
                                    m = (lo + hi) / 2
                                    ev = abs(diagnose(crop_mix(ref_lin * 2 ** m + s_lin)[0], lm).side_ev)
                                    lo, hi = (m, hi) if ev > lev else (lo, m)
                                weight[key] = 2 ** m
                            mix = ref_lin * weight[key] + s_lin
                            conds[(*key, "auto")], g = crop_mix(mix)
                            if cam == FRONT:
                                gain[key] = g
                            conds[(*key, "fixed")] = crop_mix(mix, gain[key])[0]
                    for (side, lev, ex), img in conds.items():
                        rep = dataclasses.replace(diagnose(img, lm, q.yaw), exposure=0.0)  # 좌우 보정만 시험
                        for v, out in (("orig", img), ("corrected", apply_correction(img, rep))):
                            rows.append(dict(person=person, expr=expr, cam=cam, side=side, level=lev, exposure=ex,
                                             version=v, excess_ev=rep.excess_ev, local_ev=rep.local_exposure))
                            crops.append(out)
            print(f"  {person} 합성 완료", flush=True)
    return rows, crops


def report(path: Path):
    import pandas as pd
    from scipy.stats import ttest_1samp

    df = pd.read_csv(path)
    for ex, x in df.groupby("exposure"):
        x = x.copy()
        ref = x[(x.side == "ref") & (x.version == "orig")].set_index(["person", "expr", "cam"]).score
        x["loss"] = x.score - ref.reindex(pd.MultiIndex.from_frame(x[["person", "expr", "cam"]])).values
        x = x[x.side != "ref"]
        front = x[x.cam == FRONT].groupby(["level", "person", "version"]).loss.mean().unstack()
        print(f"\n=== 노출 {ex}\n정면 셀카 점수 변화 (정면광 대비)\n{front.groupby('level').mean().round(3)}")
        for lev in LEVELS:
            g = front.loc[lev].corrected - front.loc[lev].orig
            print(f"  {lev}EV: 보정 이득 {g.mean():+.3f}, 좋아진 사람 {(g > 0).sum()}/{len(g)}, p = {ttest_1samp(g, 0).pvalue:.4f}")
        w = x.pivot_table(index=["person", "expr", "level", "version", "side"], columns="cam", values="score")
        D = (w[list(LEFT)].mean(axis=1) - w[list(RIGHT)].mean(axis=1)).unstack("side")
        out = pd.DataFrame({"왼쪽 빛 D − 오른쪽 빛 D": D.L - D.R, "판정 부호 뒤집힘": (D.L * D.R < 0).astype(float)})
        print(out.groupby(["level", "version"]).mean().round(3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "datasets/pose/K-Face/sample")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/light_correction.csv")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    if not args.report_only:
        import pandas as pd

        from khuda_cv.scorer import BeautyScorer

        rows, crops = build(args.data)
        scorer = BeautyScorer()
        s = np.concatenate([scorer.score(np.stack(crops[i:i + 32])) for i in range(0, len(crops), 32)])
        args.out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).assign(score=s).to_csv(args.out, index=False)
    report(args.out)


if __name__ == "__main__":
    main()
