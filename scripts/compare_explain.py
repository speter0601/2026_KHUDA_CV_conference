"""설명력 비교: 어떤 특징으로 '왜 한쪽이 더 잘 나오나'를 얼마나 설명하나.

    python scripts/compare_explain.py --scut outputs/halfface_scut.csv \
        --app outputs/halfface_appearance.csv --out outputs/explain_compare.json

목표 2개: D_half(머리카락·배경 포함), D_face(얼굴 윤곽 밖 가림)
특징 묶음: 자세 통제만 / 모양 10 / 모양 10 + 밝기 1(기존) / 모양 + 외형 10 (선형) / 같은 특징 비선형(부스팅, 상한 참고)
값: 인물 단위 10겹 교차검증 R². 특징은 z 변환 후 ±4 SD에서 자름.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from khuda_cv.halfface import APPEARANCE, FEATURES  # noqa: E402

GEO = [f for f in FEATURES if f != "brightness"]
CTRL = ["yaw", "pitch", "roll"]


def main():
    import pandas as pd
    import statsmodels.api as sm
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import KFold, cross_val_predict

    ap = argparse.ArgumentParser()
    ap.add_argument("--scut", required=True)
    ap.add_argument("--app", required=True)
    ap.add_argument("--max-yaw", type=float, default=5.0)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "explain_compare.json"))
    args = ap.parse_args()

    df = pd.read_csv(args.scut).merge(pd.read_csv(args.app), on="name")
    df = df[df.yaw.abs() <= args.max_yaw].dropna(subset=GEO + APPEARANCE + ["brightness", "D_face"]).reset_index(drop=True)
    feats = GEO + ["brightness"] + APPEARANCE
    Z = (df[feats] - df[feats].mean()) / df[feats].std()
    Z = Z.clip(-4, 4)
    X_all = pd.concat([Z, df[CTRL]], axis=1)
    kf = KFold(10, shuffle=True, random_state=0)
    sets = {"자세 통제만": CTRL, "모양 10": GEO + CTRL, "모양 + 밝기 (기존)": GEO + ["brightness"] + CTRL,
            "모양 + 외형 (선형)": GEO + APPEARANCE + CTRL}
    R = {"n": len(df), "r_D_half_D_face": float(np.corrcoef(df.D_half, df.D_face)[0, 1]),
         "sd": {"D_half": float(df.D_half.std()), "D_face": float(df.D_face.std())}, "cv_r2": {}}

    def r2(y, p):
        return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())

    for target in ["D_half", "D_face"]:
        y = df[target].values
        res = {}
        for name, cols in sets.items():
            res[name] = r2(y, cross_val_predict(LinearRegression(), X_all[cols].values, y, cv=kf))
        gb = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, random_state=0)
        res["모양 + 외형 (비선형, 상한 참고)"] = r2(y, cross_val_predict(gb, X_all[GEO + APPEARANCE + CTRL].values, y, cv=kf))
        R["cv_r2"][target] = res

    # 해석용 계수: 얼굴만(D_face) ~ 모양 + 외형 (표준화, HC3)
    cols = GEO + APPEARANCE
    m = sm.OLS(df.D_face, sm.add_constant(X_all[cols + CTRL])).fit(cov_type="HC3")
    R["coef_D_face"] = {c: [float(m.params[c]), float(m.bse[c]), float(m.pvalues[c])] for c in cols}
    R["r2_in_sample_D_face"] = float(m.rsquared)
    # 묶음별 기여: 하나씩 뺐을 때 교차검증 R² 감소
    base = R["cv_r2"]["D_face"]["모양 + 외형 (선형)"]
    drop = {}
    for c in cols:
        keep = [k for k in cols if k != c] + CTRL
        drop[c] = base - r2(df.D_face.values, cross_val_predict(LinearRegression(), X_all[keep].values, df.D_face.values, cv=kf))
    R["drop_one_D_face"] = drop
    # 동서양 패턴
    df["eth"] = np.where(df.name.str[0] == "A", "asian", "caucasian")
    R["coef_D_face_by_eth"] = {}
    for g, s in df.groupby("eth"):
        mm = sm.OLS(s.D_face, sm.add_constant(X_all.loc[s.index, cols + CTRL])).fit(cov_type="HC3")
        R["coef_D_face_by_eth"][g] = {c: [float(mm.params[c]), float(mm.bse[c])] for c in cols} | {"n": int(len(s))}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(R, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"n = {R['n']}, D_half vs D_face r = {R['r_D_half_D_face']:.2f}, SD {R['sd']}")
    for t, res in R["cv_r2"].items():
        print(t, {k: round(v, 3) for k, v in res.items()})
    for c in sorted(cols, key=lambda c: -abs(R["coef_D_face"][c][0])):
        b, se, p = R["coef_D_face"][c]
        print(f"  {c:16s} β {b:+.4f} ± {se:.4f} p {p:.1e}  ΔR² {drop[c]:+.4f}")


if __name__ == "__main__":
    main()
