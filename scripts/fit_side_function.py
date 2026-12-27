"""해석 가능한 '얼사 채점 함수' 적합: 왜 한쪽이 더 잘 나오나?

    python scripts/fit_side_function.py --scut outputs/halfface_scut.csv \
        --kface outputs/halfface_kface.csv --out outputs/side_function.json

1) SCUT 반쪽 합성: D_half = 점수(왼쪽 반쪽 합성) − 점수(오른쪽 반쪽 합성)
   D_half ≈ f(좌우 차이 특징) = Σ β_k · z(Δ특징_k) + 통제(yaw, pitch, roll)
   - 표준화 계수 β (특징 1 SD 차이당 점수 차), HC3 표준오차
   - 인물 단위 10겹 교차검증 R², 특징 하나씩 뺐을 때 R² 감소(기여도)
   - 동양/서양·남/여 집단마다 계수가 다른지 (상호작용 F 검정)
2) K-Face 검증 (같은 사람 실제 각도):
   - 정면 한 장의 D_half, f(특징) 가 실제로 돌린 사진의 D_turn 을 예측하나
   - 혼합효과: D_turn ~ f̂ × |yaw| + 조명 + (1 | 사람)  → 비대칭 × yaw 상호작용
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from khuda_cv.halfface import FEATURES  # noqa: E402


def zfit(df, cols):
    mu, sd = df[cols].mean(), df[cols].std()
    return mu, sd


def main():
    from khuda_cv.kface import add_unit
    import pandas as pd
    import statsmodels.formula.api as smf
    from scipy.stats import binomtest, pearsonr, spearmanr, wilcoxon
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import KFold, cross_val_predict

    ap = argparse.ArgumentParser()
    ap.add_argument("--scut", required=True)
    ap.add_argument("--kface", default=None)
    ap.add_argument("--max-yaw", type=float, default=5.0)
    ap.add_argument("--min-brightness", type=float, default=40.0, help="K-Face 어두운 조명 제외")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "side_function.json"))
    args = ap.parse_args()
    R: dict = {}

    df = pd.read_csv(args.scut)
    df["eth"] = np.where(df.name.str[0] == "A", "asian", "caucasian")
    df["sex"] = np.where(df.name.str[1] == "F", "female", "male")
    R["n_all"] = len(df)
    df = df[df.yaw.abs() <= args.max_yaw].dropna(subset=FEATURES).copy()
    R["n"] = len(df)
    D = df.D_half

    # ---- 분포: 반쪽 사이에 차이가 있나, 공통 방향이 있나
    R["D_half"] = {"mean": float(D.mean()), "sd": float(D.std()), "median": float(D.median()),
                   "share_abs_ge_0.05": float((D.abs() >= 0.05).mean()),
                   "share_left": float((D >= 0.05).mean()), "share_right": float((D <= -0.05).mean()),
                   "wilcoxon_p": float(wilcoxon(D).pvalue),
                   "sign_p": float(binomtest(int((D > 0).sum()), len(D)).pvalue)}
    for g, s in df.groupby("eth"):
        R["D_half"][f"mean_{g}"] = float(s.D_half.mean())
        R["D_half"][f"wilcoxon_p_{g}"] = float(wilcoxon(s.D_half).pvalue)

    # ---- 해석 가능한 함수
    mu, sd = zfit(df, FEATURES)
    Z = (df[FEATURES] - mu) / sd
    Z.columns = [f"z_{c}" for c in FEATURES]
    dz = pd.concat([df[["D_half", "yaw", "pitch", "roll", "eth", "sex", "name"]], Z], axis=1)
    terms = " + ".join(Z.columns)
    form = f"D_half ~ {terms} + yaw + pitch + roll"
    m = smf.ols(form, dz).fit(cov_type="HC3")
    R["model"] = {"formula": form, "r2": float(m.rsquared), "n": int(m.nobs),
                  "coef": {c: [float(m.params[f"z_{c}"]), float(m.bse[f"z_{c}"]), float(m.pvalues[f"z_{c}"])] for c in FEATURES},
                  "controls": {c: [float(m.params[c]), float(m.pvalues[c])] for c in ["yaw", "pitch", "roll"]},
                  "feature_mean": mu.to_dict(), "feature_sd": sd.to_dict()}

    X = dz[list(Z.columns) + ["yaw", "pitch", "roll"]].values
    kf = KFold(10, shuffle=True, random_state=0)

    def cv_r2(Xm):
        p = cross_val_predict(LinearRegression(), Xm, dz.D_half.values, cv=kf)
        return float(1 - ((dz.D_half - p) ** 2).sum() / ((dz.D_half - dz.D_half.mean()) ** 2).sum()), p

    r2_full, pred = cv_r2(X)
    r2_ctrl, _ = cv_r2(dz[["yaw", "pitch", "roll"]].values)
    R["cv"] = {"r2_full": r2_full, "r2_controls_only": r2_ctrl,
               "pearson": float(pearsonr(pred, dz.D_half)[0]),
               "direction_acc": float(((pred > 0) == (dz.D_half > 0))[dz.D_half.abs() >= 0.05].mean())}
    drop = {}
    for i, c in enumerate(FEATURES):
        keep = [j for j in range(X.shape[1]) if j != i]
        drop[c] = r2_full - cv_r2(X[:, keep])[0]
    R["cv"]["drop_one_r2"] = drop

    # ---- 집단별 계수 차이 (동서양·성별)
    het = {}
    for g in ["eth", "sex"]:
        full = smf.ols(f"D_half ~ ({terms}) * C({g}) + yaw + pitch + roll", dz).fit()
        base = smf.ols(f"D_half ~ {terms} + C({g}) + yaw + pitch + roll", dz).fit()
        f, p, _ = full.compare_f_test(base)
        per = {}
        for lv, s in dz.groupby(g):
            mm = smf.ols(form, s).fit(cov_type="HC3")
            per[lv] = {c: [float(mm.params[f"z_{c}"]), float(mm.bse[f"z_{c}"])] for c in FEATURES}
            per[lv]["n"] = int(mm.nobs)
        het[g] = {"F": float(f), "p": float(p), "per_group": per}
    R["heterogeneity"] = het

    # ---- 사람 평점과 관계: 비대칭(좌우 반쪽 점수 차 크기)이 큰 사람은 평점이 낮나
    rho, p = spearmanr(df.D_half.abs(), df.score)
    R["absD_vs_score"] = {"spearman": float(rho), "p": float(p)}

    # ---- K-Face 검증
    if args.kface:
        k = add_unit(pd.read_csv(args.kface, dtype={"person": str})).dropna(subset=FEATURES + ["D_turn", "light_LR"])
        k = k[k.face_brightness >= args.min_brightness]
        Zk = (k[FEATURES] - mu) / sd
        Zk.columns = [f"z_{c}" for c in FEATURES]
        Zk["yaw"], Zk["pitch"], Zk["roll"] = k.yaw_C7, 0.0, 0.0
        geo = [f for f in FEATURES if f != "brightness"]
        k = k.assign(f_hat=m.predict(Zk).values - m.params["yaw"] * k.yaw_C7.values,
                     f_geo=sum(m.params[f"z_{f}"] * Zk[f"z_{f}"] for f in geo).values)  # 밝기 뺀 '얼굴 모양' 부분
        kv = {"n": int(len(k))}
        for a, b in [("D_half", "D_turn"), ("f_hat", "D_turn"), ("f_geo", "D_turn"), ("D_half", "D_12"), ("D_half", "D_26"),
                     ("light_LR", "D_turn"), ("light_LR", "D_half")]:
            s_ = k[[a, b]].dropna()
            r, p = pearsonr(s_[a], s_[b])
            kv[f"r_{a}_{b}"] = [float(r), float(p)]
        # 조명·사람 통제 후에도 예측하나 (사람 안에서 조명·표정이 바뀔 때)
        for v in ["D_half", "f_geo"]:
            mm = smf.ols(f"D_turn ~ {v} + light_LR + C(unit)", k).fit()
            kv[f"D_turn_on_{v}_ctrl_light_person"] = [float(mm.params[v]), float(mm.pvalues[v])]
        kv["within_person_r"] = {p_: float(np.corrcoef(g.D_half, g.D_turn)[0, 1]) for p_, g in k.groupby("unit")}
        pm = k.groupby("unit")[["D_half", "f_geo", "D_turn", "light_LR"]].mean()
        kv["per_person"] = pm.round(4).to_dict(orient="index")
        # 긴 형식: 각도 12°, 26° → 모양 효과가 각도와 함께 커지나 (비대칭 × yaw)
        L = pd.concat([k.assign(absyaw=12, D=k.D_12), k.assign(absyaw=26, D=k.D_26)]).dropna(subset=["D"])
        L["yaw_s"] = L.absyaw / 26
        for v in ["D_half", "f_geo"]:
            mx = smf.mixedlm(f"D ~ {v} * yaw_s + light_LR", L, groups=L.unit).fit()
            kv[f"mixed_{v}"] = {c_: [float(mx.params[c_]), float(mx.pvalues[c_])] for c_ in [v, "yaw_s", f"{v}:yaw_s", "light_LR"]}
        R["kface"] = kv
        k.to_csv(Path(args.out).with_suffix(".kface.csv"), index=False)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(R, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    c = R["model"]["coef"]
    print(f"n = {R['n']} (|yaw| ≤ {args.max_yaw}°)")
    print("D_half:", {k_: round(v, 4) for k_, v in R["D_half"].items()})
    print(f"설명력 R² {R['model']['r2']:.3f}, 교차검증 R² {R['cv']['r2_full']:.3f} (통제만 {R['cv']['r2_controls_only']:.3f}), 방향 정확도 {R['cv']['direction_acc']:.2f}")
    for f_ in sorted(FEATURES, key=lambda f_: -abs(c[f_][0])):
        print(f"  {f_:15s} β {c[f_][0]:+.4f} ± {c[f_][1]:.4f}  p {c[f_][2]:.1e}  ΔR² {R['cv']['drop_one_r2'][f_]:+.4f}")
    print("집단 차이:", {g: (round(v['F'], 2), f"{v['p']:.1e}") for g, v in het.items()})
    if args.kface:
        print("K-Face:", json.dumps({k_: v for k_, v in R["kface"].items() if k_ != "per_person"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
