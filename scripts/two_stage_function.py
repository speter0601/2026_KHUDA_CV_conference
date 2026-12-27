"""2단계 얼사 채점 함수: 각도 함수 g + 얼굴 고유 함수 f, 그리고 실제 각도에서의 혼합효과.

    python scripts/two_stage_function.py --scut outputs/halfface_scut.csv \
        --app outputs/halfface_appearance.csv --kface outputs/halfface_kface.csv \
        --out outputs/two_stage.json

1단계 (SCUT 정면 반쪽 합성, 얼굴만 D_face, 4,338명; 반쪽 합성 = 데이터 증강)
    D_face = g(yaw, pitch, roll) + f(Δ특징) + ε
    g: 자세 각도 함수 (선형).  f = Σ β_k z(Δ_k): 모양 10 + 외형 10 좌우 차이 (해석 가능).
    새 인물 검증: 10겹 교차검증 (한 사람 = 사진 1장이라 겹 = 인물 단위),
      Spearman(예측, D_face), Spearman(f, D_face − g) = 각도를 뺀 얼굴 고유 순위상관.

2단계 (K-Face 실제로 돌려 찍은 쌍, 사람 × 조명 × 표정 × |각도| 12°/26°)
    D = β0 + β1 f + β2 f×θ + β3 θ + γ 조명 + (1 + θ | 사람) + ε,   θ = |yaw| / 26
    f 는 1단계 계수를 고정해 그 조건의 정면(C7) 사진에서 계산. β2 = 비대칭(f) × 각도 상호작용.
    새 인물 검증: 사람 하나씩 빼고 적합 → 뺀 사람의 조건별 D 를 고정효과만으로 예측,
      Spearman(사람 안), Spearman(전체 합침), 사람 평균 순위상관(6명이라 참고).
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from khuda_cv.halfface import APPEARANCE, FEATURES  # noqa: E402

GEO = [f for f in FEATURES if f != "brightness"]
FACE = GEO + APPEARANCE
POSE = ["yaw", "pitch", "roll"]
warnings.filterwarnings("ignore")


def main():
    from khuda_cv.kface import add_unit
    import pandas as pd
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    from scipy.stats import spearmanr
    from sklearn.model_selection import KFold

    ap = argparse.ArgumentParser()
    ap.add_argument("--scut", required=True)
    ap.add_argument("--app", required=True)
    ap.add_argument("--kface", required=True)
    ap.add_argument("--max-yaw", type=float, default=5.0)
    ap.add_argument("--min-brightness", type=float, default=40.0)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "two_stage.json"))
    args = ap.parse_args()
    R: dict = {}

    # ---------------- 1단계: SCUT
    df = pd.read_csv(args.scut).merge(pd.read_csv(args.app), on="name")
    df = df[df.yaw.abs() <= args.max_yaw].dropna(subset=FACE + ["D_face"]).reset_index(drop=True)
    mu, sd = df[FACE].mean(), df[FACE].std()

    def Z(d):
        return ((d[FACE] - mu) / sd).clip(-4, 4)

    Xf, Xp, y = Z(df), df[POSE], df.D_face

    def fit(idx):
        X = sm.add_constant(pd.concat([Xp.loc[idx], Xf.loc[idx]], axis=1))
        return sm.OLS(y.loc[idx], X).fit(cov_type="HC3")

    pred, fpart, gpart = np.zeros(len(df)), np.zeros(len(df)), np.zeros(len(df))
    for tr, te in KFold(10, shuffle=True, random_state=0).split(df):
        m = fit(df.index[tr])
        gpart[te] = m.params["const"] + Xp.iloc[te] @ m.params[POSE]
        fpart[te] = Xf.iloc[te] @ m.params[FACE]
        pred[te] = gpart[te] + fpart[te]
    resid_g = y - gpart
    full = fit(df.index)
    R["stage1"] = {
        "n": len(df),
        "g": {c: [float(full.params[c]), float(full.pvalues[c])] for c in POSE},
        "f": {c: [float(full.params[c]), float(full.bse[c]), float(full.pvalues[c])] for c in FACE},
        "intercept": float(full.params["const"]),
        "feature_mean": mu.to_dict(), "feature_sd": sd.to_dict(),
        "heldout": {
            "spearman_full": float(spearmanr(pred, y)[0]),
            "spearman_g_only": float(spearmanr(gpart, y)[0]),
            "spearman_f_vs_D_minus_g": float(spearmanr(fpart, resid_g)[0]),
            "r2_full": float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            "r2_g_only": float(1 - ((y - gpart) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            "direction_acc_f": float(((fpart > 0) == (resid_g > 0))[resid_g.abs() >= 0.05].mean()),
        },
    }
    # 동서양 각각에서 새 인물 순위상관
    eth = np.where(df.name.str[0] == "A", "asian", "caucasian")
    R["stage1"]["heldout"]["spearman_f_by_eth"] = {
        g: float(spearmanr(fpart[eth == g], resid_g[eth == g])[0]) for g in ["asian", "caucasian"]}

    def f_of(d):
        return ((d[FACE] - mu) / sd).clip(-4, 4) @ full.params[FACE]

    # ---------------- 2단계: K-Face
    k = add_unit(pd.read_csv(args.kface, dtype={"person": str}))
    k = k[k.face_brightness >= args.min_brightness].dropna(subset=FACE + ["light_LR"]).copy()
    k["f"] = f_of(k).values
    k["g_front"] = full.params["const"] + k[["yaw_C7", "pitch_C7", "roll_C7"]].values @ full.params[POSE].values
    kv = {"n_conditions": int(len(k)),
          "frontal_check": {  # 1단계 f 가 K-Face 정면 얼굴만 합성 차를 예측하나 (데이터셋 바뀜)
              "spearman_f_D_face": float(spearmanr(k.f, k.D_face - k.g_front)[0]),
              "spearman_f_D_face_within_person": {p: float(spearmanr(g.f, g.D_face - g.g_front)[0]) for p, g in k.groupby("unit")}}}
    L = pd.concat([k.assign(absyaw=12, D=k.D_12), k.assign(absyaw=26, D=k.D_26)]).dropna(subset=["D"]).reset_index(drop=True)
    L["theta"] = L.absyaw / 26
    # f 를 표준화해 계수 비교 쉽게
    fs = L.f.std()
    L["fz"] = L.f / fs
    kv["f_sd"] = float(fs)

    forms = {
        "조명만": "D ~ theta + light_LR",
        "f + 조명": "D ~ fz + theta + light_LR",
        "f×각도 + 조명 (전체)": "D ~ fz * theta + light_LR",
    }

    def mixed(form, data):
        return smf.mixedlm(form, data, groups=data.unit, re_formula="~theta").fit(reml=False)

    fits = {}
    for nm, fm in forms.items():
        m = mixed(fm, L)
        fits[nm] = {"params": {c: [float(m.params[c]), float(m.pvalues[c])] for c in m.fe_params.index},
                    "aic": float(m.aic), "loglik": float(m.llf),
                    "re_sd": {"intercept": float(np.sqrt(m.cov_re.iloc[0, 0])), "theta": float(np.sqrt(m.cov_re.iloc[1, 1]))}}
    kv["mixed"] = fits
    # 사람별 기울기 항이 필요한가 (LRT: 무선 기울기 있음 vs 없음)
    m1 = mixed(forms["f×각도 + 조명 (전체)"], L)
    m0 = smf.mixedlm(forms["f×각도 + 조명 (전체)"], L, groups=L.unit).fit(reml=False)
    from scipy.stats import chi2
    lr = 2 * (m1.llf - m0.llf)
    kv["lrt_random_slope"] = {"stat": float(lr), "p": float(chi2.sf(lr, 2))}

    # 새 인물 검증 (사람 하나씩 빼기)
    loo = {}
    for nm, fm in forms.items():
        preds = np.zeros(len(L))
        for p in L.unit.unique():
            tr, te = L[L.unit != p], L[L.unit == p]
            m = mixed(fm, tr)
            X = te.assign(**{"Intercept": 1.0})
            # 고정효과만으로 예측 (새 사람은 무선효과 모름)
            preds[te.index] = m.predict(te)
        L[f"pred_{nm}"] = preds
        within = {p: float(spearmanr(g[f"pred_{nm}"], g.D)[0]) for p, g in L.groupby("unit")}
        pm = L.groupby("unit")[[f"pred_{nm}", "D"]].mean()
        loo[nm] = {"spearman_pooled": float(spearmanr(preds, L.D)[0]),
                   "spearman_within_mean": float(np.mean(list(within.values()))),
                   "spearman_within": within,
                   "spearman_person_means": float(spearmanr(pm.iloc[:, 0], pm.D)[0]),
                   "direction_acc": float(((preds > 0) == (L.D > 0))[L.D.abs() >= 0.05].mean())}
    kv["leave_one_person_out"] = loo
    R["stage2"] = kv
    L.to_csv(Path(args.out).with_suffix(".kface_long.csv"), index=False)
    pd.DataFrame({"name": df.name, "D_face": y, "g": gpart, "f": fpart, "pred": pred}).to_csv(
        Path(args.out).with_suffix(".scut_heldout.csv"), index=False)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(R, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    h = R["stage1"]["heldout"]
    print(f"[1단계] n={len(df)}  새 인물 Spearman 전체 {h['spearman_full']:.3f} (각도만 {h['spearman_g_only']:.3f}), "
          f"얼굴 고유 f vs (D−g) {h['spearman_f_vs_D_minus_g']:.3f}, 동서양 {h['spearman_f_by_eth']}")
    print("  g:", {c: round(v[0], 4) for c, v in R["stage1"]["g"].items()})
    print("[2단계] K-Face 정면 f→D_face 순위상관", round(kv["frontal_check"]["spearman_f_D_face"], 3))
    for nm, v in fits.items():
        print(f"  {nm}: AIC {v['aic']:.1f}", {c: (round(a, 3), f"{b:.1e}") for c, (a, b) in v["params"].items() if c != "Group Var"})
    print("  무선 기울기 LRT", kv["lrt_random_slope"])
    for nm, v in loo.items():
        print(f"  LOPO {nm}: pooled {v['spearman_pooled']:.3f}, 사람 안 평균 {v['spearman_within_mean']:.3f}, 사람 평균 {v['spearman_person_means']:.2f}, 방향 {v['direction_acc']:.2f}")


if __name__ == "__main__":
    main()
