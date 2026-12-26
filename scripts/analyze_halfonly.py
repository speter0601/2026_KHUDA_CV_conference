"""반쪽만 넣기 vs 반쪽 합성: 결과 표 만들기 (scripts/halfonly_compare.py 결과 사용).

    python scripts/analyze_halfonly.py --scut outputs/halfonly_scut.csv --kface outputs/halfonly_kface.csv \
        --out outputs/halfonly_summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
METHODS = {"chimera": "반쪽 합성 (지금)", "raw": "반쪽만 (그대로)", "aligned": "반쪽만 (같은 방향 정렬)"}


def main():
    from khuda_cv.kface import add_unit
    import pandas as pd
    import statsmodels.formula.api as smf
    from scipy.stats import pearsonr

    ap = argparse.ArgumentParser()
    ap.add_argument("--scut", required=True)
    ap.add_argument("--kface", required=True)
    ap.add_argument("--embed", help="halfface_embed.npz (합성 D 의 중심선 -2/0/+2 값, D_shift)")
    ap.add_argument("--min-brightness", type=float, default=40)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    R = {"scut": {}, "kface": {}}

    s = pd.read_csv(args.scut)
    R["scut"]["n"] = len(s)
    for m in ["raw", "aligned"]:
        c = [s[f"D_{m}_{dx}"] for dx in (0, -2, 2)]
        r = np.mean([np.corrcoef(c[i], c[j])[0, 1] for i, j in [(0, 1), (0, 2), (1, 2)]])
        R["scut"][m] = {"reliability": float(r), "mean": float(c[0].mean()), "sd": float(c[0].std()),
                        "r_with_chimera": float(np.corrcoef(c[0], s.D_chimera_0)[0, 1])}
    R["scut"]["chimera"] = {"mean": float(s.D_chimera_0.mean()), "sd": float(s.D_chimera_0.std())}
    if args.embed:
        e = np.load(args.embed, allow_pickle=True)
        idx = {str(n): i for i, n in enumerate(e["names"])}
        Ds = e["D_shift"][[idx[n] for n in s.name]]
        for j in range(Ds.shape[1]):
            s[f"D_chimera_s{j}"] = Ds[:, j]
        r = np.corrcoef(Ds.T)[np.triu_indices(Ds.shape[1], 1)].mean()
        R["scut"]["chimera"]["reliability"] = float(r)
    full = s.score_full_crop
    R["scut"]["distribution"] = {
        "full_face": {"mean": float(full.mean()), "sd": float(full.std()), "r_human": float(pearsonr(full, s.human)[0])},
        "half_only": {"mean": float(s.halfscore_0.mean()), "sd": float(s.halfscore_0.std()), "r_human": float(pearsonr(s.halfscore_0, s.human)[0])},
        "chimera": {"mean": float(s.chimera_score.mean()), "sd": float(s.chimera_score.std()), "r_human": float(pearsonr(s.chimera_score, s.human)[0])},
    }

    k = add_unit(pd.read_csv(args.kface, dtype={"person": str}))
    k = k[k.brightness >= args.min_brightness].dropna(subset=["D_turn", "light_LR"]).copy()
    k = k.rename(columns={"D_chimera_0": "D_chimera", "D_raw_0": "D_raw", "D_aligned_0": "D_aligned"})
    R["kface"]["n"] = len(k)
    for m in METHODS:
        v = f"D_{m}"
        z = (k[v] - k[v].mean()) / k[v].std()
        kk = k.assign(z=z)
        fit = smf.ols("D_turn ~ z + light_LR + C(unit)", kk).fit()
        base = smf.ols("D_turn ~ light_LR + C(unit)", kk).fit()
        within = [np.corrcoef(g[v], g.D_turn)[0, 1] for _, g in k.groupby("unit")]
        R["kface"][m] = {
            "r_D_turn": float(pearsonr(k[v], k.D_turn)[0]),
            "within_person_r_mean": float(np.mean(within)),
            "within_person_r": [float(x) for x in within],
            "coef_per_sd_ctrl": float(fit.params["z"]), "p_ctrl": float(fit.pvalues["z"]),
            "r2_gain_ctrl": float(fit.rsquared - base.rsquared),
            "r_light": float(pearsonr(k[v], k.light_LR)[0]),
        }
    # ---- 유의성 검정
    from scipy.stats import ttest_rel, wilcoxon
    rng = np.random.default_rng(0)
    T = {}
    # (1) 같은 사람의 입력 방식별 점수 수준 차이 (짝 비교)
    for a, b in [("halfscore_0", "chimera_score"), ("halfscore_0", "score_full_crop"), ("chimera_score", "score_full_crop")]:
        d = s[a] - s[b]
        T[f"score_{a}_vs_{b}"] = {"mean_diff": float(d.mean()), "t_p": float(ttest_rel(s[a], s[b]).pvalue),
                                  "wilcoxon_p": float(wilcoxon(d).pvalue), "cohen_dz": float(d.mean() / d.std())}
    # (2) 사람 평점과의 상관 차이 (부트스트랩)
    def boot(fn, data, n=2000):
        vals = [fn(data.iloc[rng.integers(0, len(data), len(data))]) for _ in range(n)]
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return {"diff": float(fn(data)), "ci95": [float(lo), float(hi)], "p_two_sided": float(2 * min(np.mean(np.array(vals) <= 0), np.mean(np.array(vals) >= 0)))}
    T["r_human_half_minus_chimera"] = boot(lambda d: np.corrcoef(d.halfscore_0, d.human)[0, 1] - np.corrcoef(d.chimera_score, d.human)[0, 1], s)
    # (3) 신뢰도 차이 (반쪽만 정렬 vs 그대로) — 합성 신뢰도는 같은 사람의 중심선 흔들기가 없어서 halfface_embed 값과 따로 비교
    rel = lambda d, m: np.mean([np.corrcoef(d[f"D_{m}_{i}"], d[f"D_{m}_{j}"])[0, 1] for i, j in [(0, -2), (0, 2), (-2, 2)]])
    T["reliability_aligned_minus_raw"] = boot(lambda d: rel(d, "aligned") - rel(d, "raw"), s, 1000)
    if args.embed:
        relc = lambda d: np.mean([np.corrcoef(d[f"D_chimera_s{i}"], d[f"D_chimera_s{j}"])[0, 1] for i, j in [(0, 1), (0, 2), (1, 2)]])
        T["reliability_aligned_minus_chimera"] = boot(lambda d: rel(d, "aligned") - relc(d), s, 1000)
        T["reliability_raw_minus_chimera"] = boot(lambda d: rel(d, "raw") - relc(d), s, 1000)
    # (4) K-Face 타당도 차이: 사람 안 상관 평균의 차 (사람 안에서 조건을 다시 뽑는 부트스트랩)
    def within_r(d, v):
        return np.mean([np.corrcoef(g[v], g.D_turn)[0, 1] for _, g in d.groupby("unit")])
    def boot_k(v1, v2, n=2000):
        vals = []
        groups = [g for _, g in k.groupby("unit")]
        for _ in range(n):
            d = pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for g in groups])
            vals.append(within_r(d, v1) - within_r(d, v2))
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return {"diff": float(within_r(k, v1) - within_r(k, v2)), "ci95": [float(lo), float(hi)],
                "p_two_sided": float(2 * min(np.mean(np.array(vals) <= 0), np.mean(np.array(vals) >= 0)))}
    # 조명·사람 통제 후 (잔차끼리) 상관: 조명이 양쪽 모두를 움직이므로 이게 본 비교
    def partial_r(d, v):
        res = lambda y: smf.ols(f"{y} ~ light_LR + C(unit)", d).fit().resid
        return np.corrcoef(res(v), res("D_turn"))[0, 1]
    def boot_p(v1, v2, n=1000):
        groups = [g for _, g in k.groupby("unit")]
        vals = []
        for _ in range(n):
            d = pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for g in groups])
            vals.append(partial_r(d, v1) - partial_r(d, v2))
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return {"diff": float(partial_r(k, v1) - partial_r(k, v2)), "ci95": [float(lo), float(hi)],
                "p_two_sided": float(2 * min(np.mean(np.array(vals) <= 0), np.mean(np.array(vals) >= 0)))}
    for m in METHODS:
        R["kface"][m]["partial_r_ctrl"] = float(partial_r(k, f"D_{m}"))
    T["kface_partial_r_aligned_minus_chimera"] = boot_p("D_aligned", "D_chimera")
    T["kface_partial_r_raw_minus_chimera"] = boot_p("D_raw", "D_chimera")
    T["kface_within_r_aligned_minus_chimera"] = boot_k("D_aligned", "D_chimera")
    T["kface_within_r_raw_minus_chimera"] = boot_k("D_raw", "D_chimera")
    T["kface_within_r_aligned_minus_raw"] = boot_k("D_aligned", "D_raw")
    # (5) 두 방식의 판정 방향 일치율 (SCUT, |D| ≥ 0.05)
    big = (s.D_chimera_0.abs() >= 0.05) & (s.D_aligned_0.abs() >= 0.05)
    T["direction_agree_aligned_chimera"] = float((np.sign(s.D_aligned_0[big]) == np.sign(s.D_chimera_0[big])).mean())
    R["tests"] = T
    json.dump(R, open(args.out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(R, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
