"""반쪽 이미지로 점수 모델을 다시 학습해, 반쪽만 vs 반쪽 합성을 공정하게 비교.

지난 비교(research_qa 12절)는 온전한 얼굴로 학습한 점수 모델에 반쪽 입력을 넣었으므로
반쪽만 방식에 불리했을 수 있음. 여기서는 입력 종류마다 같은 CLIP 특징 위에 점수 헤드(Ridge)를
따로 학습해, 각 방식이 자기 입력에 맞춘 모델로 비교되게 함.

헤드 (모두 머리카락·배경 회색, SCUT 공식 60/40 분할, 시험 인물은 학습에 없음)
  full    : 얼굴만 남긴 온전한 얼굴 1장          → 사람 평점
  half    : 왼쪽 반쪽, 오른쪽 반쪽(좌우반전) 2장 → 둘 다 같은 사람 평점
  chimera : LL, RR 합성 2장                      → 둘 다 같은 사람 평점

    python scripts/retrain_half_heads.py embed --crops data/scut_crops.npz \
        --scut-root datasets/score/SCUT-FBP5500_v2 --out outputs/half_heads_emb.npz
    python scripts/retrain_half_heads.py kface --data datasets/pose/K-Face/sample --out outputs/half_heads_kface.npz
    python scripts/retrain_half_heads.py fit --emb outputs/half_heads_emb.npz --kface-emb outputs/half_heads_kface.npz \
        --sides outputs/kface_sides.csv --out outputs/half_heads_summary.json --save-heads models/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

KINDS = ["full", "L", "Rf", "LL", "RR"]   # Rf = 오른쪽 반쪽을 좌우반전 (왼쪽 반쪽과 같은 자리)


def make_inputs(img, lm, dx=0):
    from halfonly_compare import half_only
    from khuda_cv.halfface import composites, mask_outside_face
    l2 = lm.copy()
    l2[:, 0] += dx
    ll, rr = composites(img, l2)
    return {"full": mask_outside_face(img, l2), "L": half_only(img, l2, "L"),
            "Rf": cv2.flip(half_only(img, l2, "R"), 1),
            "LL": mask_outside_face(ll, l2), "RR": mask_outside_face(rr, l2)}


def run_embed(args):
    from khuda_cv.face import FaceAnalyzer
    from khuda_cv.scorer import embed, load_clip
    B16 = ("ViT-B-16", "laion2b_s34b_b88k")
    d = np.load(args.crops, allow_pickle=True)
    crops, names, y = d["crops"], [str(n) for n in d["names"]], d["scores"]
    split = Path(args.scut_root) / "train_test_files" / "split_of_60%training and 40%testing"
    test = {ln.split()[0] for ln in open(split / "test.txt") if ln.strip()}
    is_test = np.array([n in test for n in names])
    rng = np.random.default_rng(0)
    rel_set = set(rng.choice(np.where(is_test)[0], size=min(args.n_rel, is_test.sum()), replace=False).tolist())
    model, mean, std, dev = load_clip(None, *B16)
    E = {k: np.full((len(names), 512), np.nan, np.float32) for k in KINDS}
    Es = {f"{k}_{dx}": np.full((len(names), 512), np.nan, np.float32) for k in ["L", "Rf", "LL", "RR"] for dx in (-2, 2)}
    ok = np.zeros(len(names), bool)
    with FaceAnalyzer() as fa:
        for i in range(len(names)):
            r = fa.analyze(crops[i])
            if r is None:
                continue
            lm = r.landmarks_px
            V = make_inputs(crops[i], lm)
            ims, keys = [V[k] for k in KINDS], list(KINDS)
            if i in rel_set:
                for dx in (-2, 2):
                    V2 = make_inputs(crops[i], lm, dx)
                    for k in ["L", "Rf", "LL", "RR"]:
                        ims.append(V2[k])
                        keys.append(f"{k}_{dx}")
            e = embed(model, mean, std, dev, np.stack(ims))
            for k, v in zip(keys, e):
                (E if k in E else Es)[k][i] = v
            ok[i] = True
            if i % 250 == 0:
                print(i, flush=True)
    np.savez(args.out, names=np.array(names), y=y, is_test=is_test, ok=ok,
             rel=np.array([i in rel_set for i in range(len(names))]), **E, **Es)


def run_kface(args):
    from khuda_cv.kface import KEYS, iter_conditions, parse_filters
    from khuda_cv.crop import align_crop
    from khuda_cv.face import FaceAnalyzer
    from khuda_cv.scorer import embed, load_clip
    B16 = ("ViT-B-16", "laion2b_s34b_b88k")
    model, mean, std, dev = load_clip(None, *B16)
    meta, E = [], {k: [] for k in KINDS}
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
            V = make_inputs(crop, rc.landmarks_px)
            e = embed(model, mean, std, dev, np.stack([V[k] for k in KINDS]))
            for k, v in zip(KINDS, e):
                E[k].append(v)
            meta.append(cond)
    np.savez(args.out, **{c: np.array([str(m[c]) for m in meta]) for c in KEYS}, **{k: np.stack(v) for k, v in E.items()})


def run_fit(args):
    import pandas as pd
    import statsmodels.formula.api as smf
    from scipy.stats import pearsonr
    from sklearn.linear_model import RidgeCV

    rng = np.random.default_rng(0)
    d = np.load(args.emb, allow_pickle=True)
    ok, te, rel, y = d["ok"], d["is_test"], d["rel"], d["y"]
    tr = ok & ~te
    te = ok & te
    alphas = np.logspace(-3, 2, 12)

    def fit(X, yy):
        return RidgeCV(alphas=alphas).fit(X, yy)

    heads = {
        "full": fit(d["full"][tr], y[tr]),
        "half": fit(np.vstack([d["L"][tr], d["Rf"][tr]]), np.r_[y[tr], y[tr]]),
        "chimera": fit(np.vstack([d["LL"][tr], d["RR"][tr]]), np.r_[y[tr], y[tr]]),
    }
    P = lambda h, k: heads[h].predict(d[k])
    S = {"full": P("full", "full"),
         "half": (P("half", "L") + P("half", "Rf")) / 2,
         "chimera": (P("chimera", "LL") + P("chimera", "RR")) / 2}
    D = {"half": P("half", "L") - P("half", "Rf"), "chimera": P("chimera", "LL") - P("chimera", "RR")}
    # 비교용: 온전한 얼굴 헤드를 반쪽 입력에 그대로 (지난번 방식)
    D["half_fullhead"] = P("full", "L") - P("full", "Rf")
    D["chimera_fullhead"] = P("full", "LL") - P("full", "RR")
    R = {"n_train": int(tr.sum()), "n_test": int(te.sum()), "n_rel": int((rel & ok).sum()), "alpha": {h: float(m.alpha_) for h, m in heads.items()}}

    def boot(fn, idx, n=2000):
        v = np.array([fn(idx[rng.integers(0, len(idx), len(idx))]) for _ in range(n)])
        lo, hi = np.percentile(v, [2.5, 97.5])
        return {"diff": float(fn(idx)), "ci95": [float(lo), float(hi)], "p_two_sided": float(min(1, 2 * min((v <= 0).mean(), (v >= 0).mean())))}

    ti = np.where(te)[0]
    R["test_r_human"] = {h: float(pearsonr(S[h][te], y[te])[0]) for h in S}
    R["test_r_human_single"] = {"half_L": float(pearsonr(P("half", "L")[te], y[te])[0]),
                                "chimera_LL": float(pearsonr(P("chimera", "LL")[te], y[te])[0])}
    R["test_mae"] = {h: float(np.abs(S[h][te] - y[te]).mean()) for h in S}
    r_ = lambda a, i: np.corrcoef(a[i], y[i])[0, 1]
    R["test_r_human_half_minus_chimera"] = boot(lambda i: r_(S["half"], i) - r_(S["chimera"], i), ti)
    R["D_sd"] = {k: float(v[te].std()) for k, v in D.items()}
    R["D_mean"] = {k: float(v[te].mean()) for k, v in D.items()}
    R["r_D_half_chimera"] = float(np.corrcoef(D["half"][te], D["chimera"][te])[0, 1])

    # 신뢰도: 중심선 -2/0/+2
    ri = np.where(rel & ok)[0]
    pr = lambda h, key: heads[h].predict(d[key][ri])
    Ds = {"half": [D["half"][ri]] + [pr("half", f"L_{dx}") - pr("half", f"Rf_{dx}") for dx in (-2, 2)],
          "chimera": [D["chimera"][ri]] + [pr("chimera", f"LL_{dx}") - pr("chimera", f"RR_{dx}") for dx in (-2, 2)]}
    ri = np.arange(len(ri))  # 이후 인덱스는 Ds 안의 위치
    relf = lambda m, i: np.mean([np.corrcoef(Ds[m][a][i], Ds[m][b][i])[0, 1] for a, b in [(0, 1), (0, 2), (1, 2)]])
    R["reliability"] = {m: float(relf(m, ri)) for m in Ds}
    # 3회 평균의 신뢰도 (Spearman-Brown)
    R["reliability_avg3"] = {m: float(3 * v / (1 + 2 * v)) for m, v in R["reliability"].items()}
    R["reliability_half_minus_chimera"] = boot(lambda i: relf("half", i) - relf("chimera", i), ri, 1000)

    # K-Face 타당도
    k = np.load(args.kface_emb, allow_pickle=True)
    from khuda_cv.kface import KEYS, add_unit
    kd = pd.DataFrame({c: k[c] for c in KEYS})
    kd["D_half"] = heads["half"].predict(k["L"]) - heads["half"].predict(k["Rf"])
    kd["D_chimera"] = heads["chimera"].predict(k["LL"]) - heads["chimera"].predict(k["RR"])
    kd["D_half_fullhead"] = heads["full"].predict(k["L"]) - heads["full"].predict(k["Rf"])
    kd["D_chimera_fullhead"] = heads["full"].predict(k["LL"]) - heads["full"].predict(k["RR"])
    sd = pd.read_csv(args.sides, dtype={"person": str, "light": str})
    sd["D_turn"] = ((sd.score_C6 - sd.score_C8) + (sd.score_C5 - sd.score_C9)) / 2
    kd = kd.merge(sd[KEYS + ["brightness", "light_LR", "D_turn"]], on=KEYS)
    kd = kd[kd.brightness >= args.min_brightness].dropna(subset=["D_turn", "light_LR"]).reset_index(drop=True)
    kd = add_unit(kd)
    R["kface_n"] = len(kd)
    R["kface_people"] = int(kd.person.nunique())

    def partial_r(dd, v):
        res = lambda c: smf.ols(f"{c} ~ light_LR + C(unit)", dd).fit().resid
        return np.corrcoef(res(v), res("D_turn"))[0, 1]

    cols = ["D_half", "D_chimera", "D_half_fullhead", "D_chimera_fullhead"]
    R["kface"] = {}
    for v in cols:
        z = (kd[v] - kd[v].mean()) / kd[v].std()
        f = smf.ols("D_turn ~ z + light_LR + C(unit)", kd.assign(z=z)).fit()
        R["kface"][v] = {"partial_r": float(partial_r(kd, v)), "coef_per_sd": float(f.params["z"]), "p": float(f.pvalues["z"]),
                         "r_light": float(pearsonr(kd[v], kd.light_LR)[0]),
                         "within_r_uncontrolled": float(np.mean([np.corrcoef(g[v], g.D_turn)[0, 1] for _, g in kd.groupby("unit")]))}
    groups = [g for _, g in kd.groupby("unit")]
    vals = []
    for _ in range(1000):
        dd = pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for g in groups])
        vals.append(partial_r(dd, "D_half") - partial_r(dd, "D_chimera"))
    vals = np.array(vals)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    R["kface_partial_r_half_minus_chimera"] = {"diff": R["kface"]["D_half"]["partial_r"] - R["kface"]["D_chimera"]["partial_r"],
                                               "ci95": [float(lo), float(hi)],
                                               "p_two_sided": float(min(1, 2 * min((vals <= 0).mean(), (vals >= 0).mean())))}
    json.dump(R, open(args.out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(R, ensure_ascii=False, indent=1))
    if args.save_heads:
        out = Path(args.save_heads)
        for h, m in heads.items():
            np.savez(out / f"scorer_{h}_masked.npz", coef=m.coef_.astype(np.float32), intercept=m.intercept_,
                     arch="ViT-B-16", tag="laion2b_s34b_b88k")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["embed", "kface", "fit"])
    ap.add_argument("--crops")
    ap.add_argument("--scut-root")
    ap.add_argument("--n-rel", type=int, default=800)
    ap.add_argument("--data")
    ap.add_argument("--emb")
    ap.add_argument("--kface-emb")
    ap.add_argument("--sides")
    ap.add_argument("--min-brightness", type=float, default=40)
    ap.add_argument("--save-heads")
    ap.add_argument("--out", required=True)
    from khuda_cv.kface import cli_filters
    cli_filters(ap)
    a = ap.parse_args()
    {"embed": run_embed, "kface": run_kface, "fit": run_fit}[a.mode](a)


if __name__ == "__main__":
    main()
