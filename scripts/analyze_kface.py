"""K-Face(AI Hub 한국인 안면) 다각도·다조명 분석 → RQ1(얼사 존재) + V5(조명 반론) 예비 검증.

    python scripts/analyze_kface.py --data datasets/pose/K-Face/sample --acc all   # 샘플(1명 × 착용 6조건)
    python scripts/analyze_kface.py --data datasets/pose/K-Face/full               # 전체 데이터 (기본 맨얼굴 S001)

파일 이름 {사람ID}_{착용 S}_{조명 L}_{표정 E}_{카메라 C}.jpg 로 읽음 (khuda_cv/kface.py).
주의: 샘플의 S001~S006 은 사람이 아니라 착용 조건. 사람이 1명뿐이면 착용 조건을 분석 단위로 대신함.
카메라(샘플에서 실측한 yaw, + = 왼얼): C6 +14°, C5 +28°, C7 정면 0°, C8 −14°, C9 −28°
→ 같은 사람·같은 조명·같은 표정에서 '같은 각도'의 왼얼/오얼 쌍이 정확히 있음 (통제 실험).

D = 점수(C5,C6 평균) − 점수(C8,C9 평균)  (+면 왼얼이 높음)
조명 좌우 지수 = 정면(C7) 사진에서 얼굴 왼쪽 절반 밝기 − 오른쪽 절반 밝기 (본인 기준, +면 왼쪽이 밝음)
V5: D가 조명 지수를 따라가는지(조명 효과) vs 사람마다 조명과 무관하게 일정한지(얼굴 효과)를
     혼합모형 D ~ 조명지수 + (1 | 사람) 으로 나눔.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

LEFT_CAMS, RIGHT_CAMS, FRONT = ("C5", "C6"), ("C8", "C9"), "C7"


def cam_of(p: Path) -> str:
    return p.stem.split("_")[-1]


def face_light_index(img_rgb, r) -> tuple[float, float]:
    """정면 사진에서 (얼굴 평균 밝기, 본인 왼쪽−오른쪽 밝기 차 / 평균)."""
    pts = r.landmarks_px[:468, :2].astype(np.int32)
    hull = cv2.convexHull(pts)
    mask = np.zeros(img_rgb.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, hull, 1)
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mid = int(r.landmarks_px[1, 0])  # 코끝 x
    xs = np.arange(gray.shape[1])[None, :]
    img_left = (mask > 0) & (xs < mid)    # 이미지 왼쪽 = 본인 오른쪽
    img_right = (mask > 0) & (xs >= mid)  # 이미지 오른쪽 = 본인 왼쪽
    m = gray[mask > 0].mean()
    return float(m), float((gray[img_right].mean() - gray[img_left].mean()) / max(m, 1e-6))


def extract(data: Path, out: Path, accessories=("S001",), lights=None, people=None):
    from khuda_cv.crop import align_crop
    from khuda_cv.face import FaceAnalyzer
    from khuda_cv.scorer import BeautyScorer

    scorer = BeautyScorer()
    print(f"점수 모델: {scorer.name}")
    rows = []
    from khuda_cv.kface import iter_conditions
    with FaceAnalyzer() as fa:
        for j, (cond, files) in enumerate(iter_conditions(data, accessories, lights, people, cams=(FRONT,) + LEFT_CAMS + RIGHT_CAMS)):
            row = dict(cond)
            fr = files.get(FRONT)
            if fr is not None:
                img = cv2.cvtColor(cv2.imread(str(fr)), cv2.COLOR_BGR2RGB)
                r = fa.analyze(img)
                if r is not None:
                    row["brightness"], row["light_LR"] = face_light_index(img, r)
            for cam in LEFT_CAMS + RIGHT_CAMS:
                f = files.get(cam)
                if f is None:
                    continue
                img = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
                r = fa.analyze(img)
                if r is None:
                    continue
                row[f"yaw_{cam}"] = r.yaw
                row[f"score_{cam}"] = float(scorer.score(align_crop(img, r.landmarks_px))[0])
            rows.append(row)
            if j % 100 == 0:
                print(f"  조건 {j} 완료", flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("person", "acc", "light", "expr"), k))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return out


def analyze(csv_path: Path, min_brightness: float, json_out: Path | None = None):
    import pandas as pd
    import statsmodels.formula.api as smf
    from scipy.stats import binomtest, pearsonr, ttest_1samp

    from khuda_cv.kface import add_unit
    df = add_unit(pd.read_csv(csv_path, dtype={"person": str}))
    sc = [f"score_{c}" for c in LEFT_CAMS + RIGHT_CAMS]
    yw = [f"yaw_{c}" for c in LEFT_CAMS + RIGHT_CAMS]
    print(f"\n카메라별 측정 yaw 중앙값: " + ", ".join(f"{c[4:]} {df[c].median():+.1f}°" for c in yw))
    df = df.dropna(subset=sc + ["brightness", "light_LR"])
    n0 = len(df)
    df = df[df.brightness >= min_brightness]
    print(f"사용 조건 {len(df)}/{n0} (얼굴 밝기 < {min_brightness} 인 어두운 조명 제외)")
    df["D"] = df[sc[:2]].mean(1) - df[sc[2:]].mean(1)

    print("\n[RQ1] 단위(사람, 1명이면 착용 조건)별 D = 왼얼(C5,C6) − 오얼(C8,C9), 조명×표정 반복")
    print(f"{"단위":>5} {'n':>4} {'D 평균':>8} {'95% CI':>17} {'D>0 비율':>8}  판정")
    verdicts = {}
    for p, g in df.groupby("unit"):
        d = g.D.values
        se = d.std(ddof=1) / np.sqrt(len(d))
        lo, hi = d.mean() - 1.96 * se, d.mean() + 1.96 * se
        v = "왼얼사" if lo > 0 and d.mean() >= 0.05 else "오얼사" if hi < 0 and d.mean() <= -0.05 else "차이 거의 없음"
        verdicts[p] = v
        print(f"{p:>5} {len(d):4d} {d.mean():+8.3f} [{lo:+.3f}, {hi:+.3f}] {np.mean(d > 0):8.0%}  {v}")

    print("\n[V5] 조명이 D를 바꾸나?")
    r, pv = pearsonr(df.light_LR, df.D)
    print(f"  조명 좌우 지수 vs D 상관 r = {r:+.3f} (p = {pv:.2g}), n = {len(df)}")
    m = smf.mixedlm("D ~ light_LR", df, groups=df["unit"]).fit(reml=True)
    var_p = float(m.cov_re.iloc[0, 0])
    print(f"  혼합모형 D ~ 조명지수 + (1|단위): 조명 계수 {m.params['light_LR']:+.3f} (p = {m.pvalues['light_LR']:.2g}), "
          f"단위 간 분산 {var_p:.4f}, 잔차 분산 {m.scale:.4f}, ICC(단위) = {var_p / (var_p + m.scale):.2f}")
    q = df.light_LR.quantile([1 / 3, 2 / 3]).values
    df["light_side"] = np.where(df.light_LR <= q[0], "오른쪽 밝음", np.where(df.light_LR >= q[1], "왼쪽 밝음", "가운데"))
    agree = []
    print(f"  단위별 판정을 조명 쪽별로 따로 (조명 지수 하위/상위 1/3):")
    for p, g in df.groupby("unit"):
        parts = {}
        for side in ("오른쪽 밝음", "왼쪽 밝음"):
            d = g[g.light_side == side].D
            parts[side] = d.mean() if len(d) >= 3 else np.nan
        same = np.sign(parts["오른쪽 밝음"]) == np.sign(parts["왼쪽 밝음"])
        agree.append(bool(same))
        print(f"   {p}: 오른쪽 밝을 때 D {parts['오른쪽 밝음']:+.3f} · 왼쪽 밝을 때 D {parts['왼쪽 밝음']:+.3f} → "
              f"{'방향 유지' if same else '방향 뒤집힘'}")
    print(f"  조명을 바꿔도 D 방향 유지: {sum(agree)}/{len(agree)} 단위")

    # 조명 효과를 빼고 남는 사람별 얼굴 효과: D ~ 조명지수 + 사람 (사람별 절편 = 조명이 좌우 균형일 때 D)
    ols = smf.ols("D ~ light_LR + C(unit) - 1", df).fit()
    ci = ols.conf_int()
    print("\n[RQ1, 조명 보정] 조명이 좌우 균형(지수 0)일 때 단위별 D")
    adj = {}
    for p in sorted(df.unit.unique()):
        k = f"C(unit)[{p}]"
        lo, hi = ci.loc[k]
        adj[p] = ols.params[k]
        v = "왼얼사" if lo > 0 and adj[p] >= 0.05 else "오얼사" if hi < 0 and adj[p] <= -0.05 else "차이 거의 없음"
        print(f"   {p}: D {adj[p]:+.3f} [{lo:+.3f}, {hi:+.3f}]  {v}")
    print(f"   조명 계수 {ols.params['light_LR']:+.3f} (조명 지수 0.1 차이 → D {0.1 * ols.params['light_LR']:+.3f}점)")

    D_person = pd.Series(adj)
    summary = {"units": "person" if df.person.nunique() > 1 else "accessory (1명 샘플)",
               "n_people": int(df.person.nunique()), "n_units": int(df.unit.nunique()), "n_conditions": int(len(df)),
               "light_r": float(r), "light_coef": float(ols.params["light_LR"]),
               "icc_unit": float(var_p / (var_p + m.scale)),
               "unit_D_adj": {str(u): float(v) for u, v in adj.items()},
               "unit_ci": {str(u): [float(x) for x in ci.loc[f"C(unit)[{u}]"]] for u in adj},
               "n_left": int(sum(ci.loc[f"C(unit)[{u}]"][0] > 0 and adj[u] >= 0.05 for u in adj)),
               "n_right": int(sum(ci.loc[f"C(unit)[{u}]"][1] < 0 and adj[u] <= -0.05 for u in adj)),
               "share_D_pos": float((D_person > 0).mean()),
               "sign_test_p": float(binomtest(int((D_person > 0).sum()), len(D_person)).pvalue),
               "light_flip_keep": [int(sum(agree)), len(agree)]}
    # RQ2: 공통 방향(고정 절편) vs 개인차(사람 간 SD), 조명 통제
    m2 = smf.mixedlm("D ~ light_LR", df, groups=df["unit"]).fit(reml=True)
    summary["common_mean_D"] = [float(m2.params["Intercept"]), float(m2.pvalues["Intercept"])]
    summary["between_unit_sd"] = float(np.sqrt(max(float(m2.cov_re.iloc[0, 0]), 0)))
    print(f"\n[RQ2] 공통 평균 D {m2.params['Intercept']:+.3f} (p = {m2.pvalues['Intercept']:.2g}), "
          f"단위 간 SD {summary['between_unit_sd']:.3f}  → SD가 평균보다 크면 '사람마다 다름'")
    if json_out:
        import json
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json.dump(summary, open(json_out, "w"), ensure_ascii=False, indent=1)
        print(f"저장 {json_out}")
    print(f"\n[RQ2 예비, 조명 보정 D] 단위 D>0 {int((D_person > 0).sum())}/{len(D_person)}명, "
          f"부호검정 p = {binomtest(int((D_person > 0).sum()), len(D_person)).pvalue:.2f}, "
          f"t검정 p = {ttest_1samp(D_person, 0).pvalue:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "datasets/pose/K-Face/sample")
    ap.add_argument("--csv", type=Path, default=None, help="이미 뽑은 CSV (있으면 추출 생략)")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/kface_sides.csv")
    ap.add_argument("--min-brightness", type=float, default=40.0)
    ap.add_argument("--json", type=Path, default=None, help="요약 JSON 저장 경로")
    from khuda_cv.kface import cli_filters, parse_filters, summarize
    cli_filters(ap)
    args = ap.parse_args()
    if not args.csv:
        print("데이터 요약:", summarize(args.data))
    path = args.csv or extract(args.data, args.out, *parse_filters(args))
    analyze(path, args.min_brightness, args.json)


if __name__ == "__main__":
    main()
