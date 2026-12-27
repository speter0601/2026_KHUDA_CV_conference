"""같은 사람 다각도 데이터(BIWI 등)로 왼얼/오얼 점수 분석 → RQ1·RQ2 예비 결과 + V5 재판정 안정성.

    python scripts/analyze_sides.py --data datasets/pose/BIWI/data --step 8
    python scripts/analyze_sides.py --frames outputs/sides_frames.csv   # 이미 뽑은 프레임 CSV 재사용

1) 프레임마다: 각도(MediaPipe) + 점수(BeautyScorer, 원본·반전 평균) → outputs/sides_frames.csv
2) 사람별: 판정기(SideJudge)로 D(같은 |yaw| 구간 왼얼−오얼), z, 판정
3) RQ1: D ≠ 0 인 사람 수, 부호 검정 / RQ2: 혼합효과 score ~ s + |yaw| + (1 + s | 사람), s = 왼얼(+1)/오얼(−1)
4) V5(대용): 각 사람 프레임을 시간 순 앞/뒤 절반으로 나눠 따로 판정 → 일치율
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from khuda_cv.judge import SideJudge  # noqa: E402


def extract(data: Path, step: int, out: Path):
    import cv2

    from khuda_cv.crop import align_crop
    from khuda_cv.face import FaceAnalyzer
    from khuda_cv.scorer import BeautyScorer

    scorer = BeautyScorer()
    rows = []
    with FaceAnalyzer() as fa:
        for sd in sorted(p for p in data.iterdir() if p.is_dir()):
            files = sorted(list(sd.glob("*_rgb.png")) + list(sd.glob("*_rgb.jpg")))[::step]
            for t, f in enumerate(files):
                img = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
                r = fa.analyze(img)
                if r is None:
                    continue
                s = float(scorer.score(align_crop(img, r.landmarks_px))[0])
                rows.append({"person": sd.name, "t": t, "frame": f.name, "yaw": r.yaw, "pitch": r.pitch,
                             "roll": r.roll, "asym_index": r.features["asym_index"], "score": s})
            print(f"  {sd.name}: {sum(1 for x in rows if x['person'] == sd.name)}장", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


JUDGE_KW = {}


def judge(rows):
    j = SideJudge(**JUDGE_KW)
    for r in rows:
        j.add(r["yaw"], r["pitch"], r["score"])
    return j.result()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "datasets/pose/BIWI/data")
    ap.add_argument("--step", type=int, default=8)
    ap.add_argument("--frames", type=str, help="기존 프레임 CSV, 쉼표로 여러 개 (있으면 추출 생략)")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/sides_frames.csv")
    ap.add_argument("--min-frames", type=int, default=15, help="한쪽 최소 프레임 수")
    ap.add_argument("--autocorr", type=float, default=5.0, help="유효 표본 = n / autocorr")
    args = ap.parse_args()
    JUDGE_KW.update(min_frames=args.min_frames, autocorr=args.autocorr)

    if args.frames:
        rows = []
        for f in str(args.frames).split(","):
            with open(f, encoding="utf-8") as fp:
                rows += [{k: (v if k in ("person", "frame") else float(v)) for k, v in r.items()}
                         for r in csv.DictReader(fp)]
    else:
        rows = extract(args.data, args.step, args.out)

    people = sorted({r["person"] for r in rows})
    print(f"\n프레임 {len(rows)}장, 사람 {len(people)}명")
    print(f"{'사람':>4} {'왼얼n':>5} {'오얼n':>5} {'D(왼−오)':>9} {'z':>6}  판정        | 앞절반 / 뒤절반")
    res, stab = {}, []
    for p in people:
        pr = sorted((r for r in rows if r["person"] == p), key=lambda r: r["frame"])  # 파일명 = 시간 순
        R = judge(pr)
        half = len(pr) // 2
        a, b = judge(pr[:half]), judge(pr[half:])
        res[p] = R
        d = f"{R['diff']:+9.3f} {R['z']:6.1f}  {R['verdict']:<10}" if R["ready"] else f"{'-':>9} {'-':>6}  (데이터 부족)"
        ha = a["verdict"] if a["ready"] else "부족"
        hb = b["verdict"] if b["ready"] else "부족"
        print(f"{p:>4} {R['n_left']:5d} {R['n_right']:5d} {d} | {ha} / {hb}")
        if a["ready"] and b["ready"]:
            stab.append(a["verdict"] == b["verdict"])

    ready = {p: r for p, r in res.items() if r["ready"]}
    D = np.array([r["diff"] for r in ready.values()])
    if len(D):
        from scipy.stats import binomtest, wilcoxon

        nz = sum(r["verdict"] != "차이 거의 없음" for r in ready.values())
        nl = sum(r["verdict"] == "왼얼사" for r in ready.values())
        nr = sum(r["verdict"] == "오얼사" for r in ready.values())
        print(f"\n[RQ1] 판정 가능 {len(D)}명 중 차이 있음 {nz}명 (왼얼사 {nl}, 오얼사 {nr})")
        print(f"      |D| 중앙값 {np.median(np.abs(D)):.3f}점, 범위 {D.min():+.3f} ~ {D.max():+.3f}")
        print(f"[RQ2] 공통 쏠림? D>0 {int((D > 0).sum())}/{len(D)}명, 부호검정 p={binomtest(int((D > 0).sum()), len(D)).pvalue:.3f}, "
              f"Wilcoxon p={wilcoxon(D).pvalue:.3f}")
    if stab:
        print(f"[V5 대용] 앞/뒤 절반 재판정 일치 {sum(stab)}/{len(stab)} = {np.mean(stab):.0%}")

    try:  # 혼합효과: 공통 효과(고정) vs 사람별 차이(랜덤 기울기)
        import pandas as pd
        import statsmodels.formula.api as smf

        df = pd.DataFrame([r for r in rows if 7 <= abs(r["yaw"]) <= 35 and abs(r["pitch"]) <= 20])
        df["s"] = np.sign(df["yaw"])
        df["ay"] = df["yaw"].abs()
        df["score_c"] = df["score"] - df.groupby("person")["score"].transform("mean")
        full = smf.mixedlm("score_c ~ s + ay", df, groups=df["person"], re_formula="~s").fit(reml=False)
        base = smf.mixedlm("score_c ~ s + ay", df, groups=df["person"], re_formula="~1").fit(reml=False)
        lr = 2 * (full.llf - base.llf)
        from scipy.stats import chi2

        print(f"\n[RQ2 혼합효과] 고정효과 s(왼얼+1/오얼−1) = {full.params['s']:+.4f} (p={full.pvalues['s']:.3f})")
        print(f"               랜덤기울기 s 의 SD = {np.sqrt(max(full.cov_re.iloc[1, 1], 0)):.4f}, "
              f"LRT χ²={lr:.1f}, p≈{chi2.sf(lr, 2):.2g}  (프레임 상관 무시 → 과대평가 가능)")
    except Exception as e:  # noqa: BLE001
        print(f"(혼합효과 생략: {e})")


if __name__ == "__main__":
    main()
