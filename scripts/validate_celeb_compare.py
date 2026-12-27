"""validate_celeb.py 결과를 '알려진 쪽'(docs/celebrity_known_side.csv)과 맞춰 본다.

  python scripts/validate_celeb_compare.py --csv photos.csv [더] --ident ident.csv [더] --known docs/celebrity_known_side.csv --out outputs/celeb
사람 거르기: 얼굴 인식 유사도 MIN_SIM 미만과 같은 사진 중복은 뺀다. 이름이 ctl_ 로 시작하면 비교용 무작위 인물.
"""
import argparse
import csv
import json
from math import comb
from pathlib import Path

import numpy as np

from validate_celeb import YAW, judge

MIN_SIM = 0.35
MIN_SIDE = 6      # 한쪽 사진이 이보다 적으면 판정하지 않는다


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--csv", nargs="+", required=True)
    a.add_argument("--ident", nargs="+", required=True)
    a.add_argument("--known", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--min-sim", type=float, default=MIN_SIM)
    a.add_argument("--min-face", type=float, default=0, help="얼굴 높이(px) 하한. 민감도 확인용")
    a = a.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    keep = {r["file"] for p in a.ident for r in csv.DictReader(open(p, encoding="utf-8"))
            if float(r["sim"]) >= a.min_sim and r["dup"] == "0"}
    rows = [r for p in a.csv for r in csv.DictReader(open(p, encoding="utf-8")) if float(r["face_px"]) >= a.min_face]
    merged = out / "photos.csv"
    with merged.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    people = judge(merged, out / "people.csv", keep)
    # 어느 쪽이 더 많이 찍혔나: 화질·크기와 무관하게 각도만 센다
    pose = {}
    for r in rows:
        if r["file"] in keep and YAW[0] <= abs(float(r["yaw"])):
            pose.setdefault(r["name"], []).append(float(r["yaw"]) > 0)
    known = {r["name"]: r for r in csv.DictReader(open(a.known, encoding="utf-8"))}
    ctl = [p for p in people if p["name"].startswith("ctl_") and p.get("diff") is not None]
    cd = np.array([p["diff"] for p in ctl])
    cp = np.array([np.mean(pose[p["name"]]) for p in ctl])
    res = {"controls": {"n": len(ctl), "diff_mean": float(cd.mean()), "diff_sd": float(cd.std(ddof=1)),
                        "left_pct": float((cd > 0).mean() * 100), "shown_left_mean": float(cp.mean()), "shown_left_sd": float(cp.std(ddof=1)),
                        "shown_left_range": [float(cp.min()), float(cp.max())],
                        "corr_diff_vs_shown": float(np.corrcoef(cd, cp)[0, 1]),
                        "verdicts": {v: sum(p["verdict"] == v for p in ctl) for v in {p["verdict"] for p in ctl}}},
           "known": []}
    for p in people:
        k = known.get(p["name"])
        if not k:
            continue
        s = 1 if k["side"] == "left" else -1
        q = pose.get(p["name"], [])
        r = {**p, "known": k["side"], "basis": k["basis"], "shown_left": float(np.mean(q)) if q else None, "n_pose": len(q)}
        if p.get("diff") is not None and min(p["n_left"], p["n_right"]) >= MIN_SIDE:
            r["model_match"] = p["diff"] * s > 0
            r["ctl_pctl"] = float((cd < p["diff"]).mean() * 100)
        if "model_match" in r:  # 두 비교를 같은 사람들로
            r["shown_match"] = (r["shown_left"] - 0.5) * s > 0
            r["shown_ctl_as_extreme"] = float((np.abs(cp - 0.5) >= abs(r["shown_left"] - 0.5)).mean() * 100)
        res["known"].append(r)
    for key in ("model_match", "shown_match"):
        v = [r[key] for r in res["known"] if r.get(key) is not None]
        n, h = len(v), sum(v)
        res[key] = {"hit": h, "n": n, "p_chance": sum(comb(n, i) for i in range(h, n + 1)) / 2 ** n}
    (out / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
