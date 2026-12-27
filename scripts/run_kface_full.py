"""K-Face 전체 데이터가 오면 명령 한 줄로 전체 분석.

    python scripts/run_kface_full.py --data datasets/pose/K-Face/full
    python scripts/run_kface_full.py --data datasets/pose/K-Face/full --lights 1-30 --people 19062421,19070231 --dry-run

순서 (결과는 --out-dir, 기본 outputs/kface_full/)
  0) 데이터 요약: 사람 수·착용·조명·표정·카메라 (사람 수가 1이면 경고)
  1) analyze_kface.py   : 왼얼(C5,C6) vs 오얼(C8,C9) 실제 각도 점수, 조명 지수 → RQ1·V5·RQ2 (kface_sides.csv, kface_summary.json)
  2) halfface_kface.py  : 정면(C7) 반쪽 합성·좌우 특징 (halfface_kface.csv)
  3) fit_side_function.py / two_stage_function.py : SCUT 함수의 K-Face 검증, 혼합효과 (side_function.json, two_stage.json)
  4) retrain_half_heads.py kface + fit : 반쪽만 vs 합성 (재학습 헤드) K-Face 타당도 (half_heads_summary.json)

SCUT 쪽 파일(outputs/halfface_scut.csv, halfface_appearance.csv, half_heads_emb.npz)은 이미 있어야 함.
기본은 맨얼굴(S001)만. 시간: 조건 1개당 사진 5장 점수 → 400명 × 조명 30 × 표정 3 = 36,000 조건.
맥(MPS)에서 대략 몇 시간 걸리므로 먼저 --lights 1,8,15,22,29 처럼 줄여서 돌려 보기를 권장.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main():
    from khuda_cv.kface import cli_filters, parse_filters, summarize
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-dir", default=str(ROOT / "outputs" / "kface_full"))
    ap.add_argument("--scut-dir", default=str(ROOT / "outputs"), help="SCUT 결과가 있는 폴더")
    ap.add_argument("--steps", default="1234")
    ap.add_argument("--dry-run", action="store_true")
    cli_filters(ap)
    a = ap.parse_args()
    out, sc = Path(a.out_dir), Path(a.scut_dir)
    out.mkdir(parents=True, exist_ok=True)
    s = summarize(a.data)
    acc, lights, people = parse_filters(a)
    print("데이터:", s)
    if s["people"] < 2:
        print("[주의] 사람이 1명 → 사람 간 비교(RQ2)는 불가. 샘플이면 --acc all 로 착용 조건을 단위로 사용.")
    n_people = len(people) if people else s["people"]
    n_light = len(lights) if lights else s["lights"]
    n_acc = len(acc) if acc else len(s["accessories"])
    n_cond = n_people * n_acc * n_light * len(s["expressions"])
    print(f"예상 조건 {n_cond:,}개 (사진 {n_cond * 5:,}장 점수)")
    f = ["--acc", a.acc, "--lights", a.lights, "--people", a.people]
    py = sys.executable
    S = lambda n: str(ROOT / "scripts" / n)
    steps = []
    if "1" in a.steps:
        steps.append([py, S("analyze_kface.py"), "--data", a.data, "--out", str(out / "kface_sides.csv"),
                      "--json", str(out / "kface_summary.json"), *f])
    if "2" in a.steps:
        steps.append([py, S("halfface_kface.py"), "--data", a.data, "--sides", str(out / "kface_sides.csv"),
                      "--out", str(out / "halfface_kface.csv"), *f])
    if "3" in a.steps:
        steps.append([py, S("fit_side_function.py"), "--scut", str(sc / "halfface_scut.csv"),
                      "--kface", str(out / "halfface_kface.csv"), "--out", str(out / "side_function.json")])
        steps.append([py, S("two_stage_function.py"), "--scut", str(sc / "halfface_scut.csv"),
                      "--app", str(sc / "halfface_appearance.csv"), "--kface", str(out / "halfface_kface.csv"),
                      "--out", str(out / "two_stage.json")])
    if "4" in a.steps:
        steps.append([py, S("retrain_half_heads.py"), "kface", "--data", a.data, "--out", str(out / "half_heads_kface.npz"), *f])
        steps.append([py, S("retrain_half_heads.py"), "fit", "--emb", str(sc / "half_heads_emb.npz"),
                      "--kface-emb", str(out / "half_heads_kface.npz"), "--sides", str(out / "kface_sides.csv"),
                      "--out", str(out / "half_heads_summary.json")])
    for cmd in steps:
        print("\n$", " ".join(cmd[1:]), flush=True)
        if not a.dry_run:
            subprocess.run(cmd, check=True)
    print(f"\n끝. 결과: {out}")


if __name__ == "__main__":
    main()
