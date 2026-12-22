"""BIWI 정답 자세로 우리 yaw/pitch/roll과 왼얼/오얼 판별을 검증.

    python scripts/eval_pose_biwi.py --step 10          # 10프레임마다 1장
    python scripts/eval_pose_biwi.py --subjects 01 05   # 일부 인물만

출력: 인물별/전체 MAE(도), 왼얼·오얼 판별 정확도(정면 구간 제외), 결과 CSV.
BIWI 자세 파일: 3x3 회전행렬 + 이동. 같은 오일러 분해를 쓰고 yaw 부호를 맞춘다.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from khuda_cv.face import FaceAnalyzer, side_label  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def biwi_euler(R: np.ndarray) -> tuple[float, float, float]:
    """BIWI 회전행렬 → (yaw, pitch, roll). yaw +: 왼얼 (우리 규칙과 같음)."""
    pitch = math.degrees(math.atan2(R[2, 1], R[2, 2]))
    yaw = math.degrees(math.asin(-max(-1.0, min(1.0, R[2, 0]))))
    roll = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    return yaw, pitch, roll


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=ROOT / "datasets/pose/BIWI/data", type=Path)
    ap.add_argument("--step", type=int, default=10, help="N프레임마다 1장 사용")
    ap.add_argument("--subjects", nargs="*", help="예: 01 05 (기본: 전부)")
    ap.add_argument("--out", default=ROOT / "outputs/eval_biwi.csv", type=Path)
    args = ap.parse_args()

    subs = sorted(p for p in args.data.iterdir() if p.is_dir())
    if args.subjects:
        subs = [p for p in subs if p.name in args.subjects]
    args.out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    with FaceAnalyzer() as fa:
        for sd in subs:
            for f in sorted(list(sd.glob("*_rgb.png")) + list(sd.glob("*_rgb.jpg")))[:: args.step]:
                gt = biwi_euler(np.loadtxt(str(f).replace("_rgb.png", "_pose.txt").replace("_rgb.jpg", "_pose.txt"))[:3])
                r = fa.analyze(cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB))
                row = {"subject": sd.name, "frame": f.name,
                       "gt_yaw": gt[0], "gt_pitch": gt[1], "gt_roll": gt[2]}
                if r is not None:
                    row.update(yaw=r.yaw, pitch=r.pitch, roll=r.roll)
                rows.append(row)
            print(f"  {sd.name}: {sum(1 for x in rows if x['subject'] == sd.name)}장", flush=True)

    with open(args.out, "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=["subject", "frame", "gt_yaw", "gt_pitch", "gt_roll",
                                           "yaw", "pitch", "roll"])
        w.writeheader()
        w.writerows(rows)

    ok = [x for x in rows if "yaw" in x]
    print(f"\n검출률 {len(ok)}/{len(rows)} = {len(ok) / max(len(rows), 1):.1%}")
    if not ok:
        return
    for k in ("yaw", "pitch", "roll"):
        err = np.array([x[k] - x["gt_" + k] for x in ok])
        print(f"{k:5s} MAE {np.abs(err).mean():5.2f}°  (편향 {err.mean():+.2f}°)")

    # 왼얼/오얼 판별: 정답이 정면 구간(|yaw|<7°)인 프레임은 제외
    sided = [x for x in ok if side_label(x["gt_yaw"])[0] != "front"]
    acc = np.mean([(x["yaw"] > 0) == (x["gt_yaw"] > 0) for x in sided]) if sided else float("nan")
    print(f"왼얼/오얼 방향 정확도 {acc:.1%}  (n={len(sided)}, 정면 제외)")
    bins = np.mean([side_label(x["yaw"])[1] == side_label(x["gt_yaw"])[1] for x in ok])
    print(f"각도 구간(정면/살짝/중간/많이 × 좌우) 일치율 {bins:.1%}")
    print(f"결과 CSV: {args.out}")


if __name__ == "__main__":
    main()
