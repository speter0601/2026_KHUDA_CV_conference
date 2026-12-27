"""K-Face 정면(C7) 사진으로 반쪽 얼굴 합성 → 실제로 돌린 사진의 왼얼/오얼 차이와 비교.

    python scripts/halfface_kface.py --data datasets/pose/K-Face/sample \
        --sides outputs/kface_sides.csv --out outputs/halfface_kface.csv

--sides 는 scripts/analyze_kface.py 가 만든 표 (사람·조명·표정별 C5/C6/C8/C9 점수, 조명 지수).
출력: 사람·조명·표정별 D_half(정면 합성 차), D_face(얼굴 윤곽 밖 가림) + 모양·외형 좌우 차이 특징 + D_turn(실제 돌린 사진 차).
검증 질문: 정면 한 장의 반쪽 합성으로 "돌렸을 때 어느 쪽이 나은지"를 예측할 수 있나?
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main():
    import pandas as pd

    from khuda_cv.crop import align_crop
    from khuda_cv.face import FaceAnalyzer
    from khuda_cv.halfface import appearance_features, composites, mask_outside_face, side_features
    from khuda_cv.kface import KEYS, cli_filters, iter_conditions, parse_filters
    from khuda_cv.scorer import BeautyScorer

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--sides", required=True)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "halfface_kface.csv"))
    cli_filters(ap)
    args = ap.parse_args()

    scorer = BeautyScorer()
    rows = []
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
            ll, rr = composites(crop, rc.landmarks_px)
            lm = rc.landmarks_px
            s = scorer.score(np.stack([ll, rr, mask_outside_face(ll, lm), mask_outside_face(rr, lm)]), flip_avg=False)
            row = {**cond, "yaw_C7": rc.yaw, "pitch_C7": rc.pitch, "roll_C7": rc.roll,
                   "score_LL": float(s[0]), "score_RR": float(s[1]), "D_half": float(s[0] - s[1]),
                   "D_face": float(s[2] - s[3])}
            row.update(side_features(lm, crop))
            row.update(appearance_features(crop, lm))
            rows.append(row)
        print(f"정면 합성 {len(rows)}건")
    hf = pd.DataFrame(rows).astype({"person": str})
    sd = pd.read_csv(args.sides, dtype={"person": str})
    sd["D_12"] = sd.score_C6 - sd.score_C8
    sd["D_26"] = sd.score_C5 - sd.score_C9
    sd["D_turn"] = sd[["D_12", "D_26"]].mean(axis=1)
    sd = sd.rename(columns={"brightness": "face_brightness"})  # 특징 brightness(반쪽 밝기 차)와 구분
    out = hf.merge(sd[KEYS + ["face_brightness", "light_LR", "D_12", "D_26", "D_turn"]],
                   on=KEYS, how="left")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"저장 {args.out}")


if __name__ == "__main__":
    main()
