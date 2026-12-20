"""매력도 점수 헤드 학습 → models/scorer.npz

    python scripts/train_scorer.py                                 # SCUT + MEBeauty, CLIP ViT-B/16 (권장)
    python scripts/train_scorer.py --no-mebeauty --arch ViT-B-32 --tag laion2b_s34b_b79k   # 1차 모델 재현

1) MediaPipe로 얼굴 찾고 정렬 크롭 (khuda_cv/crop.py)  2) CLIP 임베딩 (원본 + 좌우 반전)
3) 평가: SCUT 공식 60/40 분할, MEBeauty 공식 test 분할 (시험 인물은 학습에 없음)
   MEBeauty 점수(1~10)는 학습 분할의 평균·표준편차로 SCUT 척도(1~5)에 맞춤 (z 변환)
4) 전체 데이터로 다시 학습해 헤드 저장 (백본 이름 포함)
"""
from __future__ import annotations

import argparse
import glob
import io
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from khuda_cv.crop import align_crop  # noqa: E402
from khuda_cv.face import FaceAnalyzer  # noqa: E402
from khuda_cv.scorer import DEFAULT_HEAD, embed, load_clip  # noqa: E402


def scut_data(root: Path, fa):
    lab = [ln.split() for ln in open(root / "train_test_files/All_labels.txt") if ln.strip()]
    split = root / "train_test_files/split_of_60%training and 40%testing"
    test = {ln.split()[0] for ln in open(split / "test.txt") if ln.strip()}
    C, y, is_test = [], [], []
    for i, (n, s) in enumerate(lab):
        img = cv2.cvtColor(cv2.imread(str(root / "Images" / n)), cv2.COLOR_BGR2RGB)
        r = fa.analyze(img)
        if r is None:
            continue
        C.append(align_crop(img, r.landmarks_px))
        y.append(float(s))
        is_test.append(n in test)
        if i % 1000 == 0:
            print(f"   SCUT {i}/{len(lab)}", flush=True)
    return np.array(C), np.array(y), np.array(is_test)


def mebeauty_data(root: Path, fa):
    import pyarrow.parquet as pq
    from PIL import Image

    C, y, is_test = [], [], []
    for f in sorted(glob.glob(str(root / "data/fbp_extended/*.parquet"))):
        for r in pq.read_table(f, columns=["beauty_score", "split", "image_native"]).to_pylist():
            img = np.array(Image.open(io.BytesIO(r["image_native"]["bytes"])).convert("RGB"))
            s = 1024 / max(img.shape[:2])
            if s < 1:
                img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            res = fa.analyze(img)
            if res is None:
                continue
            C.append(align_crop(img, res.landmarks_px))
            y.append(r["beauty_score"])
            is_test.append(r["split"] == "test")
        print(f"   MEBeauty {len(C)}장", flush=True)
    return np.array(C), np.array(y), np.array(is_test)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scut", type=Path, default=ROOT / "datasets/scores/SCUT-FBP5500/SCUT-FBP5500_v2")
    ap.add_argument("--mebeauty", type=Path, default=ROOT / "datasets/scores/MEBeauty")
    ap.add_argument("--no-mebeauty", action="store_true")
    ap.add_argument("--arch", default="ViT-B-16")
    ap.add_argument("--tag", default="laion2b_s34b_b88k")
    ap.add_argument("--out", type=Path, default=DEFAULT_HEAD)
    args = ap.parse_args()

    from scipy.stats import pearsonr
    from sklearn.linear_model import RidgeCV

    print("1) 얼굴 크롭")
    with FaceAnalyzer() as fa:
        sets = {"SCUT": scut_data(args.scut, fa)}
        if not args.no_mebeauty:
            sets["MEBeauty"] = mebeauty_data(args.mebeauty, fa)

    # MEBeauty → SCUT 척도
    ys, ts = sets["SCUT"][1], sets["SCUT"][2]
    mu_s, sd_s = ys[~ts].mean(), ys[~ts].std()
    if "MEBeauty" in sets:
        C, y, t = sets["MEBeauty"]
        sets["MEBeauty"] = (C, (y - y[~t].mean()) / y[~t].std() * sd_s + mu_s, t)

    print(f"2) CLIP 임베딩 ({args.arch}/{args.tag})")
    model, mean, std, dev = load_clip(None, args.arch, args.tag)
    emb = {}
    for k, (C, _, _) in sets.items():
        E = np.concatenate([embed(model, mean, std, dev, C[i:i + 64]) for i in range(0, len(C), 64)])
        Ef = np.concatenate([embed(model, mean, std, dev, C[i:i + 64, :, ::-1]) for i in range(0, len(C), 64)])
        emb[k] = (E, Ef)
        print(f"   {k} {len(E)}장", flush=True)

    def stack(which):
        X = np.vstack([np.vstack([emb[k][0][m], emb[k][1][m]]) for k, (_, _, t) in sets.items()
                       for m in [which(t)]])
        Y = np.concatenate([np.concatenate([y[which(t)], y[which(t)]]) for k, (_, y, t) in sets.items()])
        return X, Y

    alphas = np.logspace(-3, 2, 12)
    print("3) 평가 (시험 인물은 학습에 없음)")
    reg = RidgeCV(alphas=alphas).fit(*stack(lambda t: ~t))
    for k, (_, y, t) in sets.items():
        E, Ef = emb[k]
        p = (reg.predict(E[t]) + reg.predict(Ef[t])) / 2
        print(f"   {k:<9} 시험 {t.sum()}장  Pearson {pearsonr(p, y[t])[0]:.3f}")

    print("4) 전체로 재학습 → 저장")
    reg = RidgeCV(alphas=alphas).fit(*stack(lambda t: np.ones_like(t, dtype=bool)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, coef=reg.coef_.astype(np.float32), intercept=np.float32(reg.intercept_),
             arch=args.arch, tag=args.tag, datasets=",".join(sets))
    print(f"   {args.out}")


if __name__ == "__main__":
    main()
