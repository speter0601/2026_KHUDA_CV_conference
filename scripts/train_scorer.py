"""SCUT-FBP5500 평점으로 매력도 점수 헤드 학습 → models/scorer_scut_clip_b32.npz

    python scripts/train_scorer.py            # 약 5~10분 (CPU), MPS 있으면 더 빠름

1) MediaPipe로 얼굴 찾고 정렬 크롭  2) CLIP 임베딩 (원본 + 좌우 반전)
3) 공식 60/40 분할(학습 3,300 / 시험 2,200, 서로 다른 사람)로 Ridge 학습·평가
4) 전체 데이터로 다시 학습해 헤드 저장
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from khuda_cv.crop import align_crop  # noqa: E402
from khuda_cv.face import FaceAnalyzer  # noqa: E402
from khuda_cv.scorer import CLIP_ARCH, CLIP_TAG, DEFAULT_HEAD, embed, load_clip  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scut", type=Path, default=ROOT / "datasets/scores/SCUT-FBP5500/SCUT-FBP5500_v2")
    ap.add_argument("--out", type=Path, default=DEFAULT_HEAD)
    args = ap.parse_args()

    from scipy.stats import pearsonr, spearmanr
    from sklearn.linear_model import RidgeCV

    lab = [ln.split() for ln in open(args.scut / "train_test_files/All_labels.txt") if ln.strip()]
    names = [a for a, _ in lab]
    y = np.array([float(b) for _, b in lab])
    idx = {n: i for i, n in enumerate(names)}

    print("1) 얼굴 크롭")
    crops = np.zeros((len(names), 224, 224, 3), np.uint8)
    with FaceAnalyzer() as fa:
        for i, n in enumerate(names):
            img = cv2.cvtColor(cv2.imread(str(args.scut / "Images" / n)), cv2.COLOR_BGR2RGB)
            r = fa.analyze(img)
            crops[i] = align_crop(img, r.landmarks_px) if r else cv2.resize(img, (224, 224))
            if i % 1000 == 0:
                print(f"   {i}/{len(names)}", flush=True)

    print("2) CLIP 임베딩")
    model, mean, std, dev = load_clip()
    E, Ef = [], []
    for i in range(0, len(crops), 64):
        b = crops[i:i + 64]
        E.append(embed(model, mean, std, dev, b))
        Ef.append(embed(model, mean, std, dev, b[:, :, ::-1]))
        if i % 1024 == 0:
            print(f"   {i}/{len(crops)}", flush=True)
    E, Ef = np.concatenate(E), np.concatenate(Ef)

    print("3) 60/40 분할 평가 (시험 인물은 학습에 없음)")
    split = args.scut / "train_test_files/split_of_60%training and 40%testing"
    tr = [idx[ln.split()[0]] for ln in open(split / "train.txt") if ln.strip()]
    te = [idx[ln.split()[0]] for ln in open(split / "test.txt") if ln.strip()]
    alphas = np.logspace(-3, 2, 12)
    reg = RidgeCV(alphas=alphas).fit(np.vstack([E[tr], Ef[tr]]), np.concatenate([y[tr], y[tr]]))
    p = (reg.predict(E[te]) + reg.predict(Ef[te])) / 2
    print(f"   Pearson {pearsonr(p, y[te])[0]:.3f}  Spearman {spearmanr(p, y[te])[0]:.3f}  "
          f"MAE {np.abs(p - y[te]).mean():.3f}  (alpha {reg.alpha_:.3g})")

    print("4) 전체로 재학습 → 저장")
    reg = RidgeCV(alphas=alphas).fit(np.vstack([E, Ef]), np.concatenate([y, y]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, coef=reg.coef_.astype(np.float32), intercept=np.float32(reg.intercept_),
             arch=CLIP_ARCH, tag=CLIP_TAG)
    print(f"   {args.out}")


if __name__ == "__main__":
    main()
