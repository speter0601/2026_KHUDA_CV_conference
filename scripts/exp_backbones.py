"""실험: 점수 백본 비교 (CLIP vs DINOv2, 11주차 DINO 적용). 같은 크롭·분할·Ridge, 백본만 바꿈.

    python scripts/exp_backbones.py --scut datasets/scores/SCUT-FBP5500/SCUT-FBP5500_v2

결과 (2026-12-21, SCUT 60/40 시험 2,200명): CLIP ViT-B/32 Pearson 0.909, DINOv2 ViT-S/14 0.875.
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


def crops_of(scut: Path):
    lab = [ln.split() for ln in open(scut / "train_test_files/All_labels.txt") if ln.strip()]
    names = [a for a, _ in lab]
    y = np.array([float(b) for _, b in lab])
    C = np.zeros((len(names), 224, 224, 3), np.uint8)
    with FaceAnalyzer() as fa:
        for i, n in enumerate(names):
            img = cv2.cvtColor(cv2.imread(str(scut / "Images" / n)), cv2.COLOR_BGR2RGB)
            r = fa.analyze(img)
            C[i] = align_crop(img, r.landmarks_px) if r else cv2.resize(img, (224, 224))
    return names, y, C


def dino_embedder(name):
    import torch
    from transformers import AutoModel

    m = AutoModel.from_pretrained(name).eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def f(a):
        t = torch.from_numpy(np.ascontiguousarray(a)).permute(0, 3, 1, 2).float() / 255.0
        with torch.no_grad():
            o = m(pixel_values=(t - mean) / std).last_hidden_state
        e = torch.cat([o[:, 0], o[:, 1:].mean(1)], 1).numpy()  # CLS + 패치 평균
        return e / np.linalg.norm(e, axis=1, keepdims=True)
    return f


def clip_embedder():
    from khuda_cv.scorer import embed, load_clip

    model, mean, std, dev = load_clip("cpu")
    return lambda a: embed(model, mean, std, dev, a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scut", type=Path, default=ROOT / "datasets/scores/SCUT-FBP5500/SCUT-FBP5500_v2")
    ap.add_argument("--backbones", nargs="+", default=["clip", "facebook/dinov2-small"])
    args = ap.parse_args()

    from scipy.stats import pearsonr, spearmanr
    from sklearn.linear_model import RidgeCV

    names, y, C = crops_of(args.scut)
    idx = {n: i for i, n in enumerate(names)}
    split = args.scut / "train_test_files/split_of_60%training and 40%testing"
    tr = [idx[ln.split()[0]] for ln in open(split / "train.txt") if ln.strip()]
    te = [idx[ln.split()[0]] for ln in open(split / "test.txt") if ln.strip()]
    for bb in args.backbones:
        f = clip_embedder() if bb == "clip" else dino_embedder(bb)
        E = np.concatenate([f(C[i:i + 64]) for i in range(0, len(C), 64)])
        Ef = np.concatenate([f(C[i:i + 64, :, ::-1]) for i in range(0, len(C), 64)])
        reg = RidgeCV(alphas=np.logspace(-3, 2, 12)).fit(np.vstack([E[tr], Ef[tr]]), np.concatenate([y[tr], y[tr]]))
        p = (reg.predict(E[te]) + reg.predict(Ef[te])) / 2
        flip_sd = (reg.predict(E[te]) - reg.predict(Ef[te])).std()
        print(f"{bb:<26} Pearson {pearsonr(p, y[te])[0]:.3f}  Spearman {spearmanr(p, y[te])[0]:.3f}  "
              f"MAE {np.abs(p - y[te]).mean():.3f}  원본↔반전 SD {flip_sd:.3f}")


if __name__ == "__main__":
    main()
