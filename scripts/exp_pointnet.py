"""실험: 3D 랜드마크 '점구름'만으로 매력도 점수를 얼마나 맞히나 (10주차 PointNet 적용).

    python scripts/exp_pointnet.py --scut datasets/scores/SCUT-FBP5500/SCUT-FBP5500_v2

비교 (SCUT 공식 60/40 분할, 시험 인물은 학습에 없음):
  A. 기하 특징 7개 + Ridge (yaw, pitch, roll, 비대칭 지수, 눈 크기 L/R, 입꼬리, 얼굴 폭/높이 비)
  B. 정렬 좌표 468×3 펼쳐서 Ridge (점 순서에 의존)
  C. PointNet (공유 MLP → max pooling → 회귀) : 점 순서를 섞어도 같은 출력 (순열 불변)
결과는 '얼굴 모양(기하)만으로 설명되는 몫' = 채점 함수(해석 가능 모델)의 상한 참고값.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from khuda_cv.face import FaceAnalyzer, frontalize  # noqa: E402

GEO = ["yaw", "pitch", "roll", "asym_index", "eye_open_ratio_LR", "mouth_tilt_LR"]


def load(scut: Path, cache: Path):
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        return d["names"], d["y"], d["P"], d["G"]
    lab = [ln.split() for ln in open(scut / "train_test_files/All_labels.txt") if ln.strip()]
    names = np.array([a for a, _ in lab])
    y = np.array([float(b) for _, b in lab])
    P = np.zeros((len(names), 468, 3), np.float32)
    G = np.zeros((len(names), len(GEO) + 1), np.float32)
    with FaceAnalyzer() as fa:
        for i, n in enumerate(names):
            r = fa.analyze(cv2.cvtColor(cv2.imread(str(scut / "Images" / n)), cv2.COLOR_BGR2RGB))
            if r is None:
                continue
            P[i] = frontalize(r.landmarks_px)
            G[i, :-1] = [r.features[k] for k in GEO]
            G[i, -1] = r.features["face_w"] / max(r.features["face_h"], 1e-6)
            if i % 1000 == 0:
                print(f"   {i}/{len(names)}", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, names=names, y=y, P=P, G=G)
    return names, y, P, G


def pointnet_fit(Ptr, ytr, Pte, epochs=150, seed=0):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    mu, sd = Ptr.reshape(-1, 3).mean(0), Ptr.reshape(-1, 3).std(0)
    ym, ys = ytr.mean(), ytr.std()

    class PointNet(nn.Module):
        def __init__(self):
            super().__init__()
            # 점마다 같은 MLP (Conv1d k=1) → 순서와 무관한 max pooling → 회귀
            self.f = nn.Sequential(nn.Conv1d(3, 64, 1), nn.BatchNorm1d(64), nn.ReLU(),
                                   nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(),
                                   nn.Conv1d(128, 256, 1), nn.BatchNorm1d(256), nn.ReLU())
            self.h = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 1))

        def forward(self, x):  # x: (B, N, 3)
            return self.h(self.f(x.transpose(1, 2)).max(2).values).squeeze(1)

    def T(P):
        return torch.tensor((P - mu) / sd, dtype=torch.float32)

    Xtr, Ytr = T(Ptr), torch.tensor((ytr - ym) / ys, dtype=torch.float32)
    net = PointNet()
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 64):
            b = perm[i:i + 64]
            x = Xtr[b]
            x = x * torch.tensor([-1.0, 1, 1]) if np.random.rand() < 0.5 else x  # 좌우 반전 증강
            loss = ((net(x) - Ytr[b]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    net.eval()
    with torch.no_grad():
        Xte = T(Pte)
        p = net(Xte).numpy() * ys + ym
        shuffled = Xte[:, torch.randperm(Xte.shape[1])]
        p_shuf = net(shuffled).numpy() * ys + ym
    return p, float(np.abs(p - p_shuf).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scut", type=Path, default=ROOT / "datasets/scores/SCUT-FBP5500/SCUT-FBP5500_v2")
    ap.add_argument("--cache", type=Path, default=ROOT / "outputs/scut_landmarks.npz")
    ap.add_argument("--epochs", type=int, default=150)
    args = ap.parse_args()

    from scipy.stats import pearsonr
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler

    names, y, P, G = load(args.scut, args.cache)
    idx = {n: i for i, n in enumerate(names)}
    split = args.scut / "train_test_files/split_of_60%training and 40%testing"
    tr = np.array([idx[ln.split()[0]] for ln in open(split / "train.txt") if ln.strip()])
    te = np.array([idx[ln.split()[0]] for ln in open(split / "test.txt") if ln.strip()])

    def rep(name, p):
        print(f"{name:<34} Pearson {pearsonr(p, y[te])[0]:.3f}  MAE {np.abs(p - y[te]).mean():.3f}")

    sc = StandardScaler().fit(G[tr])
    rep("A. 기하 특징 7개 + Ridge", RidgeCV(np.logspace(-3, 3, 13)).fit(sc.transform(G[tr]), y[tr]).predict(sc.transform(G[te])))
    F = P.reshape(len(P), -1)
    rep("B. 정렬 좌표 1404차원 + Ridge", RidgeCV(np.logspace(-3, 3, 13)).fit(F[tr], y[tr]).predict(F[te]))
    p, dshuf = pointnet_fit(P[tr], y[tr], P[te], epochs=args.epochs)
    rep("C. PointNet (점구름)", p)
    print(f"   점 순서 섞기 전후 예측 최대 차이: {dshuf:.2e}  (순열 불변 확인)")


if __name__ == "__main__":
    main()
