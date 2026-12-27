"""사람 라벨로 '어느 쪽이 더 나은가' 모델을 학습하고, 지금 모델보다 나은지 처음 보는 사람으로 비교.

    python scripts/angle_dataset/train_pairs.py train      # labels.csv → 사람 단위 교차검증 비교, 새 헤드 저장
    python scripts/angle_dataset/train_pairs.py simulate   # 가짜 라벨로 코드 점검 + 필요한 라벨 수 계산

모델: P(왼얼을 고름) = σ((a·w0 + δ)·(왼얼 임베딩 − 오얼 임베딩)).
w0 는 지금 점수 모델의 계수다. 라벨이 적으므로 처음부터 배우지 않고 w0 에서 얼마나 벗어날지(δ)만 배우며,
벗어나는 정도(벌점)는 학습용 사람 안에서 다시 나눠 고른다. 절편이 없어서 왼쪽·오른쪽을 바꾸면 답도 정확히 바뀐다.

비교 기준: 지금 모델 = 점수가 높은 쪽. 새 모델 = 위 식. 둘 다 학습에 없던 사람의 답을 얼마나 맞히나.
자동 점수를 라벨로 쓰는 길은 일부러 넣지 않았다. 모델이 자기 답을 다시 배울 뿐이다 (simulate 의 첫 줄).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets" / "angle"
PENALTIES = (1.0, 10.0, 100.0, 1e6)  # 1e6 = 사실상 지금 모델 그대로


def load(pairs: pd.DataFrame):
    z = np.load(DATA / "emb.npz")
    at = {f: i for i, f in enumerate(z["ids"])}
    E = z["E"]
    X = E[[at[f] for f in pairs.left]] - E[[at[f] for f in pairs.right]]
    return X, z["coef"]


class PairModel:
    """X 를 '지금 모델의 차이 점수'와 나머지 방향으로 나눠 배운다. 나머지 방향은 표본 공간으로 줄여 빠르게."""

    def __init__(self, w0, penalty):
        self.w0, self.pen = w0, penalty

    def fit(self, X, y, n):
        """y = 왼얼을 고른 비율, n = 답 수 (쌍마다)."""
        d = X @ self.w0
        self.sd = d.std() or 1.0
        sx = np.sqrt((X ** 2).mean()) * np.sqrt(X.shape[1])
        Z, self.sx = X / sx, sx
        U, S, Vt = np.linalg.svd(Z, full_matrices=False)
        F = np.c_[d / self.sd, U * S]

        def loss(b):
            m = F @ b
            p = expit(m)
            val = (n * (np.logaddexp(0, m) - y * m)).sum() + 0.5 * self.pen * (b[1:] ** 2).sum() + 0.05 * b[0] ** 2
            g = F.T @ (n * (p - y))
            g[1:] += self.pen * b[1:]
            g[0] += 0.1 * b[0]
            return val, g

        b = minimize(loss, np.r_[0.5, np.zeros(len(S))], jac=True, method="L-BFGS-B").x
        self.w = b[0] / self.sd * self.w0 + (b[1:] @ Vt) / sx
        return self

    def margin(self, X):
        return X @ self.w


def nll(m, y, n):
    return (n * (np.logaddexp(0, m) - y * m)).sum() / n.sum()


def fit_cv(X, y, n, groups, w0) -> PairModel:
    """학습용 사람들 안에서 벌점을 고른 뒤 전부로 다시 학습."""
    k = min(5, len(set(groups)))
    cost = {pen: np.mean([nll(PairModel(w0, pen).fit(X[a], y[a], n[a]).margin(X[b]), y[b], n[b])
                          for a, b in GroupKFold(k).split(X, groups=groups)]) for pen in PENALTIES}
    return PairModel(w0, min(cost, key=cost.get)).fit(X, y, n)


def compare(X, y, n, groups, w0, folds=5) -> tuple[np.ndarray, np.ndarray]:
    """처음 보는 사람에서 (새 모델, 지금 모델)의 차이 점수."""
    new = np.zeros(len(y))
    for a, b in GroupKFold(folds).split(X, groups=groups):
        new[b] = fit_cv(X[a], y[a], n[a], groups[a], w0).margin(X[b])
    return new, X @ w0


def agree(m, y, n):
    """답 하나하나가 모델이 고른 쪽과 같은 비율 (쌍마다)."""
    return np.where(m > 0, y, 1 - y), n


def boot_diff(new, old, y, n, groups, reps=2000, seed=0):
    """새 모델 − 지금 모델 일치율 차이와 95% 구간. 사람을 통째로 다시 뽑는다."""
    a, b = agree(new, y, n)[0], agree(old, y, n)[0]
    g = pd.DataFrame({"g": groups, "d": (a - b) * n, "n": n}).groupby("g").sum()
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(g), (reps, len(g)))
    d = g.d.to_numpy()[i].sum(1) / g.n.to_numpy()[i].sum(1)
    return g.d.sum() / g.n.sum(), np.percentile(d, [2.5, 97.5])


def train():
    path = DATA / "labels.csv"
    if not path.exists():
        sys.exit("사람 라벨이 아직 없습니다. label.py make 로 만든 페이지에서 받은 코드를 label.py read 로 읽으세요.")
    v = pd.read_csv(path)
    s = pd.read_csv(DATA / "pairs.csv").merge(v.groupby("pair").left.agg(y="mean", n="size").reset_index(), on="pair")
    X, w0 = load(s)
    y, n, g = s.y.to_numpy(), s.n.to_numpy(float), s.group.to_numpy()
    new, old = compare(X, y, n, g, w0)
    print(f"답 {int(n.sum())}개, 쌍 {len(s)}개, 묶음 {len(set(g))}개, 응답 {v.rater.nunique()}건")
    votes = v.merge(v, on="pair").query("rater_x < rater_y")
    if len(votes):
        print(f"사람끼리 같은 답: {(votes.left_x == votes.left_y).mean():.1%} (모델이 넘기 어려운 선)")
    for name, m in (("지금 모델", old), ("새 모델", new)):
        print(f"{name}: 사람 답과 일치 {np.average(agree(m, y, n)[0], weights=n):.1%}")
    d, ci = boot_diff(new, old, y, n, g)
    print(f"차이 {d:+.1%}p, 95% 구간 {ci[0]:+.1%} ~ {ci[1]:+.1%} → {'새 모델이 낫다' if ci[0] > 0 else '낫다고 할 수 없다'}")
    final = fit_cv(X, y, n, g, w0)
    np.savez(DATA / "pair_head.npz", coef=final.w, penalty=final.pen, n_labels=n.sum())
    print("새 헤드:", DATA / "pair_head.npz", "(위 비교에서 나을 때만 쓰기)")


def simulate(reps: int = 20):
    """진짜 답을 아는 가짜 응답자로 점검. 사람의 취향 = 지금 모델 방향과 섞인 정도 share."""
    s = pd.read_csv(DATA / "label_key.csv")
    X, w0 = load(s)
    g = s.group.to_numpy()
    old = X @ w0
    m = PairModel(w0, 1.0).fit(X, (old > 0).astype(float), np.ones(len(old)))
    cv = np.zeros(len(old))
    for a, b in GroupKFold(5).split(X, groups=g):
        cv[b] = PairModel(w0, 1.0).fit(X[a], (old[a] > 0).astype(float), np.ones(len(a))).margin(X[b])
    print(f"자동 점수를 라벨로 학습하면 처음 보는 사람에서도 지금 모델과 {np.mean((cv > 0) == (old > 0)):.0%} 같은 답 → 새로 배우는 것이 없음\n")
    del m
    cov = np.linalg.svd(X - X.mean(0), full_matrices=False)
    z = lambda t: (t - t.mean()) / t.std()  # noqa: E731
    print("가짜 응답자 실험 (한 사람 56문항). 지금 모델과 취향이 같은 정도별로, 새 모델이 낫다고 나온 비율")
    print(f"{'취향 겹침':>6s} {'응답 수':>5s} {'지금 모델':>7s} {'새 모델':>6s} {'낫다고 판정':>8s}")
    for share in (1.0, 0.3):
        for raters in (5, 10, 20, 40):
            res = []
            for r in range(reps):
                rng = np.random.default_rng(1000 * raters + r)
                # 임베딩에서 실제로 많이 변하는 방향들 가운데 하나를 사람 취향으로
                other = z(cov[0][:, :12] * cov[1][:12] @ rng.normal(size=12))
                truth = 1.0 * z(share * z(old) + (1 - share ** 2) ** 0.5 * other)  # 답 일치 한계가 사람 간 약 60%가 되게
                k, c = np.zeros(len(s)), np.zeros(len(s))
                for _ in range(raters):
                    i = rng.choice(len(s), 56, replace=False)
                    c[i] += 1
                    k[i] += rng.random(56) < expit(truth[i])
                u = c > 0
                y, n = k[u] / c[u], c[u]
                new, o = compare(X[u], y, n, g[u], w0)
                d, ci = boot_diff(new, o, y, n, g[u], 500)
                res.append((np.average(agree(o, y, n)[0], weights=n), np.average(agree(new, y, n)[0], weights=n), ci[0] > 0))
            a = np.mean(res, 0)
            print(f"{share:8.1f} {raters:7d} {a[0]:9.0%} {a[1]:8.0%} {a[2]:10.0%}", flush=True)


if __name__ == "__main__":
    {"train": train, "simulate": simulate}[sys.argv[1]]()
