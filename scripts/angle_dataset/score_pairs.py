"""쌍마다 지금 점수 모델(models/scorer.npz)로 자동 채점하고, 그 점수를 라벨로 믿어도 되는지 본다.

    python scripts/angle_dataset/score_pairs.py score    # 임베딩·점수 → datasets/angle/emb.npz, scores.csv
    python scripts/angle_dataset/score_pairs.py report   # 반복성·밝기 영향·자기 답 되풀이 확인

자동 점수 D = 왼얼 점수 − 오얼 점수. 원본과 좌우 반전을 평균하므로 모델의 좌우 버릇은 없다.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "datasets" / "angle"


def score():
    from khuda_cv.scorer import BeautyScorer, embed

    p = pd.read_csv(DATA / "pairs.csv")
    ids = sorted({*p.left, *p.right})
    sc = BeautyScorer()
    E = []
    for i in range(0, len(ids), 32):
        x = np.stack([cv2.resize(cv2.imread(str(DATA / "crops" / f"{f}.jpg"))[..., ::-1], (224, 224), interpolation=cv2.INTER_AREA)
                      for f in ids[i:i + 32]])
        e = embed(sc.model, sc.mean, sc.std, sc.device, np.concatenate([x, x[:, :, ::-1]]))
        E.append((e[:len(x)] + e[len(x):]) / 2)  # 선형 모델이라 임베딩 평균 = 점수 평균
        print(f"{i + len(x)}/{len(ids)}", end="\r", flush=True)
    E = np.concatenate(E)
    s = E @ sc.coef + sc.intercept
    at = dict(zip(ids, range(len(ids))))
    np.savez(DATA / "emb.npz", ids=ids, E=E.astype(np.float32), coef=sc.coef, intercept=sc.intercept)
    p.assign(score_left=s[p.left.map(at)], score_right=s[p.right.map(at)], D=lambda t: t.score_left - t.score_right).to_csv(
        DATA / "scores.csv", index=False)


def repeatability(d: pd.DataFrame) -> tuple[float, float, float]:
    """(사람 차이 SD, 한 영상 안팎의 흔들림 SD, ICC): 사람을 묶음으로 한 일원 분산분석."""
    g = d.groupby("person").D
    n, k = g.size(), g.ngroups
    msb = (n * (g.mean() - d.D.mean()) ** 2).sum() / (k - 1)
    msw = ((d.D - g.transform("mean")) ** 2).sum() / (len(d) - k)
    n0 = (len(d) - (n ** 2).sum() / len(d)) / (k - 1)
    between = max((msb - msw) / n0, 0)
    return between ** 0.5, msw ** 0.5, between / (between + msw)


def report():
    from scipy.stats import binomtest, pearsonr

    s = pd.read_csv(DATA / "scores.csv")
    for src, g in [*s.groupby("source")]:
        # 한 영상 안의 쌍은 서로 비슷하므로 영상 평균으로 줄여서 사람마다 센다
        clip = g.groupby(["person", "clip"], as_index=False)[["D", "d_bright"]].mean()
        per = clip.groupby("person").D.mean()
        left = int((per > 0).sum())
        r, pr = pearsonr(clip.d_bright, clip.D)
        print(f"{src:6s} {len(per):3d}명 {len(g):3d}쌍  평균 D {per.mean():+.3f}  왼얼 높은 사람 {left}/{len(per)} "
              f"(p={binomtest(left, len(per)).pvalue:.3f})  밝기 차와 D 상관 r={r:+.2f} (p={pr:.3f})")
    m = s[s.source == "mead"].groupby(["person", "clip"], as_index=False).D.mean()
    m = m[m.groupby("person").clip.transform("size") >= 2]
    b, w, icc = repeatability(m)
    print(f"\nMEAD 문장·표정이 바뀌어도 같은가: 사람 차이 SD {b:.3f}, 영상마다 흔들림 SD {w:.3f}, ICC {icc:.2f} ({m.person.nunique()}명)")
    W = m.pivot(index="person", columns="clip", values="D")
    W = W.assign(neutral=W.filter(like="neutral").mean(axis=1))[["neutral", "happy_001"]].dropna()
    c = W - W.mean()  # 카메라 두 대의 공통 차이를 뺀 뒤
    print(f"  무표정과 미소에서 같은 쪽: {np.mean(W.neutral * W.happy_001 > 0):.0%}, "
          f"카메라 공통 차이를 빼면 {np.mean(c.neutral * c.happy_001 > 0):.0%}, r={pearsonr(W.neutral, W.happy_001)[0]:.2f} ({len(W)}명)")


if __name__ == "__main__":
    {"score": score, "report": report}[sys.argv[1]]()
