"""왼얼사/오얼사 판정: 같은 사람의 프레임 점수를 yaw 구간별로 모아 좌우 비교.

- |yaw| 가 [min_yaw, max_yaw] 이고 |pitch| < max_pitch 인 프레임만 사용
- 같은 |yaw| 구간(기본 5°)끼리 왼얼 평균 − 오얼 평균 → 구간별 차이를 가중 평균
  (한쪽만 많이 돌린 영향을 없애려고 '같은 각도끼리' 비교)
- 연속 프레임은 서로 비슷하므로 유효 표본 수를 n/AUTOCORR 로 줄여서 신뢰도 계산
"""
from __future__ import annotations

import math
from collections import defaultdict

AUTOCORR = 5.0


class SideJudge:
    def __init__(self, min_yaw=7.0, max_yaw=35.0, max_pitch=20.0, bin_w=5.0, min_frames=15,
                 min_diff=0.05, autocorr=AUTOCORR):
        self.min_yaw, self.max_yaw, self.max_pitch = min_yaw, max_yaw, max_pitch
        self.bin_w, self.min_frames, self.min_diff = bin_w, min_frames, min_diff
        self.autocorr = autocorr  # 실시간 30fps는 5, 띄엄띄엄 뽑은 프레임은 더 작게
        self.reset()

    def reset(self):
        self.data = {"left": defaultdict(list), "right": defaultdict(list)}

    def add(self, yaw: float, pitch: float, score: float) -> bool:
        a = abs(yaw)
        if not (self.min_yaw <= a <= self.max_yaw) or abs(pitch) > self.max_pitch:
            return False
        side = "left" if yaw > 0 else "right"
        self.data[side][int(a // self.bin_w)].append(float(score))
        return True

    def counts(self) -> tuple[int, int]:
        return tuple(sum(len(v) for v in self.data[s].values()) for s in ("left", "right"))

    def curve(self) -> dict[float, float]:
        """부호 있는 yaw 구간 중앙값(+왼얼) → 평균 점수. 그래프용."""
        out = {}
        for s, sign in (("left", 1), ("right", -1)):
            for b, v in self.data[s].items():
                out[sign * (b + 0.5) * self.bin_w] = sum(v) / len(v)
        return dict(sorted(out.items()))

    def result(self) -> dict:
        nl, nr = self.counts()
        res = {"n_left": nl, "n_right": nr, "ready": False, "verdict": None}
        if nl < self.min_frames or nr < self.min_frames:
            return res
        num = den = var = 0.0
        for b in set(self.data["left"]) & set(self.data["right"]):
            L, R = self.data["left"][b], self.data["right"][b]
            w = min(len(L), len(R))
            mL, mR = sum(L) / len(L), sum(R) / len(R)
            vL = sum((x - mL) ** 2 for x in L) / max(len(L) - 1, 1)
            vR = sum((x - mR) ** 2 for x in R) / max(len(R) - 1, 1)
            num += w * (mL - mR)
            den += w
            var += w * w * (vL / max(len(L) / self.autocorr, 1) + vR / max(len(R) / self.autocorr, 1))
        if den == 0:  # 겹치는 각도 구간이 없음
            res["hint"] = "양쪽을 비슷한 각도로 돌려 주세요"
            return res
        diff = num / den
        se = math.sqrt(var) / den
        z = diff / se if se > 0 else float("inf")
        allL = [x for v in self.data["left"].values() for x in v]
        allR = [x for v in self.data["right"].values() for x in v]
        res.update(ready=True, diff=diff, z=z, n_pair=den, mean_left=sum(allL) / nl, mean_right=sum(allR) / nr)
        if abs(diff) < self.min_diff or abs(z) < 2:
            res["verdict"] = "차이 거의 없음"
        else:
            res["verdict"] = "왼얼사" if diff > 0 else "오얼사"
        res["confidence"] = "높음" if abs(z) >= 4 else "보통" if abs(z) >= 2 else "낮음"
        return res
