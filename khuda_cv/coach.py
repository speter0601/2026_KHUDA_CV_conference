"""새 사람 판정 엔진: "당신은 왼얼사 / 오얼사입니다" 까지.

흐름 (화면 안내는 demo/side_coach.py):
  0. (선택) 본인이 잘 나왔다고 고른 셀카 폴더 → 각 사진의 각도·점수 → 증거 E_selfie + 본인 습관
  1. 정면 스캔 → 얼굴 좌우 차이 특징(모양·외형)·개념 → "왜" 설명, 조명 좌우 지수
  2. 왼뺨이 보이게 천천히 돌리기 (yaw +7~35°)  ┐ 같은 각도 구간끼리 점수 비교
  3. 오른뺨이 보이게 천천히 돌리기 (yaw −7~−35°) ┘ → 증거 E_turn
  4. 증거를 z 값으로 바꿔 가중 합산 → 점수(−100 오얼 ~ +100 왼얼) → 판정 + 추천 각도

연구 결과(models/side_function.json, scripts/export_side_function.py 가 만듦)를 그대로 씀:
  f = 얼굴 고유 함수, 개념 30개 ("왜" 설명용. 판정과 52% 만 맞아서 화면에는 쓰지 않고 보고서에만 남긴다).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from .crop import align_crop
from .face import FaceAnalyzer, imread
from .halfface import (FEATURE_KO, _half_brightness, appearance_features, composites, mask_outside_face,
                       side_features)
from .judge import SideJudge
from .scorer import embed

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FN = ROOT / "models" / "side_function.json"
# 왼얼 − 오얼 차이의 잡음(한 번 측정 안에서 줄지 않는 몫)과 개인차 SD: London 102명, 무표정과 미소로 두 번 잰 값.
# web/coach.js 와 같은 규칙이다. 바꾸면 둘 다 바꾼다 (근거: docs/side_coach.md)
TAU_TURN, SD_TURN = 0.114, 0.164
WEIGHTS = {"turn": 2.0, "selfie": 0.5}  # 고른 셀카는 조명·시기가 제각각이라 약하게
SIDE_LIGHT = 0.15  # 정면에서 빛을 준 스튜디오 사진 102명도 0.136 까지 나온다


def phi(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


# 판정 구간 (z = 근거를 합친 왼얼 쪽 증거의 세기). 가운데 0, 왼얼 +, 오얼 − 로 대칭인 점수
#   점수 = 100·(2Φ(z) − 1)  (−100 오얼 ~ 0 ~ +100 왼얼)
#   |z| ≥ 1.64 (|점수| ≥ 90): 왼얼사/오얼사      Φ(z) 95% 이상. 차이가 없는 사람이 여기 나올 확률 약 4%
#   |z| ≥ 1.0  (|점수| ≥ 68): 약한 왼얼사/오얼사   " 약 20% (이 구간 이상)
#   |z| ≥ 0.5  (|점수| ≥ 38): 왼얼/오얼 쪽으로 조금 기움 (판정 아님)   " 약 53%
#   그 밖: 차이 거의 없음
# 확률은 셀카 없이 한 번 쟀을 때. 돌린 비교의 z 를 개인차로 줄이므로 정규분포 값(10·32·62%)보다 작다
BANDS = [(1.6449, "{s}사"), (1.0, "약한 {s}사"), (0.5, "{s} 쪽으로 조금 기움")]


def side_score(z: float) -> float:
    return 100 * (2 * phi(z) - 1)


def verdict_of_z(z: float) -> str:
    s = "왼얼" if z > 0 else "오얼"
    for t, fmt in BANDS:
        if abs(z) >= t:
            return fmt.format(s=s)
    return "차이 거의 없음"


def certainty_of_z(z: float) -> str:
    a = abs(z)
    return "높음" if a >= 1.6449 else "보통" if a >= 1.0 else "낮음" if a >= 0.5 else "거의 없음"


def verdict_of(index: float) -> str:
    """(옛 방식 호환) 왼얼 우세 지수 0~100 → 판정."""
    p = min(max(index / 100, 1e-9), 1 - 1e-9)
    from statistics import NormalDist
    return verdict_of_z(NormalDist().inv_cdf(p))


class SideCoach:
    def __init__(self, scorer, fn_path: Path | str = DEFAULT_FN, n_front: int = 8, n_side: int = 24,
                 front_interval: float = 0.25):
        import open_clip
        import torch

        self.sc = scorer
        self.fn = json.loads(Path(fn_path).read_text(encoding="utf-8"))
        tok = open_clip.get_tokenizer(scorer.name.split("/")[0])
        with torch.no_grad():
            T = scorer.model.encode_text(tok([c["prompt"] for c in self.fn["concepts"]]).to(scorer.device)).float().cpu().numpy()
        self.T = T / np.linalg.norm(T, axis=1, keepdims=True)
        self.crop_fa = FaceAnalyzer()  # 크롭 위 랜드마크 (이미지 모드)
        self.n_front, self.n_side, self.front_interval = n_front, n_side, front_interval
        self.selfie: dict | None = None
        self.sessions: list[dict] = []  # 끝난 측정들의 증거 (조명 바꿔 여러 번 측정하면 합산)
        self.reset()

    # ------------------------------------------------------------------ 상태
    def reset(self, keep_sessions: bool = False):
        if not keep_sessions:
            self.sessions = []
        self.phase = "front"
        self.front: list[dict] = []
        self.judge = SideJudge(min_frames=max(self.n_side // 2, 6), autocorr=3)
        self._t_last = 0.0
        self.result: dict | None = None

    def instruction(self) -> tuple[str, str, float]:
        nl, nr = self.judge.counts()
        if self.phase == "front":
            return "1/3 정면을 보세요", "카메라를 똑바로 보고 무표정으로 잠시 멈추기", len(self.front) / self.n_front
        if self.phase == "left":
            return "2/3 왼뺨이 보이게 천천히 고개 돌리기", "화면 속 내 얼굴이 오른쪽을 보도록, 살짝~많이 여러 각도로", min(nl / self.n_side, 1)
        if self.phase == "right":
            return "3/3 오른뺨이 보이게 천천히 고개 돌리기", "아까와 비슷한 각도까지, 반대쪽으로", min(nr / self.n_side, 1)
        return "결과", "a: 조명·장소 바꿔 한 번 더(합산)  r: 처음부터  s: 저장  q: 끝", 1.0

    # ------------------------------------------------------------------ 프레임 처리
    def add(self, rgb: np.ndarray, res) -> bool:
        """원본(반전 안 된) 프레임과 FaceAnalyzer 결과. 이번 프레임을 썼으면 True."""
        if res is None or self.phase == "done":
            return False
        if self.phase == "front":
            if abs(res.yaw) > 6 or abs(res.pitch) > 15 or time.time() - self._t_last < self.front_interval:
                return False
            ok = self._front_frame(rgb, res)
            if ok:
                self._t_last = time.time()
            if len(self.front) >= self.n_front:
                self.phase = "left"
            return ok
        want = 1 if self.phase == "left" else -1
        if not (7 <= want * res.yaw <= 35) or abs(res.pitch) > 20:
            return False
        s = float(self.sc.score(align_crop(rgb, res.landmarks_px))[0])
        self.judge.add(res.yaw, res.pitch, s)
        nl, nr = self.judge.counts()
        bins = len(self.judge.data["left" if want == 1 else "right"])
        if self.phase == "left" and nl >= self.n_side and bins >= 2:
            self.phase = "right"
        elif self.phase == "right" and nr >= self.n_side and bins >= 2:
            s = self._session_evidence()
            if s["ev"]:  # 왼쪽과 같은 각도의 사진이 모일 때까지 계속 모은다
                self.phase = "done"
                self.sessions.append(s)
                self.result = self.finalize()
        return True

    def _front_frame(self, rgb, res) -> bool:
        crop = align_crop(rgb, res.landmarks_px)
        rc = self.crop_fa.analyze(crop)
        if rc is None:
            return False
        lm = rc.landmarks_px
        e = embed(self.sc.model, self.sc.mean, self.sc.std, self.sc.device,
                  np.stack([mask_outside_face(h, lm) for h in composites(crop, lm)]))
        feats = side_features(lm, crop)
        feats.update(appearance_features(crop, lm))
        self.front.append({"light": _half_brightness(crop, lm), "dE": e[0] - e[1], "feats": feats})
        return True

    # ------------------------------------------------------------------ 셀카 폴더
    def analyze_selfies(self, folder: Path | str, analyzer: FaceAnalyzer | None = None) -> dict:
        import cv2

        fa = analyzer or self.crop_fa
        rows = []
        for p in sorted(Path(folder).iterdir()):
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".heic", ".webp"):
                continue
            img = imread(p)
            if img is None:
                continue
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            r = fa.analyze(rgb)
            if r is None:
                continue
            rows.append({"file": p.name, "yaw": r.yaw, "score": float(self.sc.score(align_crop(rgb, r.landmarks_px))[0])})
        L = [r for r in rows if r["yaw"] >= 7]
        Rr = [r for r in rows if r["yaw"] <= -7]
        out = {"n": len(rows), "n_left": len(L), "n_right": len(Rr), "n_front": len(rows) - len(L) - len(Rr),
               "photos": rows}
        if len(L) >= 2 and len(Rr) >= 2:
            # 점수 ~ 왼얼 여부 + |yaw|  (각도 크기 차이를 보정한 왼/오 점수 차)
            y = np.array([r["score"] for r in L + Rr])
            X = np.c_[np.ones(len(y)), [1] * len(L) + [0] * len(Rr), [abs(r["yaw"]) for r in L + Rr]]
            b, *_ = np.linalg.lstsq(X, y, rcond=None)
            resid = y - X @ b
            dof = max(len(y) - 3, 1)
            cov = (resid @ resid / dof) * np.linalg.pinv(X.T @ X)
            out["diff"], out["se"] = float(b[1]), float(max(math.sqrt(cov[1, 1]), 0.1))
        self.selfie = out
        return out

    # ------------------------------------------------------------------ 결론
    def new_session(self):
        """조명이나 장소를 바꿔 한 번 더 측정 (지난 측정 증거는 유지)."""
        if self.phase == "done" and (not self.sessions or self.sessions[-1] is not None):
            self.reset(keep_sessions=True)

    def _session_evidence(self) -> dict:
        ev = {}
        light = float(np.mean([f["light"] for f in self.front])) if self.front else 0.0
        jr = self.judge.result()
        if jr.get("n_pair", 0) >= 6:  # 한두 장으로 판정이 정해지지 않게. web/coach.js 의 MIN_ZONE 과 같은 장수
            se = abs(jr["diff"] / jr["z"]) if jr["z"] not in (0, float("inf")) else 0.03
            ev["turn"] = {"value": jr["diff"], "se": math.hypot(se, TAU_TURN)}
        return {"ev": ev, "light": light, "curve": self.judge.curve(), "reasons": self._reasons()}

    def finalize(self) -> dict | None:
        """돌린 비교가 없으면 None. '차이 거의 없음'은 재 봤더니 차이가 작다는 뜻이고, 셀카만으로는 판정하지 않는다."""
        sess = list(self.sessions)
        if self.phase != "done":  # 진행 중인 측정도 모인 만큼 포함
            sess.append(self._session_evidence())
        vs = [(s["ev"]["turn"]["value"], s["ev"]["turn"]["se"]) for s in sess if "turn" in s["ev"]]
        if not vs:
            return None
        w = np.array([1 / se ** 2 for _, se in vs])
        v = float(np.sum(w * np.array([x for x, _ in vs])) / w.sum())
        se = float(1 / math.sqrt(w.sum()))
        # 개인차 분포를 함께 써서, 지수가 "진짜 차이가 왼얼 쪽일 확률"이 되게 한다
        ev = {"turn": {"value": v, "se": se, "z": v / se * SD_TURN / math.hypot(SD_TURN, se), "n_sessions": len(vs), "name": "실제로 돌린 비교"}}
        light = float(np.mean([s["light"] for s in sess])) if sess else 0.0
        if self.selfie and "diff" in self.selfie:
            # ±2 로 제한하면 셀카가 아무리 크게 차이 나도 판정이 한 단계까지만 바뀐다
            ev["selfie"] = {"value": self.selfie["diff"], "se": self.selfie["se"],
                            "z": float(np.clip(self.selfie["diff"] / self.selfie["se"], -2, 2)), "name": "고른 셀카 비교"}
        num = sum(WEIGHTS[k] * e["z"] for k, e in ev.items())
        den = math.sqrt(sum(WEIGHTS[k] ** 2 for k in ev)) or 1.0
        z = num / den
        index = 100 * phi(z)
        # 차이 크기 (점수 단위, 1~5점 척도): 근거 값의 가중 평균
        wts = {k: WEIGHTS[k] / e["se"] ** 2 for k, e in ev.items()}
        size = float(sum(wts[k] * e["value"] for k, e in ev.items()) / sum(wts.values())) if ev else 0.0
        verdict = verdict_of_z(z)
        reasons = sess[-1]["reasons"] if sess else []
        if abs(z) >= 0.5:  # 정면 사진 이유 중 결과와 같은 방향만 (반대 방향 이유는 헷갈리므로 뺌)
            want = "왼쪽" if z > 0 else "오른쪽"
            reasons = [t for t in reasons if t.startswith(want)]
        out = {"index_left": index, "z": z, "score": side_score(z), "verdict": verdict, "certainty": certainty_of_z(z),
               "size": size, "evidence": ev,
               "light_LR": light, "reasons": reasons, "best_angle": self._best_angle(index),
               "selfie": {k: v for k, v in (self.selfie or {}).items() if k != "photos"}}
        if self.selfie and self.selfie["n_left"] + self.selfie["n_right"] > 0:
            habit = "왼얼" if self.selfie["n_left"] > self.selfie["n_right"] else "오얼" if self.selfie["n_right"] > self.selfie["n_left"] else "반반"
            out["habit"] = habit
            out["habit_agree"] = (habit == "왼얼" and index > 50) or (habit == "오얼" and index < 50)
        if abs(light) > SIDE_LIGHT:
            out["warning"] = f"조명이 {'왼쪽' if light > 0 else '오른쪽'}에서 더 밝음. 앞에서 빛을 받고 다시 재면 더 정확"
        return out

    def _reasons(self) -> list[str]:
        if not self.front:
            return []
        fn = self.fn
        feats = {k: float(np.mean([f["feats"][k] for f in self.front])) for k in fn["f"]["coef"]}
        items = []
        for k, b in fn["f"]["coef"].items():
            if fn["f"]["p"][k] >= 0.05 or not math.isfinite(feats[k]):
                continue
            zk = float(np.clip((feats[k] - fn["f"]["mean"][k]) / fn["f"]["sd"][k], -4, 4))
            items.append((b * zk, f"{FEATURE_KO.get(k, k)}: {'왼쪽' if feats[k] > 0 else '오른쪽'}이 더 큼/높음"))
        dE = np.mean([f["dE"] for f in self.front], axis=0)
        c = self.T @ dE
        for i, cc in enumerate(fn["concepts"]):
            zc = float(np.clip((c[i] - cc["mean"]) / cc["sd"], -4, 4))
            if abs(cc["rho"]) < 0.08:
                continue
            items.append((zc * cc["rho"] * 0.1, f"'{cc['ko']}' 느낌: {'왼쪽' if zc > 0 else '오른쪽'} 반쪽이 더 강함"))
        items.sort(key=lambda t: -abs(t[0]))
        return [f"{'왼쪽' if v > 0 else '오른쪽'} 유리 · {txt}" for v, txt in items[:4]]

    def _best_angle(self, index: float) -> str | None:
        curve = self.judge.curve()
        if not curve:
            return None
        side = 1 if index >= 50 else -1
        cand = {y: s for y, s in curve.items() if y * side > 0}
        if not cand:
            return None
        best = max(cand, key=cand.get)
        lo, hi = max(abs(best) - 2.5, 7), abs(best) + 2.5
        return f"{'왼뺨' if side > 0 else '오른뺨'}이 보이게 {lo:.0f}~{hi:.0f}° 돌릴 때 점수가 가장 높음 ({cand[best]:.2f}점)"

    def report(self) -> dict:
        r = dict(self.result or self.finalize())
        r["curve"] = {str(k): v for k, v in self.judge.curve().items()}
        r["n_front"] = len(self.front)
        r["n_sessions"] = len(self.sessions)
        r["n_left"], r["n_right"] = self.judge.counts()
        return r


if __name__ == "__main__":  # 점검: python -m khuda_cv.coach
    from types import SimpleNamespace

    c = SideCoach.__new__(SideCoach)  # 점수 모델 없이 끝나는 조건만 본다
    c.sc, c.n_front, c.n_side = SimpleNamespace(score=lambda im: [3.0]), 8, 24
    c.selfie = {"diff": 0.7, "se": 0.1, "n_left": 2, "n_right": 2}
    c.reset()
    c.phase = "left"
    face = np.random.default_rng(0).uniform(50, 150, (468, 2))

    def turn(yaws):
        for y in yaws:
            c.add(np.zeros((200, 200, 3), np.uint8), SimpleNamespace(yaw=y, pitch=0, landmarks_px=face))

    turn(np.linspace(8, 14, 24))
    turn([*-np.linspace(21, 34, 30), *[-12] * 5])
    assert c.phase == "right" and c.finalize() is None, "같은 각도의 사진이 모자라면 셀카가 있어도 판정하지 않는다"
    turn([-12])
    assert c.phase == "done" and c.result["verdict"] == "차이 거의 없음", "셀카만으로 판정이 생기지 않는다"
    print("통과")
