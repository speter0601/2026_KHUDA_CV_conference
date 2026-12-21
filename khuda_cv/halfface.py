"""반쪽 얼굴 합성 + 좌우 차이 특징.

반쪽 얼굴 합성(chimeric face): 정면 사진을 얼굴 중심선에서 잘라
  - LL = 본인 왼쪽 반쪽 + 그 거울상  (왼쪽 얼굴만으로 만든 대칭 얼굴)
  - RR = 본인 오른쪽 반쪽 + 그 거울상
을 만든다. 점수(LL) − 점수(RR) = D_half 는 "어느 반쪽이 더 나은가"를
같은 사람·같은 조명·같은 사진 안에서 비교한 값이다 (+면 왼쪽 반쪽이 나음).
정면 사진 1장에서 합성 2장이 나오므로 데이터 증강 절차이기도 하다.

좌우 차이 특징: 본인 왼쪽 − 오른쪽 (눈 사이 거리로 나눈 값). 해석 가능한 채점 함수의 입력.

좌표 규칙: 반전 안 된 원본에서 본인 왼쪽은 화면 오른쪽 (MediaPipe 263 = 본인 왼눈 바깥).
"""
from __future__ import annotations

import cv2
import numpy as np

from .face import frontalize

# MediaPipe 얼굴 중심선 점 (이마 → 턱)
MIDLINE = [10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 164, 0, 11, 12, 13, 14, 15, 16, 17, 18, 200, 199, 175, 152]

# (본인 오른쪽, 본인 왼쪽) 짝
EYE_OUT, EYE_IN = (33, 263), (133, 362)
EYE_TOP, EYE_BOT = (159, 386), (145, 374)
BROW = ([70, 63, 105, 66, 107], [300, 293, 334, 296, 336])
MOUTH_CORNER = (61, 291)
CHEEK = ([234, 93, 132], [454, 323, 361])
JAW = ([172, 136, 150], [397, 365, 379])
NOSE_WING = (98, 327)

FEATURES = ["eye_open", "eye_width", "eye_height_pos", "brow_raise", "mouth_corner",
            "cheek_width", "jaw_width", "nose_wing", "nose_tip_shift", "half_width", "brightness"]
FEATURE_KO = {
    "eye_open": "눈 뜬 정도", "eye_width": "눈 가로 길이", "eye_height_pos": "눈 높이",
    "brow_raise": "눈썹 높이(눈 기준)", "mouth_corner": "입꼬리 높이", "cheek_width": "광대 폭",
    "jaw_width": "턱선 폭", "nose_wing": "콧볼 폭", "nose_tip_shift": "코끝 치우침",
    "half_width": "반쪽 얼굴 전체 폭", "brightness": "반쪽 밝기",
}


def midline_x(landmarks_px: np.ndarray, height: int) -> np.ndarray:
    """행(y)마다 중심선 x. 중심선 점들에 x = a·y + b 직선을 맞춘다."""
    m = landmarks_px[MIDLINE, :2]
    a, b = np.polyfit(m[:, 1], m[:, 0], 1)
    return a * np.arange(height) + b


def composites(rgb: np.ndarray, landmarks_px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(LL, RR) 반쪽 합성 이미지. rgb 는 반전 안 된 원본(또는 정렬 크롭)."""
    h, w = rgb.shape[:2]
    mid = midline_x(landmarks_px, h)[:, None].astype(np.float32)
    xs = np.arange(w, dtype=np.float32)[None, :].repeat(h, 0)
    ys = np.arange(h, dtype=np.float32)[:, None].repeat(w, 1)
    refl = 2 * mid - xs
    # 본인 왼쪽 = 화면 오른쪽(x > mid)
    map_ll = np.where(xs >= mid, xs, refl).astype(np.float32)
    map_rr = np.where(xs <= mid, xs, refl).astype(np.float32)
    ll = cv2.remap(rgb, map_ll, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    rr = cv2.remap(rgb, map_rr, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return ll, rr


def _half_brightness(rgb: np.ndarray, landmarks_px: np.ndarray) -> float:
    pts = landmarks_px[:468, :2].astype(np.int32)
    mask = np.zeros(rgb.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(pts), 1)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mid = midline_x(landmarks_px, rgb.shape[0])[:, None]
    xs = np.arange(rgb.shape[1])[None, :]
    left, right = (mask > 0) & (xs > mid), (mask > 0) & (xs < mid)
    mean = gray[mask > 0].mean()
    return float((gray[left].mean() - gray[right].mean()) / max(mean, 1.0))


def side_features(landmarks_px: np.ndarray, rgb: np.ndarray | None = None) -> dict[str, float]:
    """본인 왼쪽 − 오른쪽 차이 특징 (눈 사이 거리 단위, 밝기는 평균 대비 비율).

    정면화(Procrustes)한 3D 좌표에서 계산: x = 중심면에서 떨어진 거리, y = 위쪽.
    """
    A = frontalize(landmarks_px)
    # 중심선 점들의 평균 x 를 중심면으로 (정면화 후 거의 0)
    x0 = A[MIDLINE, 0].mean()
    X, Y = np.abs(A[:, 0] - x0), A[:, 1]
    iod = np.linalg.norm(A[EYE_OUT[0]] - A[EYE_OUT[1]])
    sgn_left = np.sign(A[EYE_OUT[1], 0] - x0)  # 본인 왼쪽이 + 인지 − 인지

    def d(r, l):
        return (l - r) / iod

    def eye(i):
        width = np.linalg.norm(A[EYE_OUT[i]] - A[EYE_IN[i]])
        height = np.linalg.norm(A[EYE_TOP[i]] - A[EYE_BOT[i]])
        center_y = (A[EYE_OUT[i], 1] + A[EYE_IN[i], 1]) / 2
        return width, height, center_y

    rw, rh, ry = eye(0)
    lw, lh, ly = eye(1)
    mouth_mid_y = (A[13, 1] + A[14, 1]) / 2
    f = {
        "eye_open": (lh / lw - rh / rw),  # 이미 비율
        "eye_width": d(rw, lw),
        "eye_height_pos": d(ry, ly),
        "brow_raise": d(Y[BROW[0]].mean() - ry, Y[BROW[1]].mean() - ly),
        "mouth_corner": d(Y[MOUTH_CORNER[0]] - mouth_mid_y, Y[MOUTH_CORNER[1]] - mouth_mid_y),
        "cheek_width": d(X[CHEEK[0]].mean(), X[CHEEK[1]].mean()),
        "jaw_width": d(X[JAW[0]].mean(), X[JAW[1]].mean()),
        "nose_wing": d(X[NOSE_WING[0]], X[NOSE_WING[1]]),
        "nose_tip_shift": float(sgn_left * (A[1, 0] - x0) / iod),  # +면 코끝이 본인 왼쪽으로
    }
    from .face import MIRROR
    left_idx = np.where(sgn_left * (A[:468, 0] - x0) > 0.02 * iod)[0]
    f["half_width"] = float((X[left_idx] - X[MIRROR[left_idx]]).mean() / iod)
    f["brightness"] = _half_brightness(rgb, landmarks_px) if rgb is not None else np.nan
    return {k: float(v) for k, v in f.items()}
