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


# MediaPipe 부위 윤곽 (한쪽 기준, 거울상은 합성에서 자동 대칭)
EYES = [[70, 63, 105, 66, 107, 55, 193, 245, 128, 121, 120, 119, 118, 117, 111, 35, 124, 46, 53, 52, 65],
        [300, 293, 334, 296, 336, 285, 417, 465, 357, 350, 349, 348, 347, 346, 340, 265, 353, 276, 283, 282, 295]]
NOSE = [[168, 193, 245, 188, 174, 236, 198, 209, 49, 48, 64, 98, 97, 2, 326, 327, 294, 278, 279, 429, 420, 456, 399, 412, 465, 417]]
MOUTH = [[0, 37, 39, 40, 185, 61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267]]
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
             148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
REGIONS = ["eyes_brows", "nose", "mouth", "skin_contour", "hair_background"]


def poly_mask(shape, lm, polys, dilate=3):
    m = np.zeros(shape[:2], np.uint8)
    for p in polys:
        cv2.fillPoly(m, [cv2.convexHull(lm[p, :2].astype(np.int32))], 1)
    if dilate:
        m = cv2.dilate(m, np.ones((dilate, dilate), np.uint8))
    return m.astype(bool)


def sym(mask, lm):
    """중심선 기준 거울상과 합집합 → 좌우 대칭 마스크."""
    h, w = mask.shape
    mid = midline_x(lm, h)[:, None].astype(np.float32)
    xs = np.arange(w, dtype=np.float32)[None, :].repeat(h, 0)
    ys = np.arange(h, dtype=np.float32)[:, None].repeat(w, 1)
    mir = cv2.remap(mask.astype(np.uint8), (2 * mid - xs).astype(np.float32), ys, cv2.INTER_NEAREST)
    return mask | mir.astype(bool)


def region_masks(shape, lm):
    oval = sym(poly_mask(shape, lm, [FACE_OVAL], 0), lm)
    eyes = sym(poly_mask(shape, lm, EYES), lm) & oval
    nose = sym(poly_mask(shape, lm, NOSE), lm) & oval & ~eyes
    mouth = sym(poly_mask(shape, lm, MOUTH), lm) & oval & ~eyes & ~nose
    skin = oval & ~eyes & ~nose & ~mouth
    return {"eyes_brows": eyes, "nose": nose, "mouth": mouth, "skin_contour": skin, "hair_background": ~oval}


TURNED = ["eyes_brows", "nose", "mouth", "skin_contour"]


def turned_swaps(left, lm_l, right, lm_r):
    """왼얼 크롭과 오얼 크롭에서 부위를 하나씩 맞바꾼 이미지들 (웹 face.js turnedSwaps 와 같은 계산).

    오얼은 좌우로 뒤집어 같은 쪽을 보게 하므로 점수 모델의 좌우 편향이 끼지 않는다.
    반환: [왼얼, 뒤집은 오얼, (오얼 + 왼얼 부위, 왼얼 + 오얼 부위) x TURNED]
    """
    from .face import MIRROR

    w = right.shape[1]
    flipped, lm_f = right[:, ::-1].copy(), lm_r[:468, :2][MIRROR].astype(np.float64)
    lm_f[:, 0] = w - 1 - lm_f[:, 0]
    sides = [(left, lm_l[:468, :2].astype(np.float64)), (flipped, lm_f)]

    def paste(src, dst, polys, holes):
        (a, pa), (b, pb) = src, dst
        ids = sorted({i for q in polys for i in q})
        M = np.linalg.lstsq(np.c_[pa[ids], np.ones(len(ids))], pb[ids], rcond=None)[0].T
        m = poly_mask(b.shape, pb, polys, 3 if holes is None else 0)
        if holes:
            m &= ~poly_mask(b.shape, pb, holes)
        return np.where(m[..., None], cv2.warpAffine(a, M, (w, b.shape[0]), borderMode=cv2.BORDER_REPLICATE), b)

    out = [left, flipped]
    for polys, holes in ((EYES, None), (NOSE, None), (MOUTH, None), ([FACE_OVAL], EYES + NOSE + MOUTH)):
        out += [paste(sides[0], sides[1], polys, holes), paste(sides[1], sides[0], polys, holes)]
    return out


def swap_contrib(s):
    """turned_swaps 점수 → 부위별 왼얼 우세 (+ = 왼얼). s: (..., 10)"""
    return {k: ((s[..., 2 + 2 * i] - s[..., 1]) + (s[..., 0] - s[..., 3 + 2 * i])) / 2 for i, k in enumerate(TURNED)}



APPEARANCE = ["L_mean", "L_std", "shade_slope", "redness", "yellowness", "skin_texture",
              "shadow_frac", "highlight_frac", "contour_edge", "eye_contrast"]
FEATURE_KO.update({
    "L_mean": "피부 밝기(Lab)", "L_std": "명암 대비", "shade_slope": "바깥쪽으로 어두워지는 정도",
    "redness": "붉은기", "yellowness": "노란기", "skin_texture": "피부 질감(거칠기)",
    "shadow_frac": "그림자 비율", "highlight_frac": "하이라이트 비율", "contour_edge": "윤곽선 선명도",
    "eye_contrast": "눈 주변 대비",
})


def appearance_features(rgb: np.ndarray, landmarks_px: np.ndarray) -> dict[str, float]:
    """반쪽별 외형(밝기·음영·색·질감·윤곽) 특징의 본인 왼쪽 − 오른쪽 차이.

    피부 = 얼굴 윤곽 안에서 눈·코·입을 뺀 영역. 밝기는 Lab L(0~100), 색은 a*(붉은기), b*(노란기).
    """
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L, A, B = lab[..., 0] * 100 / 255, lab[..., 1] - 128, lab[..., 2] - 128
    M = region_masks(rgb.shape, landmarks_px)
    skin, eyes, face = M["skin_contour"], M["eyes_brows"], ~M["hair_background"]
    mid = midline_x(landmarks_px, h)[:, None]
    xs = np.arange(w)[None, :].repeat(h, 0).astype(np.float32)
    dist = np.abs(xs - mid)
    left_side, right_side = xs > mid, xs < mid
    lap = np.abs(cv2.Laplacian(cv2.GaussianBlur(L, (3, 3), 0), cv2.CV_32F))
    gx, gy = cv2.Sobel(L, cv2.CV_32F, 1, 0), cv2.Sobel(L, cv2.CV_32F, 0, 1)
    edge = np.hypot(gx, gy)
    band = cv2.dilate(face.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & \
        ~cv2.erode(face.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    Lm = L[skin].mean() if skin.any() else L.mean()

    def side(sm):
        s = skin & sm
        if s.sum() < 30:
            return None
        Ls = L[s]
        slope = np.polyfit(dist[s], Ls, 1)[0] if np.ptp(dist[s]) > 0 else 0.0
        e = eyes & sm
        return {
            "L_mean": Ls.mean(), "L_std": Ls.std(), "shade_slope": -slope,
            "redness": A[s].mean(), "yellowness": B[s].mean(), "skin_texture": lap[s].mean(),
            "shadow_frac": (Ls < Lm - 15).mean(), "highlight_frac": (Ls > Lm + 15).mean(),
            "contour_edge": edge[band & sm].mean() if (band & sm).any() else np.nan,
            "eye_contrast": L[e].std() if e.sum() > 10 else np.nan,
        }

    l, r = side(left_side), side(right_side)
    if l is None or r is None:
        return {k: float("nan") for k in APPEARANCE}
    return {k: float(l[k] - r[k]) for k in APPEARANCE}


def mask_outside_face(img: np.ndarray, landmarks_px: np.ndarray, gray: int = 128) -> np.ndarray:
    """얼굴 윤곽(좌우 대칭) 밖을 회색으로 → 머리카락·배경 효과 제거."""
    out = img.copy()
    out[region_masks(img.shape, landmarks_px)["hair_background"]] = gray
    return out
