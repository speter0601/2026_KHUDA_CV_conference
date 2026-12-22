"""학습·추론 공통 얼굴 크롭.

학습(SCUT)과 실시간 데모가 '똑같은' 크롭을 써야 점수가 맞는다.
- 두 눈 중심을 잇는 선이 수평이 되게 roll 제거
- 얼굴 랜드마크 중심을 가운데로, 얼굴 높이 × MARGIN 크기의 정사각형
- 고개를 돌려도 크기가 흔들리지 않게 '높이' 기준 (yaw에 따라 폭은 줄어듦)
"""
from __future__ import annotations

import math

import cv2
import numpy as np

MARGIN = 1.6
R_EYE = [33, 133, 159, 145]
L_EYE = [263, 362, 386, 374]


def align_crop(rgb: np.ndarray, landmarks_px: np.ndarray, size: int = 224) -> np.ndarray:
    pts = landmarks_px[:468, :2].astype(np.float64)
    re, le = pts[R_EYE].mean(0), pts[L_EYE].mean(0)
    # 이미지에서 본인 오른눈은 왼쪽, 왼눈은 오른쪽 → le - re 가 +x 방향
    angle = math.degrees(math.atan2(le[1] - re[1], le[0] - re[0]))
    center = pts.mean(0)
    face_h = np.ptp(pts[:, 1]) / max(math.cos(math.radians(angle)), 0.5)
    side = max(face_h, np.ptp(pts[:, 0])) * MARGIN
    scale = size / side
    M = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), angle, scale)
    M[0, 2] += size / 2 - center[0]
    M[1, 2] += size / 2 - center[1]
    return cv2.warpAffine(rgb, M, (size, size), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
