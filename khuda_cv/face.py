"""얼굴 랜드마크 + 머리 자세 + 왼얼/오얼 판별 + 비대칭 지수.

MediaPipe Face Landmarker(478개 3D 랜드마크 + 4x4 얼굴 변환 행렬)를 감싼 모듈.
데모(demo/live_side.py), 특징 추출(scripts/extract_features.py),
BIWI 검증(scripts/eval_pose_biwi.py)이 모두 이 모듈 하나를 공유한다.

부호 규칙 (BIWI 정답으로 확인함, docs/pipeline.md 참고)
- yaw > 0 : 본인 기준 '왼쪽 얼굴(왼뺨)'이 카메라에 더 보임 → 왼얼
- yaw < 0 : 오른쪽 얼굴이 더 보임 → 오얼
- 입력은 '거울 반전하지 않은' 실제 카메라 이미지여야 한다.
  (반전 저장된 셀카면 mirrored=True: 입력을 좌우로 되돌려 분석하므로
   landmarks_px도 되돌린 이미지 기준 좌표가 된다)
"""
from __future__ import annotations

import json
import math
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = REPO_ROOT / "models" / "face_landmarker.task"
_ASSET = Path(__file__).resolve().parent / "assets" / "canonical_face.json"

# 자주 쓰는 랜드마크 번호 (MediaPipe Face Mesh 기준, '본인' 좌우)
NOSE_TIP = 1
R_CHEEK, L_CHEEK = 234, 454          # 얼굴 윤곽 (본인 오른쪽 / 왼쪽)
R_EYE_OUT, L_EYE_OUT = 33, 263
R_EYE_TOP, R_EYE_BOT = 159, 145
L_EYE_TOP, L_EYE_BOT = 386, 374
R_MOUTH, L_MOUTH = 61, 291

# 각도 구간 (|yaw|, 도). 나중에 데이터로 다시 정할 값.
ANGLE_BINS = [(7, "정면"), (20, "살짝"), (35, "중간"), (90, "많이")]


def ensure_model(path: Path | str = DEFAULT_MODEL) -> Path:
    """모델 파일이 없으면 한 번 내려받는다 (약 3.7MB)."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[khuda_cv] 모델 다운로드: {MODEL_URL}")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


def imread(path):
    """cv2.imread 는 윈도우에서 한글 경로를 못 읽어서 바이트로 읽어 디코딩. 실패하면 None."""
    import cv2

    buf = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None


def imwrite(path, img) -> None:
    """cv2.imwrite 는 윈도우 한글 경로에서 조용히 실패해서 인코딩한 바이트를 직접 씀."""
    import cv2

    path = Path(path)
    ok, buf = cv2.imencode(path.suffix, img)
    if not ok:
        raise OSError(f"이미지 인코딩 실패: {path}")
    path.write_bytes(buf.tobytes())


def _load_canonical():
    d = json.loads(_ASSET.read_text(encoding="utf-8"))
    return np.asarray(d["vertices"], dtype=np.float64), np.asarray(d["mirror"], dtype=np.int64)


CANONICAL, MIRROR = _load_canonical()  # (468,3), (468,) 좌우 짝 인덱스


def euler_from_matrix(R: np.ndarray) -> tuple[float, float, float]:
    """MediaPipe 변환 행렬 → (yaw, pitch, roll) 도. yaw 부호는 위 규칙(왼얼 +)."""
    pitch = math.degrees(math.atan2(R[2, 1], R[2, 2]))
    yaw_mp = math.degrees(math.asin(-max(-1.0, min(1.0, R[2, 0]))))
    roll = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    return -yaw_mp, pitch, roll


def side_label(yaw: float) -> tuple[str, str]:
    """yaw → ('left'|'right'|'front', 한글 라벨)."""
    a = abs(yaw)
    strength = next(name for lim, name in ANGLE_BINS if a < lim) if a < 90 else "많이"
    if strength == "정면":
        return "front", "정면"
    return ("left", f"왼얼 {strength}") if yaw > 0 else ("right", f"오얼 {strength}")


def left_probability(yaw: float, scale: float = 10.0) -> float:
    """왼얼일 확률처럼 읽는 0~1 점수 (yaw 0°에서 0.5). scale은 임시값."""
    return 1.0 / (1.0 + math.exp(-yaw / scale))


def _procrustes(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """src를 dst에 닮음변환(회전+크기+이동, 반사 없음)으로 맞춘 결과."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    U, sig, Vt = np.linalg.svd(S.T @ D)
    d = np.sign(np.linalg.det(U @ Vt))
    C = np.diag([1.0, 1.0, d])
    R = U @ C @ Vt
    s = (sig * np.diag(C)).sum() / (S ** 2).sum()
    return s * S @ R + mu_d


def frontalize(pts: np.ndarray) -> np.ndarray:
    """픽셀 좌표 랜드마크(>=468,3) → 캐노니컬 얼굴 좌표계로 정렬한 (468,3). 자세·크기·위치 제거."""
    P = pts[:468].astype(np.float64).copy()
    P[:, 1] *= -1  # 캐노니컬 좌표계(y 위, z 앞)로
    P[:, 2] *= -1
    return _procrustes(P, CANONICAL)


def asymmetry_features(pts: np.ndarray) -> dict[str, float]:
    """정면화한 3D 랜드마크로 좌우 비대칭 특징 계산.

    pts: (>=468, 3) 픽셀 단위 (x→오른쪽, y→아래, z→카메라에서 멀어짐).
    주의: 고개를 많이 돌리면 가려진 쪽 랜드마크는 모델이 '추정'한 값이라
    |yaw| < 20° 정도에서만 믿을 만하다. 또 Face Mesh는 대칭 쪽으로 규제돼 있어
    실제 비대칭보다 작게 나온다 (나중에 2D 랜드마크/다른 모델과 비교 필요).
    """
    A = frontalize(pts)
    iod = np.linalg.norm(A[R_EYE_OUT] - A[L_EYE_OUT])
    refl = A[MIRROR] * np.array([-1.0, 1.0, 1.0])
    asym = float(np.linalg.norm(A - refl, axis=1).mean() / iod)

    def eye_open(top, bot, a, b):
        return np.linalg.norm(A[top] - A[bot]) / np.linalg.norm(A[a] - A[b])

    r_eye = eye_open(R_EYE_TOP, R_EYE_BOT, R_EYE_OUT, 133)
    l_eye = eye_open(L_EYE_TOP, L_EYE_BOT, L_EYE_OUT, 362)
    mouth_tilt = float((A[L_MOUTH, 1] - A[R_MOUTH, 1]) / iod)  # +: 왼쪽 입꼬리가 더 높음
    return {
        "asym_index": asym,
        "eye_open_ratio_LR": float(l_eye / max(r_eye, 1e-6)),  # >1: 왼눈이 더 큼
        "mouth_tilt_LR": mouth_tilt,
    }


@dataclass
class FaceResult:
    landmarks_px: np.ndarray  # (478,3) 픽셀 좌표 (z는 x와 같은 스케일)
    yaw: float
    pitch: float
    roll: float
    side: str                 # left / right / front
    label: str                # 예: "왼얼 중간"
    p_left: float             # 0~1, 0.5 = 정면
    nose_ratio: float         # 2D 보조 지표: 코가 오른뺨(234) 쪽에 가까울수록 1에 가까움
    features: dict = field(default_factory=dict)


class FaceAnalyzer:
    """한 장(이미지) 또는 연속 프레임(비디오)에서 얼굴 하나를 분석."""

    def __init__(self, model_path: Path | str | None = None, video: bool = False,
                 num_faces: int = 1, mirrored: bool = False):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        self.video = video
        self.mirrored = mirrored
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=ensure_model(model_path or DEFAULT_MODEL).read_bytes()),
            running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
            num_faces=num_faces,
            output_facial_transformation_matrixes=True,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._lm = vision.FaceLandmarker.create_from_options(opts)

    def close(self):
        self._lm.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def analyze(self, rgb: np.ndarray, timestamp_ms: int | None = None) -> FaceResult | None:
        """rgb: HxWx3 uint8 (RGB 순서). 얼굴이 없으면 None."""
        if self.mirrored:  # 거울 반전된 사진 → 실제 카메라 시점으로 되돌려서 분석
            rgb = rgb[:, ::-1]
        h, w = rgb.shape[:2]
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self._lm.detect_for_video(img, int(timestamp_ms)) if self.video else self._lm.detect(img)
        if not res.face_landmarks:
            return None

        lms = res.face_landmarks[0]
        pts = np.array([(p.x * w, p.y * h, p.z * w) for p in lms], dtype=np.float32)
        R = np.asarray(res.facial_transformation_matrixes[0])[:3, :3]
        yaw, pitch, roll = euler_from_matrix(R)

        a, b, n = pts[R_CHEEK, 0], pts[L_CHEEK, 0], pts[NOSE_TIP, 0]
        nose_ratio = float((b - n) / (b - a)) if abs(b - a) > 1e-6 else 0.5

        side, label = side_label(yaw)
        xs, ys = pts[:468, 0], pts[:468, 1]
        feats = {
            "yaw": yaw, "pitch": pitch, "roll": roll,
            "face_cx": float(xs.mean() / w), "face_cy": float(ys.mean() / h),
            "face_w": float((xs.max() - xs.min()) / w), "face_h": float((ys.max() - ys.min()) / h),
            "nose_ratio": nose_ratio,
        }
        feats.update(asymmetry_features(pts))
        return FaceResult(pts, yaw, pitch, roll, side, label, left_probability(yaw), nose_ratio, feats)
