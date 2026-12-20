"""매력도 점수 모델 (SCUT-FBP5500 사람 평점 1~5로 학습).

구조: 정렬 크롭(khuda_cv/crop.py) → CLIP ViT-B/32 이미지 임베딩(고정) → 선형 회귀(Ridge).
좌우 공정성: 원본과 좌우 반전 이미지 점수를 평균 → 모델 자체의 좌/우 편향이 사라지고,
같은 사람의 왼얼 vs 오얼 점수 차이는 얼굴 자체의 비대칭에서만 나온다.

헤드 파일(models/scorer_*.npz)은 scripts/train_scorer.py 로 만든다. 헤드에 백본 이름(arch/tag)이 같이 저장된다.
데이터셋에서 나온 값이라 git에는 올리지 않는다.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HEAD = REPO_ROOT / "models" / "scorer.npz"                 # 최신 (SCUT+MEBeauty)
LEGACY_HEAD = REPO_ROOT / "models" / "scorer_scut_clip_b32.npz"    # 1차 (SCUT만)
CLIP_ARCH, CLIP_TAG = "ViT-B-32", "laion2b_s34b_b79k"


def load_clip(device: str | None = None, arch: str = CLIP_ARCH, tag: str = CLIP_TAG):
    """CLIP 이미지 인코더와 정규화 값. 첫 실행 때 HuggingFace에서 약 350MB 다운로드."""
    import open_clip
    import torch

    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    model, _, pre = open_clip.create_model_and_transforms(arch, pretrained=tag)
    model.eval().to(device)
    norm = pre.transforms[-1]
    mean = torch.tensor(norm.mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(norm.std, device=device).view(1, 3, 1, 1)
    return model, mean, std, device


def embed(model, mean, std, device, crops: np.ndarray) -> np.ndarray:
    """crops: (N,224,224,3) uint8 RGB → (N,512) L2 정규화 임베딩."""
    import torch

    t = torch.from_numpy(np.ascontiguousarray(crops)).to(device).permute(0, 3, 1, 2).float() / 255.0
    with torch.no_grad():
        e = model.encode_image((t - mean) / std).float().cpu().numpy()
    return e / np.linalg.norm(e, axis=1, keepdims=True)


class BeautyScorer:
    def __init__(self, head_path: Path | str = DEFAULT_HEAD, device: str | None = None):
        head_path = Path(head_path)
        if not head_path.exists() and head_path == DEFAULT_HEAD and LEGACY_HEAD.exists():
            head_path = LEGACY_HEAD
        if not head_path.exists():
            raise FileNotFoundError(
                f"{head_path} 없음. 먼저 `python scripts/train_scorer.py` 로 만들거나 팀원에게 받기.")
        h = np.load(head_path)
        self.coef, self.intercept = h["coef"].astype(np.float32), float(h["intercept"])
        arch = str(h["arch"]) if "arch" in h else CLIP_ARCH
        tag = str(h["tag"]) if "tag" in h else CLIP_TAG
        self.model, self.mean, self.std, self.device = load_clip(device, arch, tag)
        self.name = f"{arch}/{tag}"

    def score(self, crops: np.ndarray, flip_avg: bool = True) -> np.ndarray:
        """crops: (N,224,224,3) 또는 (224,224,3) uint8 RGB → 점수(대략 1~5)."""
        if crops.ndim == 3:
            crops = crops[None]
        batch = np.concatenate([crops, crops[:, :, ::-1]]) if flip_avg else crops
        s = embed(self.model, self.mean, self.std, self.device, batch) @ self.coef + self.intercept
        return (s[: len(crops)] + s[len(crops):]) / 2 if flip_avg else s
