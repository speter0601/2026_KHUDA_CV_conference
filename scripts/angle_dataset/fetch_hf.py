"""HuggingFace에서 고개 돌리는 영상 받기 (연구용).

- biwi  : BIWI Kinect Head Pose 사본 (20명, 약 6GB). 비상업 연구용
- phone : AxonData 폰 셀카 영상 공개 샘플 (고개 돌리기 영상 포함). CC BY-NC 4.0
- asian : UniqueData 아시아인 셀카 영상 공개 샘플 (10명). CC BY-NC-ND 4.0

    python scripts/angle_dataset/fetch_hf.py phone asian biwi
"""
import sys
import zipfile
from pathlib import Path

from huggingface_hub import snapshot_download

OUT = Path("datasets/angle")
SETS = {
    "phone": ("AxonData/selfie-and-video-dataset", ["*head_turn*", "*/selfies/*", "*.json", "README.md"]),
    "asian": ("UniqueData/asian-people-liveness-detection-video-dataset", ["files/*", "*.csv", "README.md"]),
    "biwi": ("ZihanWang1029/BIWI", ["BIWI/*"]),
}

for name in sys.argv[1:] or SETS:
    repo, patterns = SETS[name]
    dst = OUT / name
    snapshot_download(repo, repo_type="dataset", local_dir=dst, allow_patterns=patterns)
    for z in sorted(dst.glob("BIWI/*.zip")):
        with zipfile.ZipFile(z) as f:
            f.extractall(dst / "data", [m for m in f.namelist() if not m.endswith(".bin")])
    print(name, "->", dst, flush=True)
