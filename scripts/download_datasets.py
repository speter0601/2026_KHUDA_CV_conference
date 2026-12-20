"""얼굴 데이터셋 다운로드.

사용법:
    pip install gdown huggingface_hub
    python scripts/download_datasets.py scut          # SCUT-FBP5500
    python scripts/download_datasets.py mebeauty      # MEBeauty (HF 약관 동의 + huggingface-cli login 필요)
    python scripts/download_datasets.py biwi          # BIWI Kinect Head Pose (약 5GB)
    python scripts/download_datasets.py all
"""
import argparse
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "datasets"


def scut():
    import gdown

    out = ROOT / "scores" / "SCUT-FBP5500"
    out.mkdir(parents=True, exist_ok=True)
    zip_path = out / "SCUT-FBP5500_v2.zip"
    if not zip_path.exists():
        # 출처: https://github.com/HCIILAB/SCUT-FBP5500-Database-Release
        gdown.download(id="1w0TorBfTIqbquQVd6k3h_77ypnrvfGwf", output=str(zip_path), quiet=False)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out)
    print("SCUT-FBP5500 ->", out / "SCUT-FBP5500_v2")


def mebeauty():
    from huggingface_hub import snapshot_download

    out = ROOT / "scores" / "MEBeauty"
    # gated: https://huggingface.co/datasets/dr-irina-lebedeva/MEBeauty 에서 약관 동의 후 로그인 필요
    snapshot_download(
        "dr-irina-lebedeva/MEBeauty",
        repo_type="dataset",
        local_dir=out,
        allow_patterns=["README.md", "LICENSE", "data/full/*"],
    )
    print("MEBeauty ->", out)


def biwi():
    out = ROOT / "pose" / "BIWI"
    out.mkdir(parents=True, exist_ok=True)
    tgz = out / "kinect_head_pose_db.tgz"
    if not tgz.exists():
        url = "https://data.vision.ee.ethz.ch/cvl/gfanelli/kinect_head_pose_db.tgz"
        print("downloading", url)
        urllib.request.urlretrieve(url, tgz)
    with tarfile.open(tgz) as t:
        t.extractall(out, filter="data")
    print("BIWI ->", out)


JOBS = {"scut": scut, "mebeauty": mebeauty, "biwi": biwi}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=[*JOBS, "all"])
    a = p.parse_args()
    for name in JOBS if a.name == "all" else [a.name]:
        JOBS[name]()
