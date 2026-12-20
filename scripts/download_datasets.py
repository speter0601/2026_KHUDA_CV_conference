"""얼굴 데이터셋 다운로드.

사용법:
    pip install gdown huggingface_hub
    python scripts/download_datasets.py scut          # SCUT-FBP5500
    python scripts/download_datasets.py mebeauty      # MEBeauty (HF 약관 동의 + huggingface-cli login 필요)
    python scripts/download_datasets.py biwi          # BIWI Kinect Head Pose (약 6GB)
    python scripts/download_datasets.py all
"""
import argparse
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
    from huggingface_hub import snapshot_download

    # 공식 ETH 서버(data.vision.ee.ethz.ch)가 다운로드를 막아 HF 사본 사용 (원본 라이선스: 비상업 연구용)
    out = ROOT / "pose" / "BIWI"
    snapshot_download("ZihanWang1029/BIWI", repo_type="dataset", local_dir=out / "_hf")
    for z in sorted((out / "_hf" / "BIWI").glob("BK-*.zip")):
        with zipfile.ZipFile(z) as f:
            f.extractall(out / "data")
    print("BIWI ->", out / "data", "(24명, 15,678 프레임, *_rgb.png + *_pose.txt)")


JOBS = {"scut": scut, "mebeauty": mebeauty, "biwi": biwi}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=[*JOBS, "all"])
    a = p.parse_args()
    for name in JOBS if a.name == "all" else [a.name]:
        JOBS[name]()
