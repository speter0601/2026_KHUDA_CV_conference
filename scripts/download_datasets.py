"""얼굴 데이터셋 다운로드. 다시 배포할 수 없는 자료가 있어 각자 원래 출처에서 받는다.

사용법:
    pip install -r requirements.txt
    python scripts/download_datasets.py all           # 아래 순서로 모두. 하나가 막혀도 나머지는 받는다
    python scripts/download_datasets.py london        # Face Research Lab London Set (정면·좌우 3/4, 약 181MB)
    python scripts/download_datasets.py scut          # SCUT-FBP5500 (약 180MB)
    python scripts/download_datasets.py biwi          # BIWI Kinect Head Pose (약 6GB, 풀면 12GB)
    python scripts/download_datasets.py mebeauty      # MEBeauty (HF 약관 동의 + hf auth login 필요)
"""
import argparse
import hashlib
import json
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
    from huggingface_hub import snapshot_download

    # 공식 ETH 서버(data.vision.ee.ethz.ch)가 다운로드를 막아 HF 사본 사용 (원본 라이선스: 비상업 연구용)
    out = ROOT / "pose" / "BIWI"
    snapshot_download("ZihanWang1029/BIWI", repo_type="dataset", local_dir=out / "_hf")
    for z in sorted((out / "_hf" / "BIWI").glob("BK-*.zip")):
        with zipfile.ZipFile(z) as f:
            f.extractall(out / "data")
    print("BIWI ->", out / "data", "(24명, 15,678 프레임, *_rgb.png + *_pose.txt)")


def london():
    # 출처: https://doi.org/10.6084/m9.figshare.5047666 (CC BY 4.0, DeBruine & Jones 2017). 옆모습(profile)은 판정 각도 밖이라 제외
    out = ROOT / "validation" / "london"
    out.mkdir(parents=True, exist_ok=True)
    files = json.load(urllib.request.urlopen("https://api.figshare.com/v2/articles/5047666"))["files"]
    for f in files:
        if "profile" in f["name"]:
            continue
        p = out / f["name"]
        if not p.exists() or hashlib.md5(p.read_bytes()).hexdigest() != f["computed_md5"]:
            urllib.request.urlretrieve(f["download_url"], p)
        if hashlib.md5(p.read_bytes()).hexdigest() != f["computed_md5"]:
            raise OSError(f"{p.name} 내려받기 실패 (md5 다름)")
        if p.suffix == ".zip":
            with zipfile.ZipFile(p) as z:
                z.extractall(out)
    print("London Set ->", out)


JOBS = {"london": london, "scut": scut, "biwi": biwi, "mebeauty": mebeauty}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=[*JOBS, "all"])
    a = p.parse_args()
    if a.name == "all" and "OneDrive" in str(ROOT):
        raise SystemExit("이 폴더는 OneDrive 안에 있어 데이터 12GB가 클라우드로 올라갑니다. 폴더를 C:\\khuda 같은 곳으로 옮긴 뒤 다시 실행하세요.")
    failed = []
    for name in JOBS if a.name == "all" else [a.name]:
        print(f"\n== {name}", flush=True)
        try:
            JOBS[name]()
        except Exception as e:  # 하나가 막혀도 나머지는 받는다
            print(f"{name} 받지 못함: {type(e).__name__} {str(e)[:200]}")
            failed.append(name)
    if "mebeauty" in failed:
        print("\nMEBeauty 는 점수 모델을 다시 학습할 때만 필요합니다. https://huggingface.co/datasets/dr-irina-lebedeva/MEBeauty"
              " 에서 약관에 동의하고 `.venv\\Scripts\\hf auth login` (맥은 `.venv/bin/hf auth login`) 으로 로그인한 뒤 다시 실행하세요.")
    if failed:
        raise SystemExit(f"\n못 받은 것: {', '.join(failed)}  (다시 실행하면 이미 받은 파일은 건너뜁니다)")
    print("\n모두 받았습니다.")
