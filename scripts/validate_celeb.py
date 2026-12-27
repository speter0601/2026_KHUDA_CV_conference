"""알려진 왼얼사/오얼사(연예인)로 판정 함수를 외부 검증.

사진 폴더(파일명 `이름__아무거나.jpg`) → 사진별 각도·점수 CSV → 사람별 판정 CSV.
판정식은 팀원 버전 그대로: 같은 |yaw| 5° 구간끼리 왼얼 − 오얼 (khuda_cv/judge.py),
측정 잡음 TAU_TURN·개인차 SD_TURN 을 넣은 점수 −100(오얼)~+100(왼얼) (khuda_cv/coach.py).
영상과 달리 사진은 서로 독립이므로 autocorr=1.
이 파일에는 '알려진 쪽' 정답을 넣지 않는다. 정답 비교는 validate_celeb_compare.py 에서 따로 한다.

  python scripts/validate_celeb.py score  --photos 폴더 --out photos.csv
  python scripts/validate_celeb.py judge  --csv photos.csv --out people.csv
"""
import argparse
import csv
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, os.environ.get("KHUDA_ROOT", str(Path(__file__).resolve().parent.parent)))

MIN_FACE_PX = 40   # 이보다 작은 얼굴은 점수가 화질에 좌우됨
YAW, PITCH = (7, 35), 20
_G = {}


def _init():
    import torch
    torch.set_num_threads(1)
    from khuda_cv.face import FaceAnalyzer
    from khuda_cv.scorer import BeautyScorer
    _G["fa"], _G["sc"] = FaceAnalyzer(), BeautyScorer(device="cpu")


def _one(path):
    import cv2
    import numpy as np
    from khuda_cv.crop import align_crop
    from khuda_cv.face import imread
    img = imread(path)
    if img is None:
        return None
    # 꽉 찬 얼굴 크롭에서는 검출이 자주 실패 → 가장자리를 늘려 준다
    h, w = img.shape[:2]
    p = int(0.25 * max(h, w))
    rgb = cv2.cvtColor(cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_REPLICATE), cv2.COLOR_BGR2RGB)
    r = _G["fa"].analyze(rgb)
    if r is None:
        return None
    fh = float(np.ptp(r.landmarks_px[:468, 1]))
    row = {"file": Path(path).name, "name": Path(path).name.split("__")[0],
           "yaw": round(r.yaw, 2), "pitch": round(r.pitch, 2), "face_px": round(fh, 1), "score": "", "light": ""}
    if fh >= MIN_FACE_PX and abs(r.pitch) <= PITCH and YAW[0] <= abs(r.yaw) <= YAW[1]:
        from khuda_cv.halfface import _half_brightness
        crop = align_crop(rgb, r.landmarks_px)
        row["score"] = round(float(_G["sc"].score(crop)[0]), 4)
        row["light"] = round(_half_brightness(rgb, r.landmarks_px), 4)
    return row


def score(photos, out, workers, only=None):
    fs = sorted(str(p) for p in Path(photos).glob("*__*.jpg"))
    if only:
        fs = [f for f in fs if Path(f).name.split("__")[0] in only]
    out = Path(out)
    keys = ["file", "name", "yaw", "pitch", "face_px", "score", "light"]
    with ProcessPoolExecutor(workers, initializer=_init) as ex, out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for i, r in enumerate(ex.map(_one, fs, chunksize=16)):
            if r:
                w.writerow(r)
            if i % 500 == 0:
                print(i, len(fs), flush=True)
                f.flush()


def judge(csv_in, out, keep=None):
    from khuda_cv.coach import SD_TURN, TAU_TURN, side_score, verdict_of_z
    from khuda_cv.judge import SideJudge
    people = {}
    for r in csv.DictReader(open(csv_in, encoding="utf-8")):
        if r["score"] and (keep is None or r["file"] in keep):
            people.setdefault(r["name"], []).append((float(r["yaw"]), float(r["pitch"]), float(r["score"])))
    rows = []
    for name, v in sorted(people.items()):
        j = SideJudge(min_frames=6, autocorr=1)
        for x in v:
            j.add(*x)
        r = j.result()
        nl, nr = j.counts()
        row = {"name": name, "n_left": nl, "n_right": nr}
        if r.get("ready"):
            se = math.hypot(abs(r["diff"] / r["z"]), TAU_TURN)
            z = r["diff"] / se * SD_TURN / math.hypot(SD_TURN, se)
            row.update(diff=round(r["diff"], 4), se_photo=round(abs(r["diff"] / r["z"]), 4),
                       score=round(side_score(z), 1), verdict=verdict_of_z(z))
        rows.append(row)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["name", "n_left", "n_right", "diff", "se_photo", "score", "verdict"])
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["score", "judge"])
    a.add_argument("--photos")
    a.add_argument("--csv")
    a.add_argument("--out", required=True)
    a.add_argument("--workers", type=int, default=4)
    a = a.parse_args()
    if a.cmd == "score":
        score(a.photos, a.out, a.workers)
    else:
        for r in judge(a.csv, a.out):
            print(r)
