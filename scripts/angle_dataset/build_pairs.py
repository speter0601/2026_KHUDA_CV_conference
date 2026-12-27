"""영상 → 프레임 → '같은 사람의 왼얼·오얼 쌍' 만들기.

    python scripts/angle_dataset/build_pairs.py frames   # 영상에서 프레임 뽑아 각도 재고 크롭 저장
    python scripts/angle_dataset/build_pairs.py pairs    # 조건이 비슷한 왼얼·오얼끼리 짝짓기

나오는 것 (datasets/angle/, Git 에는 올라가지 않음)
- crops/<프레임>.jpg   정렬 크롭 448px (점수 모델은 224px 로 줄여 씀)
- frames.csv           프레임마다 사람, 영상, 시각, yaw/pitch/roll, 눈·입 벌림, 밝기, 선명도
- pairs.csv            왼얼 프레임과 오얼 프레임의 짝, 각도·표정·밝기 차이

왼쪽·오른쪽은 폴더 이름이 아니라 잰 각도로 정한다 (yaw > 0 = 본인 왼뺨이 보임).
group 은 학습/시험을 나누는 단위다. 보통 사람 한 명이고, BIWI 는 24개 녹화 중 4명이 두 번 나와
누가 겹치는지 라벨이 없으므로 통째로 한 묶음으로 둔다 (같은 사람이 학습과 시험에 나뉘는 것을 막음).
phone/asian 은 폰이 좌우를 뒤집어 저장했을 수 있어 mirror_known=False 로 표시한다.
뒤집혀 있어도 '두 사진 중 어느 쪽이 나은가' 학습에는 문제가 없고, 왼얼/오얼 이름만 바뀔 수 있다.
"""
from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "datasets" / "angle"
CROPS = DATA / "crops"
MIN_YAW, MAX_YAW, MAX_PITCH = 7, 40, 20   # 판정기는 35°까지. MEAD 의 30° 카메라가 조금 넘는 사람이 있어 40
MAX_YAW_GAP, MAX_PITCH_GAP = 6, 8
PAIRS_PER_CLIP = 5
MIN_FACE_PX = 90


def clips() -> list[dict]:
    out = []
    for d in sorted((DATA / "mead").glob("[MW]*")):
        for p in sorted(d.glob("*/*/*/*.mp4")):
            view, emo, _, n = p.relative_to(d).parts
            if view != "front":
                out.append(dict(source="mead", person=f"mead_{d.name}", clip=f"{emo}_{p.stem}", path=str(p), view=view, mirror_known=True))
    for d in sorted((DATA / "biwi" / "data").glob("[0-9][0-9]")):
        out.append(dict(source="biwi", person=f"biwi_{d.name}", clip="turn", path=str(d), view="", mirror_known=True))
    for p in sorted((DATA / "phone").glob("*/user_*/videos/video_head_turn.mp4")):
        out.append(dict(source="phone", person=f"phone_{p.parts[-3][5:]}", clip="turn", path=str(p), view="", mirror_known=False))
    for p in sorted((DATA / "asian" / "files").glob("*/video.*")):
        out.append(dict(source="asian", person=f"asian_{p.parts[-2]}", clip="turn", path=str(p), view="", mirror_known=False))
    return out


def read_frames(c: dict):
    """(시각, RGB) 를 차례로. MEAD 는 두 카메라에서 같은 시각 9곳 (말하기 전 입 다문 순간 포함), 나머지는 0.1초마다."""
    if c["source"] == "biwi":  # 30fps PNG 나열
        for p in sorted(Path(c["path"]).glob("frame_*_rgb.png"))[::3]:
            yield int(p.name[6:11]) / 30, cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        return
    cap = cv2.VideoCapture(c["path"])
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    if c["source"] == "mead":
        want = {round(t * fps) for t in (0, 0.15, 0.3, 0.6, 0.9, 1.2, 1.6, 2.0, 2.4)}
    else:
        want = set(range(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) + 1, max(round(fps / 10), 1)))
    for i in range(max(want) + 1):
        if not cap.grab():
            break
        if i in want:
            ok, bgr = cap.retrieve()
            if ok:
                yield i / fps, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    cap.release()


def measure(rgb: np.ndarray, r) -> dict:
    """표정·밝기·선명도: 짝을 지을 때 조건이 비슷한지 보는 값."""
    p = r.landmarks_px
    dist = lambda a, b: float(np.linalg.norm(p[a, :2] - p[b, :2]))  # noqa: E731
    height = float(np.ptp(p[:468, 1]))
    mask = np.zeros(rgb.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(p[:468, :2].astype(np.int32)), 1)
    x, y, w, h = cv2.boundingRect(p[:468, :2].astype(np.int32))
    x, y = max(x, 0), max(y, 0)
    gray = cv2.cvtColor(rgb[y:y + h, x:x + w], cv2.COLOR_RGB2GRAY)
    m = mask[y:y + h, x:x + w] > 0
    small = cv2.resize(gray, (160, 200), interpolation=cv2.INTER_AREA)
    return dict(face_px=height, eye=(dist(159, 145) + dist(386, 374)) / height, mouth=dist(13, 14) / height,
                bright=float(gray[m].mean()), sharp=float(cv2.Laplacian(small, cv2.CV_32F).var()))


def run_clip(c: dict) -> list[dict]:
    from khuda_cv.crop import align_crop
    from khuda_cv.face import FaceAnalyzer

    cv2.setNumThreads(1)
    rows = []
    with FaceAnalyzer() as fa:
        for t, rgb in read_frames(c):
            r = fa.analyze(rgb)
            if r is None or not MIN_YAW <= abs(r.yaw) <= MAX_YAW or abs(r.pitch) > MAX_PITCH:
                continue
            q = measure(rgb, r)
            if q["face_px"] < MIN_FACE_PX:
                continue
            fid = f"{c['person']}_{c['clip']}_{c['view'] or 'cam'}_{round(t * 1000):06d}"
            crop = align_crop(rgb, r.landmarks_px, 448)
            cv2.imwrite(str(CROPS / f"{fid}.jpg"), crop[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
            rows.append({"frame": fid, **{k: c[k] for k in ("source", "person", "clip", "view", "mirror_known")},
                         "t": t, "yaw": r.yaw, "pitch": r.pitch, "roll": r.roll, **q})
    return rows


def frames():
    CROPS.mkdir(parents=True, exist_ok=True)
    cs = clips()
    with Pool(4) as pool:
        rows = [r for part in pool.imap_unordered(run_clip, cs, chunksize=2) for r in part]
    df = pd.DataFrame(rows).sort_values("frame")
    df.to_csv(DATA / "frames.csv", index=False)
    print(f"영상 {len(cs)}개 → 프레임 {len(df)}장")
    print(df.groupby("source").agg(사람=("person", "nunique"), 프레임=("frame", "size"), yaw=("yaw", lambda y: y.abs().mean())).round(1))


def pair_clip(g: pd.DataFrame, open_eye: float) -> list[dict]:
    """한 영상 안에서 조건 차이가 작은 순서로 서로 겹치지 않게 짝짓기."""
    L, R = g[g.yaw > 0], g[g.yaw < 0]
    sharp = g.sharp.median()
    cand = []
    for _, a in L.iterrows():
        for _, b in R.iterrows():
            gap = dict(d_yaw=abs(a.yaw) - abs(b.yaw), d_pitch=a.pitch - b.pitch, d_eye=a.eye - b.eye,
                       d_mouth=a.mouth - b.mouth, d_bright=a.bright - b.bright, dt=a.t - b.t)
            if g.source.iloc[0] == "mead" and abs(gap["dt"]) > 0.02:  # 두 카메라의 같은 순간만
                continue
            if abs(gap["d_yaw"]) > MAX_YAW_GAP or abs(gap["d_pitch"]) > MAX_PITCH_GAP:
                continue
            if min(a.eye, b.eye) < 0.75 * open_eye or abs(gap["d_eye"]) > 0.03 or abs(gap["d_mouth"]) > 0.04:  # 그 사람 평소보다 눈을 감음, 표정 다름
                continue
            if abs(np.log(a.sharp / b.sharp)) > 0.6 or min(a.sharp, b.sharp) < 0.5 * sharp:  # 고개 돌리다 흔들린 사진
                continue
            cost = abs(gap["d_yaw"]) / 3 + abs(gap["d_pitch"]) / 4 + abs(gap["d_eye"]) / 0.01 + abs(gap["d_mouth"]) / 0.02 \
                + (a.mouth + b.mouth) / 0.02  # 말하느라 입을 벌린 순간은 뒤로
            cand.append((cost, a.frame, b.frame, abs(a.yaw), (a.mouth + b.mouth) / 2, gap))
    out, used, bins = [], set(), {}
    for cost, l, r, yaw, mouth, gap in sorted(cand, key=lambda c: c[0]):
        b = int(yaw // 7)  # 한 각도에 몰리지 않게 7° 구간마다 최대 2쌍 (MEAD 는 카메라가 고정이라 제외)
        if l in used or r in used or (g.source.iloc[0] != "mead" and bins.get(b, 0) >= 2):
            continue
        used |= {l, r}
        bins[b] = bins.get(b, 0) + 1
        out.append({"left": l, "right": r, "yaw": yaw, "cost": cost, "mouth": mouth, **gap})
        if len(out) == PAIRS_PER_CLIP and g.source.iloc[0] == "mead" or len(out) == 2 * PAIRS_PER_CLIP:
            break
    return out


def pairs():
    f = pd.read_csv(DATA / "frames.csv")
    eye = f.groupby("person").eye.median()
    rows = []
    for (src, person, clip), g in f.groupby(["source", "person", "clip"]):
        for k, p in enumerate(pair_clip(g, eye[person])):
            rows.append({"pair": f"{person}_{clip}_{k}", "source": src, "person": person, "clip": clip,
                         "group": "biwi" if src == "biwi" else person,
                         "mirror_known": bool(g.mirror_known.iloc[0]), **p})
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "pairs.csv", index=False)
    print(f"왼얼·오얼 쌍 {len(df)}개, {df.person.nunique()}명")
    print(df.groupby("source").agg(사람=("person", "nunique"), 쌍=("pair", "size"), yaw=("yaw", "mean"), yaw차=("d_yaw", lambda x: x.abs().mean()),
                                   밝기차=("d_bright", "mean")).round(2))


if __name__ == "__main__":
    {"frames": frames, "pairs": pairs}[sys.argv[1]]()
