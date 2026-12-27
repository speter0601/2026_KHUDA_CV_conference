"""사람 라벨: 같은 사람의 두 사진 중 더 잘 나온 쪽을 고르는 페이지.

    python scripts/angle_dataset/label.py make               # outputs/label/라벨링.html (사진까지 든 파일 하나)
    python scripts/angle_dataset/label.py read codes.txt     # 받은 코드 → datasets/angle/labels.csv
    python scripts/angle_dataset/label.py check              # 코드 읽기 점검

- 한 장을 좌우로 뒤집어 두 장이 같은 방향을 보게 한다. 그래서 '얼굴 방향' 취향이 아니라 어느 쪽 얼굴이 나은지를 고른다.
- 쌍은 모델 점수를 보지 않고 고른다. 화면에도 점수나 왼쪽·오른쪽 표시가 없다.
- 한 번에 60문항. 사람마다 다른 쌍을 무작위로 받고, 4문항은 자리를 바꿔 다시 나와 응답이 믿을 만한지 본다.
- 사진은 연구용으로 받은 데이터라 이 파일을 인터넷에 올리지 않는다.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA, OUT = ROOT / "datasets" / "angle", ROOT / "outputs" / "label"
KEY = DATA / "label_key.csv"
PER_PERSON = 3
MIN_SEC, MIN_REPEAT = 60, 2  # 60문항을 1초씩도 안 봤거나, 다시 나온 4문항 중 2개도 같지 않으면 뺀다


def choose(p: pd.DataFrame) -> pd.DataFrame:
    """사람마다 최대 PER_PERSON 쌍. 조건이 비슷하고 입을 덜 벌린 쌍부터, 되도록 다른 영상에서."""
    p = p[p.mouth < 0.06].sort_values("cost").copy()  # 말하느라 입을 크게 벌린 사진은 뺌
    p["nth"] = p.groupby(["person", "clip"]).cumcount()
    p = p.sort_values(["person", "nth", "cost"]).groupby("person").head(PER_PERSON)
    return p.sample(frac=1, random_state=0).reset_index(drop=True)


def set_id(pairs) -> str:
    return hashlib.sha256(",".join(pairs).encode()).hexdigest()[:4]


def make():
    key = choose(pd.read_csv(DATA / "pairs.csv"))
    sid = set_id(key.pair)
    if KEY.exists() and set_id(pd.read_csv(KEY).pair) != sid:
        sys.exit(f"고른 쌍이 바뀌었습니다. 이미 받은 코드를 읽으려면 필요한 {KEY} 를 먼저 다른 곳으로 옮기세요.")
    key.to_csv(KEY, index=False)

    def jpg(f):
        im = cv2.imread(str(DATA / "crops" / f"{f}.jpg"))[8:440, 40:408]  # 옆 배경을 조금 자름
        return base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 80])[1]).decode()

    imgs = [[jpg(r.left), jpg(r.right)] for r in key.itertuples()]
    html = (Path(__file__).parent / "label.html").read_text(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "라벨링.html"
    out.write_text(html.replace("%SET%", sid).replace('"%IMGS%"', json.dumps(imgs)), encoding="utf-8")
    print(f"{out}  {len(key)}쌍, {key.person.nunique()}명, {out.stat().st_size / 1e6:.1f}MB")


def checksum(body: str) -> int:  # label.html 과 같은 계산
    c = 7
    for ch in body:
        c = (c * 31 + ord(ch)) % 9973
    return c


def decode(text: str, sid: str, n: int) -> pd.DataFrame:
    """코드 = KL-<세트>-<문항들>-<초>-<검사합>. 문항 = 쌍 번호(36진수 2자리) + 답 한 글자.

    답: 1 왼얼 사진을 고름, 2 왼얼 사진이 왼쪽 자리, 4 다시 나온 문항.
    """
    rows, k = [], 0
    for code in dict.fromkeys(re.findall(r"KL-[\w-]+", text, re.ASCII)):
        m = re.fullmatch(rf"KL-({sid}-((?:[0-9a-z]{{2}}[0-7])+)-(\d+))-(\d+)", code)
        if not m or checksum(m[1]) != int(m[4]):
            print(f"읽지 못한 코드 (잘렸거나 다른 세트): {code[:16]}…")
            continue
        items = [(int(x[:2], 36), int(x[2])) for x in re.findall(r"...", m[2])]
        first = {i: v & 1 for i, v in items if not v & 4}
        again = [first[i] == (v & 1) for i, v in items if v & 4]
        if int(m[3]) < MIN_SEC or sum(again) < MIN_REPEAT or max(first) >= n:
            print(f"뺀 응답: {m[3]}초, 다시 나온 문항 일치 {sum(again)}/{len(again)}")
            continue
        rows += [{"rater": k, "item": i, "left": v} for i, v in first.items()]
        k += 1
        print(f"응답 {k}: {len(first)}문항, 다시 나온 문항 일치 {sum(again)}/{len(again)}")
    return pd.DataFrame(rows, columns=["rater", "item", "left"])


def read(path: str):
    key = pd.read_csv(KEY)
    v = decode(Path(path).read_text(encoding="utf-8"), set_id(key.pair), len(key))
    if v.empty:
        sys.exit("셀 수 있는 응답이 없습니다.")
    v["pair"] = key.pair.to_numpy()[v["item"]]
    v[["rater", "pair", "left"]].to_csv(DATA / "labels.csv", index=False)
    print(f"{v.rater.nunique()}명의 답 {len(v)}개, 쌍 {v.pair.nunique()}개 → {DATA / 'labels.csv'}")


def check():
    def code(ans, sec=200):
        b36 = lambda i: np.base_repr(i, 36).lower().zfill(2)  # noqa: E731
        body = "abcd-" + "".join(b36(i) + str(a) for i, a in ans) + f"-{sec}"
        return f"KL-{body}-{checksum(body)}"

    ans = [(i, i % 2) for i in range(40, 96)]
    good = code(ans + [(i, i % 2 | 4) for i in range(40, 44)])
    flip = code(ans + [(i, (1 - i % 2) | 4) for i in range(40, 44)])
    v = decode(f"친구: {good} 끝 {good} {flip} {code(ans, 5)} {good[:-1]}", "abcd", 200)
    assert v.rater.nunique() == 1 and len(v) == 56 and (v.left == v["item"] % 2).all()
    print("점검 통과")


if __name__ == "__main__":
    {"make": make, "read": read, "check": check}[sys.argv[1]](*sys.argv[2:])
