"""K-Face(AI Hub 한국인 안면 이미지) 파일 읽기.

파일 이름: {사람ID}_{착용}_{조명}_{표정}_{카메라}.jpg   예) 12345678_S001_L01_E01_C7.jpg
  사람ID : 8자리 번호 (사람 단위는 이것)
  착용 S : S001 맨얼굴, S002 안경, S003 뿔테 안경, S004 선글라스, S005 모자, S006 모자+안경
           (샘플 정면 사진으로 확인. 전체 데이터 안내서와 다르면 ACCESSORY 만 고치면 됨)
  조명 L : 1~30,  표정 E : 1~3,  카메라 C : 1~20 (C7 정면, C6/C8 ±14°, C5/C9 ±28°)

폴더 구조는 샘플(S/L/E/)과 전체 데이터(ID/S/L/E/ 등)가 다를 수 있으므로 폴더가 아니라
파일 이름으로 읽는다. 주의: 샘플은 1명 × 착용 6조건이다 (S00x 는 사람이 아님).
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

ACCESSORY = {"S001": "맨얼굴", "S002": "안경", "S003": "뿔테 안경", "S004": "선글라스", "S005": "모자", "S006": "모자+안경"}
KEYS = ["person", "acc", "light", "expr"]
_PAT = re.compile(r"^(?P<person>\d+)_(?P<acc>S\d+)_L(?P<light>\d+)_(?P<expr>E\d+)_(?P<cam>C\d+)$", re.I)


def parse(path: Path | str) -> dict | None:
    m = _PAT.match(Path(path).stem)
    if not m:
        return None
    d = m.groupdict()
    d["acc"] = d["acc"].upper()
    d["expr"] = d["expr"].upper()
    d["cam"] = d["cam"].upper()
    d["light"] = int(d["light"])
    return d


def iter_conditions(root: Path | str, accessories=("S001",), lights=None, people=None, cams=None):
    """(사람, 착용, 조명, 표정) 조건마다 {카메라: 경로} 를 돌려줌.

    accessories: 쓸 착용 조건 (None 이면 전부). 기본은 맨얼굴만.
    lights: 쓸 조명 번호 목록 (None 이면 전부). people: 쓸 사람 ID 목록. cams: 모을 카메라 (None 이면 전부).
    """
    groups: dict[tuple, dict] = defaultdict(dict)
    for f in Path(root).rglob("*.jpg"):
        p = parse(f)
        if p is None:
            continue
        if accessories is not None and p["acc"] not in accessories:
            continue
        if lights is not None and p["light"] not in lights:
            continue
        if people is not None and p["person"] not in people:
            continue
        if cams is not None and p["cam"] not in cams:
            continue
        groups[(p["person"], p["acc"], p["light"], p["expr"])][p["cam"]] = f
    for key in sorted(groups):
        yield dict(zip(KEYS, key)), groups[key]


def summarize(root: Path | str) -> dict:
    """폴더에 몇 명·몇 조건이 있는지 (데이터 받자마자 확인용)."""
    people, acc, light, expr, cams, n = set(), set(), set(), set(), set(), 0
    for f in Path(root).rglob("*.jpg"):
        p = parse(f)
        if p is None:
            continue
        n += 1
        people.add(p["person"]); acc.add(p["acc"]); light.add(p["light"]); expr.add(p["expr"]); cams.add(p["cam"])
    return {"images": n, "people": len(people), "accessories": sorted(acc), "lights": len(light),
            "expressions": sorted(expr), "cameras": len(cams)}


def add_unit(df):
    """분석 단위 열 'unit' 추가: 2명 이상이면 사람, 1명이면 착용 조건 (경고 출력).

    샘플처럼 1명뿐이면 사람 간 비교(RQ2)는 불가능하고, 착용 조건별 반복으로만 읽어야 한다.
    """
    df = df.copy()
    if "acc" not in df:
        df["acc"] = "S001"
    df["person"] = df["person"].astype(str)
    if df["person"].nunique() > 1:
        df["unit"] = df["person"]
    else:
        print(f"[주의] K-Face 사람이 1명뿐 → 분석 단위를 착용 조건으로 대신함. 사람 간 비교 결론 불가.")
        df["unit"] = df["person"] + "_" + df["acc"]
    return df


def cli_filters(ap):
    """argparse 에 --acc, --lights, --people 옵션 추가."""
    ap.add_argument("--acc", default="S001", help="착용 조건, 쉼표로 여러 개 또는 all (기본 S001 맨얼굴)")
    ap.add_argument("--lights", default="all", help="조명 번호, 예) 1-30 또는 1,4,7 (기본 all)")
    ap.add_argument("--people", default="all", help="사람 ID 쉼표 목록 또는 all")


def parse_filters(args):
    acc = None if args.acc == "all" else tuple(a.strip().upper() for a in args.acc.split(","))
    lights = None
    if args.lights != "all":
        lights = set()
        for part in args.lights.split(","):
            a, _, b = part.partition("-")
            lights |= set(range(int(a), int(b or a) + 1))
    people = None if args.people == "all" else set(args.people.split(","))
    return acc, lights, people
