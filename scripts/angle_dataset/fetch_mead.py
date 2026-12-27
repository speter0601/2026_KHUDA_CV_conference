"""MEAD에서 좌우 30° 카메라의 짧은 영상만 골라 받기 (연구용).

MEAD(ECCV 2020): 배우가 같은 순간에 7대 카메라로 찍힌 영상. 공개된 48명.
left_30 / right_30 카메라는 같은 순간·같은 표정의 양쪽 얼굴이라 좌우 비교에 맞다.
사람당 video.tar 가 5~20GB라 전부 받지 않는다. tar 안의 파일이 이름 순서라는 점을 이용해
이분 탐색으로 필요한 mp4 위치를 찾고 그 부분만 받는다. 순서가 다르면 머리글을 처음부터 차례로 읽는다.

출처: https://wywu.github.io/projects/MEAD/MEAD.html (공식 Google Drive).
공식 드라이브는 하루 사용량 제한에 자주 걸려서, 기본은 HuggingFace 사본(45명)을 읽는다.

    python scripts/angle_dataset/fetch_mead.py                  # HuggingFace 사본
    python scripts/angle_dataset/fetch_mead.py --source drive   # 공식 드라이브 (48명, 느림)
"""
from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT_FOLDER = "1GwXP-KpWOxOenOxITTsURJZQ_1pkd4-j"
HF_REPO = "jordantencent/my_MEAD"
VIEWS = ("left_30", "right_30")
# (감정, 강도, 문장 번호): 무표정 3개 + 약한 미소 1개
CLIPS = (("neutral", "level_1", "001"), ("neutral", "level_1", "002"),
         ("neutral", "level_1", "003"), ("happy", "level_1", "001"))
WANT = {f"{v}/{e}/{lv}/{n}.mp4" for v in VIEWS for e, lv, n in CLIPS}


def list_folder(folder_id: str) -> list[tuple[str, str]]:
    r = requests.get("https://drive.google.com/embeddedfolderview", params={"id": folder_id}, timeout=60)
    r.raise_for_status()
    return re.findall(r'id="entry-([^"]+)".*?flip-entry-title">([^<]+)', r.text)


def drive_people() -> dict[str, str]:
    """사람 번호 → video.tar 주소 (공식 드라이브)."""
    out = {}
    for fid, name in list_folder(ROOT_FOLDER):
        vid = [i for i, n in list_folder(fid) if n.startswith("video")]
        if vid:
            out[name] = f"https://drive.usercontent.google.com/download?id={vid[0]}&export=download&confirm=t"
    return out


def hf_people() -> dict[str, str]:
    """사람 번호 → tar 주소 (HuggingFace 사본). 파일 이름이 제각각이라 M/W + 세 자리로 맞춘다."""
    r = requests.get(f"https://huggingface.co/api/datasets/{HF_REPO}/tree/main", timeout=60)
    r.raise_for_status()
    out = {}
    for f in (x["path"] for x in r.json()):
        if m := re.fullmatch(r"W(\d+)_(?:video|v1)\.tar", f):
            pid = f"W{int(m[1]):03d}"
        elif m := re.fullmatch(r"video_?m?(\d+)(?:_1)?\.tar", f):
            pid = f"M{int(m[1]):03d}"
        else:
            continue
        out[pid] = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/{f}"
    return out


class RemoteTar:
    def __init__(self, url: str):
        self.origin = url
        self.url = None  # HuggingFace 는 임시 주소로 넘겨준다. 한 번만 물어보고 다시 쓴다 (요청 제한 때문)
        self.s = requests.Session()

    def read(self, start: int, size: int) -> bytes:
        for attempt in range(6):
            try:
                r = self.s.get(self.url or self.origin, headers={"Range": f"bytes={start}-{start + size - 1}"}, timeout=120)
                if r.status_code == 206:
                    self.url = r.url
                    return r.content
                if r.status_code == 403:  # 임시 주소가 만료됨
                    self.url = None
                if r.status_code == 416:
                    return b""
                if r.status_code == 200:  # 드라이브가 파일 대신 안내 페이지를 줌
                    raise RuntimeError("구글 드라이브 하루 사용량 초과. 내일 다시 받거나 --source hf")
                err = f"HTTP {r.status_code}"
            except requests.RequestException as e:
                err = type(e).__name__
            time.sleep(5 * 2 ** attempt if err == "HTTP 429" else 2 ** attempt)
        raise RuntimeError(err)

    @staticmethod
    def parse(h: bytes) -> tuple[str, int] | None:
        """tar 머리글이면 (이름, 크기). 영상 데이터가 우연히 비슷해 보이는 것은 검사합으로 거른다."""
        if len(h) < 512 or h[257:262] != b"ustar":
            return None
        try:
            if int(h[148:156].strip(b"\0 "), 8) != sum(h[:148]) + 256 + sum(h[156:]):
                return None
            raw = h[124:136]
            size = int.from_bytes(raw[1:], "big") if raw[0] & 0x80 else int(raw.strip(b"\0 ") or b"0", 8)
        except ValueError:
            return None
        return h[:100].split(b"\0")[0].decode("utf-8", "replace"), size

    def members(self, off: int = 0):
        """off 에 있는 머리글부터 차례로 (이름, 크기, 데이터 위치)."""
        while got := self.parse(self.read(off, 512)):
            name, size = got
            yield name, size, off + 512
            off += 512 + (size + 511) // 512 * 512

    def next_header(self, off: int, end: int) -> tuple[int, str] | None:
        """off 이후 처음 나오는 머리글 위치와 이름."""
        off = off // 512 * 512
        while off < end:
            buf = self.read(off, 1 << 20)
            for i in range(0, len(buf) - 511, 512):
                if got := self.parse(buf[i:i + 512]):
                    return off + i, got[0]
            if len(buf) < 1 << 20:
                return None
            off += 1 << 20
        return None

    def size(self) -> int:
        r = self.s.get(self.url or self.origin, headers={"Range": "bytes=0-0"}, timeout=120)
        return int(r.headers["Content-Range"].split("/")[1])

    def find(self, key: str) -> tuple[int, int] | None:
        """이름 순서로 된 tar 에서 key(시점/감정/강도/번호.mp4)의 (크기, 데이터 위치)."""
        lo, hi = 0, self.size()
        while hi - lo > 1 << 23:
            mid = (lo + hi) // 2
            got = self.next_header(mid, hi)
            if got is None or tuple(short(got[1]).split("/")) > tuple(key.split("/")):
                hi = mid
            else:
                lo = got[0]
        for n, (name, size, off) in enumerate(self.members(lo)):
            if short(name) == key:
                return size, off
            if n > 40:
                return None
        return None


def short(name: str) -> str:
    """'video/left_30/…' 처럼 맨 앞 폴더가 붙은 이름에서 시점부터 남긴다."""
    parts = name.split("/")
    return "/".join(parts[1:]) if parts[0] not in VIEWS else name


def fetch_person(pid: str, url: str, out: Path) -> tuple[str, int]:
    dst = out / pid
    done = dst / "index.json"
    if done.exists():
        return pid, len(json.loads(done.read_text()))
    tar = RemoteTar(url)
    where = {k: tar.find(k) for k in sorted(WANT)}
    if not all(where.values()):  # 이름 순서가 아닌 tar: 처음부터 차례로
        for name, size, off in tar.members():
            if (k := short(name)) in WANT:
                where[k] = (size, off)
                if all(where.values()):
                    break
    where = {k: v for k, v in where.items() if v}
    if not where:
        raise RuntimeError("필요한 영상이 없음 (사본 tar 가 중간에 끊김)")
    for key, (size, off) in where.items():
        p = dst / key
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(tar.read(off, size))
    done.write_text(json.dumps({k: v[0] for k, v in where.items()}, indent=1))
    return pid, len(where)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("datasets/angle/mead"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--source", choices=["hf", "drive"], default="hf")
    a = ap.parse_args()
    people = hf_people() if a.source == "hf" else drive_people()
    print(f"MEAD {len(people)}명", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        jobs = {ex.submit(fetch_person, n, u, a.out): n for n, u in people.items()}
        for j in as_completed(jobs):
            try:
                print(*j.result(), flush=True)
            except Exception as e:  # 한 사람이 실패해도 나머지는 계속
                print(jobs[j], "실패:", e, flush=True)
