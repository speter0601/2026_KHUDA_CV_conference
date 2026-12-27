"""런던 얼굴 40쌍 투표: 모델이 고른 쪽을 사람도 더 좋아하나 (규칙은 docs/vote.md)

    python scripts/validate_london.py turn      # 먼저 한 번: 모델 점수 (outputs/london_turn.csv)
    python scripts/vote.py make [런던 폴더]      # 투표 페이지 outputs/vote/ 와 정답표 outputs/vote_key.csv
    python scripts/vote.py report codes.txt     # 받은 코드가 들어 있는 글(카톡 내용 그대로 가능) → 결과

outputs/ 는 Git 에 올라가지 않는다. 사진이 들어 있으니 공개 저장소에 옮기지 않는다.
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
PAGE, KEY = ROOT / "outputs/vote", ROOT / "outputs/vote_key.csv"
EACH, MAX_YAW_GAP = 20, 8  # 왼얼·오얼 20명씩: 사람들이 한쪽 뺨을 무조건 좋아해도 일치율이 50% 로 남는다
MIN_SEC, MAX_SAME = 40, 36  # 40쌍을 1초씩도 안 본 응답, 거의 한 자리만 누른 응답은 뺀다


def choose(turn: pd.DataFrame) -> pd.DataFrame:
    """두 표정 모두 같은 쪽이 높고 좌우 각도가 비슷한 사람 중 차이가 큰 순서로 왼얼·오얼 EACH 명씩"""
    s = turn[turn.view != "front"].assign(side=lambda t: np.where(t.yaw > 0, "L", "R"), a=lambda t: t.yaw.abs())
    P = s.pivot_table(index="id", columns=["expr", "side"], values=["score", "a"]).dropna()
    d = pd.DataFrame({e: P["score"][e].L - P["score"][e].R for e in ("neutral", "smiling")})
    gap = pd.concat([(P["a"][e].L - P["a"][e].R).abs() for e in d], axis=1).max(axis=1)
    d = d[(d.neutral * d.smiling > 0) & (gap <= MAX_YAW_GAP)].assign(D=lambda t: t.mean(axis=1)).sort_values("D")
    return pd.concat([d.head(EACH), d.tail(EACH)]).sample(frac=1, random_state=0), d.iloc[[len(d) // 2]]


def set_id(ids) -> str:
    return hashlib.sha256(",".join(ids).encode()).hexdigest()[:4]


def make(london: str = str(ROOT / "datasets/validation/london")):
    import cv2

    from khuda_cv.crop import align_crop
    from khuda_cv.face import FaceAnalyzer, imread

    key, example = choose(pd.read_csv(ROOT / "outputs/london_turn.csv", dtype={"id": str}))
    if KEY.exists() and set_id(pd.read_csv(KEY, dtype={"id": str}).id) != set_id(key.index):
        sys.exit(f"고른 얼굴이 바뀌었습니다. 정답표를 덮어쓰면 이미 받은 코드를 읽을 수 없습니다. 새 투표를 만들려면 먼저 {KEY} 를 다른 곳으로 옮기세요.")
    (PAGE / "img").mkdir(parents=True, exist_ok=True)
    jobs = [(f"{n:02d}{e[0]}", i, e) for n, i in enumerate(key.index) for e in ("neutral", "smiling")] + [("ex", example.index[0], "smiling")]
    with FaceAnalyzer() as fa:
        for name, i, e in jobs:
            done = set()
            for v in ("left", "right"):
                rgb = cv2.cvtColor(imread(next(Path(london, f"{e}_{v}_3quarter").glob(f"{i}_*.jpg"))), cv2.COLOR_BGR2RGB)
                r = fa.analyze(rgb)
                side = int(r.yaw < 0)  # 0 왼뺨, 1 오른뺨. 폴더 이름이 아니라 잰 각도로 정한다
                done.add(side)
                im = align_crop(rgb, r.landmarks_px, 500)[:, 50:450]  # 모델이 보는 것과 같은 범위에서 양옆만 조금 자름
                (PAGE / f"img/{name}{side}.jpg").write_bytes(cv2.imencode(".jpg", im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 84])[1])
            assert done == {0, 1}, (i, e)
    key.reset_index().to_csv(KEY, index=False)
    html = (ROOT / "scripts/vote.html").read_text(encoding="utf-8").replace("%SET%", set_id(key.index))
    (PAGE / "index.html").write_text(html, encoding="utf-8")
    print(f"{PAGE}  얼굴 {len(key)}명, 모델 차이 왼얼 {key.D[key.D > 0].min():.2f}~{key.D.max():.2f}, 오얼 {-key.D[key.D < 0].max():.2f}~{-key.D.min():.2f}")


def checksum(body: str) -> int:  # vote.html 과 같은 계산
    c = 7
    for ch in body:
        c = (c * 31 + ord(ch)) % 97
    return c


def decode(text: str, sid: str, n: int) -> pd.DataFrame:
    """글 속의 코드 → 한 줄에 한 선택. 같은 코드는 한 번만 센다"""
    rows = []
    for r, code in enumerate(dict.fromkeys(re.findall(r"KV-[\w-]+", text, re.ASCII))):
        m = re.fullmatch(rf"KV-({sid}-([0-9a-f]{{{n}}})-(\d+))-(\d+)", code)
        if not m or checksum(m[1]) != int(m[4]):
            print(f"읽지 못한 코드 (잘렸거나 다른 투표): {code[:16]}…")
            continue
        picks, sec = m[2], m[3]
        v = np.array([int(c, 16) for c in picks])
        left, place = v & 1, v >> 3 & 1
        same = (left == place).sum()  # 왼쪽 자리를 누른 횟수
        if int(sec) < MIN_SEC or max(same, n - same) >= MAX_SAME:
            print(f"뺀 응답 {r + 1}: {sec}초, 왼쪽 자리 {same}/{n}")
            continue
        rows += [{"rater": r, "face": i, "left": left[i], "smile": v[i] >> 1 & 1} for i in range(n)]
    return pd.DataFrame(rows, columns=["rater", "face", "left", "smile"])


def stats(votes: pd.DataFrame, D: np.ndarray, seed: int = 0) -> dict:
    from scipy.stats import binomtest

    rng = np.random.default_rng(seed)
    corr = lambda a, b: float(np.corrcoef(a, b)[0, 1])  # noqa: E731
    V = votes.pivot(index="rater", columns="face", values="left").to_numpy(float)
    share = V.mean(0)
    use = share != 0.5
    hit = int(((share > 0.5) == (D > 0))[use].sum())
    r = corr(share, D)
    z = lambda x: (x - x.mean(-1, keepdims=True)) / x.std(-1, keepdims=True)  # noqa: E731
    null = z(rng.permuted(np.tile(D, (5000, 1)), axis=1)) @ z(share) / len(D)
    half = []  # 응답자를 반으로 나눠 사람끼리 얼마나 같은지
    for _ in range(200 if len(V) > 3 else 0):
        p = rng.permutation(len(V))
        a, b = V[p[: len(V) // 2]].mean(0), V[p[len(V) // 2:]].mean(0)
        if a.std() and b.std():
            h = corr(a, b)
            half.append(2 * h / (1 + h) if h > -1 else -1)
    return {"응답": len(V), "일치": hit, "센 얼굴": int(use.sum()), "p_일치": binomtest(hit, int(use.sum())).pvalue, "상관": r,
            "p_상관": (np.sum(np.abs(null) >= abs(r)) + 1) / 5001, "사람끼리": float(np.mean(half)) if half else float("nan"),
            "왼뺨 비율": V.mean(), "한 표 일치": float(((V > 0.5) == (D > 0)).mean())}


def report(path: str):
    key = pd.read_csv(KEY, dtype={"id": str})
    votes = decode(Path(path).read_text(encoding="utf-8"), set_id(key.id), len(key))
    if votes.empty:
        sys.exit("셀 수 있는 응답이 없습니다.")
    s = stats(votes, key.D.to_numpy())
    print(f"응답 {s['응답']}명\n"
          f"[주 결과] 다수가 고른 쪽 = 모델이 고른 쪽: {s['일치']}/{s['센 얼굴']}명 ({s['일치'] / s['센 얼굴']:.0%}), 이항검정 p={s['p_일치']:.3f}\n"
          f"[보조] 왼뺨을 고른 비율과 모델 차이의 상관 r={s['상관']:.2f}, 순열검정 p={s['p_상관']:.3f}\n"
          f"[참고] 한 표씩 보면 {s['한 표 일치']:.0%} 일치, 사람끼리의 일치도(반으로 나눈 신뢰도) {s['사람끼리']:.2f}, 왼뺨을 고른 비율 {s['왼뺨 비율']:.0%}")


def check():
    """코드를 만들고 읽는 규칙과 통계의 방향 점검"""
    D, rng = np.r_[np.full(20, 0.2), np.full(20, -0.2)], np.random.default_rng(1)

    def code(left, sec=120):
        body = f"abcd-{''.join(format(int(l) | int(rng.integers(0, 8)) << 1, 'x') for l in left)}-{sec}"
        return f"KV-{body}-{checksum(body)}"

    same = code(D > 0)
    v = decode("\n".join([f"친구: {same} 끝!", same, code(D > 0), code(D > 0, sec=12), code(D < 0)[:-3]]), "abcd", 40)
    assert v.rater.nunique() == 2, "중복·너무 빠른 응답·깨진 코드는 빼야 한다"
    assert stats(v, D)["일치"] == 40 and stats(v, -D)["일치"] == 0
    p = [stats(decode("\n".join(code(rng.random(40) < 0.7) for _ in range(12)), "abcd", 40), D)["p_일치"] < 0.05 for _ in range(200)]
    assert np.mean(p) < 0.09, "왼뺨을 무조건 좋아하는 사람들만 있어도 유의하면 안 된다"
    print("점검 통과")


if __name__ == "__main__":
    {"make": make, "report": report, "check": check}[sys.argv[1]](*sys.argv[2:])
