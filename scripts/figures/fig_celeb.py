"""연예인 외부 검증 그래프: 실제로 찍힌 쪽 vs 모델 점수. validate_celeb_compare.py 의 summary.json·people.csv 사용."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

res, font, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
KO = {"Seth_Meyers": "세스 마이어스", "Mariah_Carey": "머라이어 캐리", "Oh_Yoon-ah": "오윤아",
      "Ariana_Grande": "아리아나 그란데", "Barbra_Streisand": "바브라 스트라이샌드", "Lee_Min-jung": "이민정"}
fm.fontManager.addfont(font)
plt.rcParams.update({"font.family": fm.FontProperties(fname=font).get_name(), "axes.unicode_minus": False})
INK, SUB, L, R = "#1f1f1d", "#6b6a65", "#d95f1e", "#2a6fc9"
S = json.loads((res / "summary.json").read_text(encoding="utf-8"))
c = S["controls"]
P = sorted([p for p in S["known"] if "model_match" in p], key=lambda p: (p["known"], p["shown_left"] * (1 if p["known"] == "right" else -1)))
P = P[::-1]
fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.4), sharey=True)
fig.subplots_adjust(left=.17, right=.975, top=.74, bottom=.16, wspace=.08)
lo, hi = c["shown_left_range"]
sets = [(ax[0], [100 * p["shown_left"] for p in P], [0] * len(P), (100 * lo, 100 * hi), 50),
        (ax[1], [p["diff"] for p in P], [1.96 * p["se_photo"] for p in P],
         (c["diff_mean"] - c["diff_sd"], c["diff_mean"] + c["diff_sd"]), 0)]
for a, x, e, band, mid in sets:
    a.axvspan(*band, color="#ecebe6", lw=0, zorder=0)
    a.axvline(mid, color="#a9a8a2", lw=1, zorder=1)
    for i, (p, v, s) in enumerate(zip(P, x, e)):
        col = L if p["known"] == "left" else R
        if s:
            a.plot([v - s, v + s], [i, i], color=col, lw=2, zorder=2)
        a.plot(v, i, "o", ms=11, color=col, mec="white", mew=2, zorder=3)
        t = f"왼쪽 {v:.0f}%" if mid else f"{v:+.2f}"
        a.annotate(t, (v, i), (0, 11), textcoords="offset points", ha="center", color=INK, fontsize=10.5)
    a.set_ylim(-.6, len(P) - .3)
    for s in ("top", "right", "left"):
        a.spines[s].set_visible(False)
    a.spines["bottom"].set_color("#c9c8c2")
    a.tick_params(colors=SUB, length=0)
ax[0].set_yticks(range(len(P)), [f"{KO[p['name']]}\n({'왼얼' if p['known'] == 'left' else '오얼'}로 알려짐)" for p in P], color=INK, fontsize=11)
ax[0].set_xlim(0, 100)
ax[0].set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
ax[1].set_xlim(-.55, .55)
ax[0].set_xlabel("고개를 돌린 사진 중 왼얼이 찍힌 비율  (회색: 무작위 60명 최소~최대)", color=SUB)
ax[1].set_xlabel("왼얼 점수 − 오얼 점수, 선은 95% 구간  (회색: 무작위 60명 평균 ± 1SD)", color=SUB)
h, n = S["shown_match"]["hit"], S["shown_match"]["n"]
ax[0].set_title(f"사진에 찍힌 쪽: 알려진 쪽과 {n}명 중 {h}명 일치", loc="left", color=INK, fontsize=13, pad=14)
ax[1].set_title(f"모델이 고른 쪽: {S['model_match']['n']}명 중 {S['model_match']['hit']}명 일치, 우연 수준", loc="left", color=INK, fontsize=13, pad=14)
fig.text(.012, .925, "알려진 쪽으로 더 많이 찍히지만, 그쪽 점수가 더 높다고는 할 수 없다", fontsize=17, color=INK)
for x, col, t in ((.013, L, "왼얼로 알려진 사람"), (.15, R, "오얼로 알려진 사람")):
    fig.text(x, .865, "●", color=col, fontsize=12)
    fig.text(x + .017, .866, t, color=SUB, fontsize=11)
fig.savefig(out, dpi=170, facecolor="white")
