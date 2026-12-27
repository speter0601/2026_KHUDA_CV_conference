"""설명력 올리기 2차: 특징 사다리별 새 인물 R²·순위상관 (모두 선형 = 해석 가능).

    python scripts/improve_explain.py --scut outputs/halfface_scut.csv --app outputs/halfface_appearance.csv \
        --emb outputs/halfface_embed.npz --out outputs/improve_explain.json

정답: D_face(중심선 0) 와 D_face_avg(중심선 −2, 0, +2 평균 = 증강으로 잡음 줄인 값)
사다리:
  A 자세 3
  B A + 모양 10 + 외형 10                      (지난번 함수)
  C B + 비선형 각도(yaw², yaw³, yaw·pitch) + 화면상 반쪽 폭·면적 4
  D C + 부위별 외형 25 (눈·코·입·볼 위·볼 아래 × L·a·b·명암·질감)
  E 개념 특징 K개만 (점수 모델 임베딩 차를 문장 개념 방향에 투영)
  F D + 개념
새 인물 검증: 10겹 (한 사람 = 1행), RidgeCV 로 규제 선택. 값: 교차검증 R², Spearman.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from khuda_cv.halfface import APPEARANCE, FEATURES  # noqa: E402

GEO = [f for f in FEATURES if f != "brightness"]

# (영어 프롬프트, 한국어 이름)
CONCEPTS = [
    ("a photo of a slim face", "갸름한 얼굴"), ("a photo of a round chubby face", "둥근 얼굴"),
    ("a photo of a wide face", "넓은 얼굴"), ("a photo of a sharp jawline", "날렵한 턱선"),
    ("a photo of a smiling face", "웃는 얼굴"), ("a photo of a big smile with teeth", "치아 보이는 큰 웃음"),
    ("a photo of a serious expression", "무표정"), ("a photo of a person with bright skin", "밝은 피부"),
    ("a photo of a person with smooth clear skin", "매끈한 피부"), ("a photo of skin with blemishes", "잡티 있는 피부"),
    ("a photo of rosy red cheeks", "붉은 볼"), ("a photo of a face in shadow", "그늘진 얼굴"),
    ("a photo of a face with soft even lighting", "고른 조명"), ("a photo of a face with dramatic contrast lighting", "강한 명암"),
    ("a photo of big eyes", "큰 눈"), ("a photo of small narrow eyes", "작은 눈"),
    ("a photo of double eyelids", "쌍꺼풀"), ("a photo of thick eyebrows", "진한 눈썹"),
    ("a photo of thin eyebrows", "옅은 눈썹"), ("a photo of a high nose bridge", "높은 콧대"),
    ("a photo of high cheekbones", "높은 광대"), ("a photo of full lips", "도톰한 입술"),
    ("a photo of a symmetric face", "대칭 얼굴"), ("a photo of a youthful face", "어려 보이는 얼굴"),
    ("a photo of a mature face", "성숙해 보이는 얼굴"), ("a photo of a face with makeup", "화장한 얼굴"),
    ("a photo of a feminine face", "여성스러운 얼굴"), ("a photo of a masculine face", "남성스러운 얼굴"),
    ("a sharp detailed photo", "선명한 사진"), ("a blurry photo", "흐린 사진"),
]


def main():
    import pandas as pd
    import torch
    from scipy.stats import spearmanr
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold

    ap = argparse.ArgumentParser()
    ap.add_argument("--scut", required=True)
    ap.add_argument("--app", required=True)
    ap.add_argument("--emb", required=True)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "improve_explain.json"))
    args = ap.parse_args()

    e = np.load(args.emb, allow_pickle=True)
    E = pd.DataFrame(e["feat"], columns=e["feat_names"])
    E["name"] = e["names"]
    df = pd.read_csv(args.scut).merge(pd.read_csv(args.app), on="name").merge(E, on="name")
    order = {n: i for i, n in enumerate(e["names"])}
    ii = df.name.map(order).values
    Dsh, dE = e["D_shift"][ii], e["dE"][ii]
    df["y0"], df["yavg"] = Dsh[:, 0], Dsh.mean(1)

    # 개념 방향
    import open_clip
    from khuda_cv.scorer import BeautyScorer
    sc = BeautyScorer()
    arch = sc.name.split("/")[0]
    tok = open_clip.get_tokenizer(arch)
    with torch.no_grad():
        T = sc.model.encode_text(tok([p for p, _ in CONCEPTS]).to(sc.device)).float().cpu().numpy()
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    CN = [f"c_{i}" for i in range(len(CONCEPTS))]
    C = dE @ T.T
    for i, c in enumerate(CN):
        df[c] = C[:, i]
    # 점수 방향과 각 개념 방향의 코사인 (모델이 그 개념을 얼마나 좋게 보나)
    w = sc.coef / np.linalg.norm(sc.coef)
    concept_align = {CONCEPTS[i][1]: float(T[i] @ w) for i in range(len(CONCEPTS))}

    df["yaw2"], df["yaw3"], df["yawpitch"] = df.yaw ** 2, df.yaw ** 3, df.yaw * df.pitch
    POSE = ["yaw", "pitch", "roll"]
    POSE_NL = ["yaw2", "yaw3", "yawpitch"]
    SCREEN = ["area2d_log", "eye2d_log", "cheek2d_log", "jaw2d_log"]
    REGAPP = [c for c in e["feat_names"] if c not in SCREEN and c != "eyes_brows_Lsd"]  # eye_contrast 와 같은 값
    df = df.dropna(subset=GEO + APPEARANCE + REGAPP + SCREEN).reset_index(drop=True)
    sets = {
        "A 자세만": POSE,
        "B 모양+외형 (지난번)": POSE + GEO + APPEARANCE,
        "C + 비선형 각도·화면상 반쪽 크기": POSE + POSE_NL + SCREEN + GEO + APPEARANCE,
        "D + 부위별 외형": POSE + POSE_NL + SCREEN + GEO + APPEARANCE + REGAPP,
        "E 개념만": CN,
        "F 전체 (D + 개념)": POSE + POSE_NL + SCREEN + GEO + APPEARANCE + REGAPP + CN,
    }
    kf = KFold(10, shuffle=True, random_state=0)

    def cv(cols, y):
        X = df[cols].values
        X = np.clip((X - X.mean(0)) / (X.std(0) + 1e-9), -4, 4)
        p = np.zeros(len(y))
        for tr, te in kf.split(X):
            m = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(X[tr], y[tr])
            p[te] = m.predict(X[te])
        return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()), float(spearmanr(p, y)[0])

    R = {"n": len(df), "ladder": {}}
    rs = [np.corrcoef(Dsh[:, i], Dsh[:, j])[0, 1] for i, j in [(0, 1), (0, 2), (1, 2)]]
    r1 = float(np.mean(rs))
    R["reliability"] = {"single": r1, "avg3_spearman_brown": float(3 * r1 / (1 + 2 * r1))}
    for t in ["y0", "yavg"]:
        y = df[t].values
        R["ladder"][t] = {nm: dict(zip(["r2", "spearman"], cv(cols, y))) for nm, cols in sets.items()}

    # 최종 해석용 계수 (yavg, F)
    import statsmodels.api as sm
    cols = sets["F 전체 (D + 개념)"]
    X = df[cols]
    X = ((X - X.mean()) / X.std()).clip(-4, 4)
    m = sm.OLS(df.yavg, sm.add_constant(X)).fit(cov_type="HC3")
    names = {c: CONCEPTS[int(c[2:])][1] for c in CN}
    R["coef_final"] = {names.get(c, c): [float(m.params[c]), float(m.bse[c]), float(m.pvalues[c])] for c in cols}
    R["concept_align"] = concept_align
    # 개념별 단독 순위상관 (다른 개념과 얽힘 없이 방향 읽기)
    R["concept_spearman"] = {CONCEPTS[int(c[2:])][1]: float(spearmanr(df[c], df.y0)[0]) for c in CN}
    # 묶음별 기여: F 에서 묶음 하나를 뺐을 때 교차검증 R² 감소
    groups = {"자세(각도)": POSE + POSE_NL, "화면상 반쪽 크기": SCREEN, "모양": GEO,
              "외형(반쪽 전체)": APPEARANCE, "부위별 외형": REGAPP, "개념": CN}
    full_r2 = R["ladder"]["y0"]["F 전체 (D + 개념)"]["r2"]
    R["group_drop_y0"] = {g: full_r2 - cv([c for c in sets["F 전체 (D + 개념)"] if c not in cols_], df.y0.values)[0]
                          for g, cols_ in groups.items()}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(R, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"n = {R['n']}, 신뢰도 1회 {r1:.2f} → 3회 평균 {R['reliability']['avg3_spearman_brown']:.2f}")
    for t, v in R["ladder"].items():
        print(t)
        for nm, s in v.items():
            print(f"   {nm:28s} R² {s['r2']:.3f}  ρ {s['spearman']:.3f}")
    print("묶음 빼면 R² 감소:", {g: round(v, 3) for g, v in R["group_drop_y0"].items()})
    print("개념 단독 ρ:", dict(sorted(((k, round(v, 2)) for k, v in R["concept_spearman"].items()), key=lambda kv: -abs(kv[1]))))


if __name__ == "__main__":
    main()
