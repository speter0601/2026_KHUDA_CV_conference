"""연구 결과(2단계 함수 + 개념 통계)를 판정 프로그램이 쓰는 파일 하나로 내보내기.

    python scripts/export_side_function.py --two-stage outputs/two_stage.json \
        --improve outputs/improve_explain.json --emb outputs/halfface_embed.npz --out models/side_function.json

담는 것: 얼굴 고유 함수 f(계수·특징 평균·표준편차), 각도 함수 g, 조명 보정 계수 γ,
개념 30개(문장·한국어 이름·SCUT 평균·표준편차·단독 순위상관). SCUT 파생 값이라 models/ (git 제외) 에 둠.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main():
    import torch
    import open_clip

    from khuda_cv.scorer import BeautyScorer
    from scripts.improve_explain import CONCEPTS

    ap = argparse.ArgumentParser()
    ap.add_argument("--two-stage", required=True)
    ap.add_argument("--improve", required=True)
    ap.add_argument("--emb", required=True)
    ap.add_argument("--out", default=str(ROOT / "models" / "side_function.json"))
    args = ap.parse_args()

    T2 = json.load(open(args.two_stage, encoding="utf-8"))
    IM = json.load(open(args.improve, encoding="utf-8"))
    s1 = T2["stage1"]
    sc = BeautyScorer()
    tok = open_clip.get_tokenizer(sc.name.split("/")[0])
    with torch.no_grad():
        T = sc.model.encode_text(tok([p for p, _ in CONCEPTS]).to(sc.device)).float().cpu().numpy()
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    dE = np.load(args.emb)["dE"]
    C = dE @ T.T
    out = {
        "scorer": sc.name,
        "f": {"coef": {k: v[0] for k, v in s1["f"].items()}, "p": {k: v[2] for k, v in s1["f"].items()},
              "mean": s1["feature_mean"], "sd": s1["feature_sd"]},
        "g": {k: v[0] for k, v in s1["g"].items()},
        "light_gamma": T2["stage2"]["mixed"]["f + 조명"]["params"]["light_LR"][0],
        "D_face_sd_scut": 0.191,
        "concepts": [{"prompt": p, "ko": ko, "mean": float(C[:, i].mean()), "sd": float(C[:, i].std()),
                      "rho": IM["concept_spearman"][ko]} for i, (p, ko) in enumerate(CONCEPTS)],
        "validation": {"heldout_spearman_stage1": s1["heldout"]["spearman_full"],
                       "heldout_r2_concepts": IM["ladder"]["y0"]["F 전체 (D + 개념)"]["r2"]},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"저장 {args.out}")


if __name__ == "__main__":
    main()
