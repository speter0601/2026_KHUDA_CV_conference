"""아이폰 앱(ios/)에 넣을 파일 만들기.

    python scripts/export_ios.py              # 점수 인코더(Core ML) + 판정 파라미터
    python scripts/export_ios.py --fixtures   # Swift 시험용 정답(파이썬 계산 결과)도 다시 만들기

결과 (ios/SelfieSide/Resources/, 데이터셋 파생값이라 git 제외):
  ScorerEncoder.mlpackage  정렬 크롭 224x224 RGB → L2 정규화 CLIP 임베딩 512 (정규화 포함, float16)
  coach_params.json        점수 회귀, 얼굴 함수 f, 개념 30개의 문장 임베딩
  face_landmarker.task     연구와 같은 MediaPipe 모델
시험용 정답은 공개 사진(NASA 우주비행사, scikit-image 내장)과 가짜 계수로 만들어 git 에 올려도 된다.
"""
from __future__ import annotations

import argparse
import base64
import json
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from khuda_cv.crop import align_crop  # noqa: E402
from khuda_cv.face import FaceAnalyzer, asymmetry_features, euler_from_matrix, imwrite  # noqa: E402
from khuda_cv.halfface import (FEATURE_KO, _half_brightness, appearance_features, composites,  # noqa: E402
                               mask_outside_face, side_features)
from khuda_cv.scorer import BeautyScorer, embed  # noqa: E402

RES = ROOT / "ios" / "SelfieSide" / "Resources"
FIX = ROOT / "ios" / "SideCore" / "Tests" / "SideCoreTests" / "Fixtures"


def export_encoder(sc: BeautyScorer):
    import coremltools as ct
    import torch

    class Encoder(torch.nn.Module):
        def __init__(self, visual, mean, std):
            super().__init__()
            self.visual = visual
            self.register_buffer("mean", mean)
            self.register_buffer("std", std)

        def forward(self, x):  # x: 0~1 RGB
            e = self.visual((x - self.mean) / self.std)
            return e / e.norm(dim=-1, keepdim=True)

    enc = Encoder(sc.model.visual, sc.mean, sc.std).cpu().eval()
    x = torch.rand(1, 3, 224, 224)
    with torch.no_grad():
        traced = torch.jit.trace(enc, x)
        print("trace 차이", float((traced(x) - enc(x)).abs().max()))
    m = ct.convert(traced, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS17,
                   compute_precision=ct.precision.FLOAT16,
                   inputs=[ct.ImageType(name="image", shape=(1, 3, 224, 224), scale=1 / 255.0,
                                        color_layout=ct.colorlayout.RGB)],
                   outputs=[ct.TensorType(name="embedding", dtype=np.float32)])
    m.short_description = f"{sc.name} 이미지 인코더 (정규화 포함, L2 정규화 임베딩)"
    out = RES / "ScorerEncoder.mlpackage"
    if out.exists():
        shutil.rmtree(out)
    m.save(str(out))


def export_params(sc: BeautyScorer):
    import open_clip
    import torch

    fn = json.load(open(ROOT / "models" / "side_function.json"))
    tok = open_clip.get_tokenizer(sc.name.split("/")[0])
    with torch.no_grad():
        T = sc.model.encode_text(tok([c["prompt"] for c in fn["concepts"]]).to(sc.device)).float().cpu().numpy()
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    json.dump(coach_params(sc.coef, sc.intercept, fn, T), open(RES / "coach_params.json", "w"), ensure_ascii=False)


def coach_params(coef, intercept, fn, T) -> dict:
    return {
        "coef": np.asarray(coef).tolist(), "intercept": float(intercept),
        "features": [{"key": k, "ko": FEATURE_KO.get(k, k), "coef": float(b), "p": float(fn["f"]["p"][k]),
                      "mean": float(fn["f"]["mean"][k]), "sd": float(fn["f"]["sd"][k])}
                     for k, b in fn["f"]["coef"].items()],
        "concepts": [{"ko": c["ko"], "mean": float(c["mean"]), "sd": float(c["sd"]), "rho": float(c["rho"]),
                      "text": t.tolist()} for c, t in zip(fn["concepts"], T)],
    }


def b64(a) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def image_fixture(sc: BeautyScorer):
    from skimage.data import astronaut

    rgb = astronaut()[:300, 60:380]
    with FaceAnalyzer() as fa:
        r = fa.analyze(rgb)
        crop = align_crop(rgb, r.landmarks_px)
        rc = fa.analyze(crop)
    lm = rc.landmarks_px
    ll, rr = composites(crop, lm)
    feats = side_features(lm, crop)
    feats.update(appearance_features(crop, lm))
    json.dump({
        "width": rgb.shape[1], "height": rgb.shape[0], "rgb": b64(rgb),
        "landmarks": r.landmarks_px.astype(float).round(4).tolist(), "yaw": r.yaw, "pitch": r.pitch, "roll": r.roll,
        "crop": b64(crop), "cropLandmarks": lm.astype(float).round(4).tolist(),
        "LL": b64(ll), "RR": b64(rr), "maskedLL": b64(mask_outside_face(ll, lm)),
        "light": _half_brightness(crop, lm), "features": feats, "asym": asymmetry_features(lm),
        "embedding": embed(sc.model, sc.mean, sc.std, sc.device, crop[None])[0].astype(float).tolist(),
    }, open(FIX / "image.json", "w"))
    print("사진 정답: yaw", round(r.yaw, 1), "특징", len(feats))


def light_fixture():
    """옆빛을 준 크롭의 조명 진단·보정·라이트룸 프리셋 (khuda_cv/lighting.py)."""
    from khuda_cv.lighting import apply_correction, diagnose, make_preset, to_linear, to_srgb

    f = json.load(open(FIX / "image.json"))
    crop = np.frombuffer(base64.b64decode(f["crop"]), np.uint8).reshape(224, 224, 3)
    lm = np.array(f["cropLandmarks"])
    cases = []
    # (화면 왼쪽 끝 EV, 오른쪽 끝 EV, yaw, 강도)
    for left, right, yaw, strength in [(-1.5, 0.5, 0, 1), (0.3, -2.2, 0, 0.5), (-0.6, 0.6, 20, 1), (-1.2, -1.2, 0, 1), (3, -3, 0, 1)]:
        lit = to_srgb(to_linear(crop) * 2.0 ** np.linspace(left, right, 224)[None, :, None])
        r = diagnose(lit, lm, yaw=yaw, strength=strength)
        cases.append({
            "rgb": b64(lit), "yaw": yaw, "strength": strength, "corrected": b64(apply_correction(lit, r)),
            "sideEV": r.side_ev, "excessEV": r.excess_ev, "zero": list(map(float, r.zero_xy)),
            "full": list(map(float, r.full_xy)), "backlightEV": r.backlight_ev, "clipped": r.clipped,
            "exposure": r.exposure, "localExposure": r.local_exposure, "reshoot": bool(r.reshoot),
            "preset": make_preset(r, name="시험 & 프리셋")})
    json.dump({"landmarks": f["cropLandmarks"], "cases": cases}, open(FIX / "light.json", "w"), ensure_ascii=False)
    print("조명 정답:", [(round(c["excessEV"], 2), round(c["localExposure"], 2), c["reshoot"]) for c in cases])


def coach_fixture():
    """가짜 계수와 가짜 측정값으로 파이썬 SideCoach 결론을 계산해 저장."""
    from khuda_cv.coach import SideCoach
    from khuda_cv.judge import SideJudge

    rng = np.random.default_rng(7)
    keys = ["eye_open", "mouth_corner", "L_mean", "redness"]
    fn = {"f": {"coef": dict(zip(keys, [0.02, -0.015, 0.03, 0.01])), "p": dict(zip(keys, [0.01, 0.02, 0.001, 0.3])),
                "mean": dict.fromkeys(keys, 0.01), "sd": dict.fromkeys(keys, 0.05)},
          "concepts": [{"ko": f"개념{i}", "mean": 0.0, "sd": 0.02, "rho": r} for i, r in enumerate([0.3, -0.2, 0.05])]}
    T = rng.normal(size=(3, 8))
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    face = rng.uniform(50, 150, (468, 2))
    cases = []
    # (왼얼 − 오얼 차이, 측정 횟수, 빛 좌우 지수, 셀카에서 왼얼 − 오얼 차이)
    for shift, n_sess, light, selfie in [(0.6, 1, 0, None), (-0.45, 2, 0, None), (0.22, 1, 0.3, None), (-0.12, 1, 0, None),
                                         (0.0, 1, -0.3, None), (0.15, 1, 0, 0.9), (-0.25, 2, 0, 0.12), (0.1, 1, 0, -0.9)]:
        c = object.__new__(SideCoach)
        c.fn, c.T, c.n_side, c.n_front, c.selfie = fn, T, 24, 8, None
        photos = []
        if selfie is not None:  # 사진 대신 정한 각도와 점수를 돌려주는 가짜 모델로 셀카 분석을 실행
            photos = [[float(s * rng.uniform(8, 30)), float(rng.normal(3 + s * selfie / 2, 0.15))]
                      for s, n in ((1, 5), (-1, 3)) for _ in range(n)] + [[2.0, 3.0]]
            yaws, scores = (iter([p[k] for p in photos]) for k in (0, 1))
            c.sc = SimpleNamespace(score=lambda im: [next(scores)])
            fa = SimpleNamespace(analyze=lambda im: SimpleNamespace(yaw=next(yaws), landmarks_px=face))
            with tempfile.TemporaryDirectory() as d:
                for k in range(len(photos)):
                    imwrite(Path(d) / f"{k:02}.png", np.zeros((200, 200, 3), np.uint8))
                c.analyze_selfies(d, fa)
        c.sessions, sess_in = [], []
        for _ in range(n_sess):
            front = [{"light": float(rng.normal(light, 0.05)), "dE": rng.normal(0, 0.03, 8),
                      "feats": {k: float(rng.normal(0, 0.05)) for k in keys}} for _ in range(8)]
            turn = [[float(s * rng.uniform(7, 34)), float(rng.uniform(-15, 15)), float(rng.normal(3 + s * shift / 2, 0.08))]
                    for s in (1, -1) for _ in range(26)]
            c.front, c.judge = front, SideJudge(min_frames=12, autocorr=3)
            for t in turn:
                c.judge.add(*t)
            c.phase = "done"
            c.sessions.append(c._session_evidence())
            sess_in.append({"front": [{**f, "dE": f["dE"].tolist()} for f in front], "turn": turn})
        r = c.finalize()
        cases.append({"sessions": sess_in, "selfies": photos, "expected": {
            "score": r["score"], "z": r["z"], "verdict": r["verdict"], "light": r["light_LR"],
            "reasons": r["reasons"], "bestAngle": r["best_angle"], "warning": "warning" in r,
            "habit": r.get("habit"), "habitAgree": r.get("habit_agree"),
            "evidence": {k: [e["value"], e["se"], e["z"]] for k, e in r["evidence"].items()}}})
    json.dump({"params": coach_params(np.zeros(8), 0.0, fn, T), "cases": cases},
              open(FIX / "coach.json", "w"), ensure_ascii=False)
    # 회전 행렬 → 각도
    mats = [np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(5)]
    mats = [m * np.sign(np.linalg.det(m)) for m in mats]
    json.dump([{"R": m.tolist(), "ypr": list(euler_from_matrix(m))} for m in mats], open(FIX / "euler.json", "w"))
    print("판정 정답:", [c["expected"]["verdict"] for c in cases])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures", action="store_true", help="Swift 시험용 정답도 만들기 (pip install scikit-image)")
    ap.add_argument("--skip-model", action="store_true")
    args = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    sc = BeautyScorer(device="cpu")
    export_params(sc)
    shutil.copy(ROOT / "models" / "face_landmarker.task", RES / "face_landmarker.task")
    if args.fixtures:
        FIX.mkdir(parents=True, exist_ok=True)
        coach_fixture()
        image_fixture(sc)
        light_fixture()
    if not args.skip_model:
        export_encoder(sc)


if __name__ == "__main__":
    main()
