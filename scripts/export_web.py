"""판정 프로그램의 웹 버전(web/)이 쓰는 모델 파일 만들기.

    pip install torch open_clip_torch onnx onnxruntime onnxscript
    python scripts/export_web.py        # models/scorer.npz, models/side_function.json 필요

만드는 것 (web/model/):
  clip_graph.onnx + clip_weights.json + clip_weights_*.bin  CLIP ViT-B/16 이미지 인코더 (64개 묶음별 int8, 약 92MB)
  side_data.json  점수 헤드, 얼굴 고유 함수 f, 각도 함수 g, 개념 문장 임베딩, 표준 얼굴, 자가 점검용 정답

주의: side_data.json 은 SCUT-FBP5500·MEBeauty 로 학습한 회귀 계수다 (사진·평점 원본은 없음).
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "web" / "model"
BLOCK, CHUNK = 64, 24 * 1024 * 1024
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)[:, None, None]
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)[:, None, None]


def test_image() -> np.ndarray:
    """web/scorer-worker.js 의 testImage 와 같은 그림."""
    y, x = np.mgrid[0:224, 0:224]
    return np.stack([x, y, (x * y) >> 8], -1).astype(np.uint8)


def main():
    import onnx
    import onnxruntime as ort
    import open_clip
    import torch
    from onnx import numpy_helper as nh

    OUT.mkdir(parents=True, exist_ok=True)
    head = np.load(ROOT / "models" / "scorer.npz")
    fn = json.load(open(ROOT / "models" / "side_function.json"))
    canon = json.load(open(ROOT / "khuda_cv" / "assets" / "canonical_face.json"))
    arch, tag = str(head["arch"]), str(head["tag"])
    model, _, _ = open_clip.create_model_and_transforms(arch, pretrained=tag)
    model.eval()
    with torch.no_grad():
        T = model.encode_text(open_clip.get_tokenizer(arch)([c["prompt"] for c in fn["concepts"]])).float().numpy()
    T /= np.linalg.norm(T, axis=1, keepdims=True)

    with tempfile.TemporaryDirectory() as td:
        raw, basic, quant = (f"{td}/{n}.onnx" for n in ("raw", "basic", "quant"))
        torch.onnx.export(model.visual, torch.randn(2, 3, 224, 224), raw, input_names=["x"], output_names=["e"],
                          dynamic_axes={"x": {0: "n"}, "e": {0: "n"}}, opset_version=17, dynamo=False)
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        so.optimized_model_filepath = basic
        ort.InferenceSession(raw, so, providers=["CPUExecutionProvider"])

        g = onnx.load(basic)
        full = onnx.ModelProto()
        full.CopyFrom(g)
        buf, tensors, ext, dense, foff = bytearray(), [], [], [], 0
        for init in g.graph.initializer:
            a = nh.to_array(init)
            if a.dtype != np.float32 or a.size < 2048:
                ext.append(init)
                dense.append(init)
                continue
            rec = {"name": init.name, "off": len(buf), "foff": foff, "size": int(a.size)}
            if a.ndim == 1:
                rec["type"] = "f32"
                buf += a.astype("<f4").tobytes()
            else:
                rec["type"] = "i8"
                f = a.reshape(-1, BLOCK)
                s = np.maximum(np.abs(f).max(1, keepdims=True) / 127, 1e-12).astype("<f4")
                w = np.clip(np.rint(f / s), -127, 127).astype(np.int8)
                buf += s.tobytes() + w.tobytes()
                a = (w * s).astype(np.float32).reshape(a.shape)
            tensors.append(rec)
            t = onnx.TensorProto(name=init.name, data_type=onnx.TensorProto.FLOAT, dims=a.shape,
                                 data_location=onnx.TensorProto.EXTERNAL)
            for k, v in (("location", "weights.f32"), ("offset", foff), ("length", a.size * 4)):
                t.external_data.add(key=k, value=str(v))
            ext.append(t)
            dense.append(nh.from_array(a, init.name))
            foff += a.size * 4
        for m, inits in ((g, ext), (full, dense)):
            del m.graph.initializer[:]
            m.graph.initializer.extend(inits)
        (OUT / "clip_graph.onnx").write_bytes(g.SerializeToString())
        onnx.save(full, quant)
        sess = ort.InferenceSession(quant, providers=["CPUExecutionProvider"])
        x = (test_image().transpose(2, 0, 1)[None].astype(np.float32) / 255 - MEAN) / STD
        check = sess.run(None, {"x": x.astype(np.float32)})[0][0]
        check /= np.linalg.norm(check)

    for p in OUT.glob("clip_weights_*.bin"):
        p.unlink()
    parts = []
    for i in range(0, len(buf), CHUNK):
        parts.append(f"clip_weights_{i // CHUNK}.bin")
        (OUT / parts[-1]).write_bytes(buf[i:i + CHUNK])
    json.dump({"parts": parts, "bytes": len(buf), "float_bytes": foff, "tensors": tensors},
              open(OUT / "clip_weights.json", "w"))

    r = lambda a: [round(float(v), 7) for v in np.ravel(a)]  # noqa: E731
    json.dump({
        "scorer": f"{arch}/{tag}", "head": {"coef": r(head["coef"]), "intercept": float(head["intercept"])},
        "f": fn["f"], "g": fn["g"], "light_gamma": fn["light_gamma"],
        "concepts": [{k: c[k] for k in ("ko", "mean", "sd", "rho")} | {"text": r(T[i])} for i, c in enumerate(fn["concepts"])],
        "canonical": canon, "check": r(check),
    }, open(OUT / "side_data.json", "w"), ensure_ascii=False)
    print(f"저장 {OUT}  가중치 {len(buf) / 1e6:.0f}MB")


if __name__ == "__main__":
    main()
