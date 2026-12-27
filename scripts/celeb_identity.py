"""사람별로 ArcFace 임베딩을 뽑아 대표 얼굴과의 유사도 저장 (다른 사람 사진 거르기).

  python scripts/celeb_identity.py --photos 폴더 --model r50.onnx --out ident.csv
모델: https://huggingface.co/immich-app/buffalo_l 의 recognition/model.onnx (비상업 연구용). 파일명은 `이름__아무거나.jpg`.
"""

import argparse
import csv
import glob
import os
import sys

import cv2
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, os.environ.get("KHUDA_ROOT", str(Path(__file__).resolve().parent.parent)))
G = {}
REF = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], np.float32
)


def init(model):
    import onnxruntime as ort
    from khuda_cv.face import FaceAnalyzer

    o = ort.SessionOptions()
    o.intra_op_num_threads = 1
    G["s"] = ort.InferenceSession(model, o, providers=["CPUExecutionProvider"])
    G["f"] = FaceAnalyzer()


def one(f):
    im = cv2.imread(f)
    if im is None:
        return f, None
    h, w = im.shape[:2]
    p = int(0.25 * max(h, w))
    rgb = cv2.cvtColor(cv2.copyMakeBorder(im, p, p, p, p, cv2.BORDER_REPLICATE), cv2.COLOR_BGR2RGB)
    r = G["f"].analyze(rgb)
    if r is None:
        return f, None
    L = r.landmarks_px[:, :2]
    P = np.array([L[[33, 133]].mean(0), L[[263, 362]].mean(0), L[1], L[61], L[291]], np.float32)
    M, _ = cv2.estimateAffinePartial2D(P, REF, method=cv2.LMEDS)
    x = (cv2.warpAffine(rgb, M, (112, 112)).astype(np.float32) - 127.5) / 127.5
    e = G["s"].run(None, {G["s"].get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][0]
    return f, e / np.linalg.norm(e)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--photos", required=True)
    a.add_argument("--model", required=True)
    a.add_argument("--out", required=True)
    a = a.parse_args()
    fs = sorted(glob.glob(os.path.join(a.photos, "*__*.jpg")))
    by = {}
    with ProcessPoolExecutor(4, initializer=init, initargs=(a.model,)) as ex:
        for f, e in ex.map(one, fs, chunksize=16):
            if e is not None:
                by.setdefault(os.path.basename(f).split("__")[0], []).append((os.path.basename(f), e))
    w = csv.writer(open(a.out, "w", newline="", encoding="utf-8"))
    w.writerow(["file", "name", "sim", "dup"])
    for n, v in by.items():
        E = np.stack([e for _, e in v])
        S = E @ E.T
        c = E[np.argmax(np.median(S, 1))]
        for _ in range(5):
            k = E @ c > 0.3
            c = E[k].mean(0)
            c /= np.linalg.norm(c)
        s = E @ c
        for i, (f, _) in enumerate(v):
            w.writerow([f, n, round(float(s[i]), 3), int((S[i, :i] > 0.97).any())])
