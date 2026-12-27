"""셀카 한 장의 조명 진단 → 라이트룸 프리셋(.xmp) 저장.

    python demo/fix_light.py 셀카.jpg                  # outputs/light/ 에 결과 저장
    python demo/fix_light.py 셀카.jpg --strength 0.5   # 절반만 보정 (더 자연스럽게)
    python demo/fix_light.py 셀카.jpg --mirrored       # 좌우 반전 저장된 셀카

결과: <이름>_upright.jpg(라이트룸에 넣을 사진), <이름>_mask.xmp(이 사진 전용, 유료 마스킹),
      <이름>_basic.xmp(무료 기능만), <이름>_preview.jpg(왼쪽 원본, 오른쪽 근사 미리보기)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main():
    from khuda_cv.face import FaceAnalyzer
    from khuda_cv.lighting import apply_correction, diagnose, make_preset

    ap = argparse.ArgumentParser()
    ap.add_argument("photo", type=Path)
    ap.add_argument("--strength", type=float, default=1.0, help="좌우 차이를 메우는 정도 0~1")
    ap.add_argument("--mirrored", action="store_true", help="좌우 반전 저장된 셀카 (안내 문구의 왼쪽/오른쪽만 바뀜)")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/light")
    args = ap.parse_args()

    # imdecode: 한글 경로 대응. EXIF 회전은 여기서 적용돼 똑바로 선 사진이 된다.
    bgr = cv2.imdecode(np.fromfile(args.photo, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        sys.exit(f"사진을 못 읽음: {args.photo} (HEIC 는 JPG 로 바꿔서 넣기)")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    with FaceAnalyzer() as fa:
        r = fa.analyze(rgb)
    if r is None:
        sys.exit("얼굴을 못 찾음")
    rep = diagnose(rgb, r.landmarks_px, r.yaw, args.strength)

    advice, problems = rep.advice, rep.problems
    if args.mirrored:
        fix = lambda s: s.replace("왼쪽", "\0").replace("오른쪽", "왼쪽").replace("\0", "오른쪽")
        advice, problems = fix(advice), [fix(p) for p in problems]
    print("진단:", " · ".join(problems) or "문제 없음")
    print("안내:", advice)
    print(f"보정값: 전체 노출 {rep.exposure:+.2f}EV, 어두운 쪽 노출 {rep.local_exposure:+.2f}EV")

    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / args.photo.stem

    def save(suffix, img):
        cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(f"{stem}{suffix}")

    save("_upright.jpg", rgb)
    save("_preview.jpg", np.hstack([rgb, apply_correction(rgb, rep)]))
    Path(f"{stem}_mask.xmp").write_text(make_preset(rep, f"KHUDA {args.photo.stem}"), encoding="utf-8")
    Path(f"{stem}_basic.xmp").write_text(make_preset(rep, f"KHUDA {args.photo.stem} 기본", with_mask=False), encoding="utf-8")
    print(f"저장: {stem}_*.jpg / .xmp")


if __name__ == "__main__":
    main()
