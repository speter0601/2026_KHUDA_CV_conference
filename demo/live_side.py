"""실시간 왼얼사/오얼사 판정 데모 (웹캠).

1) 각도 측정: MediaPipe로 yaw/pitch/roll → 지금 왼얼/오얼 중 어느 쪽을 보이는지
2) 점수: 정렬 크롭 → 매력도 점수 모델(SCUT 평점 학습, 좌우 반전 평균) → 프레임 점수
3) 판정: 고개를 좌우로 천천히 돌리면, 같은 각도끼리 왼얼 평균 vs 오얼 평균 비교 → 왼얼사/오얼사

    python demo/live_side.py              # 기본 카메라
    python demo/live_side.py --camera 1   # 다른 카메라
    python demo/live_side.py --video clip.mp4

키: q/ESC 종료 · r 판정 초기화 · m 거울 보기 · 스페이스 현재 프레임+특징+점수 저장(outputs/captures)
점수 모델 파일이 없으면 각도 측정만 한다 (python scripts/train_scorer.py 로 생성).

화면은 셀카처럼 거울 반전해서 보여주지만, 판별은 반전 전 원본 프레임으로 한다.
(왼얼 = 본인 왼쪽 뺨이 카메라에 더 보이는 상태)
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from khuda_cv.crop import align_crop  # noqa: E402
from khuda_cv.face import FaceAnalyzer, left_probability, side_label  # noqa: E402
from khuda_cv.judge import SideJudge  # noqa: E402

FONT_CANDIDATES = [
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",          # macOS
    "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
    "C:/Windows/Fonts/malgun.ttf",                          # Windows
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",      # Linux
]
EN = {"정면": "FRONT", "왼얼": "LEFT", "오얼": "RIGHT", "살짝": "slight", "중간": "mid", "많이": "strong"}

COL_LEFT = (80, 170, 255)   # BGR 주황 계열
COL_RIGHT = (255, 160, 60)  # BGR 파랑 계열
COL_FRONT = (200, 200, 200)


class TextDrawer:
    """한글 출력용 (OpenCV 기본 글꼴은 한글 불가). 글꼴이 없으면 영어로 대체."""

    def __init__(self):
        self.font = None
        try:
            from PIL import ImageFont
            for p in FONT_CANDIDATES:
                if Path(p).exists():
                    self._IF = ImageFont
                    self.path = p
                    self.font = {}
                    break
        except ImportError:
            pass

    def _f(self, size):
        if size not in self.font:
            self.font[size] = self._IF.truetype(self.path, size)
        return self.font[size]

    def put(self, img, items):
        """items: [(text, (x,y), size, bgr)] — 한 번에 그려서 PIL 변환을 1회로."""
        if self.font is None:
            for text, (x, y), size, col in items:
                for k, v in EN.items():
                    text = text.replace(k, v)
                cv2.putText(img, text, (x, y + size), cv2.FONT_HERSHEY_SIMPLEX, size / 32, col, 2, cv2.LINE_AA)
            return img
        from PIL import Image, ImageDraw
        ys = [y for _, (_, y), _, _ in items]
        y0 = max(min(ys) - 4, 0)
        y1 = min(max(y + s for (_, (_, y), s, _) in items) + 10, img.shape[0])
        roi = Image.fromarray(cv2.cvtColor(img[y0:y1], cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(roi)
        for text, (x, y), size, col in items:
            d.text((x, y - y0), text, font=self._f(size), fill=(col[2], col[1], col[0]))
        img[y0:y1] = cv2.cvtColor(np.asarray(roi), cv2.COLOR_RGB2BGR)
        return img


class EMA:
    def __init__(self, a=0.35):
        self.a, self.v = a, None

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float64)
        self.v = x if self.v is None else self.a * x + (1 - self.a) * self.v
        return self.v

    def reset(self):
        self.v = None


def draw_gauge(img, p_left, x, y, w, h):
    """오얼(왼쪽 끝) ←→ 왼얼(오른쪽 끝) 막대. 거울 화면에서 고개를 본인 오른쪽으로 돌리면(왼얼) 오른쪽으로 감."""
    cv2.rectangle(img, (x, y), (x + w, y + h), (60, 60, 60), -1)
    mid = x + w // 2
    pos = int(x + p_left * w)
    col = COL_LEFT if p_left > 0.5 else COL_RIGHT
    cv2.rectangle(img, (min(mid, pos), y), (max(mid, pos), y + h), col, -1)
    cv2.line(img, (mid, y - 4), (mid, y + h + 4), (255, 255, 255), 1)
    cv2.circle(img, (pos, y + h // 2), h // 2 + 3, (255, 255, 255), -1)


def draw_curve(img, curve, x, y, w, h, lo=1.5, hi=4.5):
    """yaw 구간별 평균 점수 막대 (왼쪽=오얼, 오른쪽=왼얼, 거울 화면 기준과 같은 방향)."""
    cv2.rectangle(img, (x, y), (x + w, y + h), (30, 30, 30), -1)
    cv2.line(img, (x + w // 2, y), (x + w // 2, y + h), (120, 120, 120), 1)
    bw = max(w // 16, 4)
    for yaw, sc in curve.items():
        cx = int(x + w / 2 + yaw / 40.0 * (w / 2))
        bh = int(np.clip((sc - lo) / (hi - lo), 0, 1) * (h - 4))
        col = COL_LEFT if yaw > 0 else COL_RIGHT
        cv2.rectangle(img, (cx - bw // 2 + 1, y + h - bh), (cx + bw // 2 - 1, y + h), col, -1)


def open_camera(index: int, width: int, strict: bool = False):
    """지정 번호 → 0~3번 순서로, macOS 백엔드 → 기본 백엔드로 시도. 실제 프레임이 나와야 성공.

    macOS는 첫 실행 때 권한 팝업이 뜨는 동안 프레임이 비어 있을 수 있어서 몇 번 기다렸다 읽는다.
    아이폰 연속성 카메라가 0번을 차지하는 경우도 있어서 여러 번호를 시도한다.
    """
    backends = [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY] if sys.platform == "darwin" else [cv2.CAP_ANY]
    indices = [index] if strict else [index] + [i for i in range(4) if i != index]
    for idx in indices:
        for be in backends:
            cap = cv2.VideoCapture(idx, be)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            bright = 0.0
            for _ in range(40):  # 최대 약 4초 대기 (카메라 켜지는 시간)
                ok, frame = cap.read()
                if ok and frame is not None and frame.size:
                    bright = float(frame[::8, ::8].mean())
                    if bright > 8:  # 거의 검은 화면이면 실패로 봄
                        print(f"[camera] {idx}번 카메라 사용 ({frame.shape[1]}x{frame.shape[0]}, 밝기 {bright:.0f})")
                        return cap
                time.sleep(0.1)
            print(f"[camera] {idx}번: 화면이 검음(밝기 {bright:.1f}) → 다음 카메라 시도")
            cap.release()
    return None


CAMERA_CHOICE = Path(__file__).resolve().parent.parent / "outputs" / "camera_choice.txt"


def _camera_names() -> list[str]:
    """macOS 카메라 이름 (AVFoundation 순서). ffmpeg 가 있으면 그 목록, 없으면 빈 목록."""
    import shutil
    import subprocess
    if sys.platform != "darwin" or not shutil.which("ffmpeg"):
        return []
    try:
        out = subprocess.run(["ffmpeg", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
                             capture_output=True, text=True, timeout=5).stderr
    except Exception:
        return []
    names, video = [], False
    for line in out.splitlines():
        if "video devices" in line:
            video = True
        elif "audio devices" in line:
            break
        elif video and "] [" in line:
            names.append(line.split("] ", 2)[-1].strip())
    return names


def choose_camera(width: int, pick: bool = False):
    """노트북 내장 카메라를 기본으로. 아이폰(연속성 카메라)이 0번을 차지해도 내장 카메라를 고름.

    1) --camera 로 번호를 주면 그 번호  2) 전에 고른 번호(outputs/camera_choice.txt)
    3) 이름으로 판단 (ffmpeg 있을 때: 'FaceTime'·'Built-in'·'MacBook' = 내장, 'iPhone' 제외)
    4) 그래도 모르면 켜지는 카메라들을 한 화면에 보여 주고 숫자 키로 고르게 함 → 저장
    """
    names = _camera_names()
    if names:
        print("[camera] 목록:", ", ".join(f"{i}: {n}" for i, n in enumerate(names)))
    if not pick and CAMERA_CHOICE.exists():
        idx = int(CAMERA_CHOICE.read_text().strip())
        print(f"[camera] 저장된 선택 {idx}번 사용 (바꾸려면 --pick-camera)")
        return idx
    if not pick and names:
        builtin = [i for i, n in enumerate(names) if any(k in n.lower() for k in ("facetime", "built-in", "macbook"))
                   and "iphone" not in n.lower()]
        if builtin:
            print(f"[camera] 내장 카메라 자동 선택: {builtin[0]}번 ({names[builtin[0]]})")
            return builtin[0]
    # 화면으로 고르기
    be = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    found = []
    for idx in range(5):
        cap = cv2.VideoCapture(idx, be)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        frame = None
        for _ in range(30):
            ok, f = cap.read()
            if ok and f is not None and f[::8, ::8].mean() > 8:
                frame = f
                break
            time.sleep(0.1)
        cap.release()
        if frame is not None:
            found.append((idx, frame))
    if not found:
        return 0
    if len(found) == 1:
        return found[0][0]
    tiles = []
    for k, (idx, f) in enumerate(found):
        t = cv2.resize(f, (480, int(480 * f.shape[0] / f.shape[1])))
        t = cv2.resize(t, (480, 360))
        label = f"{k + 1}: camera {idx}" + (f" {names[idx]}" if idx < len(names) else "")
        cv2.putText(t, label, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
        tiles.append(t)
    grid = np.hstack(tiles)
    win = "Choose camera: press 1-%d" % len(found)
    cv2.imshow(win, grid)
    print(f"[camera] 창에서 노트북 카메라 화면의 숫자 키(1~{len(found)})를 누르세요")
    choice = found[0][0]
    while True:
        key = cv2.waitKey(0) & 0xFF
        if ord("1") <= key < ord("1") + len(found):
            choice = found[key - ord("1")][0]
            break
        if key in (27, ord("q")):
            break
    cv2.destroyWindow(win)
    CAMERA_CHOICE.parent.mkdir(parents=True, exist_ok=True)
    CAMERA_CHOICE.write_text(str(choice))
    print(f"[camera] {choice}번 저장 (다음부터 자동 사용)")
    return choice


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=None, help="카메라 번호 (생략하면 노트북 내장 카메라 자동/선택)")
    ap.add_argument("--pick-camera", action="store_true", help="카메라 다시 고르기")
    ap.add_argument("--video", type=str, help="웹캠 대신 영상 파일")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--no-mesh", action="store_true", help="랜드마크 점 숨기기")
    ap.add_argument("--no-score", action="store_true", help="점수 모델 끄기 (각도만)")
    ap.add_argument("--score-every", type=int, default=2, help="N프레임마다 점수 계산")
    ap.add_argument("--head", type=str, default=None, help="점수 헤드 파일 (기본 models/scorer.npz)")
    args = ap.parse_args()

    scorer = None
    if not args.no_score:
        try:
            from khuda_cv.scorer import BeautyScorer
            print("[score] 점수 모델 로딩 (첫 실행은 CLIP 다운로드로 1~2분)")
            scorer = BeautyScorer(args.head) if args.head else BeautyScorer()
            print(f"[score] 준비됨 ({scorer.name}, {scorer.device})")
        except Exception as e:  # noqa: BLE001
            print(f"[score] 점수 모델 없이 실행: {e}")

    cap = cv2.VideoCapture(args.video) if args.video else open_camera(args.camera if args.camera is not None else choose_camera(args.width, args.pick_camera), args.width, strict=True)
    if cap is None or not cap.isOpened():
        sys.exit("카메라를 열 수 없음.\n"
                 " 1) macOS: 시스템 설정 > 개인정보 보호 및 보안 > 카메라 에서 VS Code(또는 터미널) 켜기\n"
                 "    → VS Code를 완전히 종료(⌘Q) 후 다시 실행\n"
                 " 2) 다른 앱(Zoom, FaceTime, 브라우저)이 카메라를 쓰고 있으면 끄기\n"
                 " 3) 그래도 안 되면 macOS 기본 '터미널' 앱에서 같은 명령으로 실행")

    cap_dir = ROOT / "outputs" / "captures"
    td = TextDrawer()
    smooth = EMA()
    score_ema = EMA(0.3)
    judge = SideJudge()
    cur_score = None
    n_frame = 0
    mirror_view = True
    t0 = time.monotonic()
    last_ts = -1
    fps, t_prev = 0.0, time.monotonic()
    win = "KHUDA - left/right face (q: quit)"

    with FaceAnalyzer(video=True) as fa:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts = int((time.monotonic() - t0) * 1000)
            ts = max(ts, last_ts + 1)  # VIDEO 모드는 타임스탬프가 단조 증가해야 함
            last_ts = ts

            r = fa.analyze(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), ts)
            h, w = frame.shape[:2]
            view = cv2.flip(frame, 1) if mirror_view else frame.copy()

            texts = []
            n_frame += 1
            if r is None:
                smooth.reset()
                score_ema.reset()
                cur_score = None
                texts.append(("얼굴을 찾는 중…", (20, 20), 34, (255, 255, 255)))
            else:
                yaw, pitch, roll = smooth([r.yaw, r.pitch, r.roll])
                side, label = side_label(yaw)
                p_left = left_probability(yaw)
                col = {"left": COL_LEFT, "right": COL_RIGHT}.get(side, COL_FRONT)

                if not args.no_mesh:
                    pts = r.landmarks_px[:, :2].copy()
                    if mirror_view:
                        pts[:, 0] = w - 1 - pts[:, 0]
                    for px, py in pts.astype(int):
                        cv2.circle(view, (px, py), 1, col, -1, cv2.LINE_AA)

                if scorer is not None and n_frame % args.score_every == 0:
                    crop = align_crop(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), r.landmarks_px)
                    raw = float(scorer.score(crop)[0])
                    cur_score = float(score_ema(raw))
                    judge.add(r.yaw, r.pitch, raw)

                panel_h = 200
                overlay = view.copy()
                cv2.rectangle(overlay, (0, 0), (w, panel_h), (20, 20, 20), -1)
                view = cv2.addWeighted(overlay, 0.6, view, 0.4, 0)

                sc_txt = f"   현재 점수 {cur_score:.2f}" if cur_score is not None else ""
                texts += [
                    (label, (20, 14), 56, col),
                    (f"yaw {yaw:+5.1f}°  pitch {pitch:+5.1f}°  roll {roll:+5.1f}°{sc_txt}", (20, 84), 24, (235, 235, 235)),
                ]
                if scorer is not None:
                    res = judge.result()
                    if res["ready"]:
                        vcol = {"왼얼사": COL_LEFT, "오얼사": COL_RIGHT}.get(res["verdict"], (255, 255, 255))
                        verdict = (f"판정: {res['verdict']}  ({res['diff']:+.2f}점, 신뢰도 {res['confidence']})   "
                                   f"왼얼 {res['mean_left']:.2f} · 오얼 {res['mean_right']:.2f}")
                    else:
                        vcol = (255, 255, 255)
                        verdict = res.get("hint") or (
                            f"고개를 좌우로 천천히 돌려 주세요 (7~35°)   왼얼 {res['n_left']}/{judge.min_frames} · "
                            f"오얼 {res['n_right']}/{judge.min_frames}")
                    texts.append((verdict, (20, 116), 26, vcol))
                f = r.features
                if abs(yaw) < 20:
                    asym = (f"비대칭 지수 {f['asym_index']:.3f}   눈 크기 L/R {f['eye_open_ratio_LR']:.2f}   "
                            f"입꼬리 L-R {f['mouth_tilt_LR']:+.3f}")
                else:
                    asym = "비대칭 지수: 정면(|yaw|<20°)에서만 계산"
                texts.append((asym, (20, 156), 20, (180, 180, 180)))
                gx = max(w - 360, 300)
                draw_gauge(view, p_left, gx, 40, 320, 18)
                texts += [("오얼", (gx - 4, 66), 20, COL_RIGHT), ("각도", (gx + 144, 66), 20, (200, 200, 200)),
                          ("왼얼", (gx + 292, 66), 20, COL_LEFT)]
            if scorer is not None and judge.curve():
                cw, ch = 300, 110
                draw_curve(view, judge.curve(), w - cw - 20, h - ch - 50, cw, ch)
                texts.append(("각도별 평균 점수 (왼쪽 오얼 | 오른쪽 왼얼)", (w - cw - 20, h - ch - 78), 18, (220, 220, 220)))

            now = time.monotonic()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
            t_prev = now
            texts.append((f"{fps:4.1f} fps  ·  r 초기화  ·  m 거울  ·  space 저장  ·  q 종료", (20, h - 34), 18, (200, 200, 200)))
            view = td.put(view, texts)
            cv2.imshow(win, view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                judge.reset()
                print("판정 초기화")
            if key == ord("m"):
                mirror_view = not mirror_view
            if key == ord(" ") and r is not None:
                cap_dir.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                cv2.imwrite(str(cap_dir / f"{stamp}.jpg"), frame)  # 원본(반전 안 함)
                csv_path = cap_dir / "captures.csv"
                row = {"file": f"{stamp}.jpg", **r.features, "side": r.side, "score": cur_score}
                new = not csv_path.exists()
                with open(csv_path, "a", newline="") as fp:
                    wr = csv.DictWriter(fp, fieldnames=list(row))
                    if new:
                        wr.writeheader()
                    wr.writerow(row)
                print(f"저장: {stamp}.jpg  ({r.label}, yaw {r.yaw:+.1f}°)")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
