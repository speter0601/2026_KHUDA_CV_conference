"""왼얼사/오얼사 판정 프로그램 (웹캠). VS Code 에서 실행:

    python demo/side_coach.py                       # 웹캠 (노트북 내장 카메라 자동, 모르면 화면에서 고르기)
    python demo/side_coach.py --pick-camera         # 카메라 다시 고르기
    python demo/side_coach.py --camera 1            # 번호 직접 지정
    python demo/side_coach.py --selfies ~/Pictures/잘나온셀카   # 본인이 고른 셀카도 함께 분석
    python demo/side_coach.py --video test.mp4 --headless       # 영상으로 시험

단계: (셀카 폴더 분석) → 1 정면 스캔 → 2 왼뺨 보이게 돌리기 → 3 오른뺨 보이게 돌리기 → 결과
결과: "당신은 왼얼사입니다" + 점수(−100 오얼 ~ 0 ~ +100 왼얼) + 좌우 차이 크기 + 확실한 정도 + 추천 각도.
키: q 끝내기, r 처음부터, a 조명·장소 바꿔 한 번 더 측정(결과 합산), s 보고서 저장(outputs/reports/), m 거울 화면.
한 번 측정은 그때 조명에 흔들리므로(연구 V5), 확실한 판정은 조명을 바꿔 2~3번 측정해 합산하는 것을 권장.
필요한 파일: models/face_landmarker.task(자동 받기), models/scorer.npz, models/side_function.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "demo"))

from khuda_cv.coach import SideCoach  # noqa: E402
from khuda_cv.face import FaceAnalyzer, imwrite  # noqa: E402
from khuda_cv.scorer import BeautyScorer  # noqa: E402
from live_side import COL_LEFT, COL_RIGHT, TextDrawer, Window, choose_camera, draw_curve, open_camera  # noqa: E402

PANEL_W = 480
VIEW_W = 960  # 카메라 화면을 줄여 결과 패널 글씨가 작아지지 않게
WHITE, GRAY, DARK = (255, 255, 255), (170, 170, 170), (25, 25, 25)


def draw_progress(img, p, x, y, w, h, col=(120, 200, 120)):
    cv2.rectangle(img, (x, y), (x + w, y + h), (60, 60, 60), -1)
    cv2.rectangle(img, (x, y), (x + int(w * np.clip(p, 0, 1)), y + h), col, -1)


def draw_index_bar(img, score, x, y, w, h):
    """-100(오얼) ~ 0 ~ +100(왼얼) 막대. 눈금 = 조금 기움(38)·약한(68)·확정(90) 경계."""
    cv2.rectangle(img, (x, y), (x + w, y + h), (60, 60, 60), -1)
    for t in (-90, -68, -38, 38, 68, 90):
        tx = x + int(w * (t + 100) / 200)
        cv2.line(img, (tx, y), (tx, y + h), (100, 100, 100), 1)
    mid = x + w // 2
    cv2.line(img, (mid, y - 3), (mid, y + h + 3), WHITE, 1)
    pos = x + int(w * (np.clip(score, -100, 100) + 100) / 200)
    col = COL_LEFT if score >= 0 else COL_RIGHT
    cv2.rectangle(img, (min(mid, pos), y), (max(mid, pos), y + h), col, -1)
    cv2.circle(img, (pos, y + h // 2), h // 2 + 3, WHITE, -1)


def verdict_line(r) -> str:
    v = r["verdict"]
    return f"당신은 {v}입니다" if v.endswith("사") else v


def score_line(r) -> str:
    sc = r["score"]
    side = "왼얼" if sc >= 0 else "오얼"
    hi = "왼쪽" if r["size"] >= 0 else "오른쪽"
    return f"{side} 쪽 {abs(sc):.0f}점 · {hi}이 {abs(r['size']):.2f}점 높음 · 확실한 정도 {r['certainty']}"


def render(frame_bgr, coach: SideCoach, td: TextDrawer, res, used: bool, mirror: bool):
    h, w = frame_bgr.shape[:2]
    view = cv2.flip(frame_bgr, 1) if mirror else frame_bgr.copy()
    if res is not None:
        col = (120, 220, 120) if used else (90, 90, 90)
        pts = res.landmarks_px[:, :2].copy()
        if mirror:
            pts[:, 0] = w - pts[:, 0]
        x0, y0 = pts.min(0).astype(int)
        x1, y1 = pts.max(0).astype(int)
        cv2.rectangle(view, (x0, y0), (x1, y1), col, 2)
    if w > VIEW_W:
        h, w = h * VIEW_W // w, VIEW_W
        view = cv2.resize(view, (w, h), interpolation=cv2.INTER_AREA)
    if h < 680:  # 결과 글이 다 들어가도록 아래를 채움
        view = np.vstack([view, np.full((680 - h, w, 3), DARK, np.uint8)])
        h = 680
    panel = np.full((h, PANEL_W, 3), DARK, np.uint8)
    title, detail, prog = coach.instruction()
    items = [(title, (16, 16), 24, WHITE), (detail, (16, 52), 16, GRAY)]
    draw_progress(panel, prog, 16, 80, PANEL_W - 32, 12)
    if res is not None:
        items.append((f"현재 각도 yaw {res.yaw:+.0f}°  pitch {res.pitch:+.0f}°", (16, 100), 16, GRAY))
    else:
        items.append(("얼굴이 안 보여요", (16, 100), 16, (80, 80, 255)))
    if coach.selfie:
        s = coach.selfie
        items.append((f"고른 셀카 {s['n']}장: 왼얼 {s['n_left']} · 오얼 {s['n_right']} · 정면 {s['n_front']}", (16, 128), 15, GRAY))
    if coach.phase in ("left", "right") or coach.result:
        draw_curve(panel, coach.judge.curve(), 16, 160, PANEL_W - 32, 90)
        items.append(("각도별 점수 (왼쪽 = 오얼, 오른쪽 = 왼얼)", (16, 254), 13, GRAY))
    if coach.result:
        r = coach.result
        col = COL_LEFT if r["score"] >= 0 else COL_RIGHT
        items.append((verdict_line(r), (16, 290), 28, col))
        items.append((score_line(r), (16, 332), 17, WHITE))
        draw_index_bar(panel, r["score"], 16, 362, PANEL_W - 32, 14)
        items.append(("오얼 -100", (16, 380), 13, GRAY))
        items.append(("0", (16 + (PANEL_W - 32) // 2 - 4, 380), 13, GRAY))
        items.append(("+100 왼얼", (PANEL_W - 84, 380), 13, GRAY))
        y = 408
        for k, e in r["evidence"].items():
            ns = f", {e['n_sessions']}회" if e.get("n_sessions", 1) > 1 else ""
            items.append((f"· {e['name']}: {e['value']:+.3f}점 (z {e['z']:+.1f}{ns})", (16, y), 15, WHITE))
            y += 22
        if r.get("best_angle"):
            items.append(("추천: " + r["best_angle"], (16, y + 4), 14, (140, 230, 140)))
            y += 26
        if r.get("warning"):
            items.append(("주의: " + r["warning"], (16, y + 4), 13, (80, 180, 255)))
    td.put(panel, items)
    return np.hstack([view, panel])


def save_report(coach: SideCoach, canvas, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    rep = coach.report()
    rep["evidence"] = {k: {kk: vv for kk, vv in v.items()} for k, v in rep["evidence"].items()}
    json.dump(rep, open(out_dir / f"side_report_{stamp}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    imwrite(out_dir / f"side_report_{stamp}.png", canvas)
    return out_dir / f"side_report_{stamp}.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=None, help="카메라 번호 (생략하면 노트북 내장 카메라 자동/선택)")
    ap.add_argument("--pick-camera", action="store_true", help="카메라 다시 고르기 (화면에서 숫자 키)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--video", default=None, help="웹캠 대신 영상 파일 (쉼표로 여러 개 = 여러 번 측정 합산)")
    ap.add_argument("--selfies", default=None, help="본인이 잘 나왔다고 고른 셀카 폴더")
    ap.add_argument("--headless", action="store_true", help="창 없이 실행 (시험용)")
    ap.add_argument("--n-front", type=int, default=8)
    ap.add_argument("--n-side", type=int, default=24)
    ap.add_argument("--report-dir", default=str(ROOT / "outputs" / "reports"))
    args = ap.parse_args()

    print("점수 모델 불러오는 중...")
    sc = BeautyScorer()
    coach = SideCoach(sc, n_front=args.n_front, n_side=args.n_side, front_interval=0 if args.video else 0.25)
    td = TextDrawer()
    if args.selfies:
        s = coach.analyze_selfies(args.selfies)
        print(f"셀카 {s['n']}장 분석: 왼얼 {s['n_left']}, 오얼 {s['n_right']}, 정면 {s['n_front']}"
              + (f", 점수 차 {s['diff']:+.3f}" if "diff" in s else ""))
    videos = args.video.split(",") if args.video else []
    cap = cv2.VideoCapture(videos.pop(0)) if args.video else open_camera(args.camera if args.camera is not None else choose_camera(args.width, args.pick_camera), args.width, strict=True)
    if cap is None or not cap.isOpened():
        print("카메라/영상을 열 수 없음")
        return
    mirror = not args.video
    canvas = window = None
    last = np.zeros((480, 640, 3), np.uint8)
    with FaceAnalyzer(video=True) as fa:
        t0 = time.time()
        ts_off = last_ts = 0
        while True:
            ok, frame = cap.read()
            if not ok and videos and coach.phase == "done":  # 다음 영상 = 다음 측정
                cap.release()
                cap = cv2.VideoCapture(videos.pop(0))
                coach.new_session()
                ts_off = last_ts + 1000  # 영상 모드는 시간이 계속 늘어나야 함
                continue
            if not ok:
                break
            last = frame
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            last_ts = int((time.time() - t0) * 1000) if not args.video else ts_off + int(cap.get(cv2.CAP_PROP_POS_MSEC)) + 1
            res = fa.analyze(rgb, last_ts)
            used = coach.add(rgb, res)
            canvas = render(frame, coach, td, res, used, mirror)
            if args.headless:
                if coach.result and coach.phase == "done" and not videos:
                    break
                if coach.phase == "done" and videos:  # 남은 프레임 건너뛰고 다음 영상
                    cap.set(cv2.CAP_PROP_POS_FRAMES, cap.get(cv2.CAP_PROP_FRAME_COUNT))
                continue
            window = window or Window("KHUDA - side coach (q: quit)", canvas.shape)  # 윈도우는 한글 창 제목이 깨짐
            window.show(canvas)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q") or window.closed():
                break
            if k == ord("r"):
                coach.reset()
            if k == ord("a"):
                coach.new_session()
            if k == ord("m"):
                mirror = not mirror
            if k == ord("s") and coach.result:
                print("저장:", save_report(coach, canvas, Path(args.report_dir)))
    cap.release()
    if coach.result is None and coach.phase != "front":
        coach.result = coach.finalize()  # 영상이 끝났으면 모인 만큼으로 결론
        if coach.result is None:
            print("\n판정 못 함: 왼뺨과 오른뺨을 비슷한 각도로 돌린 사진이 모자랍니다. 다시 재 주세요.")
    if coach.result:
        r = coach.result
        print(f"\n결과: {verdict_line(r)}  ({score_line(r)})")
        print("  점수: −100(오얼) ~ 0 ~ +100(왼얼). |점수| 38 이상 기움, 68 이상 약한 판정, 90 이상 판정")
        for k, e in r["evidence"].items():
            print(f"  {e['name']}: {e['value']:+.3f} (z {e['z']:+.1f})")
        if r.get("best_angle"):
            print("  추천:", r["best_angle"])
        if canvas is not None:
            canvas = render(last, coach, td, None, False, mirror)
            print("보고서:", save_report(coach, canvas, Path(args.report_dir)))
    if not args.headless:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
