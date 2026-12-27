"""셀카 조명 진단 → 라이트룸 보정값.

얼굴 피부의 좌우 밝기 차를 EV(2배 = 1EV) 단위로 재서 "빛이 어느 쪽에서 얼마나 세게 오는지"를 진단하고,
어두운 쪽만 밝히는 선형 그라디언트(라이트룸 Linear Gradient 마스크)와 전체 노출 값으로 바꾼다.

용도 두 가지를 섞지 않는다.
- 서비스: 사용자 사진 한 장을 보기 좋게 보정 → diagnose() + make_preset()
- 연구: 왼얼/오얼 비교에서 조명 효과 줄이기 → 보정 이미지 점수는 참고용. 판정은 조명 통제 촬영 + 회귀 보정으로.

apply_correction() 은 라이트룸 엔진이 아니라 같은 값(노출 EV, 그라디언트)을 선형광에서 흉내 낸 미리보기다.
좌표 규칙: 반전 안 된 원본. 화면 오른쪽 = 본인 왼쪽.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from xml.sax.saxutils import escape

import cv2
import numpy as np

from .halfface import midline_x, region_masks

# 진단 기준 (EV). 데이터로 정한 값이 아니라 시작값.
SIDE_OK, SIDE_RESHOOT = 0.5, 2.0     # 좌우 차이: 이하면 균일 / 이상이면 보정보다 재촬영
MAX_LOCAL_EV, MAX_GLOBAL_EV = 2.0, 1.0
YAW_EV_PER_DEG = 0.06                # 고른 정면광에서도 고개를 돌리면 생기는 좌우 차 (K-Face L1, 1명 × 착용 6조건)
RAMP_GAIN = 1.0                      # 어두운 쪽 노출 / 좌우 차이. 2 로 하면 과보정 (K-Face 1명 합성 조명 실험, docs/lighting.md)
BACKLIGHT_EV = 1.5
HIGHLIGHT_TARGET = 0.60              # 얼굴 밝은 부분(95백분위)의 목표 선형 밝기


@dataclass
class LightReport:
    side_ev: float        # 본인 왼쪽 − 오른쪽 밝기 (EV). +면 왼쪽이 밝음
    excess_ev: float      # side_ev 에서 고개 각도 때문에 생기는 자연스러운 음영을 뺀 값 = 조명 몫
    zero_xy: tuple        # 그라디언트 시작점: 밝은 쪽 끝, 효과 0 (0~1 이미지 좌표)
    full_xy: tuple        # 그라디언트 끝점: 어두운 쪽 끝, 효과 100%
    backlight_ev: float   # 배경 − 얼굴 (EV). 크면 역광
    clipped: float        # 얼굴에서 하얗게 날아간 비율
    exposure: float       # 추천 전체 노출 (EV)
    local_exposure: float  # 추천 어두운 쪽 노출 (EV)
    problems: list
    advice: str
    reshoot: bool


def to_linear(rgb: np.ndarray) -> np.ndarray:
    x = rgb.astype(np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def to_srgb(lin: np.ndarray) -> np.ndarray:
    x = np.clip(lin, 0, 1)
    y = np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)
    return (y * 255 + 0.5).astype(np.uint8)


def luminance(rgb: np.ndarray) -> np.ndarray:
    return to_linear(rgb) @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def diagnose(rgb: np.ndarray, landmarks_px: np.ndarray, yaw: float = 0.0, strength: float = 1.0) -> LightReport:
    """yaw: FaceAnalyzer 의 yaw (+ = 왼얼). 돌린 얼굴의 자연스러운 음영을 조명으로 착각하지 않게 뺀다.
    strength: 좌우 차이를 얼마나 메울지 (1 = 전부, 단 MAX_LOCAL_EV 까지)."""
    h, w = rgb.shape[:2]
    Y = luminance(rgb)
    M = region_masks(rgb.shape, landmarks_px)
    skin, face = M["skin_contour"], ~M["hair_background"]
    if skin.sum() < 100:
        raise ValueError("얼굴이 너무 작아 조명을 잴 수 없음")
    ev = np.log2(np.maximum(Y, 1e-3))
    ys, xs = np.nonzero(skin)
    v = ev[skin]

    # 좌우 차이: 중심선 기준 중앙값 차
    right_of_mid = xs > midline_x(landmarks_px, h)[ys]
    side_ev = 0.0
    if right_of_mid.sum() > 30 and (~right_of_mid).sum() > 30:
        side_ev = float(np.median(v[right_of_mid]) - np.median(v[~right_of_mid]))

    excess = side_ev - YAW_EV_PER_DEG * yaw

    # 그라디언트: 얼굴 가로축(중심선에 수직)을 따라 밝은 쪽 끝 → 어두운 쪽 끝
    mid = midline_x(landmarks_px, h)
    y0, y1 = int(ys.min()), int(ys.max())
    axis = np.array([y1 - y0, -(mid[y1] - mid[y0])], float)
    axis /= np.linalg.norm(axis)
    u = axis if excess >= 0 else -axis                  # 밝은 쪽 방향
    center = np.array([xs.mean(), ys.mean()])
    lo, hi = np.quantile((np.stack([xs, ys], 1) - center) @ u, [0.05, 0.95])
    zero, full = center + u * hi, center + u * lo

    p95 = float(np.quantile(Y[skin], 0.95))
    clipped = float((rgb[face].min(1) >= 250).mean())
    bg = ~cv2.dilate(face.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    backlight = float(np.median(ev[bg]) - np.median(v)) if bg.sum() > 100 else 0.0

    local = float(min(abs(excess) * RAMP_GAIN * strength, MAX_LOCAL_EV)) if abs(excess) > SIDE_OK else 0.0
    # 피부색을 특정 밝기로 맞추지 않으려고 중앙값 대신 얼굴의 반사광(95백분위)만 본다
    exposure = float(np.clip(np.log2(HIGHLIGHT_TARGET / max(p95, 1e-3)), -MAX_GLOBAL_EV, MAX_GLOBAL_EV))
    if abs(exposure) < 0.2:
        exposure = 0.0

    problems = []
    if abs(excess) > SIDE_OK:
        problems.append(f"옆에서 오는 빛 ({'왼쪽' if excess > 0 else '오른쪽'} 얼굴이 {abs(excess):.1f}EV 밝음)")
    if backlight > BACKLIGHT_EV:
        problems.append(f"역광 (배경이 얼굴보다 {backlight:.1f}EV 밝음)")
    if exposure >= 0.5:
        problems.append("얼굴이 어두움")
    if clipped > 0.02:
        problems.append(f"하얗게 날아간 부분 {clipped:.0%}")
    reshoot = abs(excess) > SIDE_RESHOOT or clipped > 0.05
    if reshoot:
        if abs(excess) > SIDE_OK:
            how = f"본인 {'왼쪽' if excess > 0 else '오른쪽'}(밝은 쪽)으로 몸을 돌려 빛을 정면에서 받고"
        else:
            how = "빛이 약한 곳으로 옮기거나 노출을 낮추고"
        advice = f"보정으로 되살리기 어려움. {how} 다시 찍기"
    elif problems:
        advice = "보정으로 해결 가능"
    else:
        advice = "조명 양호, 보정 불필요"
    n = np.array([w, h], float)
    return LightReport(side_ev, float(excess), tuple(zero / n), tuple(full / n), backlight, clipped,
                       exposure, local, problems, advice, reshoot)


def apply_correction(rgb: np.ndarray, rep: LightReport) -> np.ndarray:
    """라이트룸 결과의 근사 미리보기 (노출 + 선형 그라디언트)."""
    h, w = rgb.shape[:2]
    z, f = np.array(rep.zero_xy) * [w, h], np.array(rep.full_xy) * [w, h]
    d = f - z
    L2 = float(d @ d)
    if rep.local_exposure and L2 > 1:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        mask = np.clip(((xx - z[0]) * d[0] + (yy - z[1]) * d[1]) / L2, 0, 1)
    else:
        mask = np.zeros((h, w), np.float32)
    gain = 2.0 ** (rep.exposure + rep.local_exposure * mask)
    return to_srgb(to_linear(rgb) * gain[..., None])


def make_preset(rep: LightReport, name: str = "KHUDA 조명 보정", with_mask: bool = True) -> str:
    """라이트룸 프리셋(.xmp) 문자열.

    with_mask=True : 어두운 쪽만 밝히는 마스크 포함. 이 사진 전용이고, 모바일에서는 마스킹이 유료 기능.
    with_mask=False: 무료 기능(노출·하이라이트·섀도)만. 좌우를 구분하지 못해 효과가 약하다.
    마스크 좌표는 회전 정보가 없는(똑바로 저장된) 사진 기준. LocalExposure2012 는 EV/4 로 저장된다.
    """
    uid = lambda: uuid.uuid4().hex.upper()
    a = {
        "PresetType": "Normal", "UUID": uid(), "SupportsAmount": "True", "SupportsColor": "True",
        "SupportsMonochrome": "True", "SupportsHighDynamicRange": "True", "SupportsNormalDynamicRange": "True",
        "SupportsSceneReferred": "True", "SupportsOutputReferred": "True",
        "Version": "15.0", "ProcessVersion": "11.0", "Exposure2012": f"{rep.exposure:+.2f}", "HasSettings": "True",
    }
    mask = ""
    if with_mask and rep.local_exposure:
        zx, zy, fx, fy = *rep.zero_xy, *rep.full_xy
        mask = f"""
   <crs:MaskGroupBasedCorrections>
    <rdf:Seq>
     <rdf:li>
      <rdf:Description crs:What="Correction" crs:CorrectionAmount="1" crs:CorrectionActive="true"
       crs:CorrectionName="어두운 쪽 밝히기" crs:CorrectionSyncID="{uid()}"
       crs:LocalExposure2012="{rep.local_exposure / 4:.6f}">
       <crs:CorrectionMasks>
        <rdf:Seq>
         <rdf:li crs:What="Mask/Gradient" crs:MaskActive="true" crs:MaskName="Linear Gradient 1"
          crs:MaskBlendMode="0" crs:MaskInverted="false" crs:MaskSyncID="{uid()}" crs:MaskValue="1"
          crs:ZeroX="{zx:.6f}" crs:ZeroY="{zy:.6f}" crs:FullX="{fx:.6f}" crs:FullY="{fy:.6f}"/>
        </rdf:Seq>
       </crs:CorrectionMasks>
      </rdf:Description>
     </rdf:li>
    </rdf:Seq>
   </crs:MaskGroupBasedCorrections>"""
    elif not with_mask:
        amt = int(round(min(abs(rep.excess_ev) / SIDE_RESHOOT, 1) * 50)) if abs(rep.excess_ev) > SIDE_OK else 0
        a["Shadows2012"], a["Highlights2012"] = f"{amt:+d}", f"{-amt // 2:+d}"
    attrs = "\n   ".join(f'crs:{k}="{v}"' for k, v in a.items())
    return f"""<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about="" xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
   {attrs}>
   <crs:Name>
    <rdf:Alt>
     <rdf:li xml:lang="x-default">{escape(name)}</rdf:li>
    </rdf:Alt>
   </crs:Name>{mask}
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
"""
