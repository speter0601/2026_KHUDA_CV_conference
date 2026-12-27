// 측정 단계 진행과 결론 계산. 파이썬 khuda_cv/coach.py, judge.py 를 옮긴 것.
// 파이썬과 다른 점: 점수 계산은 촬영이 끝난 뒤 워커에서 하고,
// 옆얼굴 프레임은 0.12초 간격으로 모은다(파이썬은 점수 계산 시간이 간격 역할을 했음).
import { alignCrop, eyeOpen, flip, frontalize, halfBrightness, REGION_KO, turnedSwaps } from "./face.js";

export const N_FRONT = 8, N_SIDE = 24, N_TILT = 8;
const BIN = 5, AUTOCORR = 3, MIN_FRAMES = 12;
// 왼얼 − 오얼 차이의 잡음과 개인차 SD: London 102명, 무표정과 미소로 두 번 잰 값 (scripts/validate_london.py)
// shortcut: 웹캠으로 날짜·조명을 바꿔 다시 잰 잡음은 모름, 팀원 반복 촬영이 생기면 다시 잰다
const TAU_TURN = 0.114, SD_TURN = 0.164;
const WEIGHTS = { turn: 2, selfie: 0.5 };
const SIDE_LIGHT = 0.15; // 정면에서 빛을 준 스튜디오 사진 102명도 0.136 까지 나온다
// 부위 차이의 잡음과 개인차 SD: 같은 자료에서 부위를 맞바꾼 값. 잡음의 1.5배를 넘을 때만 색칠
const TAU_PART = { eyes_brows: 0.047, nose: 0.031, skin_contour: 0.081 }, SD_PART = { eyes_brows: 0.053, nose: 0.027, skin_contour: 0.102 }, CLEAR = 1.5;
// 각도 지도: 거울처럼 왼뺨이 화면 왼쪽. 잡음과 개인차 SD 는 London 102명(정면·좌우 35°, 표정 2번)에서 잰 값
// shortcut: 7~20° 와 위아래 각도는 BIWI 한 녹화를 앞뒤로 나눠 확인해 날짜·조명이 바뀔 때의 잡음은 모름, 팀원 반복 촬영이 생기면 다시 잰다
export const ZONES = [["왼뺨", 20, 35], ["왼뺨", 7, 20], ["정면", -6, 6], ["오른뺨", -20, -7], ["오른뺨", -35, -20]].map(([name, lo, hi]) => ({ name, lo, hi }));
// 위아래 각도는 카메라 높이가 제각각이라 본인 정면 자세와의 차이로 잰다. + 가 턱을 내린 쪽
export const TILTS = [["턱 들기", -25, -10], ["똑바로", -10, 10], ["턱 내리기", 10, 25]].map(([name, lo, hi]) => ({ name, lo, hi, tilt: true }));
const TAU_ZONE = 0.085, SD_ZONE = 0.126, ZONE_CLEAR = 2, MIN_ZONE = 6, DARK = 50;
const zoneOf = (yaw) => { const a = Math.abs(yaw), k = a < 7 ? 2 : a < 20 ? 1 : 0; return yaw < 0 ? 4 - k : k; };

const sum = (a) => a.reduce((s, v) => s + v, 0), mean = (a) => sum(a) / a.length;
const variance = (a) => { const m = mean(a); return sum(a.map((x) => (x - m) ** 2)) / Math.max(a.length - 1, 1); };
const median = (a) => [...a].sort((p, q) => p - q)[a.length >> 1];
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

export function phi(z) { // 표준정규 누적확률 (Abramowitz-Stegun 7.1.26, 오차 1e-7)
  const x = Math.abs(z) / Math.SQRT2, t = 1 / (1 + 0.3275911 * x);
  const erf = 1 - t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * Math.exp(-x * x);
  return 0.5 * (1 + Math.sign(z) * erf);
}
/** 개인차 분포를 함께 써서, 100·Φ(z) 가 "진짜 차이가 왼얼 쪽일 확률"이 되게 한다 */
const trueZ = (value, se, sd) => (value / se) * sd / Math.hypot(sd, se);
/** 점수 = 100·(2Φ(z) − 1): −100 오얼 ~ 0 ~ +100 왼얼. 구간은 파이썬 coach.py 의 BANDS 와 같다 */
export const sideScore = (z) => 100 * (2 * phi(z) - 1);
export function verdictOf(z) {
  const s = z > 0 ? "왼얼" : "오얼", a = Math.abs(z);
  return a >= 1.6449 ? `${s}사` : a >= 1 ? `약한 ${s}사` : a >= 0.5 ? `${s} 쪽으로 조금 기움` : "차이 거의 없음";
}

/** side: [{yaw, s}] → 같은 각도 구간끼리 왼얼 − 오얼 */
export function judge(side, bin = BIN) {
  const L = {}, R = {};
  for (const f of side) ((f.yaw > 0 ? L : R)[Math.floor(Math.abs(f.yaw) / bin)] ??= []).push(f.s);
  const curve = [...Object.entries(R).map(([b, v]) => [-(+b + 0.5) * bin, mean(v)]), ...Object.entries(L).map(([b, v]) => [(+b + 0.5) * bin, mean(v)])]
    .sort((a, b) => a[0] - b[0]);
  const n = (o) => sum(Object.values(o).map((v) => v.length));
  if (n(L) < MIN_FRAMES || n(R) < MIN_FRAMES) return { curve };
  let num = 0, den = 0, va = 0;
  for (const b in L) if (R[b]) {
    const l = L[b], r = R[b], w = Math.min(l.length, r.length);
    num += w * (mean(l) - mean(r)); den += w;
    va += w * w * (variance(l) / Math.max(l.length / AUTOCORR, 1) + variance(r) / Math.max(r.length / AUTOCORR, 1));
  }
  if (den) return { curve, diff: num / den, se: Math.sqrt(va) / den || 0.03 };
  return bin < 20 ? { ...judge(side, 20), curve } : { curve }; // 5° 구간이 하나도 안 겹치면 20° 안팎으로 넓게 비교
}

/** 측정마다 구간 평균 점수들 → 내 평균과의 차이. 여러 번 재서 매번 같은 방향이고 잡음의 2배를 넘을 때만 추천 */
export function zoneMap(rounds, trusted = true, zones = ZONES) {
  const R = rounds.length, dev = rounds.map((s) => s.map((v) => v - mean(s)));
  return zones.map((zone, k) => {
    const d = mean(dev.map((r) => r[k])), clear = Math.abs(d) > ZONE_CLEAR * TAU_ZONE * Math.sqrt((1 - 1 / zones.length) / R) && dev.every((r) => r[k] * d > 0);
    return { ...zone, gain: d * SD_ZONE ** 2 / (SD_ZONE ** 2 + TAU_ZONE ** 2 / R), // 한 번 잰 차이는 부풀려져 있어 줄인다
      tag: !clear ? "비슷" : d < 0 ? "낮음" : R > 1 && trusted ? "추천" : "후보" };
  });
}

/** 셀카 [{yaw, s}] → 점수 ~ 왼얼 여부 + |yaw| 회귀 */
export function selfieStats(rows) {
  const L = rows.filter((r) => r.yaw >= 7), R = rows.filter((r) => r.yaw <= -7);
  const out = { n: rows.length, n_left: L.length, n_right: R.length, n_front: rows.length - L.length - R.length };
  if (L.length < 2 || R.length < 2) return out;
  // |yaw| 효과를 각 쪽 평균에서 뺀 뒤 추정하면 원래 3변수 최소제곱과 같다
  const S = [L, R].map((g) => { const x = mean(g.map((r) => Math.abs(r.yaw))), y = mean(g.map((r) => r.s)); return { g, x, y }; });
  let sxx = 0, sxy = 0;
  for (const { g, x, y } of S) for (const r of g) { sxx += (Math.abs(r.yaw) - x) ** 2; sxy += (Math.abs(r.yaw) - x) * (r.s - y); }
  const b = sxx > 1e-9 ? sxy / sxx : 0, dx = S[0].x - S[1].x;
  let rss = 0;
  for (const { g, x, y } of S) for (const r of g) rss += (r.s - y - b * (Math.abs(r.yaw) - x)) ** 2;
  const s2 = rss / Math.max(rows.length - out.n_front - 3, 1);
  out.diff = S[0].y - S[1].y - b * dx;
  out.se = Math.max(Math.sqrt(s2 * (1 / L.length + 1 / R.length + (sxx > 1e-9 ? dx * dx / sxx : 0))), 0.1);
  return out;
}

export class Coach {
  /** data: model/side_data.json, embed(images) → Promise<임베딩[]> */
  constructor(data, embed) { this.fn = data; this.embedRaw = embed; this.selfie = null; this.reset(); }

  reset(keep = false) {
    if (!keep) { this.sessions = []; this.blind = []; } // blind: 결과를 보기 전에 본인이 고른 사진
    this.asks = []; this.eyes = {};
    this.phase = "front"; this.front = []; this.side = []; this.jobs = []; this.scored = 0; this.thumbs = []; this.up = []; this.down = []; this.tiltThumbs = []; this.result = null; this.last = -1e9;
    this.shot = new Promise((ok) => { this.endShot = ok; }); // 촬영 중에 점수를 계산하면 내장 그래픽에서 얼굴 인식이 몇 초씩 멈춰, 끝난 뒤 시작한다
    this.run = {}; // 처음부터를 누르면 이전 측정의 남은 계산 결과를 버리기 위한 표시
  }
  head(e) { return dot(e, this.fn.head.coef) + this.fn.head.intercept; }
  async scoreCrop(crop) { return mean((await this.embedRaw([crop.d, flip(crop).d])).map((e) => this.head(e))); }
  job(p) {
    const run = this.run;
    const q = p.then(() => { if (run === this.run) this.scored++; });
    q.catch(() => {}); // 오류는 finish() 의 Promise.all 이 알린다
    this.jobs.push(q);
  }
  sideOf(sgn) { return this.side.filter((f) => f.yaw * sgn > 0); }
  /** 아직 사진이 모자란 각도 구간 [시작, 끝] */
  lacking(sgn) { return [[7, 20], [20, 36]].find(([a, b]) => this.sideOf(sgn).filter((f) => Math.abs(f.yaw) >= a && Math.abs(f.yaw) < b).length < MIN_ZONE); }
  keepThumb(yaw, crop) { // 구간 한가운데에 가장 가까운 사진 한 장
    const k = zoneOf(yaw), gap = Math.abs(yaw - (ZONES[k].lo + ZONES[k].hi) / 2);
    if (!(this.thumbs[k]?.gap <= gap)) this.thumbs[k] = { gap, crop };
  }
  progress() {
    return { up: this.up.length / N_TILT, down: this.down.length / N_TILT, front: Math.min(this.front.length / N_FRONT, 1), left: Math.min(this.sideOf(1).length / N_SIDE, 1), right: Math.min(this.sideOf(-1).length / N_SIDE, 1) };
  }
  /** 지금 자세에 대한 한 줄 도움말. 쓸 수 있는 자세면 null */
  hint(f) {
    if (!f) return "얼굴이 안 보여요. 화면 가운데로 와 주세요";
    if (this.phase === "front") return Math.abs(f.yaw) > 6 ? "정면을 봐 주세요" : Math.abs(f.pitch) > 15 ? "턱을 들거나 내려 카메라와 눈높이를 맞춰 주세요" : null;
    if (this[this.phase]) { // up, down
      const s = this.phase === "up" ? -1 : 1, t = s * (f.pitch - this.base), [verb, back] = s < 0 ? ["들어", "내려"] : ["내려", "들어"];
      return Math.abs(f.yaw) > 12 ? "정면을 봐 주세요" : t < 10 ? `턱을 조금 더 ${verb} 주세요` : t > 25 ? `너무 많이 움직였어요. 턱을 조금 ${back} 주세요` : null;
    }
    const want = this.phase === "left" ? 1 : -1, y = want * f.yaw;
    if (Math.abs(f.pitch) > 20) return "고개를 위아래로는 숙이지 말아 주세요";
    if (y < -7) return "반대쪽으로 돌려 주세요";
    if (y < 7) return "조금 더 돌려 주세요";
    if (y > 35) return "너무 많이 돌렸어요. 조금만 되돌아와 주세요";
    const lack = this.sideOf(want).length >= N_SIDE && this.lacking(want);
    if (lack && y < lack[0]) return "조금 더 많이 돌린 사진이 필요해요";
    if (lack && y >= lack[1]) return "조금 덜 돌린 사진이 필요해요";
    const bin = Math.floor(y / BIN), same = this.sideOf(want).filter((q) => Math.floor(Math.abs(q.yaw) / BIN) === bin).length;
    return same >= N_SIDE ? "이 각도는 충분해요. 조금 다른 각도로 움직여 주세요" : null;
  }

  /** 감은 눈: 이 단계에서 본 눈 크기 중앙값의 60% 미만. BIWI 에서 이런 프레임은 점수가 0.08 낮았다 */
  blink(face) {
    const seen = (this.eyes[this.phase] ??= []), e = eyeOpen(face.lm);
    seen.push(e);
    return e < 0.6 * median(seen);
  }

  /** rgb(): 원본 프레임, face: parseFace 결과, detect(crop): 크롭 위 랜드마크. 프레임을 썼으면 true */
  add(rgb, face, detect, now) {
    if (this.phase === "done" || this.hint(face) || this.blink(face)) return false;
    if (now - this.last < (this.phase === "left" || this.phase === "right" ? 120 : 250)) return false;
    const crop = alignCrop(rgb(), face.lm);
    if (this.phase === "front") {
      const c = detect(crop);
      if (!c) return false;
      const rec = { tilt: face.pitch, light: halfBrightness(crop, c.lm), bright: mean(crop.d), shape: frontalize(c.lm) };
      this.front.push(rec);
      this.keepThumb(face.yaw, crop);
      this.job(this.shot.then(() => this.scoreCrop(crop)).then((s) => { rec.s = s; }));
      if (this.front.length >= N_FRONT) { this.phase = "left"; this.base = mean(this.front.map((f) => f.tilt)); }
    } else if (this[this.phase]) { // up, down
      const list = this[this.phase], rec = {}, k = this.phase === "up" ? 0 : 2, gap = Math.abs(Math.abs(face.pitch - this.base) - 17);
      list.push(rec);
      if (!(this.tiltThumbs[k]?.gap <= gap)) this.tiltThumbs[k] = { gap, crop };
      this.job(this.shot.then(() => this.scoreCrop(crop)).then((s) => { rec.s = s; }));
      if (list.length >= N_TILT) this.phase = k ? "done" : "down";
      if (this.phase === "done") { this.tiltThumbs[1] = this.thumbs[2]; this.compareRegions(detect); this.endShot(); }
    } else {
      const sgn = this.phase === "left" ? 1 : -1, rec = { yaw: face.yaw, pitch: face.pitch, crop };
      this.side.push(rec);
      this.keepThumb(face.yaw, crop);
      this.job(this.shot.then(() => this.scoreCrop(crop)).then((s) => { rec.s = s; }));
      if (this.sideOf(sgn).length >= N_SIDE && !this.lacking(sgn)) this.phase = sgn > 0 ? "right" : "up";
    }
    this.last = now;
    return true;
  }

  /** 각도가 가장 비슷한 왼얼·오얼 프레임 짝 최대 3개에서 부위를 맞바꿔 점수 변화를 잰다 */
  compareRegions(detect) {
    const pairs = [];
    for (let b = 7; b > 0 && pairs.length < 3; b--) { // 검증(London 3/4)과 가까운 큰 각도부터
      const [L, R] = [1, -1].map((g) => this.sideOf(g).filter((f) => Math.floor(Math.abs(f.yaw) / BIN) === b));
      const best = L.flatMap((l) => R.map((r) => [l, r])).sort((p, q) => Math.abs(p[0].yaw + p[1].yaw) - Math.abs(q[0].yaw + q[1].yaw))[0];
      const lm = best?.map((f) => detect(f.crop)?.lm);
      if (!lm?.every(Boolean)) continue;
      pairs.push([best[0].crop, lm[0], best[1].crop, lm[1]]);
      this.asks.push(best.map((f) => ({ shot: f, crop: f.crop })));
    }
    this.side.forEach((f) => { delete f.crop; });
    const swaps = (this.swaps = []);
    for (const p of pairs) this.job(this.embedRaw(turnedSwaps(...p).map((im) => im.d)).then((e) => {
      const s = e.map((v) => this.head(v));
      swaps.push(Object.keys(REGION_KO).map((_, i) => (s[2 + 2 * i] - s[1] + s[0] - s[3 + 2 * i]) / 2));
    }));
  }

  /** 남은 점수 계산을 기다렸다가 결론. 도중에 처음부터를 누르면 null */
  async finish() {
    const run = this.run;
    await Promise.all(this.jobs);
    if (run !== this.run) return null;
    this.sessions.push(this.evidence());
    return (this.result = this.conclude());
  }

  evidence() {
    const j = judge(this.side), avg = (k) => mean(this.front.map((f) => f[k]));
    const zones = ZONES.map((_, k) => mean((k === 2 ? this.front : this.side.filter((f) => zoneOf(f.yaw) === k)).map((f) => f.s)));
    const tilts = [this.up, this.front, this.down].map((g) => mean(g.map((f) => f.s)));
    return { turn: j.diff === undefined ? null : { value: j.diff, se: Math.hypot(j.se, TAU_TURN) }, light: avg("light"), bright: avg("bright"), zones, tilts, curve: j.curve,
      shape: this.front[0].shape.map((_, i) => [0, 1, 2].map((k) => mean(this.front.map((f) => f.shape[i][k])))),
      swaps: this.swaps };
  }

  conclude() {
    const ev = {}, turns = this.sessions.map((s) => s.turn).filter(Boolean), sf = this.selfie;
    if (turns.length) {
      const w = turns.map((e) => 1 / e.se ** 2), value = sum(turns.map((e, i) => e.value * w[i])) / sum(w), se = 1 / Math.sqrt(sum(w));
      ev.turn = { name: "고개를 돌려 비교", value, se, z: trueZ(value, se, SD_TURN), n: turns.length };
    }
    // ±2 로 제한하면 셀카가 아무리 크게 차이 나도 판정이 한 단계까지만 바뀐다
    if (sf?.diff !== undefined) ev.selfie = { name: "고른 셀카 비교", value: sf.diff, se: sf.se, z: Math.max(-2, Math.min(2, sf.diff / sf.se)), n: 1 };
    const keys = Object.keys(ev);
    const z = sum(keys.map((k) => WEIGHTS[k] * ev[k].z)) / (Math.hypot(...keys.map((k) => WEIGHTS[k])) || 1);
    const index = 100 * phi(z), lastS = this.sessions.at(-1), light = mean(this.sessions.map((s) => s.light));
    const out = { index_left: index, z, score: sideScore(z), verdict: verdictOf(z), evidence: ev, light_LR: light, shape: lastS.shape, curve: lastS.curve, n_sessions: this.sessions.length, blind: this.blind };
    const swaps = this.sessions.flatMap((s) => s.swaps), rounds = this.sessions.filter((s) => s.swaps.length).length;
    out.regions = {};
    if (rounds) Object.keys(REGION_KO).forEach((k, i) => {
      const v = swaps.map((s) => s[i]), value = mean(v), se = TAU_PART[k] / Math.sqrt(rounds), z = value / se;
      const agree = v.filter((x) => x * value > 0).length / v.length;
      out.regions[k] = { value, z, index_left: 100 * phi(trueZ(value, se, SD_PART[k])), clear: Math.abs(z) > CLEAR && agree >= 0.75 };
    });
    if (sf && sf.n_left + sf.n_right > 0) {
      out.selfie = sf;
      out.habit = sf.n_left > sf.n_right ? "왼얼" : sf.n_right > sf.n_left ? "오얼" : "반반";
    }
    if (Math.abs(light) > SIDE_LIGHT) out.light_warning = light > 0 ? "왼쪽" : "오른쪽";
    out.dark = this.sessions.some((s) => s.bright < DARK);
    out.zones = zoneMap(this.sessions.map((s) => s.zones), !out.dark && !out.light_warning);
    out.tilts = zoneMap(this.sessions.map((s) => s.tilts), !out.dark && !out.light_warning, TILTS);
    return out;
  }
}
