// 측정 단계 진행과 결론 계산. 파이썬 khuda_cv/coach.py, judge.py 를 옮긴 것.
// 파이썬과 다른 점: 점수 계산을 뒤에서 따로 돌리므로(브라우저 CPU 는 느림) 프레임 모으기와 점수가 분리돼 있고,
// 옆얼굴 프레임은 0.12초 간격으로 모은다(파이썬은 점수 계산 시간이 간격 역할을 했음).
import { alignCrop, appearanceFeatures, composites, FEATURE_KO, flip, halfBrightness, maskOutside, sideFeatures } from "./face.js";

export const N_FRONT = 8, N_SIDE = 24;
const LIGHT_GAMMA_FRONT = -0.085, BIN = 5, AUTOCORR = 3, MIN_FRAMES = 12;
const TAU = { front: 0.172 / Math.SQRT2, turn: 0.133 / Math.SQRT2 }; // 한 번 측정 안에서 줄지 않는 잡음
const WEIGHTS = { turn: 2, front: 1, selfie: 0.5 };
const NAMES = { turn: "고개를 돌려 비교", front: "정면 반쪽끼리 비교", selfie: "고른 셀카 비교" };

const sum = (a) => a.reduce((s, v) => s + v, 0), mean = (a) => sum(a) / a.length;
const variance = (a) => { const m = mean(a); return sum(a.map((x) => (x - m) ** 2)) / Math.max(a.length - 1, 1); };
const clip = (v, a) => Math.max(-a, Math.min(a, v));
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

export function phi(z) { // 표준정규 누적확률 (Abramowitz-Stegun 7.1.26, 오차 1e-7)
  const x = Math.abs(z) / Math.SQRT2, t = 1 / (1 + 0.3275911 * x);
  const erf = 1 - t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * Math.exp(-x * x);
  return 0.5 * (1 + Math.sign(z) * erf);
}
export function verdictOf(i) {
  return i >= 95 ? "왼얼사" : i <= 5 ? "오얼사" : i >= 84 ? "약한 왼얼사" : i <= 16 ? "약한 오얼사" : "차이 거의 없음";
}

/** side: [{yaw, s}] → 같은 각도 구간끼리 왼얼 − 오얼 */
export function judge(side) {
  const L = {}, R = {};
  for (const f of side) ((f.yaw > 0 ? L : R)[Math.floor(Math.abs(f.yaw) / BIN)] ??= []).push(f.s);
  const curve = [...Object.entries(R).map(([b, v]) => [-(+b + 0.5) * BIN, mean(v)]), ...Object.entries(L).map(([b, v]) => [(+b + 0.5) * BIN, mean(v)])]
    .sort((a, b) => a[0] - b[0]);
  const n = (o) => sum(Object.values(o).map((v) => v.length));
  if (n(L) < MIN_FRAMES || n(R) < MIN_FRAMES) return { curve };
  let num = 0, den = 0, va = 0;
  for (const b in L) if (R[b]) {
    const l = L[b], r = R[b], w = Math.min(l.length, r.length);
    num += w * (mean(l) - mean(r)); den += w;
    va += w * w * (variance(l) / Math.max(l.length / AUTOCORR, 1) + variance(r) / Math.max(r.length / AUTOCORR, 1));
  }
  return den ? { curve, diff: num / den, se: Math.sqrt(va) / den || 0.03 } : { curve };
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
    if (!keep) this.sessions = [];
    this.phase = "front"; this.front = []; this.side = []; this.jobs = []; this.scored = 0; this.result = null; this.last = -1e9;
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
  progress() {
    return { front: Math.min(this.front.length / N_FRONT, 1), left: Math.min(this.sideOf(1).length / N_SIDE, 1), right: Math.min(this.sideOf(-1).length / N_SIDE, 1) };
  }
  /** 지금 자세에 대한 한 줄 도움말. 쓸 수 있는 자세면 null */
  hint(f) {
    if (!f) return "얼굴이 안 보여요. 화면 가운데로 와 주세요";
    if (this.phase === "front") return Math.abs(f.yaw) > 6 ? "정면을 봐 주세요" : Math.abs(f.pitch) > 15 ? "턱을 들거나 내려 카메라와 눈높이를 맞춰 주세요" : null;
    const want = this.phase === "left" ? 1 : -1, y = want * f.yaw;
    if (Math.abs(f.pitch) > 20) return "고개를 위아래로는 숙이지 말아 주세요";
    if (y < -7) return "반대쪽으로 돌려 주세요";
    if (y < 7) return "조금 더 돌려 주세요";
    if (y > 35) return "너무 많이 돌렸어요. 조금만 되돌아와 주세요";
    const bin = Math.floor(y / BIN), same = this.sideOf(want).filter((q) => Math.floor(Math.abs(q.yaw) / BIN) === bin).length;
    return same >= N_SIDE ? "이 각도는 충분해요. 조금 다른 각도로 움직여 주세요" : null;
  }

  /** rgb(): 원본 프레임, face: parseFace 결과, detect(crop): 크롭 위 랜드마크. 프레임을 썼으면 true */
  add(rgb, face, detect, now) {
    if (this.phase === "done" || this.hint(face)) return false;
    if (now - this.last < (this.phase === "front" ? 250 : 120)) return false;
    const crop = alignCrop(rgb(), face.lm);
    if (this.phase === "front") {
      const c = detect(crop);
      if (!c) return false;
      const ims = [];
      for (const dx of [0, -2, 2]) {
        const l = c.lm.map((p) => [p[0] + dx, p[1], p[2]]);
        for (const half of composites(crop, l)) ims.push(maskOutside(half, l).d);
      }
      const rec = { yaw: c.yaw, pitch: c.pitch, roll: c.roll, light: halfBrightness(crop, c.lm),
        feats: { ...sideFeatures(c.lm, crop), ...appearanceFeatures(crop, c.lm) } };
      this.front.push(rec);
      this.job(this.embedRaw(ims).then((e) => {
        const s = e.map((v) => this.head(v));
        rec.D = (s[0] - s[1] + s[2] - s[3] + s[4] - s[5]) / 3;
        rec.dE = e[0].map((v, i) => v - e[1][i]);
      }));
      if (this.front.length >= N_FRONT) this.phase = "left";
    } else {
      const sgn = this.phase === "left" ? 1 : -1, rec = { yaw: face.yaw, pitch: face.pitch };
      this.side.push(rec);
      this.job(this.scoreCrop(crop).then((s) => { rec.s = s; }));
      const mine = this.sideOf(sgn), bins = new Set(mine.map((f) => Math.floor(Math.abs(f.yaw) / BIN)));
      if (mine.length >= N_SIDE && bins.size >= 2) this.phase = sgn > 0 ? "right" : "done";
    }
    this.last = now;
    return true;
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
    const { g, light_gamma } = this.fn, light = mean(this.front.map((f) => f.light)), ev = {};
    const adj = this.front.map((f) => f.D - (g.yaw * f.yaw + g.pitch * f.pitch + g.roll * f.roll));
    ev.front = { value: mean(adj) - LIGHT_GAMMA_FRONT * light, se: Math.hypot(Math.sqrt(variance(adj) / Math.max(adj.length / 3, 1)), TAU.front) };
    const j = judge(this.side);
    if (j.diff !== undefined) ev.turn = { value: j.diff - light_gamma * light, se: Math.hypot(j.se, TAU.turn) };
    return { ev, light, curve: j.curve, reasons: this.reasons() };
  }

  conclude() {
    const ev = {};
    for (const k of ["turn", "front"]) {
      const v = this.sessions.map((s) => s.ev[k]).filter(Boolean);
      if (!v.length) continue;
      const w = v.map((e) => 1 / e.se ** 2), value = sum(v.map((e, i) => e.value * w[i])) / sum(w), se = 1 / Math.sqrt(sum(w));
      ev[k] = { name: NAMES[k], value, se, z: value / se, n: v.length };
    }
    const sf = this.selfie;
    if (sf?.diff !== undefined) ev.selfie = { name: NAMES.selfie, value: sf.diff, se: sf.se, z: sf.diff / sf.se, n: 1 };
    const keys = Object.keys(ev);
    const z = sum(keys.map((k) => WEIGHTS[k] * clip(ev[k].z, 6))) / (Math.hypot(...keys.map((k) => WEIGHTS[k])) || 1);
    const index = 100 * phi(z), lastS = this.sessions.at(-1), light = mean(this.sessions.map((s) => s.light));
    const sg = index >= 50 ? 1 : -1, best = lastS.curve.filter(([y]) => y * sg > 0).sort((a, b) => b[1] - a[1])[0];
    const out = { index_left: index, z, verdict: verdictOf(index), evidence: ev, light_LR: light, reasons: lastS.reasons, curve: lastS.curve, n_sessions: this.sessions.length };
    if (best) out.best_angle = { cheek: sg > 0 ? "왼뺨" : "오른뺨", from: Math.max(Math.abs(best[0]) - 2.5, 7), to: Math.abs(best[0]) + 2.5, score: best[1] };
    if (sf && sf.n_left + sf.n_right > 0) {
      out.selfie = sf;
      out.habit = sf.n_left > sf.n_right ? "왼얼" : sf.n_right > sf.n_left ? "오얼" : "반반";
    }
    if (Math.abs(light) > 0.05) out.light_warning = light > 0 ? "왼쪽" : "오른쪽";
    return out;
  }

  reasons() {
    const { f, concepts } = this.fn, items = [];
    for (const [k, b] of Object.entries(f.coef)) {
      const v = mean(this.front.map((q) => q.feats[k] ?? NaN));
      if (f.p[k] >= 0.05 || !Number.isFinite(v)) continue;
      items.push([b * clip((v - f.mean[k]) / f.sd[k], 4), `${FEATURE_KO[k] ?? k}: ${v > 0 ? "왼쪽" : "오른쪽"}이 더 큼/높음`]);
    }
    const dE = this.front[0].dE.map((_, i) => mean(this.front.map((q) => q.dE[i])));
    for (const c of concepts) {
      if (Math.abs(c.rho) < 0.08) continue;
      const zc = clip((dot(c.text, dE) - c.mean) / c.sd, 4);
      items.push([zc * c.rho * 0.1, `‘${c.ko}’ 느낌: ${zc > 0 ? "왼쪽" : "오른쪽"} 반쪽이 더 강함`]);
    }
    return items.sort((a, b) => Math.abs(b[0]) - Math.abs(a[0])).slice(0, 4).map(([v, text]) => ({ side: v > 0 ? "왼쪽" : "오른쪽", text }));
  }
}
