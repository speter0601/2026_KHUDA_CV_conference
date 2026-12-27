// 얼굴 기하·픽셀 계산. 파이썬 khuda_cv 의 face.py, crop.py, halfface.py 를 그대로 옮긴 것.
// 이미지 형식: {w, h, d} (d = RGB Uint8Array). 랜드마크: [[x, y, z], ...] 픽셀 좌표.
// 부호: yaw > 0 = 왼얼(본인 왼뺨이 보임). 입력은 거울 반전 안 된 원본.

const DEG = 180 / Math.PI;
const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

let CANON, MIRROR;
export function setCanonical(c) { CANON = c.vertices; MIRROR = c.mirror; }

/** MediaPipe 결과 → 픽셀 랜드마크와 각도 */
export function parseFace(res, w, h) {
  if (!res.faceLandmarks.length) return null;
  const lm = res.faceLandmarks[0].map((p) => [p.x * w, p.y * h, p.z * w]);
  const m = res.facialTransformationMatrixes[0].data, R = (r, c) => m[c * 4 + r]; // 열 우선 저장
  return {
    lm,
    yaw: Math.asin(clamp(R(2, 0), -1, 1)) * DEG,
    pitch: Math.atan2(R(2, 1), R(2, 2)) * DEG,
    roll: Math.atan2(R(1, 0), R(0, 0)) * DEG,
  };
}

export function rgbFromCanvas(ctx, w, h) {
  const s = ctx.getImageData(0, 0, w, h).data, d = new Uint8Array(w * h * 3);
  for (let i = 0, j = 0; i < s.length; i += 4) { d[j++] = s[i]; d[j++] = s[i + 1]; d[j++] = s[i + 2]; }
  return { w, h, d };
}
export function toImageData(im) {
  const o = new ImageData(im.w, im.h);
  for (let i = 0, j = 0; j < im.d.length; i += 4) {
    o.data[i] = im.d[j++]; o.data[i + 1] = im.d[j++]; o.data[i + 2] = im.d[j++]; o.data[i + 3] = 255;
  }
  return o;
}
export function flip(im) {
  const { w, h, d } = im, o = new Uint8Array(d.length);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let c = 0; c < 3; c++)
    o[(y * w + x) * 3 + c] = d[(y * w + w - 1 - x) * 3 + c];
  return { w, h, d: o };
}

/** 쌍선형 보간, 밖은 가장자리 값 */
function sample(im, x, y, out, o) {
  const { w, h, d } = im, x0 = Math.floor(x), y0 = Math.floor(y), fx = x - x0, fy = y - y0;
  const xa = clamp(x0, 0, w - 1), xb = clamp(x0 + 1, 0, w - 1), ya = clamp(y0, 0, h - 1) * w, yb = clamp(y0 + 1, 0, h - 1) * w;
  for (let c = 0; c < 3; c++) {
    const t = d[(ya + xa) * 3 + c] * (1 - fx) + d[(ya + xb) * 3 + c] * fx;
    const b = d[(yb + xa) * 3 + c] * (1 - fx) + d[(yb + xb) * 3 + c] * fx;
    out[o + c] = Math.round(t * (1 - fy) + b * fy);
  }
}

/** 두 눈을 수평으로, 얼굴 높이 × 1.6 정사각형 (crop.align_crop) */
export function alignCrop(im, lm, size = 224) {
  const p = lm.slice(0, 468), at = (ids, k) => mean(ids.map((i) => p[i][k]));
  const RE = [33, 133, 159, 145], LE = [263, 362, 386, 374];
  const ang = Math.atan2(at(LE, 1) - at(RE, 1), at(LE, 0) - at(RE, 0));
  const xs = p.map((q) => q[0]), ys = p.map((q) => q[1]), cx = mean(xs), cy = mean(ys);
  const span = (a) => Math.max(...a) - Math.min(...a);
  const side = Math.max(span(ys) / Math.max(Math.cos(ang), 0.5), span(xs)) * 1.6;
  const k = side / size, c = Math.cos(ang) * k, s = Math.sin(ang) * k;
  const d = new Uint8Array(size * size * 3);
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const u = x - size / 2, v = y - size / 2;
    sample(im, cx + c * u - s * v, cy + s * u + c * v, d, (y * size + x) * 3);
  }
  return { w: size, h: size, d };
}

// ---------------------------------------------------------------- 중심선·얼굴 영역
const MIDLINE = [10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 164, 0, 11, 12, 13, 14, 15, 16, 17, 18, 200, 199, 175, 152];
const OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
  148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109];
const EYES = [[70, 63, 105, 66, 107, 55, 193, 245, 128, 121, 120, 119, 118, 117, 111, 35, 124, 46, 53, 52, 65],
  [300, 293, 334, 296, 336, 285, 417, 465, 357, 350, 349, 348, 347, 346, 340, 265, 353, 276, 283, 282, 295]];
const NOSE = [[168, 193, 245, 188, 174, 236, 198, 209, 49, 48, 64, 98, 97, 2, 326, 327, 294, 278, 279, 429, 420, 456, 399, 412, 465, 417]];
const MOUTH = [[0, 37, 39, 40, 185, 61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267]];

function slopeFit(xs, ys) { // y = a x + b
  const mx = mean(xs), my = mean(ys);
  let n = 0, q = 0;
  xs.forEach((x, i) => { n += (x - mx) * (ys[i] - my); q += (x - mx) ** 2; });
  const a = q ? n / q : 0;
  return [a, my - a * mx];
}
function midline(lm, h) {
  const [a, b] = slopeFit(MIDLINE.map((i) => lm[i][1]), MIDLINE.map((i) => lm[i][0]));
  return Float64Array.from({ length: h }, (_, y) => a * y + b);
}

function hull(pts) {
  const p = pts.map((q) => [Math.trunc(q[0]), Math.trunc(q[1])]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const half = (ps) => {
    const o = [];
    for (const q of ps) {
      while (o.length > 1) {
        const [a, b] = o.slice(-2);
        if ((b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0]) > 0) break;
        o.pop();
      }
      o.push(q);
    }
    o.pop();
    return o;
  };
  return [...half(p), ...half([...p].reverse())];
}
/** 볼록 다각형 채우기 (경계 포함) */
function fillHull(m, w, h, pts) {
  const p = hull(pts);
  const lo = new Float64Array(h).fill(Infinity), hi = new Float64Array(h).fill(-Infinity);
  const put = (x, y) => { if (y >= 0 && y < h) { lo[y] = Math.min(lo[y], x); hi[y] = Math.max(hi[y], x); } };
  p.forEach((a, i) => {
    const b = p[(i + 1) % p.length], n = Math.max(Math.abs(b[0] - a[0]), Math.abs(b[1] - a[1]), 1);
    for (let k = 0; k <= n; k++) put(Math.round(a[0] + ((b[0] - a[0]) * k) / n), Math.round(a[1] + ((b[1] - a[1]) * k) / n));
  });
  for (let y = 0; y < h; y++) for (let x = Math.max(lo[y], 0); x <= Math.min(hi[y], w - 1); x++) m[y * w + x] = 1;
  return m;
}
/** 정사각형 팽창(want=1) / 침식(want=0) */
function morph(m, w, h, r, want) {
  const pass = (src, dx, dy) => src.map((_, i) => {
    const x = i % w, y = (i / w) | 0;
    for (let k = -r; k <= r; k++) {
      const a = x + k * dx, b = y + k * dy;
      if (a >= 0 && a < w && b >= 0 && b < h && src[b * w + a] === want) return want;
    }
    return 1 - want;
  });
  return pass(pass(m, 1, 0), 0, 1);
}
function polyMask(w, h, lm, polys, dilate) {
  const m = new Uint8Array(w * h);
  for (const p of polys) fillHull(m, w, h, p.map((i) => lm[i]));
  return dilate ? morph(m, w, h, 1, 1) : m;
}
/** 눈 뜬 정도: 눈 높이 ÷ 눈 너비의 양쪽 평균 */
export function eyeOpen(lm) {
  const d = (a, b) => Math.hypot(...lm[a].map((v, k) => v - lm[b][k]));
  return (d(159, 145) / d(33, 133) + d(386, 374) / d(263, 362)) / 2;
}

/** 얼굴 안 좌우 밝기 차 (+ = 본인 왼쪽이 밝음) */
export function halfBrightness(im, lm) {
  const { w, h, d } = im, mid = midline(lm, h), m = fillHull(new Uint8Array(w * h), w, h, lm.slice(0, 468));
  let l = 0, nl = 0, r = 0, nr = 0, a = 0, n = 0;
  for (let i = 0; i < m.length; i++) if (m[i]) {
    const g = Math.round(0.299 * d[i * 3] + 0.587 * d[i * 3 + 1] + 0.114 * d[i * 3 + 2]), dx = (i % w) - mid[(i / w) | 0];
    a += g; n++;
    if (dx > 0) { l += g; nl++; } else if (dx < 0) { r += g; nr++; }
  }
  return (l / nl - r / nr) / Math.max(a / n, 1);
}

// ---------------------------------------------------------------- 3D 모양
/** 표준 얼굴에 닮음변환으로 맞춘 468점 (Horn 사원수 해) */
export function frontalize(lm) {
  const P = lm.slice(0, 468).map((p) => [p[0], -p[1], -p[2]]);
  const cen = (a) => [0, 1, 2].map((k) => mean(a.map((p) => p[k])));
  const ms = cen(P), md = cen(CANON), M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  let ss = 0;
  P.forEach((p, i) => {
    for (let a = 0; a < 3; a++) {
      const s = p[a] - ms[a];
      ss += s * s;
      for (let b = 0; b < 3; b++) M[a][b] += s * (CANON[i][b] - md[b]);
    }
  });
  const [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = M;
  const A = [[xx + yy + zz, yz - zy, zx - xz, xy - yx], [yz - zy, xx - yy - zz, xy + yx, zx + xz],
    [zx - xz, xy + yx, yy - xx - zz, yz + zy], [xy - yx, zx + xz, yz + zy, zz - xx - yy]];
  const V = [0, 1, 2, 3].map((i) => [0, 1, 2, 3].map((j) => +(i === j)));
  for (let it = 0; it < 30; it++) for (let p = 0; p < 3; p++) for (let q = p + 1; q < 4; q++) { // 야코비 회전
    if (Math.abs(A[p][q]) < 1e-12) continue;
    const th = 0.5 * Math.atan2(2 * A[p][q], A[q][q] - A[p][p]), c = Math.cos(th), s = Math.sin(th);
    for (let k = 0; k < 4; k++) { const a = A[k][p], b = A[k][q]; A[k][p] = c * a - s * b; A[k][q] = s * a + c * b; }
    for (let k = 0; k < 4; k++) { const a = A[p][k], b = A[q][k]; A[p][k] = c * a - s * b; A[q][k] = s * a + c * b; }
    for (let k = 0; k < 4; k++) { const a = V[k][p], b = V[k][q]; V[k][p] = c * a - s * b; V[k][q] = s * a + c * b; }
  }
  let j = 0;
  for (let i = 1; i < 4; i++) if (A[i][i] > A[j][j]) j = i;
  const [w, x, y, z] = V.map((r) => r[j]), k = A[j][j] / ss;
  const Q = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]];
  return P.map((p) => Q.map((r, a) => k * (r[0] * (p[0] - ms[0]) + r[1] * (p[1] - ms[1]) + r[2] * (p[2] - ms[2])) + md[a]));
}

// ---------------------------------------------------------------- 돌린 좌우 사진끼리 부위 비교
export const REGION_KO = { eyes_brows: "눈·눈썹", nose: "코", skin_contour: "피부·윤곽" }; // 입은 표정마다 뒤집혀(London 102명 r 0.21) 뺐다
const PARTS = { eyes_brows: [EYES], nose: [NOSE], skin_contour: [[OVAL], [...EYES, ...NOSE, ...MOUTH]] };

/** src 크롭의 한 부위를 아핀 맞춤으로 dst 크롭에 붙인 이미지 */
function paste([a, pa], [b, pb], [polys, holes]) {
  const { w, h } = b, ids = [...new Set(polys.flat())];
  const c = (p, k) => mean(ids.map((i) => p[i][k])), ma = [c(pa, 0), c(pa, 1)], mb = [c(pb, 0), c(pb, 1)];
  const S = (p, j, mp, q, k, mq) => ids.reduce((s, i) => s + (p[i][j] - mp[j]) * (q[i][k] - mq[k]), 0);
  const xx = S(pa, 0, ma, pa, 0, ma), xy = S(pa, 0, ma, pa, 1, ma), yy = S(pa, 1, ma, pa, 1, ma), det = xx * yy - xy * xy;
  const [m0, m1] = [0, 1].map((k) => { // 최소제곱 아핀 a → b
    const tx = S(pa, 0, ma, pb, k, mb), ty = S(pa, 1, ma, pb, k, mb);
    return [(tx * yy - ty * xy) / det, (ty * xx - tx * xy) / det];
  });
  const inv = m0[0] * m1[1] - m0[1] * m1[0], cut = holes && polyMask(w, h, pb, holes, true);
  const d = b.d.slice();
  polyMask(w, h, pb, polys, !holes).forEach((v, i) => {
    if (!v || cut?.[i]) return;
    const x = (i % w) - mb[0], y = ((i / w) | 0) - mb[1];
    sample(a, (m1[1] * x - m0[1] * y) / inv + ma[0], (m0[0] * y - m1[0] * x) / inv + ma[1], d, i * 3);
  });
  return { w, h, d };
}

/** [왼얼, 뒤집은 오얼, (오얼 + 왼얼 부위, 왼얼 + 오얼 부위) x 부위] (halfface.turned_swaps) */
export function turnedSwaps(left, lmL, right, lmR) {
  const L = [left, lmL], R = [flip(right), MIRROR.map((j) => [right.w - 1 - lmR[j][0], lmR[j][1]])];
  return [left, R[0], ...Object.values(PARTS).flatMap((p) => [paste(L, R, p), paste(R, L, p)])];
}

/** 표준 얼굴에서 삼각형마다 어느 부위, 어느 쪽인지. 3D 지도 색칠용 */
export function triangleRegions(tris) {
  const P = CANON.map((v) => [v[0] * 100, v[1] * 100]);
  const H = [["eyes_brows", EYES], ["nose", NOSE], ["mouth", MOUTH]].map(([k, qs]) => [k, qs.map((q) => hull(q.map((i) => P[i])))]);
  return tris.map((t) => {
    const x = mean(t.map((i) => P[i][0])), y = mean(t.map((i) => P[i][1]));
    const inside = (h) => h.every((a, i) => { const b = h[(i + 1) % h.length]; return (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]) >= 0; });
    return { k: H.find(([, hs]) => hs.some(inside))?.[0] ?? "skin_contour", left: x > 0 };
  });
}
