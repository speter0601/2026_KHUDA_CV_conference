// 투명한 3D 얼굴 지도. MediaPipe 메시(468점)를 캔버스에 직접 그린다. 드래그나 방향키로 돌린다.
import { FaceLandmarker } from "./lib/vision_bundle.mjs";
import { REGION_KO, triangleRegions } from "./face.js";

const E = FaceLandmarker.FACE_LANDMARKS_TESSELATION; // 선 3개가 삼각형 하나
export const TRIS = Array.from({ length: E.length / 3 }, (_, i) => [0, 1, 2].map((k) => E[i * 3 + k].start));
const ANCHOR = { eyes_brows: [105, 334], nose: [49, 279], skin_contour: [214, 434] }; // [본인 오른쪽, 왼쪽]

/** shape: 정면화한 468점, regions: coach 결과(없으면 무색). 멈추는 함수를 돌려준다 */
export function faceMap(canvas, labels, shape, regions = {}) {
  const css = getComputedStyle(document.documentElement), rgb = (n) => css.getPropertyValue(n).trim();
  const INK = rgb("--mesh"), SIDE = [rgb("--right-rgb"), rgb("--left-rgb")], where = triangleRegions(TRIS);
  const c = [0, 1, 2].map((k) => (Math.min(...shape.map((p) => p[k])) + Math.max(...shape.map((p) => p[k]))) / 2);
  const tall = Math.max(...shape.map((p) => p[1])) - Math.min(...shape.map((p) => p[1]));
  const shown = Object.entries(regions);
  const lead = Math.sign(shown.reduce((s, [, r]) => s + r.clear * r.z, 0));
  let yaw = lead * 0.35, pitch = 0, auto = !matchMedia("(prefers-reduced-motion: reduce)").matches, raf, t0;

  labels.replaceChildren(...shown.map(([k, r]) => {
    const e = document.createElement("div"), left = r.z > 0;
    if (!r.clear) { e.className = "chip"; e.textContent = `${REGION_KO[k]} 비슷`; return e; }
    e.className = "chip " + (left ? "l" : "r");
    e.append(Object.assign(document.createElement("b"), { textContent: Math.round(Math.abs(2 * r.index_left - 100)) }), `${REGION_KO[k]} ${left ? "왼쪽" : "오른쪽"}`);
    return e;
  }));

  function draw() {
    const box = canvas.getBoundingClientRect(), dpr = Math.min(devicePixelRatio, 2), W = box.width, H = box.height;
    if (!W || !H) return;
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) { canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr); }
    const g = canvas.getContext("2d"), k = Math.min(H * 0.78, W * 0.95) / tall;
    const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    const P = shape.map((p) => {
      const x = c[0] - p[0], y = p[1] - c[1], z = p[2] - c[2]; // x 반전 = 거울처럼 본인 왼쪽이 화면 왼쪽
      const x1 = x * cy + z * sy, z1 = z * cy - x * sy, y1 = y * cp - z1 * sp, z2 = y * sp + z1 * cp, f = k * 60 / (60 - z2);
      return [W / 2 + x1 * f, H / 2 - y1 * f, z2];
    });
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);
    g.lineWidth = 0.6;
    TRIS.map((t, i) => ({ t, w: where[i], z: P[t[0]][2] + P[t[1]][2] + P[t[2]][2] })).sort((a, b) => a.z - b.z).forEach(({ t, w }) => {
      const [a, b, d] = t.map((i) => P[i]), r = regions[w.k];
      const ux = b[0] - a[0], uy = b[1] - a[1], uz = (b[2] - a[2]) * k, vx = d[0] - a[0], vy = d[1] - a[1], vz = (d[2] - a[2]) * k;
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx, rim = 1 - Math.abs(nz) / (Math.hypot(nx, ny, nz) || 1);
      const on = r?.clear && r.z > 0 === w.left, col = on ? SIDE[+w.left] : INK, al = on ? 0.3 + 0.12 * Math.min(Math.abs(r.z), 3) : 0.05;
      g.beginPath(); g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]); g.lineTo(d[0], d[1]); g.closePath();
      g.fillStyle = `rgb(${col} / ${al + 0.35 * rim * rim})`; g.fill();
      g.strokeStyle = `rgb(${col} / ${on ? 0.55 : 0.22})`; g.stroke();
    });
    shown.forEach(([key, r], i) => {
      const [x, y] = P[ANCHOR[key][+(r.z > 0)]], e = labels.children[i], side = Math.sign(x - W / 2) || 1;
      const lx = Math.max(8, Math.min(W - e.offsetWidth - 8, W / 2 + side * Math.min(W * 0.34, tall * k * 0.52) - (side < 0 ? e.offsetWidth : 0)));
      e.style.transform = `translate(${lx}px,${y - e.offsetHeight / 2}px)`;
      g.strokeStyle = `rgb(${r.clear ? SIDE[+(r.z > 0)] : INK})`; g.lineWidth = 1.5;
      g.beginPath(); g.moveTo(x, y); g.lineTo(side < 0 ? lx + e.offsetWidth : lx, y); g.stroke();
      g.beginPath(); g.arc(x, y, 3, 0, 7); g.fillStyle = g.strokeStyle; g.fill();
    });
  }
  const loop = (t) => {
    t0 ??= t;
    if (auto) { yaw = lead * 0.35 + 0.3 * Math.sin((t - t0) / 2400); draw(); raf = requestAnimationFrame(loop); }
  };
  const turn = (dy, dp) => { auto = false; yaw = Math.max(-1.5, Math.min(1.5, yaw + dy)); pitch = Math.max(-0.7, Math.min(0.7, pitch + dp)); draw(); };
  canvas.onpointerdown = (e) => canvas.setPointerCapture(e.pointerId);
  canvas.onpointermove = (e) => { if (e.buttons) turn(e.movementX / 160, e.movementY / 200); };
  canvas.onkeydown = (e) => {
    const m = { ArrowLeft: [-0.12, 0], ArrowRight: [0.12, 0], ArrowUp: [0, -0.1], ArrowDown: [0, 0.1] }[e.key];
    if (m) { e.preventDefault(); turn(...m); }
  };
  const ro = new ResizeObserver(draw);
  ro.observe(canvas);
  draw();
  raf = requestAnimationFrame(loop);
  return () => { auto = false; cancelAnimationFrame(raf); ro.disconnect(); };
}
