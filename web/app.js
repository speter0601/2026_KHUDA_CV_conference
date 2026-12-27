// 화면·카메라·모델 연결. 계산은 face.js(얼굴), coach.js(판정), scorer-worker.js(점수 모델).
import { FaceLandmarker } from "./lib/vision_bundle.mjs";
import { alignCrop, parseFace, rgbFromCanvas, setCanonical, toImageData } from "./face.js";
import { Coach, selfieStats } from "./coach.js";
import { faceMap, TRIS } from "./facemap.js";

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
const video = $("video"), overlay = $("overlay"), params = new URLSearchParams(location.search);

// ---------------------------------------------------------------- 여러 코어 쓰기 (coi-sw.js 설명 참고)
async function isolate() {
  if (crossOriginIsolated || !("serviceWorker" in navigator)) return;
  try {
    await navigator.serviceWorker.register("coi-sw.js");
    await navigator.serviceWorker.ready;
    if (sessionStorage.getItem("coi")) return; // 한 번 새로고침해도 안 되면 그대로 진행
    sessionStorage.setItem("coi", "1");
    location.reload();
    await new Promise(() => {});
  } catch { /* 코어 하나로도 동작한다 */ }
}

// ---------------------------------------------------------------- 점수 모델 워커
const waiting = new Map();
let nextId = 1, scorer, modelReady, modelFail;
const modelLoaded = new Promise((ok, no) => { modelReady = ok; modelFail = no; });
function startScorer(check) {
  scorer = new Worker("scorer-worker.js", { type: "module" });
  scorer.onmessage = ({ data }) => {
    if (data.type === "progress") {
      $("load").value = data.loaded / data.total;
      $("loadtext").textContent = `점수 모델 받는 중 ${Math.round(data.loaded / 1e6)} / ${Math.round(data.total / 1e6)}MB`;
    } else if (data.type === "status") $("loadtext").textContent = data.text;
    else if (data.type === "ready") modelReady(data);
    else if (data.id) {
      const w = waiting.get(data.id);
      waiting.delete(data.id);
      data.type === "error" ? w.no(new Error(data.text)) : w.ok(data.embeddings);
    } else modelFail(new Error(data.text));
  };
  scorer.onerror = (e) => modelFail(new Error(e.message || "점수 모델을 시작하지 못함"));
  const cores = crossOriginIsolated ? Math.max(1, Math.min(navigator.hardwareConcurrency - 1 || 1, 6)) : 1;
  scorer.postMessage({ type: "init", threads: cores, check, forceCpu: params.has("cpu") });
}
const embed = (images) => new Promise((ok, no) => {
  const id = nextId++;
  waiting.set(id, { ok, no });
  scorer.postMessage({ type: "embed", id, images });
});

// ---------------------------------------------------------------- 얼굴 인식
let live, still, coach;
async function loadFace() {
  const files = { wasmLoaderPath: "lib/vision_wasm_internal.js", wasmBinaryPath: "lib/vision_wasm_internal.wasm" };
  const make = (runningMode) => FaceLandmarker.createFromOptions(files, {
    baseOptions: { modelAssetPath: "model/face_landmarker.task", delegate: "CPU" }, runningMode, numFaces: 1, outputFacialTransformationMatrixes: true,
  });
  live = await make("VIDEO");
  still = await make("IMAGE");
}
const detectStill = (im) => parseFace(still.detect(toImageData(im)), im.w, im.h);

// ---------------------------------------------------------------- 카메라 반복
const frame = document.createElement("canvas"), fctx = frame.getContext("2d", { willReadFrequently: true });
let running = false, shownPhase = "", stopMap, best = null;
const TEXT = {
  front: ["정면을 보세요", "카메라를 똑바로 보고 무표정으로 잠깐 멈춰 주세요"],
  left: ["왼뺨이 보이게 천천히 돌리세요", "화면 속 얼굴이 오른쪽을 보게, 살짝부터 많이까지 여러 각도로"],
  right: ["오른뺨이 보이게 천천히 돌리세요", "이번엔 반대쪽으로, 아까와 비슷한 각도까지"],
  up: ["턱을 천천히 드세요", "몸은 그대로, 눈은 계속 카메라를 봐 주세요"],
  down: ["턱을 천천히 내리세요", "이번엔 반대로, 눈은 계속 카메라를 봐 주세요"],
  ask: ["어느 사진이 더 마음에 드세요?", "점수를 계산하는 동안 골라 주세요. 다 고르면 결과를 보여 드려요"],
  done: ["다 찍었어요", "점수를 계산하고 있어요. 이제 움직여도 돼요"],
};

async function openCamera(id) {
  video.srcObject?.getTracks().forEach((t) => t.stop());
  const which = id ? { deviceId: { exact: id } } : { facingMode: "user" };
  video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { ...which, width: { ideal: 1280 }, height: { ideal: 720 } } });
  await video.play();
  await new Promise((r) => setTimeout(r, 1000)); // 켠 직후 1초는 노출이 안 맞아 아주 어둡다
}
// 가상 카메라(연결된 휴대폰·태블릿)가 섞여 있을 때만 진짜 카메라를 고른다. 이름은 카메라를 허용한 뒤에만 보인다
const isVirtual = (d) => /virtual|가상/i.test(d.label);
const cameras = async () => (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
const realCamera = (cams) => cams.some(isVirtual) ? cams.find((d) => d.label && !isVirtual(d))?.deviceId : undefined;
const cameraError = (e) => e.name === "NotAllowedError" ? "카메라가 막혀 있어요. 주소창의 카메라 아이콘에서 허용한 뒤 다시 눌러 주세요"
  : e.name === "NotFoundError" ? "카메라를 찾지 못했어요. 카메라를 연결한 뒤 다시 눌러 주세요"
  : "카메라를 열지 못했어요. 카메라를 쓰는 다른 앱을 끄고 다시 눌러 주세요";

async function startCamera() {
  $("start").disabled = true;
  try {
    const current = () => video.srcObject.getVideoTracks()[0].getSettings().deviceId;
    const known = realCamera(await cameras());
    try { await openCamera(known); } catch (e) {
      const real = realCamera(await cameras());
      if (known || !real) throw e;
      await openCamera(real);
    }
    const cams = await cameras(), real = realCamera(cams);
    if (real && isVirtual(cams.find((d) => d.deviceId === current()) ?? { label: "" })) await openCamera(real);
    $("camera").replaceChildren(...cams.map((d, i) => new Option(d.label || `카메라 ${i + 1}`, d.deviceId, false, d.deviceId === current())));
    $("camera").hidden = cams.length < 2;
  } catch (e) {
    $("start").disabled = false;
    $("loadtext").textContent = cameraError(e);
    return;
  }
  $("intro").hidden = true;
  $("selfiebox").hidden = true;
  begin(false);
}
function stopCamera() {
  running = false;
  video.srcObject?.getTracks().forEach((t) => t.stop());
  video.srcObject = null;
}
function begin(keep) {
  coach.reset(keep);
  document.body.className = "camera";
  $("live").hidden = true;
  best = null;
  stopMap?.();
  $("result").hidden = $("ask").hidden = true;
  $("guide").hidden = false;
  shownPhase = "";
  if (!running) { running = true; requestAnimationFrame(tick); }
}

let lastTime = -1;
function tick(now) {
  if (!running) return;
  requestAnimationFrame(tick);
  if (video.readyState < 2 || video.currentTime === lastTime) return;
  lastTime = video.currentTime;
  const w = video.videoWidth, h = video.videoHeight;
  if (frame.width !== w || frame.height !== h) { frame.width = overlay.width = w; frame.height = overlay.height = h; }
  fctx.drawImage(video, 0, 0);
  const face = coach.phase === "done" && !best ? null : parseFace(live.detectForVideo(frame, now), w, h); // 점수 계산 중에는 그래픽 장치를 비워 둔다
  const hint = coach.phase === "done" ? null : coach.hint(face);
  coach.add(() => rgbFromCanvas(fctx, w, h), face, detectStill, now);
  drawMesh(face, !hint);
  if (best) return guideAngle(face);
  showStep(hint);
  if (coach.phase === "done" && shownPhase !== "finishing") {
    shownPhase = "finishing";
    const asked = askPairs();
    coach.finish().then((r) => r && asked.then(() => showResult(r)), showError);
  }
}

function drawMesh(face, good) {
  const c = overlay.getContext("2d");
  c.clearRect(0, 0, overlay.width, overlay.height);
  if (!face || coach.phase === "done") return;
  c.lineWidth = overlay.width / 1400;
  c.strokeStyle = !good ? "#ffffff40" : coach.phase === "left" ? "#ff7a59" : coach.phase === "right" ? "#6d9bff" : "#ffffffb0";
  c.beginPath();
  for (const [i, j, k] of TRIS) { c.moveTo(face.lm[i][0], face.lm[i][1]); c.lineTo(face.lm[j][0], face.lm[j][1]); c.lineTo(face.lm[k][0], face.lm[k][1]); }
  c.stroke();
}
/** 결과가 나온 뒤 고른 각도까지 실시간 안내 */
function guideAngle(face) {
  const y = face && (best.tilt ? face.pitch - coach.base : face.yaw), [more, less] = best.tilt ? ["턱을 아래로", "턱을 위로"] : ["왼뺨이 보이게", "오른뺨이 보이게"];
  const text = !face ? "얼굴이 안 보여요" : y < best.lo ? `${more} ${Math.ceil(best.lo - y)}° 더` : y > best.hi ? `${less} ${Math.ceil(y - best.hi)}° 더` : "지금 이 각도예요";
  if ($("live").textContent !== text) $("live").textContent = text;
  $("live").classList.toggle("ok", !!face && y >= best.lo && y <= best.hi);
}
function showStep(hint) {
  const [t, d] = TEXT[$("ask").hidden ? coach.phase : "ask"];
  if ($("title").textContent !== t) $("title").textContent = t;
  const line = hint || d;
  if ($("detail").textContent !== line) $("detail").textContent = line;
  $("detail").classList.toggle("warn", !!hint);
  const p = { ...coach.progress(), score: coach.phase === "done" ? coach.scored / coach.jobs.length : 0 };
  for (const li of $("steps").children) {
    li.classList.toggle("on", li.dataset.k === coach.phase || (li.dataset.k === "score" && coach.phase === "done"));
    li.querySelector("b").style.width = 100 * p[li.dataset.k] + "%";
  }
}

// ---------------------------------------------------------------- 결과를 보기 전에 본인이 고르기
function photo(im) {
  const c = el("canvas");
  c.width = im.w; c.height = im.h;
  c.getContext("2d").putImageData(toImageData(im), 0, 0);
  return c;
}
/** 각도가 비슷한 왼얼·오얼 사진 짝을 순서와 좌우 반전을 섞어 보여 준다. 결과를 한 번 본 사람에게는 묻지 않는다 */
async function askPairs() {
  const box = $("ask"), { blind } = coach, asks = coach.sessions.length ? [] : coach.asks;
  for (const [i, [left, right]] of asks.entries()) {
    const mirrored = Math.random() < 0.5;
    const pick = await new Promise((ok) => {
      const button = (name, side, ...inside) => { const b = el("button"); b.append(...inside, name); b.onclick = () => ok(side); return b; };
      const order = [[left, "left"], [right, "right"]];
      if (Math.random() < 0.5) order.reverse();
      const row = el("div", mirrored ? "zones" : "zones plain");
      row.append(...order.map(([a, side], k) => button(`사진 ${k + 1}`, side, photo(a.crop))));
      box.replaceChildren(row, button("못 고르겠어요", null), el("span", "", `${i + 1} / ${asks.length}`));
      box.hidden = false;
    });
    blind.push({ left: left.shot, right: right.shot, pick, mirrored });
  }
  box.hidden = true;
}

// ---------------------------------------------------------------- 결과
const signed = (v) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(2);
function showResult(r) {
  const box = $("result"), none = Math.abs(r.z) < 0.5, sure = r.verdict.endsWith("사"), left = r.z >= 0;
  box.replaceChildren();
  box.className = none ? "" : left ? "left" : "right";
  const add = (...a) => box.appendChild(el(...a));
  add("h2", "", none ? "좌우 차이가 거의 없어요" : sure ? `당신은 ${r.verdict}입니다` : `${left ? "왼얼" : "오얼"} 쪽으로 조금 기울었어요`);
  const g = add("div", "gauge"), dot = g.appendChild(el("b"));
  dot.style.left = 96 - r.index_left * 0.92 + "%"; // 거울처럼 왼얼이 화면 왼쪽
  const ends = add("div", "ends");
  ends.append(el("span", "", "왼얼사"), el("span", "", none ? "" : `${left ? "왼얼" : "오얼"} 쪽 ${Math.abs(r.score).toFixed(0)}점`), el("span", "", "오얼사"));
  const picks = r.blind.filter((b) => b.pick), nl = picks.filter((b) => b.pick === "left").length, nr = picks.length - nl;
  if (picks.length) add("p", "note", `결과를 보기 전에 왼얼 ${nl}번, 오얼 ${nr}번 골랐어요.` + (!sure || nl === nr ? "" : nl > nr === left ? " 판정과 같은 쪽이에요." : " 판정과 다른 쪽이에요."));
  showZones(add, r);
  if (r.light_warning) add("p", "note", `빛이 ${r.light_warning}에서 더 밝게 들어왔어요. 앞에서 빛을 받고 한 번 더 재면 더 정확해요.`);
  const more = add("details");
  more.append(el("summary", "", "판정 근거"), el("p", "", "가운데가 0점, 양쪽 끝이 100점이에요. 90점부터 왼얼사·오얼사, 68점부터 약한 판정이고, 그보다 낮으면 판정하지 않아요. 아래 점수 차이의 +는 왼얼, −는 오얼이 유리하다는 뜻이에요. 빛이 반대쪽에서 오게 돌아앉아 한 번 더 재면 더 믿을 만해져요."));
  const ul = more.appendChild(el("ul"));
  for (const e of Object.values(r.evidence)) {
    const li = ul.appendChild(el("li", "ev"));
    li.append(el("span", "", e.name + (e.n > 1 ? ` (${e.n}회 합산)` : "")), el("span", "", `${signed(e.value)}점`));
  }
  more.append(el("p", "", "찍은 각도별 평균 점수"));
  drawCurve(more, r.curve);
  if (r.habit) more.append(el("p", "", `고른 셀카는 왼얼 ${r.selfie.n_left}장, 오얼 ${r.selfie.n_right}장, 정면 ${r.selfie.n_front}장이에요.`));
  const act = add("div", "actions"), btn = (t, c, f) => { const b = act.appendChild(el("button", c, t)); b.onclick = f; };
  btn("조명 바꿔 한 번 더", "main", () => begin(true));
  btn("다른 사람 재기", "", () => { coach.selfie = null; begin(false); });
  btn("결과 파일 저장", "", () => save(r));
  $("guide").hidden = true;
  box.hidden = false;
  document.body.className = "result";
  $("live").hidden = !best;
  const clear = Object.values(r.regions).filter((q) => q.clear).length;
  $("mapnote").hidden = false;
  $("mapnote").textContent = !Object.keys(r.regions).length ? "좌우를 비슷한 각도로 돌린 사진이 없어 부위를 비교하지 못했어요."
    : clear ? "색이 있는 쪽이 더 좋은 점수를 받은 부위예요. 회색은 차이가 작거나 판단하지 않은 곳이에요. 끌어서 돌려 보세요."
    : "부위별 차이가 모두 작아 색을 칠하지 않았어요. 끌어서 돌려 보세요.";
  stopMap = faceMap($("map"), $("labels"), r.shape, r.regions);
}
/** 내 각도 지도: 구간별 내 사진과 내 평균 대비 점수. 누르면 그 각도로 안내 */
function showZones(add, r) {
  const buttons = [], good = (zs) => zs.filter((z) => z.tag === "추천" || z.tag === "후보").sort((a, b) => b.gain - a.gain);
  const degrees = (z) => { const [a, b] = [Math.abs(z.lo), Math.abs(z.hi)].sort((p, q) => p - q); return z.lo < 0 && z.hi > 0 ? "" : `${a}~${b}°`; };
  best = good(r.zones)[0] ?? good(r.tilts)[0] ?? null;
  for (const [title, zs, thumbs] of [["좌우 각도", r.zones, coach.thumbs], ["위아래 각도", r.tilts, coach.tiltThumbs]]) {
    const up = good(zs);
    add("h3", "", title);
    add("p", "big", up.length ? `${up[0].tag}: ${up.map((z) => `${z.name} ${degrees(z)}`.trim()).join(", ")}` : "각도에 따른 차이가 작아요");
    const row = add("div", "zones");
    zs.forEach((z, k) => {
      const b = row.appendChild(el("button"));
      b.append(photo(thumbs[k].crop), el("span", "", z.name), el("span", "", degrees(z) || "0°"), el("b", "", signed(z.gain)), el("em", up.includes(z) ? "up" : "", z.tag));
      b.setAttribute("aria-pressed", z === best);
      buttons.push(b);
      b.onclick = () => {
        best = z;
        $("live").hidden = false;
        for (const o of buttons) o.setAttribute("aria-pressed", o === b);
      };
    });
  }
  add("p", "hint", "숫자는 그 줄의 내 평균보다 몇 점 높은지예요. 위아래는 정면을 볼 때와의 차이예요. 사진을 누르면 그 각도로 안내해요."
    + (r.n_sessions < 2 ? " 한 번 더 재서 똑같이 나오면 후보가 추천으로 바뀌어요." : ""));
  if (r.dark) add("p", "note", "얼굴이 어둡게 찍혀 추천을 정하지 않았어요. 밝은 곳에서 다시 재 주세요.");
}
function drawCurve(box, curve) {
  const NS = "http://www.w3.org/2000/svg", W = 400, H = 130;
  const s = document.createElementNS(NS, "svg");
  s.id = "curve"; s.setAttribute("viewBox", `0 0 ${W} ${H}`); s.setAttribute("role", "img");
  s.setAttribute("aria-label", "각도별 점수: " + curve.map(([y, v]) => `${y > 0 ? "왼얼" : "오얼"} ${Math.abs(y)}도 ${v.toFixed(2)}점`).join(", "));
  const node = (t, a, text) => { const n = document.createElementNS(NS, t); for (const k in a) n.setAttribute(k, a[k]); if (text) n.textContent = text; s.appendChild(n); };
  const vs = curve.map((c) => c[1]), lo = Math.min(...vs), hi = Math.max(...vs), X = (y) => W / 2 - (y / 40) * (W / 2 - 14), Y = (v) => 92 - ((v - lo) / Math.max(hi - lo, 0.05)) * 66;
  node("line", { x1: W / 2, x2: W / 2, y1: 14, y2: 104, stroke: "var(--line)", "stroke-width": 2 });
  for (const sg of [-1, 1]) {
    const p = curve.filter(([y]) => y * sg > 0), col = sg > 0 ? "var(--left)" : "var(--right)";
    node("polyline", { points: p.map(([y, v]) => `${X(y)},${Y(v)}`).join(" "), fill: "none", stroke: col, "stroke-width": 3 });
    p.forEach(([y, v]) => node("circle", { cx: X(y), cy: Y(v), r: 5, fill: col }));
    const top = p.reduce((a, b) => (b[1] > a[1] ? b : a));
    node("text", { x: X(top[0]), y: Y(top[1]) - 10, "text-anchor": "middle" }, top[1].toFixed(2));
  }
  node("text", { x: 4, y: 124 }, "왼얼 많이 돌림");
  node("text", { x: W / 2, y: 124, "text-anchor": "middle" }, "정면");
  node("text", { x: W - 4, y: 124, "text-anchor": "end" }, "오얼 많이 돌림");
  box.appendChild(s);
}
function save(r) {
  const a = el("a"), d = new Date(), p = (n) => String(n).padStart(2, "0");
  a.href = URL.createObjectURL(new Blob([JSON.stringify({ ...r, shape: undefined }, null, 1)], { type: "application/json" }));
  a.download = `khuda_result_${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}_${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
function showError(e) {
  console.error(e);
  running = false;
  $("result").hidden = $("ask").hidden = true;
  $("guide").hidden = false;
  $("title").textContent = "문제가 생겼어요";
  $("detail").textContent = `${e.message || e}. 새로고침한 뒤 다시 해 보세요.`;
}

// ---------------------------------------------------------------- 셀카 분석
$("selfies").onchange = async ({ target }) => {
  const files = [...target.files], rows = [], out = $("selfietext"), cv = document.createElement("canvas");
  if (!files.length) return;
  $("start").disabled = target.disabled = true;
  let bad = 0;
  for (const [i, f] of files.entries()) {
    out.textContent = `셀카 분석 중 ${i + 1} / ${files.length}`;
    try {
      const b = await createImageBitmap(f), k = Math.min(1, 1600 / Math.max(b.width, b.height));
      cv.width = Math.round(b.width * k); cv.height = Math.round(b.height * k);
      const c = cv.getContext("2d", { willReadFrequently: true });
      if ($("mirrored").checked) { c.translate(cv.width, 0); c.scale(-1, 1); }
      c.drawImage(b, 0, 0, cv.width, cv.height);
      const im = rgbFromCanvas(c, cv.width, cv.height), face = detectStill(im);
      if (!face) { bad++; continue; }
      rows.push({ yaw: face.yaw, s: await coach.scoreCrop(alignCrop(im, face.lm)) });
    } catch (e) { console.warn(f.name, e); bad++; }
  }
  const s = selfieStats(rows);
  coach.selfie = rows.length ? s : null;
  out.textContent = `왼얼 ${s.n_left}장, 오얼 ${s.n_right}장, 정면 ${s.n_front}장` + (bad ? `, 얼굴을 못 읽은 사진 ${bad}장` : "")
    + (s.diff === undefined ? ". 왼얼과 오얼이 각각 2장 이상이어야 근거로 쓰여요" : ". 판정에 함께 쓸게요");
  $("start").disabled = target.disabled = false;
  target.value = "";
};

// ---------------------------------------------------------------- 시작
$("start").onclick = startCamera;
$("camera").onchange = ({ target }) => openCamera(target.value).then(() => begin(false), (e) => showError(new Error(cameraError(e))));
addEventListener("pagehide", stopCamera);
(async () => {
  await isolate();
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("이 브라우저는 카메라를 쓸 수 없어요. 크롬이나 엣지에서 열어 주세요");
    if (/Android|iPhone|iPad/.test(navigator.userAgent)) { // 휴대폰 데이터로 140MB 를 묻지 않고 쓰지 않는다
      $("loadtext").textContent = "처음 한 번만 약 140MB를 받아요. 와이파이에서 눌러 주세요";
      await new Promise((ok) => Object.assign($("start"), { disabled: false, textContent: "모델 받기", onclick: ok }));
      Object.assign($("start"), { disabled: true, textContent: "모델 받는 중", onclick: startCamera });
    }
    const r = await fetch("model/side_data.json");
    if (!r.ok) throw new Error("모델 파일을 받지 못했어요");
    const data = await r.json();
    setCanonical(data.canonical);
    stopMap = faceMap($("map"), $("labels"), data.canonical.vertices);
    startScorer(data.check);
    const [info] = await Promise.all([modelLoaded, loadFace()]);
    coach = new Coach(data, embed);
    console.log("점수 모델:", info.backend, "코어", info.threads);
    document.body.dataset.backend = info.backend;
    $("load").hidden = true;
    $("loadtext").textContent = info.backend === "webgpu" ? "준비됐어요" : "준비됐어요. 이 컴퓨터는 점수 계산에 시간이 조금 걸릴 수 있어요";
    $("start").textContent = "카메라 켜고 시작";
    $("start").disabled = $("selfies").disabled = false;
  } catch (e) {
    console.error(e);
    $("load").hidden = true;
    $("start").textContent = "준비 실패";
    $("loadtext").textContent = `${e.message || e}. 최신 크롬이나 엣지에서 새로고침해 주세요.`;
  }
})();
