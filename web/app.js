// 화면·카메라·모델 연결. 계산은 face.js(얼굴), coach.js(판정), scorer-worker.js(점수 모델).
import { FaceLandmarker } from "./lib/vision_bundle.mjs";
import { alignCrop, parseFace, rgbFromCanvas, setCanonical, toImageData } from "./face.js";
import { Coach, selfieStats } from "./coach.js";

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
let running = false, shownPhase = "";
const TEXT = {
  front: ["정면을 보세요", "카메라를 똑바로 보고 무표정으로 잠깐 멈춰 주세요"],
  left: ["왼뺨이 보이게 천천히 돌리세요", "화면 속 얼굴이 오른쪽을 보게, 살짝부터 많이까지 여러 각도로"],
  right: ["오른뺨이 보이게 천천히 돌리세요", "이번엔 반대쪽으로, 아까와 비슷한 각도까지"],
  done: ["다 찍었어요", "점수를 계산하고 있어요. 이제 움직여도 돼요"],
};

async function startCamera() {
  $("start").disabled = true;
  try {
    video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } } });
  } catch (e) {
    $("start").disabled = false;
    $("loadtext").textContent = e.name === "NotAllowedError" ? "카메라가 막혀 있어요. 주소창의 카메라 아이콘에서 허용한 뒤 다시 눌러 주세요"
      : e.name === "NotFoundError" ? "카메라를 찾지 못했어요. 카메라를 연결한 뒤 다시 눌러 주세요"
      : "카메라를 열지 못했어요. 카메라를 쓰는 다른 앱을 끄고 다시 눌러 주세요";
    return;
  }
  await video.play();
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
  $("result").hidden = true;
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
  const face = parseFace(live.detectForVideo(frame, now), w, h);
  const hint = coach.phase === "done" ? null : coach.hint(face);
  coach.add(() => rgbFromCanvas(fctx, w, h), face, detectStill, now);
  drawBox(face, !hint);
  showStep(hint);
  if (coach.phase === "done" && shownPhase !== "finishing") {
    shownPhase = "finishing";
    coach.finish().then((r) => r && showResult(r), showError);
  }
}

function drawBox(face, good) {
  const c = overlay.getContext("2d");
  c.clearRect(0, 0, overlay.width, overlay.height);
  if (!face || coach.phase === "done") return;
  const xs = face.lm.map((p) => p[0]), ys = face.lm.map((p) => p[1]);
  const x = Math.min(...xs), y = Math.min(...ys);
  c.lineWidth = overlay.width / 200;
  c.strokeStyle = !good ? "#a89a8a" : coach.phase === "left" ? "#f2802b" : coach.phase === "right" ? "#3f8fe8" : "#fbf4e6";
  c.beginPath();
  c.roundRect(x, y, Math.max(...xs) - x, Math.max(...ys) - y, overlay.width / 40);
  c.stroke();
}
function showStep(hint) {
  const [t, d] = TEXT[coach.phase];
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

// ---------------------------------------------------------------- 결과
const signed = (v) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(2);
function showResult(r) {
  const box = $("result"), none = r.verdict === "차이 거의 없음", left = r.index_left >= 50;
  box.replaceChildren();
  box.className = none ? "" : left ? "left" : "right";
  const add = (...a) => box.appendChild(el(...a));
  add("h2", "", none ? "좌우 차이가 거의 없어요" : `당신은 ${r.verdict}입니다`);
  const g = add("div", "gauge"), dot = g.appendChild(el("b"));
  dot.style.left = 4 + r.index_left * 0.92 + "%";
  const ends = add("div", "ends");
  ends.append(el("span", "", "오얼사 0"), el("span", "", `왼얼 우세 지수 ${r.index_left.toFixed(0)}`), el("span", "", "100 왼얼사"));
  if (r.best_angle) {
    const b = r.best_angle;
    add("h3", "", "추천 각도");
    add("p", "", `${b.cheek}이 보이게 ${b.from.toFixed(0)}~${b.to.toFixed(0)}° 돌릴 때 점수가 가장 높았어요`);
  }
  add("h3", "", "각도별 점수");
  drawCurve(box, r.curve);
  add("h3", "", "판정 근거 (+는 왼얼, −는 오얼이 유리)");
  const ul = add("ul");
  for (const e of Object.values(r.evidence)) {
    const li = ul.appendChild(el("li", "ev"));
    li.append(el("span", "", e.name + (e.n > 1 ? ` (${e.n}회 합산)` : "")), el("span", "", `${signed(e.value)}점`));
  }
  if (r.reasons.length) {
    add("h3", "", "좌우가 다르게 보인 점");
    const u = add("ul");
    for (const q of r.reasons) {
      const li = u.appendChild(el("li"));
      li.append(el("span", "tag " + (q.side === "왼쪽" ? "l" : "r"), q.side + " 유리 "), q.text);
    }
  }
  if (r.habit) add("p", "note", `고른 셀카는 왼얼 ${r.selfie.n_left}장, 오얼 ${r.selfie.n_right}장, 정면 ${r.selfie.n_front}장이에요.`);
  if (r.light_warning) add("p", "note", `빛이 ${r.light_warning}에서 더 밝게 들어왔어요. 보정은 했지만, 앞에서 빛을 받고 한 번 더 재면 더 정확해요.`);
  add("p", "note", "한 번 잰 결과는 조명에 흔들려요. 자리나 조명을 바꿔 2~3번 재면 결과가 합쳐져 더 믿을 만해져요.");
  const act = add("div", "actions"), btn = (t, c, f) => { const b = act.appendChild(el("button", c, t)); b.onclick = f; };
  btn("조명 바꿔 한 번 더", "main", () => begin(true));
  btn("다른 사람 재기", "", () => { coach.selfie = null; begin(false); });
  btn("결과 파일 저장", "", () => save(r));
  $("guide").hidden = true;
  box.hidden = false;
  box.scrollIntoView({ block: "nearest" });
}
function drawCurve(box, curve) {
  const NS = "http://www.w3.org/2000/svg", W = 400, H = 130;
  const s = document.createElementNS(NS, "svg");
  s.id = "curve"; s.setAttribute("viewBox", `0 0 ${W} ${H}`); s.setAttribute("role", "img");
  s.setAttribute("aria-label", "각도별 점수: " + curve.map(([y, v]) => `${y > 0 ? "왼얼" : "오얼"} ${Math.abs(y)}도 ${v.toFixed(2)}점`).join(", "));
  const node = (t, a, text) => { const n = document.createElementNS(NS, t); for (const k in a) n.setAttribute(k, a[k]); if (text) n.textContent = text; s.appendChild(n); };
  const vs = curve.map((c) => c[1]), lo = Math.min(...vs), hi = Math.max(...vs), X = (y) => W / 2 + (y / 40) * (W / 2 - 14), Y = (v) => 92 - ((v - lo) / Math.max(hi - lo, 0.05)) * 66;
  node("line", { x1: W / 2, x2: W / 2, y1: 14, y2: 104, stroke: "var(--line)", "stroke-width": 2 });
  for (const sg of [-1, 1]) {
    const p = curve.filter(([y]) => y * sg > 0), col = sg > 0 ? "var(--left)" : "var(--right)";
    node("polyline", { points: p.map(([y, v]) => `${X(y)},${Y(v)}`).join(" "), fill: "none", stroke: col, "stroke-width": 3 });
    p.forEach(([y, v]) => node("circle", { cx: X(y), cy: Y(v), r: 5, fill: col }));
    const top = p.reduce((a, b) => (b[1] > a[1] ? b : a));
    node("text", { x: X(top[0]), y: Y(top[1]) - 10, "text-anchor": "middle" }, top[1].toFixed(2));
  }
  node("text", { x: 4, y: 124 }, "오얼 많이 돌림");
  node("text", { x: W / 2, y: 124, "text-anchor": "middle" }, "정면");
  node("text", { x: W - 4, y: 124, "text-anchor": "end" }, "왼얼 많이 돌림");
  box.appendChild(s);
}
function save(r) {
  const a = el("a"), d = new Date(), p = (n) => String(n).padStart(2, "0");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(r, null, 1)], { type: "application/json" }));
  a.download = `khuda_result_${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}_${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
function showError(e) {
  console.error(e);
  running = false;
  $("result").hidden = true;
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
addEventListener("pagehide", stopCamera);
(async () => {
  await isolate();
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("이 브라우저는 카메라를 쓸 수 없어요. 크롬이나 엣지에서 열어 주세요");
    const r = await fetch("model/side_data.json");
    if (!r.ok) throw new Error("모델 파일을 받지 못했어요");
    const data = await r.json();
    setCanonical(data.canonical);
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
