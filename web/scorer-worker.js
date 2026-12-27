// 점수 모델(CLIP ViT-B/16 이미지 인코더)을 브라우저 안에서 돌리는 워커.
// 가중치는 int8 로 줄여 저장했고, 여기서 실수로 풀어서 쓴다. WebGPU 가 없거나 결과가 이상하면 CPU(WASM)로 돈다.
import * as ort from "./lib/ort.webgpu.min.mjs";

const SIZE = 224, DIM = 512;
const MEAN = [0.48145466, 0.4578275, 0.40821073], STD = [0.26862954, 0.26130258, 0.27577711];
let session;

async function loadWeights() {
  const man = await (await fetch("model/clip_weights.json")).json();
  const raw = new Uint8Array(man.bytes);
  let off = 0;
  for (const p of man.parts) {
    const r = await fetch("model/" + p);
    if (!r.ok) throw new Error(`모델 파일을 받지 못함 (${p}, ${r.status})`);
    const rd = r.body.getReader();
    for (;;) {
      const { done, value } = await rd.read();
      if (done) break;
      raw.set(value, off);
      off += value.length;
      postMessage({ type: "progress", loaded: off, total: man.bytes });
    }
  }
  if (off !== man.bytes) throw new Error("모델 파일이 덜 받아짐");
  const out = new Float32Array(man.float_bytes / 4);
  for (const t of man.tensors) {
    const dst = out.subarray(t.foff / 4, t.foff / 4 + t.size);
    if (t.type === "f32") {
      dst.set(new Float32Array(raw.buffer, t.off, t.size));
    } else { // 64개 묶음마다 배율 하나
      const nb = t.size / 64, s = new Float32Array(raw.buffer, t.off, nb);
      const w = new Int8Array(raw.buffer, t.off + nb * 4, t.size);
      for (let b = 0, i = 0; b < nb; b++) for (let k = 0; k < 64; k++, i++) dst[i] = w[i] * s[b];
    }
  }
  return new Uint8Array(out.buffer);
}

async function create(ep, graph, weights) {
  return ort.InferenceSession.create(graph, {
    executionProviders: [ep], externalData: [{ path: "weights.f32", data: weights }],
  });
}

// images: 224x224 RGB(Uint8) 여러 장 → 길이 1로 맞춘 임베딩
async function embed(images) {
  const n = images.length, P = SIZE * SIZE, x = new Float32Array(n * 3 * P);
  images.forEach((im, j) => {
    for (let c = 0; c < 3; c++) {
      const o = (j * 3 + c) * P;
      for (let i = 0; i < P; i++) x[o + i] = (im[i * 3 + c] / 255 - MEAN[c]) / STD[c];
    }
  });
  const e = (await session.run({ x: new ort.Tensor("float32", x, [n, 3, SIZE, SIZE]) })).e.data;
  return images.map((_, j) => {
    const v = Float32Array.from(e.subarray(j * DIM, (j + 1) * DIM));
    const l = Math.hypot(...v);
    return v.map((a) => a / l);
  });
}

export function testImage() {
  const im = new Uint8Array(SIZE * SIZE * 3);
  for (let y = 0, i = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) {
    im[i++] = x; im[i++] = y; im[i++] = (x * y) >> 8;
  }
  return im;
}

async function init({ threads, check, forceCpu }) {
  const gpu = !forceCpu && self.navigator.gpu && await navigator.gpu.requestAdapter().catch(() => null);
  ort.env.wasm.wasmPaths = new URL("lib/", self.location.href).href;
  ort.env.wasm.numThreads = gpu ? 1 : threads; // 그래픽 장치로 계산할 때 여러 코어는 더 느리고, 멈추는 브라우저도 있다
  ort.env.logLevel = "error";
  const [graph, weights] = await Promise.all([
    fetch("model/clip_graph.onnx").then((r) => r.arrayBuffer()).then((b) => new Uint8Array(b)), loadWeights()]);
  postMessage({ type: "status", text: "점수 모델 준비 중" });
  const works = async () => {
    const [e] = await embed([testImage()]);
    let dot = 0;
    for (let i = 0; i < DIM; i++) dot += e[i] * check[i];
    return dot > 0.999;
  };
  let backend = "cpu";
  if (gpu) {
    try {
      session = await create("webgpu", graph, weights);
      if (await works()) backend = "webgpu";
      else await session.release();
    } catch (e) { console.warn("WebGPU 사용 불가, CPU 로 전환", e); }
  }
  if (backend === "cpu") {
    session = await create("wasm", graph, weights);
    if (!(await works())) throw new Error("이 브라우저에서 점수 모델이 올바르게 계산되지 않음");
  }
  postMessage({ type: "ready", backend, threads: ort.env.wasm.numThreads });
}

let chain = Promise.resolve(); // 한 번에 하나씩 계산
self.onmessage = ({ data }) => {
  chain = chain.then(async () => {
    try {
      if (data.type === "init") await init(data);
      else postMessage({ type: "embed", id: data.id, embeddings: await embed(data.images) });
    } catch (e) {
      postMessage({ type: "error", id: data.id, text: e.message || String(e) });
    }
  });
};
