// emotionDetecter live: face detection (MediaPipe) -> alignment -> emotion model (ONNX Runtime Web).
// Everything runs in the browser; no frame ever leaves the device.
import { FaceDetector, FaceLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.1.0/vision_bundle.mjs";
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.30.0/dist/ort.all.min.mjs";
import { COLORS, LiveMesh, faceCount, reducedMotion } from "./mesh.js?v=31";

const INK = "#0d0e10", FG = "#f2f3f4";

const MEDIAPIPE = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.1.0/wasm";
const DETECTOR_MODEL =
  "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite";
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.30.0/dist/";

const SUPERSAMPLE = 4;     // faces are cut out at 4x and box-averaged down, like a camera sensor would
const SMOOTH_MS = 300;     // time constant of the probability smoothing
const TRACK_TTL_MS = 600;  // forget a face that has not been seen for this long
const MIN_SCORE = 0.5;     // face detector confidence
const MAX_FACES = 6;
const MIN_FACE_PX = 28;    // smaller faces carry too little detail to read an expression
const VERIFY_MS = 1000;    // re-check each tracked face with the landmark model this often
const MIN_HITS = 2;        // a live face must appear in 2 frames before it gets a label
const UNSURE_BELOW = 0.4;  // below this confidence the app says "unsure" instead of guessing
const MAX_YAW = 0.55;      // heads turned further than this are too sideways to judge
const LANDMARKER_MODEL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

const $ = (id) => document.getElementById(id);
const ui = {
  video: $("video"), still: $("still"), overlay: $("overlay"), viewport: $("viewport"), notice: $("notice"),
  camera: $("camera"), file: $("file"), smooth: $("smooth"), showCrops: $("showCrops"), stats: $("stats"),
  models: $("models"), bars: $("bars"), crops: $("crops"), cropsRow: $("cropsRow"), people: $("people"),
  live: $("live"), intro: $("intro"), readout: $("readout"), word: $("word"), sub: $("sub"), snap: $("snap"),
  moods: $("moods"), ribbon: $("ribbon"), loading: $("loading"), loadText: $("loadText"), loadBar: $("loadBar"),
  loadPct: $("loadPct"), loadNote: $("loadNote"), pill: $("loadPill"),
};
const state = {
  manifest: null, model: null, sessions: new Map(), detectors: {}, mode: "idle", stream: null,
  tracks: [], nextId: 1, busy: false, fps: 0, lastTick: 0, inferMs: 0, faces: 0, photo: null,
};

// ---------------------------------------------------------------- alignment (same math as src/align.py)

// Least-squares similarity transform (scale, rotation, translation) mapping src points onto dst points.
// Returned as canvas setTransform() arguments: x' = a*x + c*y + e, y' = b*x + d*y + f.
export function fitSimilarity(src, dst) {
  const n = src.length;
  let sx = 0, sy = 0, dx = 0, dy = 0;
  for (let i = 0; i < n; i++) { sx += src[i][0]; sy += src[i][1]; dx += dst[i][0]; dy += dst[i][1]; }
  sx /= n; sy /= n; dx /= n; dy /= n;
  let num = 0, cross = 0, varSrc = 0;
  for (let i = 0; i < n; i++) {
    const px = src[i][0] - sx, py = src[i][1] - sy, qx = dst[i][0] - dx, qy = dst[i][1] - dy;
    num += px * qx + py * qy;
    cross += px * qy - py * qx;
    varSrc += px * px + py * py;
  }
  const c = num / varSrc, s = cross / varSrc;  // scale*cos, scale*sin
  return { a: c, b: s, c: -s, d: c, e: dx - (c * sx - s * sy), f: dy - (s * sx + c * sy) };
}

const work = document.createElement("canvas");
const workCtx = work.getContext("2d", { willReadFrequently: true });

// Training (OpenCV) extends the image border outward when a crop reaches past the edge.
// Do the same here: copy the image onto a larger canvas and stretch its outermost pixels.
function replicatePad(source, width, height, pad) {
  const c = document.createElement("canvas");
  c.width = width + 2 * pad;
  c.height = height + 2 * pad;
  const ctx = c.getContext("2d");
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(source, pad, pad, width, height);
  ctx.drawImage(source, 0, 0, 1, height, 0, pad, pad, height);                        // left
  ctx.drawImage(source, width - 1, 0, 1, height, pad + width, pad, pad, height);      // right
  ctx.drawImage(c, 0, pad, c.width, 1, 0, 0, c.width, pad);                           // top
  ctx.drawImage(c, 0, pad + height - 1, c.width, 1, 0, pad + height, c.width, pad);   // bottom
  return c;
}

// Source-image area a crop needs: the template square mapped back through the alignment.
function cropReach(m, size) {
  const det = m.a * m.d - m.b * m.c;
  return [[0, 0], [size, 0], [0, size], [size, size]].map(([x, y]) => {
    const u = x - m.e, v = y - m.f;
    return [(m.d * u - m.c * v) / det, (-m.b * u + m.a * v) / det];
  });
}

// Cut one face out of `source`, aligned to the model's template. Returns size*size gray values (0-255).
// Training used OpenCV (pixel centers at integer coordinates); the half-pixel shifts below make the
// browser sample exactly the same spots.
export function extractFace(source, keypoints, model) {
  const S = model.size, K = SUPERSAMPLE, big = S * K;
  let m = fitSimilarity(keypoints, model.template);
  const width = source.videoWidth || source.width, height = source.videoHeight || source.height;
  const reach = cropReach(m, S);
  const overflow = Math.max(0, ...reach.map(([x, y]) => Math.max(-x, -y, x - width, y - height)));
  if (overflow > 0) {
    const pad = Math.ceil(overflow) + 2;
    source = replicatePad(source, width, height, pad);
    m = fitSimilarity(keypoints.map(([x, y]) => [x + pad, y + pad]), model.template);
  }
  work.width = big;
  work.height = big;
  workCtx.fillStyle = "#808080";
  workCtx.fillRect(0, 0, big, big);
  workCtx.imageSmoothingEnabled = true;
  workCtx.imageSmoothingQuality = "medium";
  workCtx.setTransform(m.a * K, m.b * K, m.c * K, m.d * K,
    (m.e - 0.5 * (m.a + m.c) + 0.5) * K, (m.f - 0.5 * (m.b + m.d) + 0.5) * K);
  workCtx.drawImage(source, 0, 0);
  workCtx.setTransform(1, 0, 0, 1, 0, 0);
  const px = workCtx.getImageData(0, 0, big, big).data;
  const gray = new Float32Array(S * S);
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      let sum = 0;
      for (let j = 0; j < K; j++) {
        let i = ((y * K + j) * big + x * K) * 4;
        for (let k = 0; k < K; k++, i += 4) sum += 0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2];
      }
      gray[y * S + x] = sum / (K * K);
    }
  }
  return gray;
}

// ---------------------------------------------------------------- model

// Download a model file, reporting how much has arrived.
async function download({ file: url, bytes: total }, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url} could not be downloaded (${res.status})`);
  const reader = res.body.getReader(), parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    onProgress(got, total || got);
  }
  const bytes = new Uint8Array(got);
  let at = 0;
  for (const part of parts) { bytes.set(part, at); at += part.length; }
  return bytes;
}

// The loading card on the stage, and a small copy of it for people who have scrolled away.
function showLoading(title, note = "", share = 0) {
  const pct = `${Math.round(Math.min(1, share) * 100)}%`;
  ui.live.toggleAttribute("data-loading", Boolean(title));
  ui.loading.hidden = !title;
  ui.pill.hidden = !title || state.stageVisible !== false;
  if (!title) return;
  ui.live.style.setProperty("--load", pct);
  ui.loadPct.textContent = pct;
  ui.loadText.textContent = title;
  ui.loadNote.textContent = note;
  ui.loadBar.setAttribute("aria-valuenow", parseInt(pct, 10));
  ui.pill.textContent = `${title}, ${pct}`;
}
const mb = (n) => (n / 1e6).toFixed(0);

// First visit: the emotion model is most of the wait, the face finder's four parts are the rest.
const boot = { got: 0, total: 1, parts: 0 };
function showBoot() {
  if (state.ready) return;
  const share = 0.85 * Math.min(1, boot.got / boot.total) + 0.15 * (boot.parts / 4);
  const note = boot.got < boot.total ? `${mb(boot.got)} of ${mb(boot.total)} MB. Next time it opens much faster.` : "Downloaded. Starting it up.";
  showLoading("Loading the model", note, Math.min(0.99, share));
}

async function loadSession(entry, onProgress) {
  if (!state.sessions.has(entry.version)) {
    const bytes = await download(entry, onProgress);
    let session, backend = "WebGPU";
    try {
      if (!navigator.gpu) throw new Error("no WebGPU");
      session = await ort.InferenceSession.create(bytes, { executionProviders: ["webgpu"] });
    } catch {
      backend = "WASM";
      session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
    }
    state.sessions.set(entry.version, { session, backend });
  }
  return state.sessions.get(entry.version);
}

const softmax = (z, o) => {
  let max = -Infinity;
  for (let k = 0; k < 7; k++) max = Math.max(max, z[o + k]);
  const e = Array.from({ length: 7 }, (_, k) => Math.exp(z[o + k] - max));
  const sum = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / sum);
};

// ONNX Runtime allows one run at a time, but the camera and the video analysis can overlap: queue them.
let modelQueue = Promise.resolve();
function runModel(session, inputs) {
  const run = modelQueue.then(() => session.run(inputs));
  modelQueue = run.catch(() => {});
  return run;
}

// Classify aligned crops; every face is also classified mirrored and the two answers averaged.
async function classify(crops, model) {
  const S = model.size, plane = S * S, n = crops.length;
  const data = new Float32Array(2 * n * plane);
  crops.forEach((g, i) => {
    const o = 2 * i * plane, of = o + plane;
    for (let y = 0; y < S; y++) {
      for (let x = 0; x < S; x++) {
        const v = (g[y * S + x] / 255 - model.mean) / model.std;
        data[o + y * S + x] = v;
        data[of + y * S + (S - 1 - x)] = v;
      }
    }
  });
  const t0 = performance.now();
  const out = await runModel(model.session, { input: new ort.Tensor("float32", data, [2 * n, 1, S, S]) });
  state.inferMs = 0.8 * state.inferMs + 0.2 * (performance.now() - t0);
  const z = out.logits.data;
  return crops.map((_, i) => {
    const a = softmax(z, 14 * i), b = softmax(z, 14 * i + 7);
    return a.map((p, k) => (p + b[k]) / 2);
  });
}

// ---------------------------------------------------------------- finding real faces

const iou = (p, q) => {
  const x1 = Math.max(p[0], q[0]), y1 = Math.max(p[1], q[1]);
  const x2 = Math.min(p[0] + p[2], q[0] + q[2]), y2 = Math.min(p[1] + p[3], q[1] + q[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  return inter / (p[2] * p[3] + q[2] * q[3] - inter);
};

// Same rule as src/align.py plausible(): the keypoints must be laid out like a face.
function plausible(kp, box) {
  const [re, le, nose, mouth] = kp;
  const eye = Math.hypot(le[0] - re[0], le[1] - re[1]);
  const mid = [(le[0] + re[0]) / 2, (le[1] + re[1]) / 2];
  const size = Math.max(box[2], box[3]);
  return eye > 0.12 * size && eye < 0.9 * size
    && Math.hypot(mouth[0] - mid[0], mouth[1] - mid[1]) > 0.4 * eye
    && Math.hypot(nose[0] - mid[0], nose[1] - mid[1]) < 1.5 * eye;
}

function toCandidates(detections, width, height) {
  return detections
    .filter((d) => d.categories[0].score >= MIN_SCORE && d.keypoints.length >= 4)
    .map((d) => ({
      box: [d.boundingBox.originX, d.boundingBox.originY, d.boundingBox.width, d.boundingBox.height],
      kp: d.keypoints.slice(0, 4).map((k) => [k.x * width, k.y * height]),
      score: d.categories[0].score,
    }))
    .filter((f) => f.box[2] >= MIN_FACE_PX && plausible(f.kp, f.box));
}

// Second opinion: cut out the area around a candidate and ask MediaPipe's 478-point face
// landmark model whether there really is a face there. Posters, toys, patterns, ears and
// other look-alikes usually fail this. Also estimates how far the head is turned (yaw).
const verifyCanvas = document.createElement("canvas");
verifyCanvas.width = verifyCanvas.height = 256;
const verifyCtx = verifyCanvas.getContext("2d", { willReadFrequently: true });

function verifyFace(source, box) {
  const side = 2.2 * Math.max(box[2], box[3]);
  const cx = box[0] + box[2] / 2, cy = box[1] + box[3] / 2;
  verifyCtx.setTransform(1, 0, 0, 1, 0, 0);
  verifyCtx.fillStyle = "#808080";
  verifyCtx.fillRect(0, 0, 256, 256);
  verifyCtx.drawImage(source, cx - side / 2, cy - side / 2, side, side, 0, 0, 256, 256);
  const result = state.landmarker.detect(verifyCanvas);
  for (const lm of result.faceLandmarks) {
    const xs = lm.map((p) => p.x), ys = lm.map((p) => p.y);
    const w = Math.max(...xs) - Math.min(...xs), mx = (Math.max(...xs) + Math.min(...xs)) / 2;
    const my = (Math.max(...ys) + Math.min(...ys)) / 2;
    // the face we were asked about sits in the middle of the cut-out at about 1/2.2 of its size
    if (Math.abs(mx - 0.5) < 0.2 && Math.abs(my - 0.5) < 0.22 && w > 0.2 && w < 0.85) {
      const nose = lm[1], left = lm[263], right = lm[33];
      const eyes = Math.hypot(left.x - right.x, left.y - right.y);
      return { ok: true, yaw: (nose.x - (left.x + right.x) / 2) / Math.max(eyes, 1e-6) };
    }
  }
  return { ok: false, yaw: 0 };
}

// Third opinion: the face gate, a small CNN trained to tell human faces from animals,
// cartoons and emoji (scripts/train_gate.py). It looks at the same aligned crop as the
// emotion model. Without web/models/gate.onnx this check is skipped.
async function gatePasses(source, faces) {
  if (!state.gate || !faces.length) return faces.map(() => true);
  const g = state.gate, S = g.size, plane = S * S;
  const data = new Float32Array(faces.length * plane);
  faces.forEach((f, i) => {
    const crop = extractFace(source, f.kp, g);
    for (let j = 0; j < plane; j++) data[i * plane + j] = (crop[j] / 255 - g.mean) / g.std;
  });
  const out = await runModel(g.session, { input: new ort.Tensor("float32", data, [faces.length, 1, S, S]) });
  return Array.from(out.logit.data, (z) => 1 / (1 + Math.exp(-z)) >= g.threshold);
}

// The detector looks at a 128 x 128 version of the picture, so a face that is small in a big
// frame shrinks to a few pixels and is missed. Pictures are therefore also scanned in
// overlapping square tiles at two scales (half and a quarter of the short side), where those
// faces appear large. Used for photos and video analysis, where accuracy beats speed.
function detectTiles(canvas, detector, scales = [0.5, 0.28]) {
  const out = [...detector.detect(canvas).detections];
  const W = canvas.width, H = canvas.height;
  const tile = document.createElement("canvas");
  const ctx = tile.getContext("2d");
  for (const frac of scales) {
    const t = Math.round(Math.min(W, H) * frac);
    if (t < 140) continue;  // the tile itself would be tiny: nothing to gain
    tile.width = tile.height = t;
    const step = Math.round(t * 0.66);
    const xs = [], ys = [];
    for (let x = 0; x + t < W; x += step) xs.push(x);
    for (let y = 0; y + t < H; y += step) ys.push(y);
    xs.push(W - t);
    ys.push(H - t);
    for (const oy of ys) {
      for (const ox of xs) {
        ctx.drawImage(canvas, ox, oy, t, t, 0, 0, t, t);
        for (const d of detector.detect(tile).detections) {
          out.push({
            ...d,
            boundingBox: { ...d.boundingBox, originX: d.boundingBox.originX + ox, originY: d.boundingBox.originY + oy },
            keypoints: d.keypoints.map((k) => ({ ...k, x: (k.x * t + ox) / W, y: (k.y * t + oy) / H })),
          });
        }
      }
    }
  }
  // merge duplicates found by several scans, keeping the most confident one
  out.sort((p, q) => q.categories[0].score - p.categories[0].score);
  const kept = [];
  const box = (d) => [d.boundingBox.originX, d.boundingBox.originY, d.boundingBox.width, d.boundingBox.height];
  for (const d of out) if (!kept.some((k) => iou(box(k), box(d)) > 0.35)) kept.push(d);
  return kept;
}

// Photos: faces filling the whole picture are hard for the detector, so retry on a padded copy.
function detectInImage(canvas, scales) {
  const found = detectTiles(canvas, state.detectors.image, scales);
  if (found.length) return found;
  const pad = Math.round(0.25 * Math.max(canvas.width, canvas.height));
  const padded = document.createElement("canvas");
  padded.width = canvas.width + 2 * pad;
  padded.height = canvas.height + 2 * pad;
  const ctx = padded.getContext("2d");
  ctx.fillStyle = "#808080";
  ctx.fillRect(0, 0, padded.width, padded.height);
  ctx.drawImage(canvas, pad, pad);
  return state.detectors.image.detect(padded).detections.map((d) => ({
    ...d,
    boundingBox: { ...d.boundingBox, originX: d.boundingBox.originX - pad, originY: d.boundingBox.originY - pad },
    keypoints: d.keypoints.map((k) => ({
      ...k,
      x: (k.x * padded.width - pad) / canvas.width,
      y: (k.y * padded.height - pad) / canvas.height,
    })),
  }));
}

const isUnsure = (probs, yaw) => Math.max(...probs) < UNSURE_BELOW || Math.abs(yaw) > MAX_YAW;

// ---------------------------------------------------------------- tracking + smoothing

// Candidates are matched to the people already being tracked; each person keeps a running
// average of their probabilities so a single noisy frame cannot flip the label.
function assignTracks(faces, now) {
  const used = new Set();
  for (const face of faces) {
    let best = null, bestIou = 0.3;
    for (const t of state.tracks) {
      const o = iou(t.box, face.box);
      if (!used.has(t) && o > bestIou) { best = t; bestIou = o; }
    }
    if (!best) {
      best = { id: state.nextId++, hits: 0, probs: null };
      state.tracks.push(best);
    }
    Object.assign(best, { box: face.box, hits: best.hits + 1 });
    used.add(best);
    face.track = best;
  }
}

// ---------------------------------------------------------------- pipeline

async function processFrame(source, width, height, detections, mirrored, smooth, live = true) {
  const now = performance.now();
  const candidates = toCandidates(detections, width, height);
  assignTracks(candidates, now);
  const toVerify = candidates.filter((f) => f.track.verifiedAt === undefined || now - f.track.verifiedAt > VERIFY_MS);
  for (const f of toVerify) Object.assign(f.track, verifyFace(source, f.box), { verifiedAt: now });
  const passed = toVerify.filter((f) => f.track.ok);
  const gate = await gatePasses(source, passed);
  passed.forEach((f, i) => { f.track.ok = gate[i]; });
  for (const f of toVerify) f.track.verified = f.track.ok;
  // shown = verified faces; live faces must also have been seen in a couple of frames
  const faces = candidates
    .filter((f) => f.track.verified && (!live || f.track.hits >= MIN_HITS))
    .sort((p, q) => q.box[2] * q.box[3] - p.box[2] * p.box[3])
    .slice(0, MAX_FACES);
  state.rejected = candidates.filter((f) => !f.track.verified).length;

  const model = state.model;
  let crops = [], mainProbs = null;
  if (faces.length) {
    crops = faces.map((f) => extractFace(source, f.kp, model));
    const probs = await classify(crops, model);
    if (model !== state.model) return;  // the user switched models meanwhile
    faces.forEach((f, i) => {
      const t = f.track;
      const alpha = smooth && t.probs ? 1 - Math.exp(-(now - t.seen) / SMOOTH_MS) : 1;
      t.probs = t.probs ? t.probs.map((p, k) => p + alpha * (probs[i][k] - p)) : probs[i].slice();
      t.seen = now;
      t.unsure = isUnsure(t.probs, t.yaw);
    });
    mainProbs = probs[0];  // largest face, unsmoothed: games need the fastest reaction
  }
  for (const f of candidates) f.track.seenAny = now;
  state.tracks = state.tracks.filter((t) => now - (t.seenAny ?? now) < TRACK_TTL_MS);
  state.faces = faces.length;
  if (state.mode === "camera") {
    window.dispatchEvent(new CustomEvent("emotion", { detail: {
      probs: mainProbs, smoothed: faces[0]?.track.probs ?? null, box: faces[0]?.box ?? null,
      width, height, source, emotions: state.manifest.emotions, emoji: state.manifest.emoji,
    } }));
  }
  if (source === ui.video || source === ui.still) drawOverlay(faces, width, height, mirrored);
  recordMood(faces[0]?.track, now);
  renderPanel(faces[0]?.track, faces.length);
  renderPeople(faces);
  renderCrops(crops, model.size);
  tickFps(now);
}

// One loop per camera target: moving the camera starts a new loop and the old one ends here.
async function cameraLoop(id) {
  if (id !== state.loopId || state.mode !== "camera" || !state.source) return;
  const v = state.source;
  if (state.ready && v.readyState >= 2 && !state.busy) {
    state.busy = true;
    try {
      const result = state.detectors.video.detectForVideo(v, performance.now());
      await processFrame(v, v.videoWidth, v.videoHeight, result.detections, true, ui.smooth.checked);
    } finally {
      state.busy = false;
    }
  }
  if (v.requestVideoFrameCallback) v.requestVideoFrameCallback(() => cameraLoop(id));
  else requestAnimationFrame(() => cameraLoop(id));
}

async function runPhoto(bitmap = state.photo) {
  if (!bitmap) return;
  state.photo = bitmap;
  const c = ui.still;
  c.width = bitmap.width;
  c.height = bitmap.height;
  c.getContext("2d").drawImage(bitmap, 0, 0);
  setAspect(bitmap.width, bitmap.height);
  state.tracks = [];
  await processFrame(c, c.width, c.height, detectInImage(c), false, false, false);
}

// For video analysis (video.js): every verified face in one still frame, with its probabilities.
// thorough = also scan small tiles (finds far-away faces, ~4x slower).
async function analyzeStill(canvas, { thorough = true } = {}) {
  const scales = thorough ? [0.5, 0.28] : [0.5];
  const candidates = toCandidates(detectInImage(canvas, scales), canvas.width, canvas.height);
  let faces = [];
  for (const f of candidates) {
    const v = verifyFace(canvas, f.box);
    if (v.ok) faces.push({ ...f, yaw: v.yaw });
  }
  const gate = await gatePasses(canvas, faces);
  faces = faces.filter((_, i) => gate[i]);
  const rejected = candidates.length - faces.length;
  if (!faces.length) return { faces, rejected };
  const probs = await classify(faces.map((f) => extractFace(canvas, f.kp, state.model)), state.model);
  faces.forEach((f, i) => { f.probs = probs[i]; f.unsure = isUnsure(probs[i], f.yaw); });
  return { faces, rejected };
}

// ---------------------------------------------------------------- drawing

function setAspect(w, h) {
  ui.live.style.setProperty("--ratio", (w / h).toFixed(4));
}

function drawOverlay(faces, width, height, mirrored) {
  state.lastOverlay = [faces, width, height, mirrored];
  const rect = ui.overlay.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  ui.overlay.width = Math.round(rect.width * dpr);
  ui.overlay.height = Math.round(rect.height * dpr);
  const ctx = ui.overlay.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, rect.width, rect.height);
  const scale = Math.min(rect.width / width, rect.height / height);
  const ox = (rect.width - width * scale) / 2, oy = (rect.height - height * scale) / 2;
  const { emotions } = state.manifest;

  for (const face of faces) {
    let [x, y, w, h] = face.box;
    if (mirrored) x = width - x - w;
    x = ox + x * scale; y = oy + y * scale; w *= scale; h *= scale;
    const p = face.track.probs, top = topOf(p);
    const color = COLORS[face.track.unsure ? "neutral" : emotions[top]];
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, 10);
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = color;
    ctx.stroke();

    const who = faces.length > 1 ? `${personNumber(face.track)}  ` : "";
    const label = face.track.unsure ? `${who}Unsure` : `${who}${cap(emotions[top])} ${Math.round(p[top] * 100)}%`;
    ctx.font = "600 15px Host Grotesk, system-ui, sans-serif";
    const tw = ctx.measureText(label).width + 22, th = 30;
    const lx = Math.max(4, Math.min(x, rect.width - tw - 4));
    const ly = y - th - 8 >= 0 ? y - th - 8 : y + 8;
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.roundRect(lx, ly, tw, th, 7);
    ctx.fill();
    ctx.fillStyle = INK;
    ctx.textBaseline = "middle";
    ctx.fillText(label, lx + 11, ly + th / 2 + 1);
  }
}

const topOf = (p) => p.indexOf(Math.max(...p));
const cap = (t) => t[0].toUpperCase() + t.slice(1);

function buildBars() {
  ui.bars.innerHTML = state.manifest.emotions.map((e) => `<li><span class="name">${e}</span>` +
    `<span class="track"><span class="fill"></span></span><span class="value">0%</span></li>`).join("");
}

function renderPanel(track, nFaces) {
  const { emotions } = state.manifest;
  const rows = [...ui.bars.children];
  if (!track) {
    for (const li of rows) {
      li.classList.remove("best");
      li.querySelector(".fill").style.width = "0%";
      li.querySelector(".value").textContent = "–";
    }
    ui.word.textContent = "No face";
    ui.sub.textContent = state.mode === "photo" ? "Try a photo with a clearer view of the face" : "Look at the camera";
    return;
  }
  const p = track.probs, top = topOf(p);
  rows.forEach((li, i) => {
    li.classList.toggle("best", i === top);
    li.querySelector(".fill").style.width = `${(p[i] * 100).toFixed(1)}%`;
    li.querySelector(".value").textContent = `${Math.round(p[i] * 100)}%`;
  });
  ui.word.textContent = track.unsure ? "Unsure" : cap(emotions[top]);
  const others = nFaces > 1 ? `, person ${personNumber(track)} of ${nFaces}` : "";
  ui.sub.textContent = track.unsure ? "Face the camera, or show it more clearly" : `${Math.round(p[top] * 100)}% confident${others}`;
}

// Stable, small person numbers (1, 2, 3 …) for the tracks currently on screen.
function personNumber(track) {
  if (!state.personIds) state.personIds = new Map();
  if (!state.personIds.has(track.id)) {
    const used = new Set(state.tracks.filter((t) => state.personIds.has(t.id)).map((t) => state.personIds.get(t.id)));
    let n = 1;
    while (used.has(n)) n++;
    state.personIds.set(track.id, n);
  }
  return state.personIds.get(track.id);
}

// With more than one person on screen, list everyone with their current emotion.
function renderPeople(faces) {
  const { emotions } = state.manifest;
  ui.people.hidden = faces.length < 2;
  if (faces.length < 2) return;
  const html = faces
    .map((f) => [personNumber(f.track), f.track])
    .sort((p, q) => p[0] - q[0])
    .map(([n, t]) => {
      const e = t.unsure ? "unsure" : emotions[topOf(t.probs)];
      return `<div class="person"><i style="background:${COLORS[e]}"></i>${n} ${cap(e)}</div>`;
    }).join("");
  if (html !== state.peopleHtml) ui.people.innerHTML = state.peopleHtml = html;
}

// ---------------------------------------------------------------- page mood + the last 60 seconds

const RIBBON_MS = 60000, MOOD_HOLD_MS = 350;
const mesh = new LiveMesh($("mesh"));
const mood = { shown: "neutral", next: null, since: 0, history: [], idle: "neutral", picked: false };

function setMood(name) {
  mood.shown = name;
  document.documentElement.style.setProperty("--mood", COLORS[name]);
}

// The accent only changes colour once an emotion has held for a moment, so it never flickers.
function recordMood(track, now) {
  const e = !track ? null : track.unsure ? "neutral" : state.manifest.emotions[topOf(track.probs)];
  if (state.mode === "camera") {
    mood.history.push({ t: now, e });
    while (mood.history.length && now - mood.history[0].t > RIBBON_MS) mood.history.shift();
    drawRibbon(now);
  }
  if (!e || e === mood.shown) { mood.next = null; return; }
  if (mood.next !== e) { mood.next = e; mood.since = now; }
  if (state.mode === "photo" || now - mood.since > MOOD_HOLD_MS) setMood(e);
}

function drawRibbon(now) {
  const c = ui.ribbon, w = c.clientWidth, h = c.clientHeight, dpr = window.devicePixelRatio || 1;
  if (!w) return;
  if (c.width !== Math.round(w * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const x = (t) => w - ((now - t) / RIBBON_MS) * w;
  mood.history.forEach((s, i) => {
    if (!s.e) return;
    const end = Math.min(mood.history[i + 1]?.t ?? now, s.t + 1500);
    ctx.fillStyle = COLORS[s.e];
    ctx.fillRect(x(s.t), 0, x(end) - x(s.t) + 0.7, h);
  });
}

function showIdleMood(name) {
  mood.idle = name;
  mesh.set(name);
  $("idleName").textContent = cap(name);
  $("idleCount").textContent = `Average of ${faceCount(name)} faces`;
  for (const b of ui.moods.children) b.setAttribute("aria-pressed", String(b.dataset.mood === name));
  setMood(name);
}

function buildMoods() {
  for (const e of state.manifest.emotions) {
    const b = document.createElement("button");
    b.className = "mood-btn";
    b.dataset.mood = e;
    b.textContent = e;
    b.setAttribute("aria-label", `Show ${e}`);
    b.addEventListener("click", () => { mood.picked = true; showIdleMood(e); });
    b.addEventListener("pointerenter", (ev) => { if (ev.pointerType === "mouse") { mood.picked = true; showIdleMood(e); } });
    ui.moods.append(b);
  }
  showIdleMood("neutral");
  setInterval(() => {  // until someone picks one, the start screen walks through the seven expressions
    if (!state.ready || mood.picked || reducedMotion.matches || state.mode !== "idle" || document.hidden || scrollY > innerHeight * 0.7) return;
    const all = state.manifest.emotions;
    showIdleMood(all[(all.indexOf(mood.idle) + 1) % all.length]);
  }, 3200);
}

// "idle" = the 3D face, "camera" / "photo" = picture with live results next to it
function showStage(mode) {
  ui.live.dataset.mode = mode;
  const on = mode !== "idle";
  ui.intro.hidden = on;
  ui.readout.hidden = !on;
  ui.snap.hidden = !on;
  ui.video.hidden = mode !== "camera";
  ui.still.hidden = mode !== "photo";
  ui.moods.hidden = on;
  $("strip").hidden = mode !== "camera";
  if (!on) {
    ui.live.style.removeProperty("--ratio");
    drawOverlay([], 1, 1, false);
  }
}

function say(text) {
  ui.notice.textContent = text || "";
  ui.notice.hidden = !text;
}

function renderCrops(crops, size) {
  if (!ui.showCrops.checked) return;
  ui.cropsRow.innerHTML = "";
  for (const g of crops) {
    const c = document.createElement("canvas");
    c.width = size;
    c.height = size;
    const img = c.getContext("2d").createImageData(size, size);
    g.forEach((v, i) => img.data.set([v, v, v, 255], i * 4));
    c.getContext("2d").putImageData(img, 0, 0);
    ui.cropsRow.append(c);
  }
}

function tickFps(now) {
  if (state.lastTick) state.fps = 0.9 * state.fps + 0.1 * (1000 / Math.max(1, now - state.lastTick));
  state.lastTick = now;
  updateStats();
}

function updateStats() {
  const s = state.sessions.get(state.model?.version);
  const parts = [];
  if (state.mode === "camera") parts.push(`${state.fps.toFixed(0)} fps`);
  if (state.mode !== "idle" && state.inferMs) parts.push(`${state.inferMs.toFixed(0)} ms per frame on ${s?.backend === "WebGPU" ? "the GPU" : "the CPU"}`);
  if (state.mode !== "idle" && state.rejected) parts.push(`${state.rejected} ignored, not a face`);
  ui.stats.textContent = parts.join(", ");
}

// ---------------------------------------------------------------- controls

function buildModelChips() {
  for (const m of state.manifest.models) {
    const chip = document.createElement("button");
    chip.className = "chip";
    chip.setAttribute("role", "radio");
    chip.dataset.version = m.version;
    chip.textContent = m.version;
    chip.title = m.summary;
    chip.disabled = true;
    chip.addEventListener("click", () => selectModel(m.version));
    ui.models.append(chip);
  }
}

async function selectModel(version) {
  const entry = state.manifest.models.find((m) => m.version === version);
  state.wanted = version;
  for (const chip of ui.models.children) chip.setAttribute("aria-checked", String(chip.dataset.version === version));
  let session;
  try {
    ({ session } = await loadSession(entry, (got, total) => {
      if (state.wanted === version) showLoading(`Loading ${version}`, `${mb(got)} of ${mb(total)} MB`, got / total);
    }));
  } catch (err) {
    showLoading("");
    if (!state.model) throw err;
    say(`${version} could not be loaded: ${err.message}`);
    return selectModel(state.model.version);
  }
  if (state.wanted !== version) return;  // another model was picked while this one was loading
  showLoading("");
  state.model = { ...entry, session };
  state.tracks = [];  // never blend probabilities from two different models
  updateStats();
  if (state.mode === "photo") await runPhoto();
}

// The camera feeds one <video> at a time: the main stage, or a game's own camera view.
// Only that element is shown and analysed, so the stage goes dark while a game plays.
async function startCamera(target = ui.video) {
  if (!state.stream) {
    try {
      state.stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" }, audio: false,
      });
    } catch (err) {
      say(err.name === "NotAllowedError"
        ? "The camera is blocked. Allow it in the address bar and try again, or upload a photo."
        : "No camera found. Connect one and try again, or upload a photo.");
      return;
    }
  }
  if (state.source && state.source !== target) state.source.srcObject = null;
  target.srcObject = state.stream;
  await target.play();
  state.source = target;
  const onStage = target === ui.video;
  ui.video.classList.add("mirrored");
  say(onStage ? "" : "The camera is in the game below. Press Start camera to bring it back.");
  showStage(onStage ? "camera" : "idle");
  if (onStage) setAspect(ui.video.videoWidth, ui.video.videoHeight);
  ui.camera.textContent = onStage ? "Stop camera" : "Start camera";
  mood.history = [];
  if (!state.ready) {
    ui.word.textContent = "One moment";
    ui.sub.textContent = "The model is still waking up";
  }
  state.tracks = [];
  state.mode = "camera";
  state.loopId = (state.loopId || 0) + 1;
  cameraLoop(state.loopId);
}

function stopCamera() {
  state.stream?.getTracks().forEach((t) => t.stop());
  if (state.source) state.source.srcObject = null;
  state.stream = null;
  state.source = null;
  state.mode = "idle";
  ui.camera.textContent = "Start camera";
  say("");
  showStage("idle");
  if (state.ready) showIdleMood(mood.shown);
  updateStats();
  window.dispatchEvent(new CustomEvent("camerastop"));
}

async function openPhoto(file) {
  if (!file) return;
  if (!state.ready) {
    state.queuedPhoto = file;
    return say("Got your photo. It opens as soon as the model is awake.");
  }
  let bitmap;
  try { bitmap = await createImageBitmap(file); } catch { return say("This file can't be opened as a photo. Try a JPG or PNG."); }
  stopCamera();
  state.mode = "photo";
  showStage("photo");
  await runPhoto(bitmap);
}

// ---------------------------------------------------------------- share card

// The current picture, what the model read and the seven scores as one 1080 x 1350 image.
function makeCard() {
  const { emotions } = state.manifest, W = 1080, H = 1350, M = 60;
  const source = state.mode === "camera" ? ui.video : ui.still, live = state.mode === "camera";
  const sw = source.videoWidth || source.width, sh = source.videoHeight || source.height;
  const track = [...state.tracks].filter((t) => t.probs && t.verified).sort((a, b) => b.box[2] * b.box[3] - a.box[2] * a.box[3])[0];
  const p = track?.probs, top = p ? topOf(p) : -1;
  const name = !p ? "No face" : track.unsure ? "Unsure" : cap(emotions[top]);
  const c = document.createElement("canvas");
  c.width = W; c.height = H;
  const ctx = c.getContext("2d");
  const accent = COLORS[p && !track.unsure ? emotions[top] : "neutral"];
  ctx.fillStyle = INK;
  ctx.fillRect(0, 0, W, H);

  // photo, cropped around the face to fill its frame
  const pw = W - 2 * M, ph = 760, scale = Math.max(pw / sw, ph / sh), cw = pw / scale, ch = ph / scale;
  const fx = track ? track.box[0] + track.box[2] / 2 : sw / 2, fy = track ? track.box[1] + track.box[3] / 2 : sh / 2;
  const cx = Math.max(0, Math.min(sw - cw, fx - cw / 2)), cy = Math.max(0, Math.min(sh - ch, fy - ch / 2));
  ctx.save();
  ctx.beginPath();
  ctx.roundRect(M, M, pw, ph, 24);
  ctx.clip();
  if (live) { ctx.translate(W, 0); ctx.scale(-1, 1); }  // mirrored, like on screen
  ctx.drawImage(source, cx, cy, cw, ch, M, M, pw, ph);
  ctx.restore();

  ctx.fillStyle = accent;
  ctx.textBaseline = "alphabetic";
  ctx.font = "600 130px Host Grotesk, system-ui, sans-serif";
  ctx.fillText(name, M - 4, 985);
  ctx.fillStyle = FG;
  if (p) {
    if (!track.unsure) {
      ctx.font = "600 38px Host Grotesk, system-ui, sans-serif";
      ctx.fillText(`${Math.round(p[top] * 100)}% confident`, M, 1045);
    }
    const bw = (pw - 6 * 14) / 7;
    emotions.forEach((e, i) => {
      const x = M + i * (bw + 14), h = Math.max(6, p[i] * 130);
      ctx.fillStyle = "#1e2125";
      ctx.beginPath(); ctx.roundRect(x, 1085, bw, 130, 8); ctx.fill();
      ctx.fillStyle = i === top ? accent : "#6d747c";
      ctx.beginPath(); ctx.roundRect(x, 1215 - h, bw, h, Math.min(8, h / 2)); ctx.fill();
      ctx.fillStyle = FG;
      ctx.font = "600 24px Host Grotesk, system-ui, sans-serif";
      ctx.fillText(cap(e), x, 1250);
    });
  }
  ctx.font = "600 28px Host Grotesk, system-ui, sans-serif";
  ctx.fillText(location.hostname === "localhost" ? "emotiondetecter.web.app" : location.host, M, 1312);
  return c;
}

ui.snap.addEventListener("click", () => {
  const url = makeCard().toDataURL("image/png");
  $("cardImg").src = url;
  $("cardSave").href = url;
  $("card").showModal();
});
$("retry").addEventListener("click", () => location.reload());
$("cardClose").addEventListener("click", () => $("card").close());

ui.camera.addEventListener("click", () =>
  (state.mode === "camera" && state.source === ui.video ? stopCamera() : startCamera(ui.video)));
ui.file.addEventListener("change", () => { openPhoto(ui.file.files[0]); ui.file.value = ""; });
ui.showCrops.addEventListener("change", () => {
  ui.crops.hidden = !ui.showCrops.checked;
  if (state.mode === "photo") runPhoto();
});
ui.viewport.addEventListener("dragover", (e) => { e.preventDefault(); ui.viewport.classList.add("dragging"); });
ui.viewport.addEventListener("dragleave", () => ui.viewport.classList.remove("dragging"));
ui.viewport.addEventListener("drop", (e) => {
  e.preventDefault();
  ui.viewport.classList.remove("dragging");
  openPhoto(e.dataTransfer.files[0]);
});
new ResizeObserver(() => state.mode === "photo" && state.lastOverlay && drawOverlay(...state.lastOverlay)).observe(ui.viewport);

// ---------------------------------------------------------------- results + how it works

const pct = (x) => `${(x * 100).toFixed(1)}%`;

// Recall of eDv1.0 on the FER+ and RAF-DB test sets together (see the README).
const RECALL = { happy: 94.6, surprise: 91.2, neutral: 86.3, angry: 85.2, sad: 81.2, disgust: 65.8, fear: 63.5 };

function renderResults() {
  const tests = [["test_ferplus", "FER+"], ["test_rafdb", "RAF-DB"], ["webcam", "Simulated webcam"]];
  $("scores").innerHTML = `<div class="score top" aria-hidden="true"><div></div>${tests.map(([, t]) => `<div>${t}</div>`).join("")}</div>` +
    state.manifest.about.map((m) => `<div class="score${m.version === state.manifest.default ? " best" : ""}">` +
      `<div><h3>${m.version}</h3><p>${m.summary} ${m.train_images.toLocaleString("en")} images, trained in <span style="white-space:nowrap">${m.train_time}</span>${m.version === "eDv1.0" ? ", plus 2 h 40 min for its teachers" : ""}.</p></div>` +
      tests.map(([k, t]) => `<div class="cell"><span>${t}</span><b>${pct(m[k])}</b><span class="bar"><i style="width:${pct(m[k])}"></i></span></div>`).join("") +
      `</div>`).join("");
  $("recall").innerHTML = Object.entries(RECALL).map(([e, v]) =>
    `<div class="recall-row"><span>${e}</span><span class="bar"><i style="width:${v}%"></i></span><b>${Math.round(v)}%</b></div>`).join("");
}

// One real test photo moves through the four steps; CSS animates between them (data-step).
// Images and numbers come from scripts/how_it_works.py, which runs the actual pipeline.
async function renderSteps() {
  const { emotions } = state.manifest, stage = $("howStage"), items = [...$("howList").children];
  const dir = "assets/how/", d = await (await fetch(`${dir}result.json`)).json();
  const tag = (x, y, w, text, fill = "#33383f", ink = FG) => `<g transform="translate(${x} ${y})"><rect x="${-w / 2}" y="-17" width="${w}" height="34" rx="8" fill="${fill}"/>` +
    `<text y="6" text-anchor="middle" fill="${ink}">${text}</text></g>`;
  const n = d.size;

  // photo pixels -> stage: upright photo in step 1, the real alignment transform in step 2
  const P = 268, px = 300 - P / 2, py = 118, k0 = P / n, A = 350, ax = 125, ay = 65, k1 = A / 64, [r0, r1] = d.matrix;
  stage.style.setProperty("--photo", `matrix(${k0},0,0,${k0},${px},${py})`);
  stage.style.setProperty("--aligned", `matrix(${[r0[0], r1[0], r0[1], r1[1]].map((v) => v * k1)},${r0[2] * k1 + ax},${r1[2] * k1 + ay})`);
  const [bx, by, bw] = d.box, box = { x: px + bx * k0, y: py + by * k0, s: bw * k0 };
  const eyeY = ay + ((d.template[0][1] + d.template[1][1]) / 2) * k1, noseX = ax + d.template[2][0] * k1;

  const bars = emotions.map((e, i) => {
    const y = 90 + i * 50, v = d.scores[i];
    return `<text x="316" y="${y + 6}">${cap(e)}</text><rect x="396" y="${y - 10}" width="122" height="20" rx="4" fill="#2a2e34"/>` +
      `<rect class="grow" x="396" y="${y - 10}" width="${Math.max(5, v * 122)}" height="20" rx="${Math.min(4, Math.max(2.5, v * 61))}" fill="${v > 0.5 ? COLORS[e] : "#7b828a"}" style="transition-delay:${0.25 + i * 0.05}s"/>` +
      `<text x="574" y="${y + 6}" text-anchor="end">${Math.round(v * 100)}%</text>`;
  }).join("");

  const X = (i) => 56 + (i / (d.raw.length - 1)) * 488, Y = (p) => 412 - p * 240;
  const line = (v) => `M${v.map((p, i) => `${X(i).toFixed(1)} ${Y(p).toFixed(1)}`).join("L")}`;
  const T = 62, m = d.shown.length;
  const thumbs = d.shown.map((f, i) => `<path d="M${X(f)} ${30 + T}V${Y(d.raw[f])}" stroke="#59616a" stroke-width="1.5" stroke-dasharray="3 5"/>` +
    `<svg x="${X(f) - T / 2}" y="30" width="${T}" height="${T}" viewBox="${i * 64} 0 64 64"><image href="${dir}frames.png" width="${m * 64}" height="64"/></svg>` +
    `<circle cx="${X(f)}" cy="${Y(d.raw[f])}" r="5" fill="#16181b" stroke="${COLORS.surprise}" stroke-width="2.5"/>` +
    `<text x="${X(f)}" y="${30 + T + 22}" text-anchor="middle" class="halo">${Math.round(d.raw[f] * 100)}%</text>`).join("");

  stage.innerHTML = `<svg viewBox="0 0 600 480" fill="${FG}" role="img" aria-label="A photo of a surprised person is found, straightened, scored as ${Math.round(Math.max(...d.scores) * 100)} percent surprise, and tracked over 60 noisy frames">
    <clipPath id="hwp"><rect width="${n}" height="${n}" rx="1.8"/></clipPath><clipPath id="hwo"><rect width="126" height="126" rx="10"/></clipPath>
    <clipPath id="hwc"><rect x="44" y="110" width="236" height="236" rx="10"/></clipPath>
    <g class="on0 side-l"><g transform="translate(20 190)"><image href="${dir}cat.jpg" width="126" height="126" clip-path="url(#hwo)"/></g>${tag(83, 342, 120, "Cat, ignored")}</g>
    <g class="on0 side-r"><g transform="translate(454 190)"><image href="${dir}cartoon.jpg" width="126" height="126" clip-path="url(#hwo)"/></g>${tag(517, 342, 146, "Cartoon, ignored")}</g>

    <g class="photo"><image href="${dir}face.png" width="${n}" height="${n}" clip-path="url(#hwp)"/>
      <g class="on1">${d.keypoints.map(([x, y]) => `<circle cx="${x}" cy="${y}" r="1" fill="${COLORS.surprise}" stroke="#fff" stroke-width=".35"/>`).join("")}</g></g>
    <g class="on0"><rect x="${box.x}" y="${box.y}" width="${box.s}" height="${box.s}" rx="10" fill="none" stroke="${COLORS.surprise}" stroke-width="3.5"/>${tag(300, 84, 120, "Face, found", FG, INK)}</g>

    <g class="on1"><path d="M0 ${eyeY}H600M${noseX} 0V480" stroke="#fff" stroke-opacity=".6" stroke-width="1.5" stroke-dasharray="6 7"/>
      <rect x="${ax}" y="${ay}" width="${A}" height="${A}" rx="6" fill="none" stroke="#fff" stroke-width="3"/>${tag(300, 446, 190, "The model gets this", FG, INK)}</g>

    <g class="on2"><image href="${dir}aligned.png" x="44" y="110" width="236" height="236" clip-path="url(#hwc)" style="image-rendering:pixelated"/>
      <text x="162" y="380" text-anchor="middle">64×64 pixels</text>${bars}</g>

    <g class="on3"><path d="${line(d.raw)}" fill="none" stroke="#6d747c" stroke-width="2.5" stroke-linejoin="round"/>
      <path class="draw" pathLength="1" d="${line(d.smooth)}" fill="none" stroke="${COLORS.surprise}" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"/>
      ${thumbs}${tag(82, 446, 112, "Each frame")}${tag(213, 446, 134, "What you see", COLORS.surprise, INK)}
      <text x="576" y="452" text-anchor="end">Surprise score, 2 seconds</text></g>
  </svg>`;

  let step = 0, picked = false, visible = false;
  const show = (n) => {
    step = n;
    stage.dataset.step = n;
    items.forEach((li, i) => {
      li.classList.toggle("on", i === n);
      li.firstElementChild.setAttribute("aria-pressed", String(i === n));
    });
  };
  items.forEach((li, i) => li.firstElementChild.addEventListener("click", () => { picked = true; show(i); }));
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; }, { threshold: 0.5 }).observe(stage);
  setInterval(() => { if (visible && !picked && !document.hidden && !reducedMotion.matches) show((step + 1) % 4); }, 4200);
  show(0);
}

// ---------------------------------------------------------------- start

async function init() {
  state.manifest = await (await fetch("models/manifest.json")).json();
  buildModelChips();
  buildBars();
  buildMoods();
  renderPanel(null, 0);
  renderResults();
  renderSteps().catch(console.error);
  const first = state.manifest.models.find((m) => m.version === state.manifest.default);
  boot.total = first.bytes;
  showBoot();
  await Promise.all([
    loadFaceFinder(),
    loadSession(first, (got) => { boot.got = got; showBoot(); }).then(loadGate),
  ]);
  await selectModel(first.version);
  state.ready = true;
  for (const chip of ui.models.children) chip.disabled = false;
  if (!mood.picked) showIdleMood("happy");
  if (state.queuedPhoto) await openPhoto(state.queuedPhoto);
}

async function loadFaceFinder() {
  const step = (x) => { boot.parts++; showBoot(); return x; };
  const vision = step(await FilesetResolver.forVisionTasks(MEDIAPIPE));
  const options = (runningMode) => ({
    baseOptions: { modelAssetPath: DETECTOR_MODEL, delegate: "GPU" }, runningMode, minDetectionConfidence: MIN_SCORE,
  });
  state.detectors.video = step(await FaceDetector.createFromOptions(vision, options("VIDEO")));
  state.detectors.image = step(await FaceDetector.createFromOptions(vision, options("IMAGE")));
  state.landmarker = step(await FaceLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: LANDMARKER_MODEL, delegate: "GPU" },
    runningMode: "IMAGE", numFaces: 3, minFaceDetectionConfidence: 0.5, minFacePresenceConfidence: 0.5,
  }));
}

async function loadGate() {
  if (!state.manifest.gate) return;
  try {
    const session = await ort.InferenceSession.create(state.manifest.gate.file, {
      executionProviders: navigator.gpu ? ["webgpu", "wasm"] : ["wasm"] });
    state.gate = { ...state.manifest.gate, session };
  } catch (err) {
    console.warn("face gate not loaded, continuing without it", err);
  }
}

new IntersectionObserver(([e]) => {
  state.stageVisible = e.isIntersecting;
  ui.pill.hidden = ui.loading.hidden || e.isIntersecting;
}).observe(ui.viewport);

// phone menu
const menu = $("menu"), links = $("links");
const toggleMenu = (open) => { links.classList.toggle("open", open); menu.setAttribute("aria-expanded", String(open)); };
menu.addEventListener("click", () => toggleMenu(!links.classList.contains("open")));
links.addEventListener("click", () => toggleMenu(false));
addEventListener("keydown", (e) => e.key === "Escape" && toggleMenu(false));

// Used by games.js (camera control) and by tests (photo pipeline on an image URL).
window.emotionDetecter = {
  state, fitSimilarity, extractFace, selectModel,
  startCamera: (target) => startCamera(target),
  analyzeStill,
  stopCamera: () => stopCamera(),
  get stream() { return state.stream; },
  get ready() { return Boolean(state.ready); },
  get failed() { return Boolean(state.failed); },
  async photoFromUrl(url) {
    state.mode = "photo";
    showStage("photo");
    await runPhoto(await createImageBitmap(await (await fetch(url)).blob()));
    return state.tracks.map((t) => t.probs);
  },
};

init().catch((err) => {
  showLoading("");
  state.failed = true;
  $("retry").hidden = false;
  say("The model could not be loaded. Check your connection and try again.");
  console.error(err);
});
