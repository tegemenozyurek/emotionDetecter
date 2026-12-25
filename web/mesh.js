// The 3D face used in the app. Its shapes are measured, not drawn: assets/mesh.json holds the average
// position of MediaPipe's 468 face points per emotion (see scripts/face_mesh.py).

export const COLORS = {
  angry: "#f0705c", disgust: "#8fb35e", fear: "#a08df0", happy: "#f0c04a",
  neutral: "#9aa1a9", sad: "#5b9be6", surprise: "#e583b6", unsure: "#565c64",
};
export const EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"];
export const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

const data = await (await fetch(new URL("./assets/mesh.json", import.meta.url))).json();
const N = data.faces.neutral.length;
export const shape = (name) => data.faces[name] || data.faces.neutral;

export const faceCount = (name) => data.count[name];

// triangles = every three points that are all connected to each other
const near = Array.from({ length: N }, () => new Set());
for (const [a, b] of data.mesh) { near[a].add(b); near[b].add(a); }
const triangles = data.mesh.flatMap(([a, b]) => [...near[a]].filter((c) => c > b && near[b].has(c)).map((c) => [a, b, c]));

const LIGHT = [-0.42, -0.5, -0.76];

// Draws a shape into the square x, y, size. yaw and pitch in radians.
export function drawMesh(ctx, points, x, y, size, { yaw = 0, pitch = 0, tone = [236, 238, 240], wire = 0.1 } = {}) {
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  const k = size * 0.42, ox = x + size / 2, oy = y + size / 2;
  const p = points.map(([a, b, c]) => {
    const u = a * cy + c * sy, w = -a * sy + c * cy;
    return [u, b * cp - w * sp, b * sp + w * cp];
  });
  const faces = [];
  for (const [i, j, l] of triangles) {
    const a = p[i], b = p[j], c = p[l];
    let nx = (b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1]);
    let ny = (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]);
    let nz = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    const len = Math.hypot(nx, ny, nz) || 1, s = nz > 0 ? -1 / len : 1 / len;  // towards the viewer
    nx *= s; ny *= s; nz *= s;
    const lit = Math.max(0, nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2]);
    faces.push([a[2] + b[2] + c[2], a, b, c, 0.1 + 0.86 * lit ** 1.5]);
  }
  faces.sort((a, b) => b[0] - a[0]);
  ctx.lineJoin = "round";
  for (const [, a, b, c, lit] of faces) {
    ctx.beginPath();
    ctx.moveTo(ox + a[0] * k, oy + a[1] * k);
    ctx.lineTo(ox + b[0] * k, oy + b[1] * k);
    ctx.lineTo(ox + c[0] * k, oy + c[1] * k);
    ctx.closePath();
    ctx.fillStyle = ctx.strokeStyle = `rgb(${tone.map((v) => Math.round(v * lit)).join()})`;
    ctx.fill();
    ctx.lineWidth = 0.7;
    ctx.stroke();  // closes the hairline gaps between triangles
  }
  if (wire) {
    ctx.beginPath();
    for (const [a, b] of data.mesh) {
      ctx.moveTo(ox + p[a][0] * k, oy + p[a][1] * k);
      ctx.lineTo(ox + p[b][0] * k, oy + p[b][1] * k);
    }
    ctx.lineWidth = Math.max(0.5, size / 700);
    ctx.strokeStyle = `rgba(255,255,255,${wire})`;
    ctx.stroke();
  }
}

// A small still of one emotion as an image address, for thumbnails.
const thumbs = {};
export function thumb(name, size = 160) {
  if (!thumbs[name]) {
    const c = document.createElement("canvas");
    c.width = c.height = size;
    drawMesh(c.getContext("2d"), shape(name), 0, 0, size, { yaw: -0.28, wire: 0 });
    thumbs[name] = c.toDataURL();
  }
  return thumbs[name];
}

const pointer = { x: 0, y: 0, seen: false };
addEventListener("pointermove", (e) => Object.assign(pointer, { x: e.clientX, y: e.clientY, seen: true }), { passive: true });

// A canvas in the page whose face eases towards its target shape and turns towards the pointer.
export class LiveMesh {
  constructor(canvas, name = "neutral") {
    this.canvas = canvas;
    this.now = shape(name).map((p) => [...p]);
    this.target = shape(name);
    this.yaw = -0.3; this.pitch = 0;
    const tick = (t) => { this.step(t); requestAnimationFrame(tick); };
    requestAnimationFrame(tick);
  }
  set(target) { this.target = typeof target === "string" ? shape(target) : target; }
  step(t) {
    const c = this.canvas, box = c.getBoundingClientRect();
    if (!c.offsetParent || box.bottom < 0 || box.top > innerHeight) return;
    const calm = reducedMotion.matches, k = calm ? 1 : 0.11;
    this.now.forEach((p, i) => { for (let a = 0; a < 3; a++) p[a] += (this.target[i][a] - p[a]) * k; });
    let yaw = calm ? -0.3 : Math.sin(t / 2600) * 0.38, pitch = 0;
    if (pointer.seen && !calm) {
      yaw = Math.max(-0.65, Math.min(0.65, -(pointer.x - box.left - box.width / 2) / innerWidth * 1.3));
      pitch = Math.max(-0.3, Math.min(0.3, (pointer.y - box.top - box.height / 2) / innerHeight * 0.6));
    }
    this.yaw += (yaw - this.yaw) * (calm ? 1 : 0.06);
    this.pitch += (pitch - this.pitch) * (calm ? 1 : 0.06);
    const dpr = Math.min(2, devicePixelRatio || 1), w = Math.round(box.width * dpr), h = Math.round(box.height * dpr);
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    const ctx = c.getContext("2d"), size = Math.min(w, h);
    ctx.clearRect(0, 0, w, h);
    drawMesh(ctx, this.now, (w - size) / 2, (h - size) / 2, size, { yaw: this.yaw, pitch: this.pitch });
  }
}
