// The drawn face used everywhere in the app: the start screen, the live mirror, the games and the
// share card. One set of numbers per emotion; blending those numbers blends the expression.

export const COLORS = {
  angry: "#ff6a4d", disgust: "#9bcb3c", fear: "#b39dff", happy: "#ffd02f",
  neutral: "#d5dade", sad: "#6db5ff", surprise: "#ff9ccb", unsure: "#8b9095",
};
export const INK = "#161616";
export const EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"];

// brow: height at the inner and outer end, arc. eye: half width, top, bottom, tilt, pupil size.
// mouth: half width, corner height, upper and lower lip, skew, teeth.
const POSES = {
  neutral: { bi: -43, bo: -41, ba: 5, ew: 14, et: -15, eb: 15, tilt: 0, pu: 20, mw: 25, mc: 0, mu: 0, ml: 2, sk: 0, te: 0 },
  happy: { bi: -52, bo: -45, ba: 10, ew: 19, et: -21, eb: -7, tilt: 0, pu: 24, mw: 46, mc: -12, mu: -5, ml: 56, sk: 0, te: 1 },
  sad: { bi: -57, bo: -37, ba: 2, ew: 16, et: -9, eb: 15, tilt: 12, pu: 11, mw: 27, mc: 15, mu: -13, ml: -9, sk: 0, te: 0 },
  angry: { bi: -25, bo: -52, ba: -3, ew: 17, et: -9, eb: 14, tilt: -14, pu: 9, mw: 35, mc: 14, mu: -16, ml: 12, sk: 0, te: 1 },
  disgust: { bi: -29, bo: -44, ba: 3, ew: 17, et: -6, eb: 8, tilt: -6, pu: 9, mw: 31, mc: 8, mu: -16, ml: -2, sk: 13, te: 0 },
  fear: { bi: -64, bo: -46, ba: 3, ew: 20, et: -22, eb: 20, tilt: 6, pu: 7, mw: 35, mc: 13, mu: -8, ml: 20, sk: 0, te: 1 },
  surprise: { bi: -67, bo: -59, ba: 13, ew: 21, et: -24, eb: 24, tilt: 0, pu: 9, mw: 18, mc: 5, mu: -24, ml: 38, sk: 0, te: 0 },
  asleep: { bi: -38, bo: -35, ba: 4, ew: 18, et: 7, eb: 9, tilt: 0, pu: 0, mw: 11, mc: 0, mu: -6, ml: 9, sk: 0, te: 0 },
};
const KEYS = Object.keys(POSES.neutral);

export const pose = (name) => POSES[name] || POSES.neutral;

// Weighted average of the poses. Squaring favours the strongest emotion, so the face commits.
export function blend(probs, names = EMOTIONS) {
  const w = probs.map((p) => p * p), sum = w.reduce((a, b) => a + b, 0) || 1;
  return Object.fromEntries(KEYS.map((k) => [k, names.reduce((a, n, i) => a + pose(n)[k] * w[i], 0) / sum]));
}

const EYE_X = 38, EYE_Y = -10, MOUTH_Y = 42;
const r = (v) => Math.round(v * 100) / 100;

function shapes(p, gaze) {
  const brow = (s) => `M${r(s * 60)} ${r(p.bo)}Q${r(s * 40)} ${r((p.bi + p.bo) / 2 - 2 * p.ba)} ${r(s * 20)} ${r(p.bi)}`;
  const eye = (s) => {
    const cx = s * EYE_X, k = Math.tan((p.tilt * Math.PI) / 180) * p.ew * s;
    const y0 = EYE_Y - k, y1 = EYE_Y + k, x0 = cx - p.ew, x1 = cx + p.ew;
    return `M${r(x0)} ${r(y0)}C${r(x0)} ${r(y0 + 1.33 * p.et)} ${r(x1)} ${r(y1 + 1.33 * p.et)} ${r(x1)} ${r(y1)}` +
      `C${r(x1)} ${r(y1 + 1.33 * p.eb)} ${r(x0)} ${r(y0 + 1.33 * p.eb)} ${r(x0)} ${r(y0)}Z`;
  };
  const L = -p.mw, R = p.mw, c = MOUTH_Y + p.mc, u = MOUTH_Y + 1.33 * p.mu, l = MOUTH_Y + 1.33 * p.ml, kx = p.mw * 0.86;
  const mouth = `M${r(L)} ${r(c + p.sk / 2)}C${r(-kx)} ${r(u - p.sk)} ${r(kx)} ${r(u + p.sk)} ${r(R)} ${r(c - p.sk / 2)}` +
    `C${r(kx)} ${r(l + p.sk)} ${r(-kx)} ${r(l - p.sk)} ${r(L)} ${r(c + p.sk / 2)}Z`;
  const mid = EYE_Y + (p.et + p.eb) / 2;
  return { brows: [brow(-1), brow(1)], eyes: [eye(-1), eye(1)], mouth,
    pupils: [-1, 1].map((s) => [r(s * EYE_X + gaze[0]), r(mid + gaze[1]), r(Math.max(0, p.pu))]),
    teeth: [r(L), r(Math.min(c, MOUTH_Y + p.mu) - 6), r(2 * p.mw), r(Math.max(0, p.te) * (8 + 0.75 * Math.abs(p.mu)) + 6)] };
}

let uid = 0;
export function faceSVG(p, { gaze = [0, 0], id = ++uid, label = "" } = {}) {
  if (typeof p === "string") p = pose(p);
  const s = shapes(p, gaze);
  const teeth = p.te > 0.05 ? `<rect x="${s.teeth[0]}" y="${s.teeth[1]}" width="${s.teeth[2]}" height="${s.teeth[3]}" fill="#fff" clip-path="url(#fm${id})"/>` : "";
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="-100 -100 200 200" ${label ? `role="img" aria-label="${label}"` : `aria-hidden="true"`}>` +
    `<clipPath id="fe${id}"><path d="${s.eyes.join("")}"/></clipPath><clipPath id="fm${id}"><path d="${s.mouth}"/></clipPath>` +
    `<path d="${s.eyes.join("")}" fill="#fff"/><g clip-path="url(#fe${id})" fill="${INK}">` +
    s.pupils.map(([x, y, q]) => `<circle cx="${x}" cy="${y}" r="${q}"/>`).join("") + `</g>` +
    `<path d="${s.mouth}" fill="${INK}"/>${teeth}` +
    `<g fill="none" stroke="${INK}" stroke-linecap="round" stroke-linejoin="round">` +
    `<path d="${s.eyes.join("")}" stroke-width="5"/><path d="${s.mouth}" stroke-width="6"/>` +
    `<path d="${s.brows.join("")}" stroke-width="8"/></g></svg>`;
}

// The same face on a canvas, filling the square x, y, size.
export function drawFace(ctx, p, x, y, size) {
  if (typeof p === "string") p = pose(p);
  const s = shapes(p, [0, 0]), eyes = new Path2D(s.eyes.join("")), mouth = new Path2D(s.mouth);
  ctx.save();
  ctx.translate(x + size / 2, y + size / 2);
  ctx.scale(size / 200, size / 200);
  ctx.lineCap = ctx.lineJoin = "round";
  ctx.strokeStyle = INK;
  ctx.fillStyle = "#fff";
  ctx.fill(eyes);
  ctx.save();
  ctx.clip(eyes);
  ctx.fillStyle = INK;
  for (const [cx, cy, q] of s.pupils) { ctx.beginPath(); ctx.arc(cx, cy, q, 0, 7); ctx.fill(); }
  ctx.restore();
  ctx.fillStyle = INK;
  ctx.fill(mouth);
  if (p.te > 0.05) {
    ctx.save();
    ctx.clip(mouth);
    ctx.fillStyle = "#fff";
    ctx.fillRect(...s.teeth);
    ctx.restore();
  }
  ctx.lineWidth = 5; ctx.stroke(eyes);
  ctx.lineWidth = 6; ctx.stroke(mouth);
  ctx.lineWidth = 8; ctx.stroke(new Path2D(s.brows.join("")));
  ctx.restore();
}

export const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const pointer = { x: 0, y: 0, seen: false };
addEventListener("pointermove", (e) => Object.assign(pointer, { x: e.clientX, y: e.clientY, seen: true }), { passive: true });

// A face in the page that eases towards its target expression and looks at the pointer.
export class LiveFace {
  constructor(el, name = "neutral") {
    this.el = el;
    this.id = ++uid;
    this.now = { ...pose(name) };
    this.target = pose(name);
    this.gaze = [0, 0];
    this.last = "";
    this.draw();
    const tick = () => { this.step(); requestAnimationFrame(tick); };
    requestAnimationFrame(tick);
  }
  set(target) { this.target = typeof target === "string" ? pose(target) : target; }
  step() {
    if (!this.el.offsetParent) return;  // hidden
    const k = reducedMotion.matches ? 1 : 0.16;
    for (const key of KEYS) this.now[key] += (this.target[key] - this.now[key]) * k;
    let aim = [0, 0];
    if (pointer.seen && !reducedMotion.matches) {
      const b = this.el.getBoundingClientRect();
      const dx = pointer.x - (b.left + b.width / 2), dy = pointer.y - (b.top + b.height / 2);
      const reach = Math.min(1, Math.hypot(dx, dy) / 300) * 5, a = Math.atan2(dy, dx);
      aim = [Math.cos(a) * reach, Math.sin(a) * reach];
    }
    this.gaze = this.gaze.map((g, i) => g + (aim[i] - g) * k);
    this.draw();
  }
  draw() {
    const html = faceSVG(this.now, { gaze: this.gaze, id: this.id });
    if (html !== this.last) this.el.innerHTML = this.last = html;
  }
}
