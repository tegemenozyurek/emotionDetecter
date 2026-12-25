// Two small games driven by the live emotion stream from app.js ("emotion" events).
//   Reaction Dino — a cube wearing your face: smile to jump, look surprised to duck.
//   Actor Game    — act the emotion on screen; the model scores how convincing it was.
// While a game runs, the camera is moved from the main stage to the game's own camera view.

import { COLORS, thumb } from "./mesh.js?v=31";

const INK = "#0d0e10", FG = "#f2f3f4", FACES = {};
const faceImage = (e) => { if (!FACES[e]) { FACES[e] = new Image(); FACES[e].src = thumb(e); } return FACES[e]; };

const HAPPY = "happy", SURPRISE = "surprise";
const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------- shared: emotion stream + camera

const live = { probs: null, smoothed: null, box: null, width: 1, height: 1, source: null, emotions: [], emoji: [], at: 0 };
window.addEventListener("emotion", (e) => Object.assign(live, e.detail, { at: performance.now() }));
window.addEventListener("camerastop", () => Object.assign(live, { probs: null, box: null, source: null }));

const prob = (name) => (live.probs ? live.probs[live.emotions.indexOf(name)] : 0);
const faceVisible = () => Boolean(live.probs) && performance.now() - live.at < 600;

// Opens the camera straight away, then waits until the model is ready to read it.
async function useCamera(video, tell = () => {}) {
  const ed = window.emotionDetecter;
  await ed.startCamera(video);
  while (ed.stream && !ed.ready && !ed.failed) {
    tell("The model is still loading. The game starts when it's ready.");
    await new Promise((r) => setTimeout(r, 150));
  }
  return Boolean(ed.stream) && ed.ready;
}

function loadBest(key) {
  try { return Number(localStorage.getItem(key)) || 0; } catch { return 0; }
}
function saveBest(key, value) {
  try { localStorage.setItem(key, String(value)); } catch { /* storage unavailable */ }
}

function fitCanvas(canvas, width, height) {
  const dpr = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(width * dpr)) canvas.width = Math.round(width * dpr);
  if (canvas.height !== Math.round(height * dpr)) canvas.height = Math.round(height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

// A still copy of the current camera frame and what the model saw in it.
function snapshot() {
  const v = live.source;
  if (!v || v.readyState < 2) return null;
  const image = document.createElement("canvas");
  image.width = v.videoWidth;
  image.height = v.videoHeight;
  image.getContext("2d").drawImage(v, 0, 0);
  return { image, box: faceVisible() ? live.box?.slice() : null, width: live.width, height: live.height,
    probs: (live.smoothed || live.probs)?.slice() };
}

const liveView = () => ({ image: null, box: faceVisible() ? live.box : null, width: live.width, height: live.height,
  probs: live.smoothed || live.probs });

// Game camera view: mirrored video with the face box and the current emotion, like the main stage.
// With a frozen snapshot it shows that still frame instead (the moment the player lost).
function drawCamOverlay(canvas, video, frozen = null) {
  const rect = canvas.getBoundingClientRect();
  const ctx = fitCanvas(canvas, rect.width, rect.height);
  ctx.clearRect(0, 0, rect.width, rect.height);
  if (!frozen && live.source !== video) return;
  const view = frozen || liveView();
  // the camera view uses object-fit: cover, so scale to fill and crop the overflow
  const scale = Math.max(rect.width / view.width, rect.height / view.height);
  const ox = (rect.width - view.width * scale) / 2, oy = (rect.height - view.height * scale) / 2;
  if (frozen) {
    ctx.save();
    ctx.translate(rect.width, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(frozen.image, ox, oy, view.width * scale, view.height * scale);
    ctx.restore();
  }
  if (!view.box || !view.probs) return;
  let [x, y, w, h] = view.box;
  x = view.width - x - w;  // mirrored
  x = ox + x * scale; y = oy + y * scale; w *= scale; h *= scale;
  const p = view.probs, top = p.indexOf(Math.max(...p)), name = live.emotions[top];
  ctx.lineWidth = 3;
  ctx.strokeStyle = COLORS[name];
  ctx.beginPath(); ctx.roundRect(x, y, w, h, 8); ctx.stroke();
  const label = `${name[0].toUpperCase()}${name.slice(1)} ${Math.round(p[top] * 100)}%`;
  ctx.font = "600 13px Host Grotesk, system-ui, sans-serif";
  const tw = ctx.measureText(label).width + 16, lx = Math.max(3, Math.min(x, rect.width - tw - 3));
  const ly = y - 28 >= 0 ? y - 28 : y + 4;
  ctx.fillStyle = COLORS[name];
  ctx.beginPath(); ctx.roundRect(lx, ly, tw, 24, 6); ctx.fill();
  ctx.fillStyle = INK;
  ctx.textBaseline = "middle";
  ctx.fillText(label, lx + 8, ly + 12.5);
}

// ---------------------------------------------------------------- Reaction Dino (a cube with your face)

let W = 900;  // the visible width follows the shape of the canvas
const H = 330, GROUND = 262, CUBE = 56;
const GRAVITY = 2400, JUMP_SPEED = 860, THRESHOLD = 0.5;

const dino = {
  ctx: null, state: "ready", score: 0, best: loadBest("dino-best"), speed: 0,
  y: 0, vy: 0, ducking: false, obstacles: [], nextSpawn: 0, last: 0, wasSmiling: false, keys: {},
};

function dinoReset(state) {
  Object.assign(dino, { state, frozen: null, score: 0, speed: 380, y: 0, vy: 0, ducking: false,
    obstacles: [], nextSpawn: 1.2, wasSmiling: true });  // a smile held at start does not jump
}

function cubeBox() {
  const ducked = dino.ducking && dino.y === 0;
  const h = ducked ? 32 : CUBE, w = ducked ? 66 : CUBE;
  return { x: 70, y: GROUND - dino.y - h, w, h };
}

function spawnObstacle() {
  const bird = dino.score > 120 && Math.random() < 0.38;
  dino.obstacles.push(bird
    ? { kind: "bird", x: W + 20, y: GROUND - 66, w: 44, h: 26 }
    : { kind: "cactus", x: W + 20, y: GROUND - 46, w: 26 + Math.random() * 14, h: 46 });
}

function dinoStep(dt) {
  const smiling = prob(HAPPY) > THRESHOLD || dino.keys.jump;
  const surprised = prob(SURPRISE) > THRESHOLD || dino.keys.duck;
  if (dino.state !== "playing") return;
  if (smiling && !dino.wasSmiling && dino.y === 0) dino.vy = JUMP_SPEED;  // each new smile = one jump
  dino.wasSmiling = smiling;
  dino.ducking = surprised;

  dino.vy -= (dino.ducking ? GRAVITY * 1.8 : GRAVITY) * dt;  // ducking in the air drops faster
  dino.y = Math.max(0, dino.y + dino.vy * dt);
  if (dino.y === 0) dino.vy = Math.max(0, dino.vy);

  dino.speed += 9 * dt;
  dino.score += dino.speed * dt * 0.05;
  dino.nextSpawn -= dt;
  if (dino.nextSpawn <= 0) {
    spawnObstacle();
    dino.nextSpawn = 0.85 + Math.random() * 0.9 * (420 / dino.speed);
  }
  for (const o of dino.obstacles) o.x -= dino.speed * dt;
  dino.obstacles = dino.obstacles.filter((o) => o.x + o.w > -10);

  const c = cubeBox();
  const hit = dino.obstacles.some((o) => c.x + 4 < o.x + o.w && c.x + c.w - 4 > o.x && c.y + 4 < o.y + o.h && c.y + c.h > o.y + 4);
  if (hit) {
    dino.state = "over";
    dino.frozen = snapshot();  // keep the player's face exactly as it was when they lost
    window.emotionDetecter.stopCamera();
    if (Math.floor(dino.score) > dino.best) {
      dino.best = Math.floor(dino.score);
      saveBest("dino-best", dino.best);
    }
    $("dinoStart").textContent = "Restart";
  }
}

// The cube's face: the player's face cut out of the camera (mirrored), or the 3D face without a camera.
function drawCube(ctx, c) {
  ctx.save();
  ctx.beginPath();
  ctx.roundRect(c.x, c.y, c.w, c.h, 10);
  ctx.clip();
  const frozen = dino.state === "over" ? dino.frozen : null;
  const image = frozen ? frozen.image : live.source;
  const box = frozen ? frozen.box : (faceVisible() ? live.box : null);
  if (image && box && (frozen || image.readyState >= 2)) {
    const [bx, by, bw, bh] = box;
    const side = Math.max(bw, bh) * 1.25, cx = bx + bw / 2, cy = by + bh / 2;
    ctx.translate(c.x + c.w, c.y);
    ctx.scale(-1, 1);
    ctx.drawImage(image, cx - side / 2, cy - side / 2, side, side, 0, 0, c.w, c.h);
  } else {
    ctx.fillStyle = "#23272c";
    ctx.fillRect(c.x, c.y, c.w, c.h);
    const size = Math.min(c.w, c.h) * 0.98;
    ctx.drawImage(faceImage(dino.state === "over" ? "sad" : dino.y > 0 ? "happy" : dino.ducking ? "surprise" : "neutral"),
      c.x + (c.w - size) / 2, c.y + (c.h - size) / 2, size, size);
  }
  ctx.restore();
  ctx.lineWidth = 2.5;
  ctx.strokeStyle = FG;
  ctx.beginPath();
  ctx.roundRect(c.x, c.y, c.w, c.h, 10);
  ctx.stroke();
}

function drawCactus(ctx, o) {
  const t = o.w * 0.36, cx = o.x + o.w / 2;
  ctx.fillStyle = ctx.strokeStyle = "#aab1b8";
  ctx.lineWidth = 1;
  ctx.lineJoin = "round";
  const arm = (side, y) => {
    ctx.beginPath();
    ctx.roundRect(side < 0 ? cx - t * 1.5 : cx, y + 6, t * 1.5, t * 0.8, 4);
    ctx.roundRect(cx + side * t * 1.5 - (side < 0 ? 0 : t * 0.8), y - 8, t * 0.8, 20, 4);
    ctx.stroke(); ctx.fill();
  };
  arm(-1, o.y + 16);
  arm(1, o.y + 10);
  ctx.beginPath();
  ctx.roundRect(cx - t / 2, o.y, t, o.h + 1, [t / 2, t / 2, 0, 0]);
  ctx.stroke(); ctx.fill();
}

function drawBird(ctx, o, now) {
  const flap = Math.sin(now / 80) * 14, x = o.x, y = o.y;
  ctx.fillStyle = ctx.strokeStyle = "#aab1b8";
  ctx.lineWidth = 1;
  ctx.lineJoin = "round";
  ctx.beginPath();  // body, beak to the left, tail to the right
  ctx.moveTo(x - 4, y + 14);
  ctx.quadraticCurveTo(x + 8, y + 2, x + 24, y + 7);
  ctx.lineTo(x + 46, y + 4);
  ctx.lineTo(x + 40, y + 17);
  ctx.quadraticCurveTo(x + 22, y + 28, x + 8, y + 19);
  ctx.closePath();
  ctx.fill(); ctx.stroke();
  ctx.beginPath();  // wing
  ctx.moveTo(x + 14, y + 11);
  ctx.quadraticCurveTo(x + 26, y + 10 - flap * 1.6, x + 36, y + 11 - flap * 1.3);
  ctx.quadraticCurveTo(x + 32, y + 16, x + 24, y + 16);
  ctx.closePath();
  ctx.fill(); ctx.stroke();
  ctx.fillStyle = INK;
  ctx.beginPath(); ctx.arc(x + 8, y + 11, 2.4, 0, 7); ctx.fill();
}

function setText(id, html) { if ($(id).innerHTML !== html) $(id).innerHTML = html; }

function dinoDraw() {
  const rect = $("dinoCanvas").getBoundingClientRect();
  const ctx = fitCanvas($("dinoCanvas"), rect.width, rect.height);
  const k = rect.height / H;
  W = rect.width / k;
  ctx.scale(k, k);
  ctx.clearRect(0, 0, W, H);
  dino.scroll = (dino.scroll || 0) + (dino.state === "playing" ? dino.speed / 60 : 0);
  ctx.fillStyle = "#59616a";
  ctx.fillRect(0, GROUND - 1, W, 2);
  for (let i = 0; i < W / 90 + 2; i++) {  // pebbles make the speed visible
    const x = ((i * 90 - dino.scroll) % (W + 90) + W + 90) % (W + 90) - 40;
    ctx.beginPath(); ctx.roundRect(x, GROUND + 20 + (i % 3) * 13, 12 + (i % 2) * 14, 3, 2); ctx.fillStyle = "#3b4149"; ctx.fill();
  }
  for (const o of dino.obstacles) (o.kind === "bird" ? drawBird : drawCactus)(ctx, o, performance.now());
  drawCube(ctx, cubeBox());

  setText("dinoScore", String(Math.floor(dino.score)));
  setText("dinoBest", dino.best ? `Best ${dino.best}` : "");
  setText("dinoMsg", dino.state === "playing" ? "" : dino.state === "over"
    ? `Ouch.<small>You made it to ${Math.floor(dino.score)}. Press Restart to go again.</small>`
    : "Ready to run?<small class=\"key-hint\">No camera? The ↑ and ↓ keys work too.</small>");
}

function meter(id, value) {
  $(id).style.width = `${Math.round(value * 100)}%`;
  $(id).parentElement.classList.toggle("on", value > THRESHOLD);
}

async function dinoStart() {
  $("dinoStart").disabled = true;
  const ok = await useCamera($("dinoCam"), (t) => { $("dinoHint").textContent = t; });
  $("dinoStart").disabled = false;
  $("dinoHint").textContent = ok ? "" : "No camera, so play with the ↑ and ↓ keys.";
  dinoReset("playing");
  $("dinoStart").textContent = "Restart";
}

// ---------------------------------------------------------------- Actor Game

const ROUNDS = 5, COUNTDOWN = 3, PERFORM = 3, WINDOW = 6;
const TARGETS = Object.keys(COLORS).filter((e) => e !== "unsure");
const actorFace = (e) => `<div class="actor-face"><img src="${thumb(e)}" alt="" width="160" height="160"></div>`;
const actor = { run: 0, best: loadBest("actor-best") };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function rating(avg) {
  if (avg >= 85) return "Oscar-worthy";
  if (avg >= 65) return "Leading role";
  if (avg >= 45) return "Supporting role";
  return "Audience member";
}

// Returns the round's score, or null if a restart cancelled this run.
async function actorRound(run, target, index) {
  $("actorStage").style.setProperty("--mood", COLORS[target]);
  $("actorStage").innerHTML = `<div class="actor-round">Round ${index + 1} of ${ROUNDS}</div>${actorFace(target)}<div class="actor-target">${target[0].toUpperCase()}${target.slice(1)}</div>` +
    `<div class="actor-count" id="actorCount"></div><div class="actor-meter"><span id="actorMeter"></span></div>`;
  for (let c = COUNTDOWN; c > 0; c--) {
    if (run !== actor.run) return null;
    $("actorCount").textContent = `Get ready, ${c}`;
    await sleep(1000);
  }
  // Score = the most convincing moment: highest short-window average of the target probability.
  const recent = [];
  let best = 0;
  const end = performance.now() + PERFORM * 1000;
  while (performance.now() < end) {
    if (run !== actor.run) return null;
    $("actorCount").textContent = `Act! ${Math.ceil((end - performance.now()) / 1000)}`;
    recent.push(faceVisible() ? prob(target) : 0);
    if (recent.length > WINDOW) recent.shift();
    const avg = recent.reduce((a, b) => a + b, 0) / recent.length;
    best = Math.max(best, avg);
    $("actorMeter").style.width = `${Math.round(avg * 100)}%`;
    await sleep(80);
  }
  return Math.round(best * 100);
}

async function actorPlay() {
  const run = ++actor.run;  // pressing Restart starts a new run; the old one stops at its next check
  $("actorStart").textContent = "Restart";
  const ok = await useCamera($("actorCam"), (t) => {
    if (run === actor.run) $("actorStage").innerHTML = `${actorFace("neutral")}<div class="actor-target">One moment</div><div class="actor-best">${t}</div>`;
  });
  if (run !== actor.run) return;
  if (!ok) {
    $("actorStage").innerHTML = `${actorFace("sad")}<div class="actor-target">Camera needed</div>` +
      `<div class="actor-best">Allow camera access in the address bar, then press Start again.</div>`;
    $("actorStart").textContent = "Start";
    return;
  }
  const pool = [...TARGETS];
  const targets = Array.from({ length: ROUNDS }, () => pool.splice(Math.floor(Math.random() * pool.length), 1)[0]);
  const scores = [];
  for (const [i, t] of targets.entries()) {
    const s = await actorRound(run, t, i);
    if (s === null) return;
    scores.push(s);
  }
  const total = scores.reduce((a, b) => a + b, 0);
  if (total > actor.best) {
    actor.best = total;
    saveBest("actor-best", total);
  }
  $("actorStage").innerHTML = `<div class="actor-target">${rating(total / ROUNDS)}</div>` +
    `<div class="actor-total">${total} of ${ROUNDS * 100}</div>` +
    `<ul class="actor-scores">${targets.map((t, i) => `<li><img src="${thumb(t)}" alt="" width="34" height="34"><span>${t}</span>` +
      `<span class="bar"><span style="width:${scores[i]}%;background:${COLORS[t]}"></span></span><b>${scores[i]}</b></li>`).join("")}</ul>` +
    `<div class="actor-best">Your best: ${actor.best}</div>`;
  $("actorStart").textContent = "Play again";
}

// ---------------------------------------------------------------- loop, tabs, controls

function frame(now) {
  const dt = Math.min(0.05, (now - (dino.last || now)) / 1000);
  dino.last = now;
  if (!document.hidden) {
    if ($("game-dino").classList.contains("active")) {
      dinoStep(dt);
      dinoDraw();
      meter("dinoSmile", prob(HAPPY));
      meter("dinoSurprise", prob(SURPRISE));
      drawCamOverlay($("dinoCamOverlay"), $("dinoCam"), dino.state === "over" ? dino.frozen : null);
      if (dino.state === "over") $("dinoHint").textContent = "The camera is off.";
      else if (dino.state === "playing" && live.source === $("dinoCam")) $("dinoHint").textContent = faceVisible() ? "" : "No face. Look at the camera.";
    } else {
      drawCamOverlay($("actorCamOverlay"), $("actorCam"));
    }
  }
  requestAnimationFrame(frame);
}

function actorReady() {
  $("actorStage").innerHTML = `${actorFace("happy")}<div class="actor-target">Ready for your close-up?</div>` +
    (actor.best ? `<div class="actor-best">Your best: ${actor.best} of ${ROUNDS * 100}</div>` : "");
  $("actorStart").textContent = "Start";
}

function showGame(name) {
  for (const tab of document.querySelectorAll(".game-tab")) tab.setAttribute("aria-selected", String(tab.dataset.game === name));
  for (const panel of document.querySelectorAll(".game")) panel.classList.toggle("active", panel.id === `game-${name}`);
  // keep the camera with the game on screen if a game already has it
  const cams = { dino: $("dinoCam"), actor: $("actorCam") };
  if (live.source && Object.values(cams).includes(live.source) && live.source !== cams[name]) {
    window.emotionDetecter.startCamera(cams[name]);
  }
  if (name !== "actor") { actor.run++; actorReady(); }  // leaving the Actor Game stops a running round
}

document.querySelectorAll(".game-tab").forEach((tab) => tab.addEventListener("click", () => showGame(tab.dataset.game)));
$("dinoStart").addEventListener("click", dinoStart);
$("actorStart").addEventListener("click", actorPlay);

const keyMap = { ArrowUp: "jump", " ": "jump", ArrowDown: "duck" };
window.addEventListener("keydown", (e) => {
  if (!keyMap[e.key] || !$("game-dino").classList.contains("active") || dino.state !== "playing") return;
  e.preventDefault();
  dino.keys[keyMap[e.key]] = true;
});
window.addEventListener("keyup", (e) => { if (keyMap[e.key]) dino.keys[keyMap[e.key]] = false; });

window.emotionGames = { dino, actor, live, step: dinoStep, draw: dinoDraw };  // test hook

dinoReset("ready");
showGame("dino");
requestAnimationFrame(frame);
