"""The seven face meshes on the web app's start screen, measured on real faces.

Per emotion, the FER-2013 training faces that look at the camera and that eDv1.0 reads most clearly
go through MediaPipe's face landmarker (468 points in 3D). The points are moved onto the same
position, size and rotation and averaged; the difference to neutral is then made larger. The landmarker runs in the browser, so this script
serves a page: open the address it prints and wait for "saved".

Usage: python scripts/face_mesh.py      # writes web/assets/mesh.json
"""
import json
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.align import fit_similarity  # noqa: E402

OUT, TOP, PORT = ROOT / "web" / "assets" / "mesh.json", 240, 8766
EXAGGERATE = 1.55  # how far each expression is pushed away from neutral, to read well at small sizes
# points that hardly move with an expression: eye corners, nose bridge, forehead, temples
STABLE = [33, 133, 263, 362, 168, 6, 197, 10, 109, 338, 127, 356, 234, 454]

PAGE = """<!doctype html><meta charset=utf-8><p id=s>starting</p><script type=module>
import { FaceLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.1.0/vision_bundle.mjs";
const faces = FACES, out = {}, s = document.getElementById("s");
const v = await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.1.0/wasm");
const lm = await FaceLandmarker.createFromOptions(v, { baseOptions: { modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" }, runningMode: "IMAGE", numFaces: 1, minFaceDetectionConfidence: 0.3 });
const c = document.createElement("canvas"); c.width = c.height = 512; const x = c.getContext("2d");
for (const [e, paths] of Object.entries(faces)) { out[e] = [];
  for (const p of paths) { const im = new Image(); im.src = "/" + p; await im.decode();
    x.fillStyle = "#808080"; x.fillRect(0, 0, 512, 512); x.imageSmoothingQuality = "high"; x.drawImage(im, 80, 80, 352, 352);
    const r = lm.detect(c).faceLandmarks[0]; if (r) out[e].push(r.slice(0, 468).map((q) => [q.x, q.y, q.z])); s.textContent = e + " " + out[e].length; } }
const pairs = (l) => l.map((k) => [k.start, k.end]);
const F = FaceLandmarker, r = await fetch("/save", { method: "POST", body: JSON.stringify({ points: out, mesh: pairs(F.FACE_LANDMARKS_TESSELATION),
  lines: pairs([...F.FACE_LANDMARKS_LIPS, ...F.FACE_LANDMARKS_LEFT_EYE, ...F.FACE_LANDMARKS_RIGHT_EYE, ...F.FACE_LANDMARKS_LEFT_EYEBROW, ...F.FACE_LANDMARKS_RIGHT_EYEBROW, ...F.FACE_LANDMARKS_FACE_OVAL]) }) });
s.textContent = await r.text();
</script>"""


def pick_faces():
    manifest = json.loads((ROOT / "web/models/manifest.json").read_text())
    model, names = manifest["models"][-1], manifest["emotions"]
    net = ort.InferenceSession(str(ROOT / "web" / model["file"]))
    found = {e: [] for e in names}
    for line in open(ROOT / "data/aligned/keypoints.jsonl"):
        row = json.loads(line)
        if "fer2013/train/" not in row["path"] or not row["ok"]:
            continue
        kp = np.array(row["kp"])[:4]
        eyes = np.linalg.norm(kp[1] - kp[0])
        if eyes < 13 or abs(np.dot(kp[2] - (kp[0] + kp[1]) / 2, kp[1] - kp[0])) / eyes ** 2 > 0.05:
            continue  # too small, or not looking at the camera
        gray = cv2.imread(str(ROOT / row["path"]), 0)
        crop = cv2.warpAffine(gray, fit_similarity(kp, np.array(model["template"])), (64, 64), borderMode=cv2.BORDER_REPLICATE)
        z = net.run(None, {"input": ((crop / 255 - model["mean"]) / model["std"]).astype(np.float32)[None, None]})[0][0]
        label = row["path"].split("/")[-2]
        p = np.exp(z - z.max())
        found[label].append((float(p[names.index(label)] / p.sum()), row["path"]))
    return {e: [p for _, p in sorted(f, reverse=True)[:TOP]] for e, f in found.items()}


def fit(points, target):  # rotation, scale and shift that bring the stable points onto the target
    a, b = points[STABLE], target[STABLE]
    ca, cb = a.mean(0), b.mean(0)
    u, d, vt = np.linalg.svd((b - cb).T @ (a - ca))
    flip = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    rot = u @ flip @ vt
    return (points - ca) @ rot.T * (np.trace(np.diag(d) @ flip) / ((a - ca) ** 2).sum()) + cb


def average(raw):
    sets = {e: np.array(v) for e, v in raw["points"].items()}
    for e in ("sad", "angry", "disgust"):  # the most closed mouths: crying and shouting faces all look alike
        gap = np.abs(sets[e][:, 14, 1] - sets[e][:, 13, 1])
        sets[e] = sets[e][np.argsort(gap)[:len(gap) // 3]]
    ref = sets["neutral"][0]
    for _ in range(4):
        ref = np.mean([fit(p, ref) for p in sets["neutral"]], axis=0)
    # upright, facing the camera, centred, face height about 2
    right, left = ref[[33, 133]].mean(0), ref[[263, 362]].mean(0)
    x = left - right
    x /= np.linalg.norm(x)
    y = ref[152] - ref[10]
    y -= x * (x @ y)
    y /= np.linalg.norm(y)
    axes = np.array([x, y, np.cross(x, y)])
    centre, scale = (ref[10] + ref[152]) / 2, 2 / np.linalg.norm(ref[152] - ref[10])
    ref = (ref - centre) @ axes.T * scale
    faces = {e: np.median([fit(p, ref) for p in v], axis=0) for e, v in sets.items()}
    calm = faces["neutral"]
    faces = {e: (calm + EXAGGERATE * (f - calm)).round(3).tolist() for e, f in faces.items()}
    edges = {tuple(sorted(p)) for p in raw["mesh"]}
    return {"count": {e: len(v) for e, v in sets.items()}, "faces": faces, "mesh": sorted(edges),
            "lines": sorted({tuple(sorted(p)) for p in raw["lines"]})}


def main():
    page = PAGE.replace("FACES", json.dumps(pick_faces())).encode()

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args):
            super().__init__(*args, directory=str(ROOT))

        def log_message(self, *args):
            pass

        def answer(self, body, kind):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.answer(page, "text/html") if self.path == "/" else super().do_GET()

        def do_POST(self):
            raw = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            result = average(raw)
            OUT.write_text(json.dumps(result, separators=(",", ":")) + "\n")
            print("saved", OUT, result["count"], flush=True)
            self.answer(b"saved", "text/plain")

    print(f"open http://localhost:{PORT}/", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
