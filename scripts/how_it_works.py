"""Real images and real model output for the "Follow one face" section of the web app.

Runs one FER-2013 test photo, one cat and one cartoon through the same steps as the app:
detector keypoints, face gate, alignment, eDv1.0, and 60 frames with simulated webcam noise
(the augmentation used in training) smoothed exactly like the live view.

Usage: python scripts/how_it_works.py      # writes web/assets/how/
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.align import fit_similarity  # noqa: E402
from src.augment import augment_video  # noqa: E402

FACE = "data/fer2013/test/surprise/PublicTest_49739228.jpg"
OTHERS = {"cat": "data/negatives/afhq/train/cat/flickr_cat_000127.jpg",
          "cartoon": "data/negatives/cartoon/cs10000898984263089511.png"}
OUT = ROOT / "web" / "assets" / "how"
FRAMES, FPS, SMOOTH_MS = 60, 30, 300
SHOWN = [2, 13, 22, 31, 41, 51, 59]  # frames pictured above the chart, good and bad ones


def keypoints(name, path):
    for line in open(ROOT / "data" / "aligned" / name):
        row = json.loads(line)
        if row["path"] == path:
            return row
    raise SystemExit(f"no keypoints for {path}")


def crop(gray, row, model):
    m = fit_similarity(np.array(row["kp"])[:4], np.array(model["template"]))
    size = (model["size"], model["size"])
    return m, cv2.warpAffine(gray, m, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "web/models/manifest.json").read_text())
    model, gate = manifest["models"][-1], manifest["gate"]
    emotion_net = ort.InferenceSession(str(ROOT / "web" / model["file"]))
    gate_net = ort.InferenceSession(str(ROOT / "web" / gate["file"]))

    def is_human(gray, row):
        x = (crop(gray, row, gate)[1] / 255 - gate["mean"]) / gate["std"]
        z = float(gate_net.run(None, {"input": x.astype(np.float32)[None, None]})[0].ravel()[0])
        return 1 / (1 + np.exp(-z)) >= gate["threshold"]

    def scores(batch):  # like the app: every face also mirrored, answers averaged
        x = ((batch - model["mean"]) / model["std"]).astype(np.float32)
        both = [emotion_net.run(None, {"input": v})[0] for v in (x, x[..., ::-1].copy())]
        return sum(np.exp(z) / np.exp(z).sum(1, keepdims=True) for z in both) / 2

    row = keypoints("keypoints.jsonl", FACE)
    gray = cv2.imread(str(ROOT / FACE), 0)
    assert is_human(gray, row)
    m, aligned = crop(gray, row, model)
    cv2.imwrite(str(OUT / "face.png"), cv2.resize(gray, None, fx=8, fy=8, interpolation=cv2.INTER_CUBIC))
    cv2.imwrite(str(OUT / "aligned.png"), aligned)
    for name, path in OTHERS.items():
        other = keypoints("neg_keypoints.jsonl", path)
        image = cv2.imread(str(ROOT / path))
        assert not is_human(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), other), f"{name} passed the gate"
        cv2.imwrite(str(OUT / f"{name}.jpg"), cv2.resize(image, (300, 300), interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 86])

    torch.manual_seed(4)
    noisy = torch.from_numpy(aligned / 255).float()[None, None].repeat(FRAMES, 1, 1, 1)
    for _ in range(3):  # three rounds: a really bad webcam, so that single frames do go wrong
        noisy = augment_video(noisy, max_shift=0.1, blur_prob=0.6, lowres_prob=0.6, noise_prob=1.0, erase_prob=0.6)
    noisy = noisy.clamp(0, 1).numpy()
    raw = scores(noisy)[:, manifest["emotions"].index("surprise")]
    alpha, smooth = 1 - np.exp(-1000 / FPS / SMOOTH_MS), [float(raw[0])]
    for p in raw[1:]:
        smooth.append(smooth[-1] + alpha * (float(p) - smooth[-1]))
    strip = np.hstack([noisy[i, 0] for i in SHOWN])
    cv2.imwrite(str(OUT / "frames.png"), (strip * 255).astype(np.uint8))

    result = {"size": gray.shape[0], "box": row["box"], "keypoints": row["kp"][:4], "matrix": m.round(4).tolist(),
              "template": model["template"], "scores": scores(aligned[None, None] / 255)[0].round(4).tolist(),
              "shown": SHOWN, "raw": raw.round(3).tolist(), "smooth": np.round(smooth, 3).tolist()}
    (OUT / "result.json").write_text(json.dumps(result) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
