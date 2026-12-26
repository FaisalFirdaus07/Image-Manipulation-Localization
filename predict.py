import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from evaluate import load
from iml.forge import CLASS_NAMES
from iml.metrics import image_score
from iml.models import predict_probs

ROOT = Path(__file__).parent
COLOURS = np.array([[0, 0, 0], [230, 75, 53], [60, 110, 230], [240, 180, 0]], np.uint8)


@torch.no_grad()
def analyse(model, rgb, dev, thr=0.5, max_side=1600):
    h, w = rgb.shape[:2]
    s = min(1, max_side / max(h, w))
    small = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else rgb
    x = torch.from_numpy(small.transpose(2, 0, 1).copy())[None].float().to(dev) / 255
    p = predict_probs(model, x)[0].cpu().numpy()
    p = np.stack([cv2.resize(c, (w, h)) for c in p]) if s < 1 else p
    fake = 1 - p[0]
    mask = fake > thr
    types = np.where(mask, p[1:].argmax(0) + 1, 0)
    overlay = rgb.copy()
    overlay[mask] = (0.45 * rgb[mask] + 0.55 * COLOURS[types[mask]]).astype(np.uint8)
    return {"heat": fake, "mask": mask, "types": types, "overlay": overlay, "score": image_score(fake),
            "area": {CLASS_NAMES[c]: float((types == c).mean()) for c in (1, 2, 3)}}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("image"); p.add_argument("--out", default="results")
    p.add_argument("--checkpoint", default=str(ROOT / "runs/stage3/dual_unet_balanced/best.pt"))
    p.add_argument("--threshold", type=float, default=0.5)
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bgr = cv2.imdecode(np.fromfile(a.image, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"cannot read {a.image}")
    r = analyse(load(a.checkpoint, dev), bgr[..., ::-1].copy(), dev, a.threshold)
    out, stem = Path(a.out), Path(a.image).stem
    out.mkdir(parents=True, exist_ok=True)
    for name, im in {"mask": r["mask"].astype(np.uint8) * 255, "heat": (r["heat"] * 255).astype(np.uint8),
                     "types": COLOURS[r["types"]][..., ::-1], "overlay": r["overlay"][..., ::-1]}.items():
        cv2.imencode(".png", im)[1].tofile(str(out / f"{stem}_{name}.png"))
    print(f"suspicion score {r['score']:.3f}; flagged area " + ", ".join(f"{k} {v:.1%}" for k, v in r["area"].items()))
