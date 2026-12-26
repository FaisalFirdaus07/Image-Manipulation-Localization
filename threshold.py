import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from evaluate import load
from iml.data import ForgeryFolder
from iml.models import predict_probs

BINS = 100


@torch.no_grad()
def histograms(model, ds, dev):
    out = []
    for x, y, _ in DataLoader(ds, 1, num_workers=2):
        with torch.autocast(dev, enabled=dev == "cuda"):
            p = predict_probs(model, x.to(dev))[0]
        b = ((1 - p[0].float()) * BINS).long().clamp(0, BINS - 1).flatten()
        gt = (y[0].to(dev) > 0).flatten().long()
        out.append(torch.bincount(gt * BINS + b, minlength=2 * BINS).view(2, BINS).cpu().numpy())
    return np.stack(out)


def curve(h):
    above = h[:, :, ::-1].cumsum(2)[:, :, ::-1]
    fp, tp = above[:, 0], above[:, 1]
    n_forged = h[:, 1].sum(1)
    forged = n_forged > 0
    f1 = 2 * tp[forged] / (tp + fp + n_forged[:, None])[forged]
    area = fp[~forged] / h[~forged].sum((1, 2))[:, None]
    return {"f1": f1.mean(0), "missed": (f1 < 0.05).mean(0), "alarm": (area > 0.01).mean(0), "fp_area": area.mean(0)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("--checkpoint", default=str(Path(__file__).parent / "runs/stage3/dual_unet_balanced/best.pt"))
    p.add_argument("--binary", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--at", type=float, nargs="+", default=[.1, .2, .3, .4, .5, .6, .7, .75, .8, .85, .9, .95])
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ds = ForgeryFolder(a.data, not a.binary)
    if a.limit and a.limit < len(ds):
        ds = Subset(ds, np.random.default_rng(0).permutation(len(ds))[:a.limit].tolist())
    c = curve(histograms(load(a.checkpoint, dev), ds, dev))
    print(a.data, len(ds), "images")
    print("threshold" + "".join(f"{k:>9}" for k in c))
    for t in a.at:
        print(f"{t:>9.2f}" + "".join(f"{v[round(t * BINS)]:>9.3f}" for v in c.values()))
