import argparse, json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from iml.data import ForgeryFolder
from iml.forge import CLASS_NAMES
from iml.metrics import auc, f1_iou, image_score
from iml.models import build, predict_probs


def load(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=True)
    m = build(ck["model"], pretrained=False)
    m.load_state_dict(ck["state"])
    return m.to(dev).eval()


@torch.no_grad()
def evaluate(model, ds, dev, limit=None, thr=0.5):
    model.eval()
    if limit and limit < len(ds):
        ds = Subset(ds, np.random.default_rng(0).permutation(len(ds))[:limit].tolist())
    typed = (ds.dataset if isinstance(ds, Subset) else ds).typed
    f1s, ious, fp, scores, labels, flag_all = [], [], [], [], [], []
    kind, conf = defaultdict(list), np.zeros((4, 4), np.int64)
    for x, y, _ in DataLoader(ds, 1, num_workers=0):
        with torch.autocast(dev, enabled=dev == "cuda"):
            p = predict_probs(model, x.to(dev))[0]
        fake, y = (1 - p[0]).cpu().numpy(), y[0].numpy()
        pred, gt = fake > thr, y > 0
        scores.append(image_score(fake)); labels.append(gt.any())
        if gt.any():
            f, i = f1_iou(pred, gt)
            f1s.append(f); ious.append(i); flag_all.append(f1_iou(np.ones_like(gt), gt)[0])
            if typed:
                kind[CLASS_NAMES[int(y.max())]].append(f)
        else:
            fp.append(pred.mean())
        if typed:
            c = np.where(pred, p[1:].argmax(0).cpu().numpy() + 1, 0)
            conf += np.bincount(y.ravel() * 4 + c.ravel(), minlength=16).reshape(4, 4)
    r = {"n_forged": len(f1s), "n_authentic": len(fp), "f1": float(np.mean(f1s)), "iou": float(np.mean(ious)), "f1_flag_everything": float(np.mean(flag_all)),
         "fp_area": float(np.mean(fp)) if fp else None, "image_auc": auc(scores, labels)}
    if typed:
        r["f1_by_type"] = {k: float(np.mean(v)) for k, v in kind.items()}
        d = np.diag(conf)
        r["class_iou"] = dict(zip(CLASS_NAMES, (d / np.maximum(conf.sum(0) + conf.sum(1) - d, 1)).tolist()))
    return r


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint"); p.add_argument("data")
    p.add_argument("--binary", action="store_true", help="masks are 0/1, without manipulation type")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    r = evaluate(load(a.checkpoint, dev), ForgeryFolder(a.data, not a.binary), dev, a.limit)
    print(json.dumps(r, indent=1))
    Path(a.checkpoint).with_name(f"eval_{'_'.join(Path(a.data).parts[-2:])}.json").write_text(json.dumps(r, indent=1))
