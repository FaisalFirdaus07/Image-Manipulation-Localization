import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset, WeightedRandomSampler

from evaluate import evaluate
from iml import losses, losses_v3
from iml.data import ForgeryFolder
from iml.forge import jpeg
from iml.models import build

ROOT = Path(__file__).parent
SHARE = {"synthetic": 0.50, "forged": 0.35, "authentic": 0.15}


class CasiaTrain(ForgeryFolder):
    def load(self, i):
        img, mask = super().load(i)
        if self.files[self.names[i]].suffix == ".tif" and torch.rand(()) < 0.8:
            img = jpeg(img, int(torch.randint(75, 97, ())))
        return img, mask


def data(a):
    syn = ForgeryFolder(a.synthetic / "train", True, a.crop, a.rescale)
    cas = (CasiaTrain if a.recipe == "balanced" else ForgeryFolder)(a.casia / "train", False, a.crop, a.rescale)
    forged = [i for i, n in enumerate(cas.names) if n.startswith("Tp_")]
    real = [i for i, n in enumerate(cas.names) if n.startswith("Au_")]
    parts = {"synthetic": syn, "forged": Subset(cas, forged)}
    if a.recipe == "balanced":
        parts["authentic"] = Subset(cas, real)
        w = np.concatenate([np.full(len(p), SHARE[k] / len(p)) for k, p in parts.items()])
    else:
        w = np.ones(sum(map(len, parts.values())))
    print("train", a.recipe, {k: len(p) for k, p in parts.items()}, flush=True)
    sampler = WeightedRandomSampler(torch.as_tensor(w), a.steps * a.batch, replacement=True)
    vals = {"synthetic": ForgeryFolder(a.synthetic / "val", True), "casia2": ForgeryFolder(a.casia / "val", False)}
    return DataLoader(ConcatDataset(list(parts.values())), a.batch, sampler=sampler, drop_last=True,
                      num_workers=a.workers, pin_memory=True, persistent_workers=a.workers > 0), vals


def main(a):
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = a.out / f"{a.model}_{a.recipe}"
    last, done = out / "last.pt", out / "log.json"
    if done.exists() and not a.resume:
        raise SystemExit(f"{out} already has results; use --resume")
    if done.exists() and len(json.loads(done.read_text())) >= a.epochs:
        return print(f"{out.name}: all {a.epochs} epochs are already done", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    dl, vals = data(a)
    loss_fn = (losses_v3 if a.recipe == "balanced" else losses).segmentation_loss

    model = build(a.model).to(dev)
    enc = [p for n, p in model.named_parameters() if n.startswith(("rgb.", "noise."))]
    rest = [p for n, p in model.named_parameters() if not n.startswith(("rgb.", "noise."))]
    groups = [{"params": rest, "lr": a.lr}] + ([{"params": enc, "lr": a.lr / 5}] if enc else [])
    opt = torch.optim.AdamW(groups, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in groups], total_steps=a.epochs * a.steps, pct_start=.1)
    scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda")
    best, log = -1, []
    if last.exists():
        ck = torch.load(last, map_location=dev, weights_only=True)
        if (ck["epochs"], ck["steps"]) != (a.epochs, a.steps):
            raise SystemExit(f"{last} belongs to a run of {ck['epochs']} epochs x {ck['steps']} steps")
        for obj, key in ((model, "model"), (opt, "opt"), (sched, "sched"), (scaler, "scaler")):
            obj.load_state_dict(ck[key])
        best, log = ck["best"], ck["log"]
        torch.manual_seed(a.seed + len(log))
        del ck
        print(f"resuming {out.name} at epoch {len(log) + 1}/{a.epochs}", flush=True)
    for ep in range(len(log), a.epochs):
        model.train()
        t0, tot = time.time(), torch.zeros(3, device=dev)
        for step, (x, y, typed) in enumerate(dl, 1):
            x, y, typed = (v.to(dev, non_blocking=True) for v in (x, y, typed))
            with torch.autocast(dev, enabled=dev == "cuda"):
                logits = model(x)
            loss, seg, dice = loss_fn(logits, y, typed, a.lambda_dice)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += torch.stack([loss.detach(), seg, dice])
            if step % 200 == 0:
                print(f"  ep{ep} {step}/{len(dl)} loss {tot[0].item()/step:.3f} {step*a.batch/(time.time()-t0):.0f} img/s", flush=True)
        l = (tot / len(dl)).tolist()
        res = {k: evaluate(model, v, dev, limit=a.val_limit) for k, v in vals.items()}
        score = sum(r["f1"] for r in res.values()) / len(res)
        log.append({"epoch": ep, "loss": l[0], "L_seg": l[1], "L_dice": l[2], "val": res, "sec": time.time() - t0})
        print(f"ep{ep} loss {l[0]:.3f} seg {l[1]:.3f} dice {l[2]:.3f} | " +
              " | ".join(f"{k} F1 {r['f1']:.3f} AUC {r['image_auc']:.3f} FP {r['fp_area']:.3f}" for k, r in res.items()) +
              f" | {time.time()-t0:.0f}s", flush=True)
        if score > best:
            best = score
            torch.save({"model": a.model, "state": model.state_dict(), "epoch": ep, "val_f1": score,
                        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}}, out / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "best": best, "log": log, "epochs": a.epochs, "steps": a.steps}, out / "last.tmp")
        (out / "last.tmp").replace(last)
        done.write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="dual_unet", choices=["rgb_unet", "dual_unet"])
    p.add_argument("--recipe", default="balanced", choices=["old", "balanced"])
    p.add_argument("--synthetic", type=Path, default=ROOT / "data/synthetic")
    p.add_argument("--casia", type=Path, default=ROOT / "data/casia2_v3")
    p.add_argument("--out", type=Path, default=ROOT / "runs/stage3")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--steps", type=int, default=1499, help="per epoch; same as stage 2")
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--crop", type=int, default=384)
    p.add_argument("--rescale", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lambda-dice", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--val-limit", type=int, default=600)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    main(p.parse_args())
