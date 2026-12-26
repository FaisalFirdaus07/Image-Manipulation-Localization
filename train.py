import argparse, json, time
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader

from evaluate import evaluate
from iml.data import ForgeryFolder
from iml.losses import segmentation_loss
from iml.models import build

ROOT = Path(__file__).parent


def main(a):
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out) / a.model
    last = out / "last.pt"
    if a.resume and (out / "log.json").exists() and len(json.loads((out / "log.json").read_text())) >= a.epochs:
        return print(f"{a.model}: all {a.epochs} epochs are already done", flush=True)
    resume = a.resume and last.exists()
    if (out / "best.pt").exists() and not (a.overwrite or a.resume):
        raise SystemExit(f"{out/'best.pt'} exists; pass --overwrite to replace it")
    out.mkdir(parents=True, exist_ok=True)

    sets = [ForgeryFolder(Path(a.synthetic) / "train", True, a.crop, a.rescale)]
    vals = {"synthetic": ForgeryFolder(Path(a.synthetic) / "val", True)}
    if a.casia and Path(a.casia, "train/index.json").exists():
        sets.append(ForgeryFolder(Path(a.casia) / "train", False, a.crop, a.rescale))
        vals["casia2"] = ForgeryFolder(Path(a.casia) / "val", False)
    print("train", [len(s) for s in sets], "val", {k: len(v) for k, v in vals.items()}, flush=True)
    dl = DataLoader(ConcatDataset(sets), a.batch, shuffle=True, drop_last=True, num_workers=a.workers,
                    pin_memory=True, persistent_workers=a.workers > 0)

    model = build(a.model).to(dev)
    enc = [p for n, p in model.named_parameters() if n.startswith(("rgb.", "noise."))]
    rest = [p for n, p in model.named_parameters() if not n.startswith(("rgb.", "noise."))]
    groups = [{"params": rest, "lr": a.lr}] + ([{"params": enc, "lr": a.lr / 5}] if enc else [])
    opt = torch.optim.AdamW(groups, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in groups], total_steps=a.epochs * len(dl), pct_start=.1)
    scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda")

    best, log = -1, []
    if resume:
        ck = torch.load(last, map_location=dev, weights_only=True)
        if ck["epochs"] != a.epochs:
            raise SystemExit(f"{last} belongs to a {ck['epochs']}-epoch run; use --epochs {ck['epochs']}")
        for obj, key in ((model, "model"), (opt, "opt"), (sched, "sched"), (scaler, "scaler")):
            obj.load_state_dict(ck[key])
        best, log = ck["best"], ck["log"]
        torch.manual_seed(a.seed + len(log))
        del ck
        print(f"resuming {a.model} at epoch {len(log) + 1}/{a.epochs}", flush=True)
    elif a.resume:
        print(f"{a.model}: no last.pt, starting at epoch 1", flush=True)
    for ep in range(len(log), a.epochs):
        model.train()
        t0, tot = time.time(), torch.zeros(3, device=dev)
        for step, (x, y, typed) in enumerate(dl, 1):
            x, y, typed = (v.to(dev, non_blocking=True) for v in (x, y, typed))
            with torch.autocast(dev, enabled=dev == "cuda"):
                logits = model(x)
            loss, seg, dice = segmentation_loss(logits, y, typed, a.lambda_dice)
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
              " ".join(f"{k} F1 {r['f1']:.3f} AUC {r['image_auc']:.3f}" for k, r in res.items()) +
              f" | {time.time()-t0:.0f}s", flush=True)
        if score > best:
            best = score
            torch.save({"model": a.model, "state": model.state_dict(), "epoch": ep, "val_f1": score, "args": vars(a)}, out / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "best": best, "log": log, "epochs": a.epochs}, out / "last.tmp")
        (out / "last.tmp").replace(last)
        (out / "log.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="dual_unet", choices=["cnn", "unet", "rgb_unet", "dual_unet"])
    p.add_argument("--synthetic", default=str(ROOT / "data/synthetic"))
    p.add_argument("--casia", default=str(ROOT / "data/casia2"))
    p.add_argument("--out", default=str(ROOT / "runs"))
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--crop", type=int, default=384)
    p.add_argument("--rescale", type=float, default=0.5, help="share of training images randomly rescaled 0.5-2.5x")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lambda-dice", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--val-limit", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--resume", action="store_true", help="continue from last.pt; skip if finished")
    main(p.parse_args())
