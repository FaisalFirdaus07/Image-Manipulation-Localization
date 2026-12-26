import argparse, json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from iml import forge

ROOT = Path(__file__).parent


def read(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def raster(ann, h, w):
    m = np.zeros((h, w), np.uint8)
    for p in ann["segmentation"]:
        cv2.fillPoly(m, [np.round(np.array(p).reshape(-1, 2)).astype(np.int32)], 1)
    return m


def pick(anns, h, w, rng, lo=0.01, hi=0.35):
    ok = [a for a in anns if lo * h * w < a["area"] < hi * h * w]
    return raster(ok[rng.integers(len(ok))], h, w) if ok else None


def forge_one(job):
    cv2.setNumThreads(1)
    img_dir, out, item, donor, other, seed = job
    rng = np.random.default_rng(seed)
    img = read(Path(img_dir) / item["file"])
    h, w = img.shape[:2]
    made = {"authentic": (img, np.zeros((h, w), np.uint8))}

    if rng.random() < 0.35:
        src, m = img, pick(item["anns"], h, w, rng)
    else:
        src = read(Path(img_dir) / donor["file"])
        m = pick(donor["anns"], *src.shape[:2], rng)
    if m is not None and m.any():
        r = forge.insert_object(img, src, m, rng)
        if r is not None:
            made["inserted"] = r
    m = pick(item["anns"], h, w, rng, hi=0.25)
    if m is not None and m.any():
        made["removed"] = forge.remove_object(img, m, rng)
    big = [raster(a, h, w) for a in item["anns"] if a["area"] > 0.02 * h * w]
    if big:
        fg = np.maximum.reduce(big)
        if 0.08 < fg.mean() < 0.7:
            made["background"] = forge.alter_background(img, fg, read(Path(img_dir) / other["file"]), rng)

    names = []
    for kind, (im, lab) in made.items():
        name = f"{item['id']:012d}_{kind}"
        cv2.imwrite(f"{out}/images/{name}.jpg", im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(70, 97))])
        cv2.imwrite(f"{out}/masks/{name}.png", lab)
        names.append(name)
    return names


def main(images, annotations, out, workers, limit, seed=0):
    coco = json.loads(Path(annotations).read_text())
    by_img = defaultdict(list)
    for a in coco["annotations"]:
        if not a["iscrowd"] and isinstance(a["segmentation"], list):
            by_img[a["image_id"]].append({"segmentation": a["segmentation"], "area": a["area"]})
    items = [{"id": i["id"], "file": i["file_name"], "anns": by_img[i["id"]]}
             for i in sorted(coco["images"], key=lambda i: i["id"])]
    rng = np.random.default_rng(seed)
    items = [items[i] for i in rng.permutation(len(items))][:limit]
    n = len(items)
    cuts = {"train": items[:int(.8 * n)], "val": items[int(.8 * n):int(.9 * n)], "test": items[int(.9 * n):]}
    for split, group in cuts.items():
        d = Path(out) / split
        for s in ("images", "masks"):
            (d / s).mkdir(parents=True, exist_ok=True)
        with_obj = [i for i in group if i["anns"]]
        jobs = [(str(images), str(d), it, with_obj[rng.integers(len(with_obj))],
                 group[rng.integers(len(group))], int(rng.integers(2**31))) for it in group]
        if (d / "index.json").exists():
            print(split, "already built", flush=True)
            continue
        with ProcessPoolExecutor(workers) as ex:
            names = [x for r in ex.map(forge_one, jobs, chunksize=16) for x in r]
        (d / "index.json").write_text(json.dumps(names))
        kinds = defaultdict(int)
        for x in names:
            kinds[x.split("_")[1]] += 1
        print(split, dict(kinds), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--images", default=ROOT / "data/raw/coco/val2017")
    p.add_argument("--annotations", default=ROOT / "data/raw/coco/annotations/instances_val2017.json")
    p.add_argument("--out", default=ROOT / "data/synthetic")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=None)
    main(**vars(p.parse_args()))
