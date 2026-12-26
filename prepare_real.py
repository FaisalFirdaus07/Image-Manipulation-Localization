import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent
RAW, DATA = ROOT / "data/raw", ROOT / "data"


def ext(b):
    for sig, e in ((b"\xff\xd8", ".jpg"), (b"\x89PNG", ".png"), (b"II*\0", ".tif"), (b"MM\0*", ".tif"), (b"BM", ".bmp")):
        if b.startswith(sig):
            return e
    raise ValueError(b[:8])


class Writer:
    def __init__(self, out):
        self.out, self.names, self.skipped = Path(out), [], 0
        for s in ("images", "masks"):
            (self.out / s).mkdir(parents=True, exist_ok=True)

    def add(self, name, img_bytes, mask_bytes):
        img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            self.skipped += 1
            return
        if mask_bytes is None:
            mask = np.zeros(img.shape[:2], np.uint8)
        else:
            mask = cv2.imdecode(np.frombuffer(mask_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
            mask = None if mask is None else (mask > 127).astype(np.uint8)
            if mask is None or mask.shape != img.shape[:2] or not mask.any():
                self.skipped += 1
                return
        (self.out / "images" / (name + ext(img_bytes))).write_bytes(img_bytes)
        cv2.imwrite(str(self.out / "masks" / f"{name}.png"), mask)
        self.names.append(name)

    def close(self):
        (self.out / "index.json").write_text(json.dumps(self.names))
        print(self.out.relative_to(ROOT), len(self.names), "images, skipped", self.skipped, flush=True)


def parquet(files, out):
    import pyarrow.parquet as pq
    w = Writer(out)
    for f in files:
        for g in range((pf := pq.ParquetFile(f)).num_row_groups):
            t = pf.read_row_group(g, columns=["image", "mask"]).to_pylist()
            for k, r in enumerate(t):
                w.add(f"{f.stem}_{g:03d}_{k:04d}", r["image"]["bytes"], r["mask"] and r["mask"]["bytes"])
    w.close()


def casia1_native():
    src, w = DATA / "casia1/test", Writer(DATA / "casia1_native/test")
    for n in json.loads((src / "index.json").read_text()):
        f = next((src / "images").glob(n + ".*"))
        img = cv2.resize(cv2.imread(str(f)), (384, 256), interpolation=cv2.INTER_AREA)
        mask = cv2.imread(str(src / "masks" / f"{n}.png"), cv2.IMREAD_GRAYSCALE)
        small = cv2.resize(mask, (384, 256), interpolation=cv2.INTER_NEAREST) * 255
        w.add(n, cv2.imencode(".png", img)[1].tobytes(), cv2.imencode(".png", small)[1].tobytes() if mask.any() else None)
    w.close()


def cocoglide():
    def by_id(kind):
        return {int(re.search(r"_(\d+)(_up|_mask)?$", p.stem)[1]): p for p in (RAW / "cocoglide" / kind).iterdir()}
    fake, mask, real = by_id("fake"), by_id("mask"), by_id("real")
    assert fake.keys() == mask.keys() == real.keys() and len(fake) == 512
    seen = {int(n.split("_")[0]) for n in json.loads((DATA / "synthetic/train/index.json").read_text())}
    for out, ids in (("test", fake.keys() - seen), ("overlap", fake.keys() & seen)):
        w = Writer(DATA / "cocoglide" / out)
        for i in sorted(ids):
            w.add(f"{i:012d}_fake", fake[i].read_bytes(), mask[i].read_bytes())
            w.add(f"{i:012d}_real", real[i].read_bytes(), None)
        w.close()


if __name__ == "__main__":
    for key in sys.argv[1:]:
        if key == "casia2":
            parquet(sorted((RAW / "casia2").glob("train-*.parquet")), DATA / "casia2/train")
            parquet(sorted((RAW / "casia2").glob("validation-*.parquet")), DATA / "casia2/val")
        elif key == "casia1":
            parquet(sorted((RAW / "casia1").glob("*.parquet")), DATA / "casia1/test")
        elif key == "casia1_native":
            casia1_native()
        elif key == "cocoglide":
            cocoglide()
        else:
            raise SystemExit(f"unknown dataset {key}")
