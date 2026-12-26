import io
import json
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAW = Path(__file__).parent / "data/raw"
PIECE = 2**20
HF = "https://huggingface.co/datasets/{}/resolve/main/{}"
C2, C1 = "KhangTruong/Casia-v2.0-Fake", "ThaneJoss/CASIAv1"
SOURCES = {
    "weights": [(f"weights/{m}.safetensors", f"https://huggingface.co/timm/{m}.a1_in1k/resolve/main/model.safetensors")
                for m in ("resnet34", "resnet18")],
    "coco": [("coco/val2017.zip", "http://images.cocodataset.org/zips/val2017.zip")],
    "casia2": [(f"casia2/{s}-{i:02d}.parquet", HF.format(C2, f"data/{s}/{s}-{i:05d}-of-{n:05d}.parquet"))
               for s, n in (("validation", 2), ("train", 12)) for i in range(n)],
    "casia1": [(f"casia1/test-{i:02d}.parquet", HF.format(C1, f"casiav1/parquet/test-{i:05d}-of-00006.parquet"))
               for i in range(6)],
    "cocoglide": [("cocoglide/CocoGlide.zip", "https://www.grip.unina.it/download/prog/TruFor/CocoGlide.zip")],
}


def request(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "python-urllib"})
    return urllib.request.urlopen(req, timeout=30)


def retry(fn, tries=40):
    for k in range(tries):
        try:
            return fn()
        except Exception as e:
            if k == tries - 1:
                raise
            err = e
            time.sleep(min(20, 1 + k))
    raise err


def total_size(url):
    with request(url, 0, 0) as r:
        return int(r.headers["Content-Range"].split("/")[1])


class Remote(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos, self.size = url, 0, retry(lambda: total_size(url))

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off + (0, self.pos, self.size)[whence]
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size or not len(buf):
            return 0
        a, b = self.pos, min(self.size, self.pos + len(buf)) - 1

        def get():
            with request(self.url, a, b) as r:
                d = r.read()
            if len(d) != b - a + 1:
                raise IOError("short read")
            return d
        data = retry(get)
        buf[:len(data)] = data
        self.pos += len(data)
        return len(data)


def coco_annotations():
    out = RAW / "coco/annotations/instances_val2017.json"
    if out.exists():
        return
    url = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
    with zipfile.ZipFile(io.BufferedReader(Remote(url), PIECE)) as z:
        data = z.read("annotations/instances_val2017.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    print("coco annotations done", flush=True)


def fetch(name, url, threads=2):
    out = RAW / name
    if out.exists():
        return print(name, "already present", flush=True)
    parts = out.with_name(out.name + ".pieces")
    parts.mkdir(parents=True, exist_ok=True)
    size = retry(lambda: total_size(url))
    n = -(-size // PIECE)

    def piece(i):
        dst, a = parts / f"{i:05d}", i * PIECE
        b = min(size, a + PIECE) - 1
        if dst.exists() and dst.stat().st_size == b - a + 1:
            return

        def get():
            with request(url, a, b) as r:
                data = r.read()
            if r.status != 206 or len(data) != b - a + 1:
                raise IOError("short read")
            dst.write_bytes(data)
        retry(get)

    t0 = time.time()
    with ThreadPoolExecutor(threads) as ex:
        for k, _ in enumerate(ex.map(piece, range(n)), 1):
            if k % 50 == 0:
                print(f"{name} {k}/{n} pieces, {time.time()-t0:.0f}s", flush=True)
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "wb") as f:
        for i in range(n):
            f.write((parts / f"{i:05d}").read_bytes())
    assert tmp.stat().st_size == size
    tmp.rename(out)
    for i in range(n):
        (parts / f"{i:05d}").unlink()
    parts.rmdir()
    print(name, "done", flush=True)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        if key == "coco":
            coco_annotations()
        for name, url in SOURCES[key]:
            fetch(name, url)
        if key in ("coco", "cocoglide"):
            for name, _ in SOURCES[key]:
                z = zipfile.ZipFile(RAW / name)
                bad = z.testzip()
                assert bad is None, bad
                z.extractall((RAW / name).parent)
            print(json.dumps({key: "extracted"}), flush=True)
