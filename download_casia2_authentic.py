import io
import sys
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq

from download import HF, RAW, Remote

URL = HF.format("KhangTruong/Casia-v2.0", "data/cross_test-00000-of-00001.parquet")
OUT = RAW / "casia2_authentic"


class Ranged(Remote):
    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        start, step = self.pos, 4 * 2**20

        def piece(a):
            r, buf = Remote.__new__(Remote), bytearray(min(step, start + n - a))
            r.url, r.size, r.pos = self.url, self.size, a
            r.readinto(buf)
            return bytes(buf)
        with ThreadPoolExecutor(2) as ex:
            data = b"".join(ex.map(piece, range(start, start + n, step)))
        self.pos = start + n
        return data


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    f = pq.ParquetFile(Ranged(URL))
    for g in range(f.num_row_groups):
        done = OUT / f".group{g}.done"
        names = f.read_row_group(g, columns=["image.path"]).column("image").to_pylist()
        if done.exists() or not any(r["path"].startswith("Au_") for r in names):
            continue
        for r in f.read_row_group(g, columns=["image"]).column("image").to_pylist():
            if r["path"].startswith("Au_"):
                (OUT / r["path"]).write_bytes(r["bytes"])
        done.touch()
        print("row group", g, "done,", len(list(OUT.glob("Au_*"))), "authentic photos", flush=True)


if __name__ == "__main__":
    sys.exit(main())
