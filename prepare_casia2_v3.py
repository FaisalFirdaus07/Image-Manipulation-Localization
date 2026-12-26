import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from prepare_real import DATA, RAW, Writer

OUT = DATA / "casia2_v3"
SAME, V1 = 20, 25
VAL, TEST = 300, 400
FORGED = re.compile(r"Tp_([SD])_\w{3}_\w_\w_([a-z]{3}\d{5})_([a-z]{3}\d{5})_")


def dhash(data):
    g = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    s = cv2.resize(g, (17, 16), interpolation=cv2.INTER_AREA)
    return (s[:, 1:] > s[:, :-1]).ravel()


def distances(a, b):
    a, b = a.astype(np.float32), b.astype(np.float32)
    return a.sum(1)[:, None] + b.sum(1)[None] - 2 * a @ b.T


def rows(folder, columns):
    for f in sorted((RAW / folder).glob("*.parquet")):
        p = pq.ParquetFile(f)
        for g in range(p.num_row_groups):
            yield from p.read_row_group(g, columns=columns).to_pylist()


def hashes(folder):
    names, out = [], []
    with ThreadPoolExecutor(6) as ex:
        for f in sorted((RAW / folder).glob("*.parquet")):
            p = pq.ParquetFile(f)
            for g in range(p.num_row_groups):
                t = p.read_row_group(g, columns=["image"]).column("image").to_pylist()
                names += [Path(r["path"]).name for r in t]
                out += ex.map(dhash, [r["bytes"] for r in t])
    return names, np.array(out)


class Groups(dict):
    def find(self, x):
        self.setdefault(x, x)
        while self[x] != x:
            x = self[x]
        return x

    def join(self, a, b):
        self[self.find(a)] = self.find(b)


def plan(authentic, forged, v1, seed=0):
    rng = np.random.default_rng(seed)
    a_names, a_hash = authentic
    f_names, f_hash = forged
    ids = ["".join(re.match(r"Au_([a-z]{3})_(\d+)", n).groups()) for n in a_names]
    same = Groups()
    d = distances(a_hash, a_hash)
    for i, j in zip(*np.nonzero(np.triu(d <= SAME, 1))):
        same.join(ids[i], ids[j])
    src = {n: {same.find(i)} for n, i in zip(a_names, ids)}
    src |= {n: {same.find(i) for i in FORGED.match(n).groups()[1:]} for n in f_names}
    d = distances(f_hash, a_hash)
    for i, j in zip(*np.nonzero(d <= SAME)):
        src[f_names[i]].add(same.find(ids[j]))

    linked = {s for n in np.array(a_names)[(distances(a_hash, v1[1]) <= V1).any(1)] for s in src[str(n)]}
    near = set(np.array(f_names)[(distances(f_hash, v1[1]) <= V1).any(1)].tolist())
    pool = [n for n in f_names if src[n] & linked or n in near]
    free = [n for n in f_names if not (src[n] & linked or n in near)]

    comp = Groups()
    for n in free:
        first, *more = src[n]
        for m in more:
            comp.join(first, m)
    members = defaultdict(list)
    for n in free:
        members[comp.find(next(iter(src[n])))].append(n)
    want = {k: VAL * sum(FORGED.match(n)[1] == k for n in free) / len(free) for k in "SD"}
    val, have = [], Counter()
    keys = sorted(members)
    for k in rng.permutation(len(keys)):
        kinds = Counter(FORGED.match(n)[1] for n in members[keys[k]])
        if len(members[keys[k]]) <= 60 and all(have[t] + kinds[t] <= want[t] + 1 for t in "SD"):
            val += members[keys[k]]
            have += kinds
    train = sorted(set(free) - set(val))
    used = {s for n in train + val for s in src[n]}
    clean = [n for n in pool if not src[n] & used]
    test = [clean[i] for i in rng.permutation(len(clean))[:TEST]]

    s_val, s_test = ({s for n in part for s in src[n]} for part in (val, test))
    s_train = {s for n in train for s in src[n]}
    au = [a_names[i] for i in rng.permutation(len(a_names))]
    a_test = [n for n in au if src[n] & linked and not src[n] & (s_train | s_val)][:len(test)]
    rest = [n for n in au if not src[n] & (linked | s_train | s_test)]
    a_val = sorted(rest, key=lambda n: not src[n] & s_val)[:len(val)]
    s_val |= {s for n in a_val for s in src[n]}
    a_train = [n for n in au if not src[n] & (linked | s_val | s_test)]
    return {"train": train + a_train, "val": val + a_val, "test": test + a_test}, src


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; nothing was changed")
    files = sorted((RAW / "casia2_authentic").glob("Au_*"))
    with ThreadPoolExecutor(6) as ex:
        authentic = [f.name for f in files], np.array(list(ex.map(lambda f: dhash(f.read_bytes()), files)))
    splits, src = plan(authentic, hashes("casia2"), hashes("casia1"))
    seen = {s: set().union(*(src[n] for n in names)) for s, names in splits.items()}
    assert not (seen["train"] & seen["val"] or seen["train"] & seen["test"] or seen["val"] & seen["test"])
    where = {n: s for s, names in splits.items() for n in names}
    out = {s: Writer(OUT / s) for s in splits}
    for f in files:
        if f.name in where:
            out[where[f.name]].add(f.stem, f.read_bytes(), None)
    for r in rows("casia2", ["image", "mask"]):
        n = r["image"]["path"]
        if n in where:
            out[where[n]].add(Path(n).stem, r["image"]["bytes"], r["mask"]["bytes"])
    for s, w in out.items():
        w.close()
        print("  ", dict(Counter(n[:4] for n in w.names)), flush=True)


if __name__ == "__main__":
    main()
