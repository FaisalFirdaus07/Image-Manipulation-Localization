import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .forge import jpeg
from .losses import IGNORE


class ForgeryFolder(Dataset):
    def __init__(self, root, typed, crop=None, rescale=0.5):
        self.root, self.typed, self.crop, self.rescale = Path(root), typed, crop, rescale
        self.names = json.loads((self.root / "index.json").read_text())
        self.files = {p.stem: p for p in (self.root / "images").iterdir()}

    def __len__(self):
        return len(self.names)

    def load(self, i):
        n = self.names[i]
        img = cv2.cvtColor(cv2.imread(str(self.files[n])), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(self.root / "masks" / f"{n}.png"), cv2.IMREAD_GRAYSCALE)
        assert img.shape[:2] == mask.shape, n
        return img, mask

    def __getitem__(self, i):
        img, mask = self.load(i)
        if self.crop:
            img, mask = self.augment(img, mask)
        x = torch.from_numpy(img.transpose(2, 0, 1).copy()).float() / 255
        return x, torch.from_numpy(mask.copy()).long(), self.typed

    def augment(self, img, mask):
        rng = np.random.default_rng(int(torch.randint(2**31, (1,))))
        if rng.random() < self.rescale:
            s = float(np.exp(rng.uniform(np.log(0.5), np.log(2.5))))
            how = cv2.INTER_AREA if s < 1 else int(rng.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC]))
            size = (max(64, round(mask.shape[1] * s)), max(64, round(mask.shape[0] * s)))
            img = cv2.resize(img, size, interpolation=how)
            mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
        c, (h, w) = self.crop, mask.shape
        if h < c or w < c:
            ph, pw = max(0, c - h), max(0, c - w)
            img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT)
            mask = cv2.copyMakeBorder(mask, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=IGNORE)
            h, w = mask.shape
        y, x = int(rng.integers(0, h - c + 1)), int(rng.integers(0, w - c + 1))
        ys, xs = np.nonzero((mask > 0) & (mask != IGNORE))
        if len(ys) and rng.random() < 0.7:
            k = rng.integers(len(ys))
            y = int(np.clip(ys[k] - rng.integers(c), 0, h - c))
            x = int(np.clip(xs[k] - rng.integers(c), 0, w - c))
        img, mask = img[y:y + c, x:x + c], mask[y:y + c, x:x + c]
        if rng.random() < 0.5:
            img, mask = img[:, ::-1], mask[:, ::-1]
        if rng.random() < 0.3:
            img = jpeg(img, rng.integers(60, 96))
        return img, mask
