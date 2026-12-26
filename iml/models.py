from pathlib import Path

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

N_CLASSES = 4
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def encoder(name, pretrained, **kw):
    f = Path(__file__).parents[1] / "data/raw/weights" / f"{name}.safetensors"
    if pretrained and f.exists():
        kw["pretrained_cfg_overlay"] = {"file": str(f)}
    return timm.create_model(name, pretrained=pretrained, features_only=True, **kw)


def double_conv(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Normalise(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


class UNet(nn.Module):
    def __init__(self, widths=(32, 64, 128, 256, 512), use_skips=True):
        super().__init__()
        self.use_skips = use_skips
        self.norm = Normalise()
        self.enc = nn.ModuleList(double_conv(i, o) for i, o in zip((3,) + widths[:-1], widths))
        rev = widths[::-1]
        self.up = nn.ModuleList(nn.ConvTranspose2d(i, o, 2, stride=2) for i, o in zip(rev, rev[1:]))
        self.dec = nn.ModuleList(double_conv(o * 2 if use_skips else o, o) for o in rev[1:])
        self.head = nn.Conv2d(widths[0], N_CLASSES, 1)

    def forward(self, x):
        x, skips = self.norm(x), []
        for i, block in enumerate(self.enc):
            x = block(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        for up, dec, skip in zip(self.up, self.dec, skips[-2::-1]):
            x = up(x)
            x = dec(torch.cat([x, skip], 1) if self.use_skips else x)
        return self.head(x)


class SRM(nn.Module):
    def __init__(self):
        super().__init__()
        a = torch.zeros(5, 5)
        a[1:4, 1:4] = torch.tensor([[-1., 2, -1], [2, -4, 2], [-1, 2, -1]]) / 4
        b = torch.tensor([[-1., 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2],
                          [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]]) / 12
        c = torch.zeros(5, 5)
        c[2, 1:4] = torch.tensor([1., -2, 1]) / 2
        self.register_buffer("k", torch.stack([a, b, c]).unsqueeze(1).repeat(3, 1, 1, 1))

    def forward(self, x):
        x = F.pad(x * 255, (2, 2, 2, 2), mode="reflect")
        return F.conv2d(x, self.k, groups=3).clamp(-3, 3) / 3


class BayarConv(nn.Module):
    def __init__(self, out=3, k=5):
        super().__init__()
        self.k = k
        self.weight = nn.Parameter(torch.rand(out, 3, k * k - 1))

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            w = self.weight.float()
            total = w.sum(-1, keepdim=True)
            total = torch.where(total.abs() < 1e-4, torch.full_like(total, 1e-4), total)
            w = w / total
            mid = w.shape[-1] // 2
            w = torch.cat([w[..., :mid], -torch.ones_like(w[..., :1]), w[..., mid:]], -1)
            w = w.view(w.shape[0], 3, self.k, self.k)
            p = self.k // 2
            return F.conv2d(F.pad(x.float(), (p,) * 4, mode="reflect"), w) * 10


class DualUNet(nn.Module):
    def __init__(self, pretrained=True, use_noise=True):
        super().__init__()
        self.use_noise = use_noise
        self.norm = Normalise()
        self.rgb = encoder("resnet34", pretrained)
        ch = self.rgb.feature_info.channels()
        if use_noise:
            self.srm, self.bayar = SRM(), BayarConv()
            self.noise = encoder("resnet18", pretrained, in_chans=12)
            nch = self.noise.feature_info.channels()
            self.fuse = nn.ModuleList(
                nn.Sequential(nn.Conv2d(a + b, a, 1, bias=False), nn.BatchNorm2d(a), nn.ReLU(inplace=True))
                for a, b in zip(ch, nch))
        self.stem = double_conv(15 if use_noise else 3, 32)
        skips = [32] + ch[:-1]
        x, dec = ch[-1], []
        for s, o in zip(skips[::-1], (256, 128, 64, 48, 32)):
            dec.append(double_conv(x + s, o))
            x = o
        self.dec = nn.ModuleList(dec)
        self.head = nn.Conv2d(x, N_CLASSES, 1)

    def forward(self, x):
        rgb = self.norm(x)
        feats = self.rgb(rgb)
        if self.use_noise:
            noise = torch.cat([self.srm(x), self.bayar(x)], 1)
            feats = [f(torch.cat([a, b], 1)) for f, a, b in zip(self.fuse, feats, self.noise(noise))]
            rgb = torch.cat([rgb, noise], 1)
        skips = [self.stem(rgb)] + feats[:-1]
        y = feats[-1]
        for dec, s in zip(self.dec, skips[::-1]):
            y = dec(torch.cat([F.interpolate(y, size=s.shape[-2:], mode="bilinear", align_corners=False), s], 1))
        return self.head(y)


def build(name, pretrained=True):
    if name == "cnn":
        return UNet(use_skips=False)
    if name == "unet":
        return UNet()
    if name == "rgb_unet":
        return DualUNet(pretrained, use_noise=False)
    if name == "dual_unet":
        return DualUNet(pretrained)
    raise ValueError(name)


def predict_probs(model, x):
    h, w = x.shape[-2:]
    pad = (0, -w % 32, 0, -h % 32)
    return model(F.pad(x, pad, mode="replicate"))[..., :h, :w].float().softmax(1)
