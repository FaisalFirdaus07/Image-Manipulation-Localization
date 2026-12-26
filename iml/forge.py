import cv2
import numpy as np

AUTHENTIC, INSERTED, REMOVED, BACKGROUND = 0, 1, 2, 3
CLASS_NAMES = ["authentic", "inserted", "removed", "background"]


def _soft(mask, rng):
    a = mask.astype(np.float32)
    k = int(rng.choice([0, 3, 5, 7]))
    return cv2.GaussianBlur(a, (k, k), 0) if k else a


def _blend(base, top, alpha):
    a = alpha[..., None]
    return np.clip(base * (1 - a) + top * a, 0, 255).astype(np.uint8)


def _match_colour(src, src_mask, dst, strength):
    px = src[src_mask > 0].astype(np.float32)
    ref = dst.reshape(-1, 3).astype(np.float32)
    ms, ss, mr, sr = px.mean(0), px.std(0) + 1e-3, ref.mean(0), ref.std(0)
    moved = (src.astype(np.float32) - ms) * np.clip(sr / ss, 0.6, 1.6) + mr
    return np.clip(src * (1 - strength) + moved * strength, 0, 255).astype(np.uint8)


def insert_object(host, donor, donor_mask, rng):
    H, W = host.shape[:2]
    ys, xs = np.nonzero(donor_mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    obj, m = donor[y0:y1, x0:x1], donor_mask[y0:y1, x0:x1].astype(np.uint8)
    if rng.random() < 0.5:
        obj, m = obj[:, ::-1].copy(), m[:, ::-1].copy()
    s = rng.uniform(0.7, 1.4)
    s = min(s, 0.8 * H / m.shape[0], 0.8 * W / m.shape[1])
    size = (max(8, int(m.shape[1] * s)), max(8, int(m.shape[0] * s)))
    obj = cv2.resize(obj, size, interpolation=cv2.INTER_LINEAR)
    m = cv2.resize(m, size, interpolation=cv2.INTER_NEAREST)
    if m.sum() == 0:
        return None
    if rng.random() < 0.6:
        obj = _match_colour(obj, m, host, rng.uniform(0.2, 0.7))
    h, w = m.shape
    ty, tx = int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1))
    layer, full = host.copy(), np.zeros((H, W), np.uint8)
    layer[ty:ty + h, tx:tx + w] = np.where(m[..., None] > 0, obj, layer[ty:ty + h, tx:tx + w])
    full[ty:ty + h, tx:tx + w] = m
    out = _blend(host, layer, np.maximum(_soft(full, rng), 0) * 1.0)
    return out, np.where(full > 0, INSERTED, AUTHENTIC).astype(np.uint8)


def remove_object(img, mask, rng):
    k = int(rng.integers(5, 14))
    hole = cv2.dilate(mask.astype(np.uint8), np.ones((k, k), np.uint8))
    H, W = hole.shape
    method = rng.choice(["telea", "ns", "clone"], p=[0.25, 0.25, 0.5])
    out = None
    if method == "clone":
        ys, xs = np.nonzero(hole)
        h, w = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
        for _ in range(30):
            dy = int(rng.integers(-ys.min(), H - ys.max()))
            dx = int(rng.integers(-xs.min(), W - xs.max()))
            if abs(dy) < h * 0.5 and abs(dx) < w * 0.5:
                continue
            if hole[ys + dy, xs + dx].mean() < 0.02:
                layer = img.copy()
                layer[ys, xs] = img[ys + dy, xs + dx]
                out = _blend(img, layer, _soft(hole, rng))
                core = mask > 0
                out[core] = layer[core]
                break
    if out is None:
        flag = cv2.INPAINT_NS if method == "ns" else cv2.INPAINT_TELEA
        out = cv2.inpaint(img, hole, 5, flag)
        if rng.random() < 0.5:
            noise = rng.normal(0, rng.uniform(1, 5), img.shape)
            out = np.where(hole[..., None] > 0, np.clip(out + noise, 0, 255), out).astype(np.uint8)
    return out, np.where(hole > 0, REMOVED, AUTHENTIC).astype(np.uint8)


def alter_background(img, fg_mask, other, rng):
    H, W = fg_mask.shape
    mode = rng.choice(["swap", "blur", "recolour"], p=[0.7, 0.15, 0.15])
    if mode == "swap":
        s = max(H / other.shape[0], W / other.shape[1])
        bg = cv2.resize(other, (int(np.ceil(other.shape[1] * s)), int(np.ceil(other.shape[0] * s))))[:H, :W]
    elif mode == "blur":
        bg = cv2.GaussianBlur(img, (0, 0), rng.uniform(3, 9))
    else:
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.int32)
        hsv[..., 0] = (hsv[..., 0] + int(rng.integers(25, 155))) % 180
        hsv[..., 2] = np.clip(hsv[..., 2] * rng.uniform(0.6, 1.4), 0, 255)
        bg = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    out = _blend(bg, img, _soft(fg_mask, rng))
    return out, np.where(fg_mask > 0, AUTHENTIC, BACKGROUND).astype(np.uint8)


def jpeg(img, quality):
    ok, buf = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    assert ok
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1].copy()
