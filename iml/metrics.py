import numpy as np


def f1_iou(pred, gt):
    tp = np.logical_and(pred, gt).sum()
    fp, fn = pred.sum() - tp, gt.sum() - tp
    if tp + fp + fn == 0:
        return 1.0, 1.0
    return float(2 * tp / (2 * tp + fp + fn)), float(tp / (tp + fp + fn))


def auc(scores, labels):
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def image_score(p_fake):
    flat = p_fake.ravel()
    k = max(1, flat.size // 100)
    return float(np.partition(flat, -k)[-k:].mean())
