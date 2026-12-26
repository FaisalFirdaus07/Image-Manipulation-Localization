import torch
import torch.nn.functional as F

IGNORE = 255


def dice_loss(p, t, eps=1.0):
    p, t = p.flatten(), t.flatten()
    return 1 - (2 * (p * t).sum() + eps) / (p.sum() + t.sum() + eps)


def segmentation_loss(logits, label, typed, lambda_dice=1.0):
    logits = logits.float()
    logp = F.log_softmax(logits, 1)
    valid = label != IGNORE
    target = ((label > 0) & valid).float()

    log_fake, log_real = torch.logsumexp(logp[:, 1:], 1), logp[:, 0]
    bce = -(target * log_fake + (1 - target) * log_real)
    safe = torch.where(valid & typed[:, None, None], label, torch.zeros_like(label)).long()
    ce = F.nll_loss(logp, safe, reduction="none")
    per_pixel = torch.where(typed[:, None, None], ce, bce)
    seg = (per_pixel * valid).sum() / valid.sum().clamp(min=1)

    dice = dice_loss(log_fake.exp() * valid, target)
    if typed.any():
        p, y, v = logp[typed].exp(), safe[typed], valid[typed]
        present = [c for c in (1, 2, 3) if (y == c).any()]
        if present:
            per_class = [dice_loss(p[:, c] * v, (y == c).float()) for c in present]
            dice = 0.5 * dice + 0.5 * torch.stack(per_class).mean()
    return seg + lambda_dice * dice, seg.detach(), dice.detach()
