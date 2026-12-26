import torch
import torch.nn.functional as F

from .losses import IGNORE


def dice_per_image(p, t, eps=1.0):
    p, t = p.flatten(1), t.flatten(1)
    return 1 - (2 * (p * t).sum(1) + eps) / (p.sum(1) + t.sum(1) + eps)


def segmentation_loss(logits, label, typed, lambda_dice=1.0):
    logits = logits.float()
    logp = F.log_softmax(logits, 1)
    valid = label != IGNORE
    target = ((label > 0) & valid).float()
    log_fake, log_real = torch.logsumexp(logp[:, 1:], 1), logp[:, 0]
    bce = -(target * log_fake + (1 - target) * log_real)
    safe = torch.where(valid & typed[:, None, None], label, torch.zeros_like(label)).long()
    ce = F.nll_loss(logp, safe, reduction="none")
    seg = torch.where(typed[:, None, None], ce, bce)
    seg = ((seg * valid).flatten(1).sum(1) / valid.flatten(1).sum(1).clamp(min=1)).mean()

    dice = dice_per_image(log_fake.exp() * valid, target)
    kind = safe.flatten(1).amax(1)
    p_kind = logp.exp().gather(1, kind[:, None, None, None].expand(-1, 1, *label.shape[1:]))[:, 0]
    by_type = dice_per_image(p_kind * valid, (safe == kind[:, None, None]).float() * valid)
    dice = torch.where(typed, 0.5 * dice + 0.5 * by_type, dice)
    forged = target.flatten(1).any(1)
    dice = (dice * forged).sum() / forged.sum().clamp(min=1)
    return seg + lambda_dice * dice, seg.detach(), dice.detach()
