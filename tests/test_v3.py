import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parents[1]))
from iml.losses import IGNORE
from iml.losses_v3 import segmentation_loss
from prepare_casia2_v3 import plan


def perfect(label):
    return 20 * torch.nn.functional.one_hot(label, 4).permute(0, 3, 1, 2).float()


def test_loss_perfect_wrong_ignored_and_binary():
    y = torch.zeros(3, 16, 16, dtype=torch.long); y[0, :8] = 2; y[1, 4:9] = 3
    typed = torch.tensor([True, True, True])
    good = segmentation_loss(perfect(y), y, typed)[0]
    assert good < 1e-3 < 1 < segmentation_loss(perfect((y + 1) % 4), y, typed)[0]
    y2 = y.clone(); y2[:, -2:] = IGNORE
    assert torch.isclose(segmentation_loss(perfect(y), y2, typed)[0], good, atol=1e-3)
    b = (y > 0).long()
    assert segmentation_loss(perfect(y), b, ~typed)[0] < 1e-3
    assert segmentation_loss(perfect(y), b, typed)[0] > 0.5


def test_small_region_counts_as_much_as_a_large_one():
    y = torch.zeros(2, 64, 64, dtype=torch.long); y[0, :48] = 1; y[1, :4, :4] = 1
    typed = torch.tensor([False, False])
    miss = []
    for k in (0, 1):
        p = y.clone(); p[k] = 0
        miss.append(segmentation_loss(perfect(p), y, typed)[2].item())
    assert abs(miss[0] - miss[1]) < 0.05


def test_all_authentic_batch_has_finite_gradient():
    x = torch.randn(2, 4, 16, 16, requires_grad=True)
    loss, _, dice = segmentation_loss(x, torch.zeros(2, 16, 16, dtype=torch.long), torch.tensor([True, False]))
    loss.backward()
    assert dice == 0 and torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


def test_split_never_shares_a_source():
    rng = np.random.default_rng(0)
    au = [f"Au_ani_{i:05d}.jpg" for i in range(300)]
    h = rng.random((300, 256)) < .5
    h[1] = h[0]
    ab = rng.integers(0, 300, (200, 2)); ab[::2, 1] = ab[::2, 0]
    fo = [f"Tp_{'S' if a == b else 'D'}_NNN_S_N_ani{a:05d}_ani{b:05d}_{k:05d}.tif" for k, (a, b) in enumerate(ab)]
    splits, src = plan((au, h), (fo, h[ab[:, 0]]), ([], h[:60]))
    s = {k: set().union(*(src[n] for n in v)) for k, v in splits.items()}
    assert all(splits.values())
    assert not s["train"] & s["val"] and not s["train"] & s["test"] and not s["val"] & s["test"]
    v1 = {f"ani{i:05d}" for i in range(60)}
    assert not (s["train"] | s["val"]) & v1
    assert src[au[0]] == src[au[1]]
