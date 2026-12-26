import json, sys
from pathlib import Path
import cv2, numpy as np, pytest, torch
sys.path.insert(0, str(Path(__file__).parents[1]))
from iml import forge
from iml.data import ForgeryFolder
from iml.losses import IGNORE, dice_loss, segmentation_loss
from iml.metrics import auc, f1_iou
from iml.models import SRM, BayarConv, build, predict_probs


def scene(seed=0, h=120, w=160):
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.integers(0, 256, (h, w, 3), np.uint8), (0, 0), 2)
    m = np.zeros((h, w), np.uint8); cv2.circle(m, (60, 50), 18, 1, -1)
    return img, m


@pytest.mark.parametrize("kind", ["splice", "copymove", "remove", "background"])
def test_masks_cover_every_changed_pixel(kind):
    for seed in range(25):
        rng = np.random.default_rng(seed)
        img, m = scene(seed); donor, _ = scene(seed + 100, 90, 140)
        dm = np.zeros((90, 140), np.uint8); dm[20:50, 30:80] = 1
        out, lab = {"splice": lambda: forge.insert_object(img, donor, dm, rng),
                    "copymove": lambda: forge.insert_object(img, img, m, rng),
                    "remove": lambda: forge.remove_object(img, m, rng),
                    "background": lambda: forge.alter_background(img, m, donor, rng)}[kind]()
        want = {"splice": 1, "copymove": 1, "remove": 2, "background": 3}[kind]
        assert out.shape == img.shape and out.dtype == np.uint8
        assert set(np.unique(lab)) == {0, want}
        changed = (np.abs(out.astype(int) - img).max(-1) > 1)
        near = cv2.dilate((lab > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        assert not (changed & ~near).any()
        assert changed[lab > 0].mean() > 0.5
        if kind == "remove":
            assert (lab[m > 0] == 2).all()


def test_dice_values():
    t = torch.tensor([1., 1, 0, 0])
    assert dice_loss(t, t) < 1e-6
    assert dice_loss(1 - t, t) > 0.7
    assert dice_loss(torch.zeros(4), torch.zeros(4)) == 0


def perfect(label):
    return 20 * torch.nn.functional.one_hot(label, 4).permute(0, 3, 1, 2).float()


def test_loss_perfect_wrong_and_ignored():
    y = torch.zeros(2, 16, 16, dtype=torch.long); y[0, :8] = 2; y[1, 4:9] = 3
    typed = torch.tensor([True, True])
    good = segmentation_loss(perfect(y), y, typed)[0]
    assert good < 1e-3 < 1 < segmentation_loss(perfect((y + 1) % 4), y, typed)[0]
    y2 = y.clone(); y2[:, -2:] = IGNORE
    assert torch.isclose(segmentation_loss(perfect(y), y2, typed)[0], good, atol=1e-3)


def test_binary_only_images_accept_any_type():
    y = torch.zeros(1, 16, 16, dtype=torch.long); y[0, :8] = 1
    as_bg = perfect(y * 3)
    assert segmentation_loss(as_bg, y, torch.tensor([False]))[0] < 1e-3
    assert segmentation_loss(as_bg, y, torch.tensor([True]))[0] > 1


@pytest.mark.parametrize("name", ["cnn", "unet", "rgb_unet", "dual_unet"])
def test_models_shape_and_gradients(name):
    m = build(name, pretrained=False)
    x = torch.rand(2, 3, 64, 96)
    y = torch.randint(0, 4, (2, 64, 96))
    out = m(x); assert out.shape == (2, 4, 64, 96)
    segmentation_loss(out, y, torch.tensor([True, False]))[0].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    assert predict_probs(m.eval(), torch.rand(1, 3, 50, 71)).shape == (1, 4, 50, 71)


def test_noise_filters_ignore_flat_regions():
    x = torch.full((1, 3, 20, 20), 0.4)
    assert SRM()(x).abs().max() < 1e-3
    assert BayarConv()(x).abs().max() < 1e-3


def test_metrics():
    a = np.array([1, 1, 0, 0], bool); b = np.array([1, 0, 1, 0], bool)
    assert f1_iou(a, b) == (0.5, pytest.approx(1 / 3))
    assert auc([.9, .8, .1, .2], [1, 1, 0, 0]) == 1 and auc([.5, .5], [1, 0]) == .5


def test_crop_keeps_image_and_mask_aligned(tmp_path):
    (tmp_path / "images").mkdir(); (tmp_path / "masks").mkdir()
    m = np.zeros((100, 300), np.uint8); m[30:60, 200:260] = 2
    cv2.imwrite(str(tmp_path / "images/a.png"), np.repeat((m * 100)[..., None], 3, 2))
    cv2.imwrite(str(tmp_path / "masks/a.png"), m)
    (tmp_path / "index.json").write_text(json.dumps(["a"]))
    torch.manual_seed(0)
    ds = ForgeryFolder(tmp_path, True, crop=128)
    for _ in range(20):
        x, y, _ = ds[0]
        v = y != IGNORE
        assert x.shape == (3, 128, 128) and v.any()
        agree = ((x[0] > 0.4) == (y == 2))[v].float().mean()
        assert agree > 0.98
