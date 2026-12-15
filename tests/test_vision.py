import numpy as np
import pytest

torch = pytest.importorskip("torch")

from medpredict.vision.data import PhantomDataset, apply_window, synthetic_phantom  # noqa: E402
from medpredict.vision.models import DiceBCELoss, GradCAM, UNet, build_classifier, dice_score  # noqa: E402

pytestmark = pytest.mark.torch


def test_phantom_generation():
    img, mask, label = synthetic_phantom(64, lesion=True, rng=np.random.default_rng(0))
    assert img.shape == (64, 64) and label == 1 and mask.sum() > 0
    _, mask0, label0 = synthetic_phantom(64, lesion=False, rng=np.random.default_rng(0))
    assert label0 == 0 and mask0.sum() == 0


def test_ct_windowing():
    out = apply_window(np.array([-2000.0, -600.0, 3000.0]), -600, 1500)
    assert out.tolist() == pytest.approx([0.0, 0.5, 1.0])


@pytest.mark.parametrize("size", [64, 96])
def test_unet_shapes_and_loss(size):
    model = UNet(1, 1, base=8, depth=3)
    x = torch.randn(2, 1, size, size)
    y = (torch.rand(2, 1, size, size) > 0.9).float()
    out = model(x)
    assert out.shape == y.shape
    loss = DiceBCELoss()(out, y)
    loss.backward()
    assert 0 <= dice_score(out, y) <= 1


@pytest.mark.parametrize("arch", ["lesionnet", "resnet18"])
def test_classifier_and_gradcam(arch):
    model = build_classifier(arch, num_classes=2, in_channels=1)
    x = PhantomDataset(2, 64, seed=0)[0][0][None]
    cam, probs = GradCAM(model)(x)
    assert cam.shape == (64, 64) and float(cam.max()) <= 1.0 and probs.sum().item() == pytest.approx(1.0, abs=1e-5)
