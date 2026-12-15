"""CNN classifiers, U-Net, segmentation losses/metrics and Grad-CAM."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# --- Classification -------------------------------------------------------------------


class LesionNet(nn.Module):
    """Compact CNN (4 conv blocks, GAP head) — fast CPU baseline for 1-channel scans."""

    def __init__(self, in_channels: int = 1, num_classes: int = 2, width: int = 32, dropout: float = 0.3):
        super().__init__()

        def block(i: int, o: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(in_channels, width), block(width, width * 2),
                                      block(width * 2, width * 4), block(width * 4, width * 8))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(width * 8, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def build_classifier(arch: str = "lesionnet", num_classes: int = 2, in_channels: int = 1, pretrained: bool = False) -> nn.Module:
    """``lesionnet`` | ``resnet18`` | ``resnet50`` | ``densenet121`` (CheXNet) | ``efficientnet_b0``.

    ImageNet backbones are adapted to single-channel scans by summing the pretrained
    first-layer filters over RGB (preserves learned edge detectors).
    """
    if arch == "lesionnet":
        return LesionNet(in_channels, num_classes)
    import torchvision.models as tvm

    weights = "DEFAULT" if pretrained else None
    model = getattr(tvm, arch)(weights=weights)
    if arch.startswith("resnet"):
        old = model.conv1
        model.conv1 = nn.Conv2d(in_channels, old.out_channels, old.kernel_size, old.stride, old.padding, bias=False)
        if pretrained and in_channels == 1:
            model.conv1.weight.data = old.weight.data.sum(1, keepdim=True)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch.startswith("densenet"):
        old = model.features.conv0
        model.features.conv0 = nn.Conv2d(in_channels, old.out_channels, old.kernel_size, old.stride, old.padding, bias=False)
        if pretrained and in_channels == 1:
            model.features.conv0.weight.data = old.weight.data.sum(1, keepdim=True)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    elif arch.startswith("efficientnet"):
        old = model.features[0][0]
        model.features[0][0] = nn.Conv2d(in_channels, old.out_channels, old.kernel_size, old.stride, old.padding, bias=False)
        if pretrained and in_channels == 1:
            model.features[0][0].weight.data = old.weight.data.sum(1, keepdim=True)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    else:
        raise ValueError(f"Unsupported architecture {arch}")
    return model


# --- Segmentation: U-Net (Ronneberger et al., 2015) --------------------------------------


class DoubleConv(nn.Sequential):
    def __init__(self, i: int, o: int, dropout: float = 0.0):
        super().__init__(
            nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout else nn.Identity(),
            nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    """Configurable U-Net: ``depth`` down-sampling stages, ``base`` filters doubling per stage,
    bilinear up-sampling + skip connections. Outputs logits (``out_channels`` = 1 for binary)."""

    def __init__(self, in_channels: int = 1, out_channels: int = 1, base: int = 32, depth: int = 4, dropout: float = 0.1):
        super().__init__()
        chs = [base * 2**i for i in range(depth + 1)]
        self.inc = DoubleConv(in_channels, chs[0])
        self.down = nn.ModuleList(DoubleConv(chs[i], chs[i + 1], dropout if i == depth - 1 else 0.0) for i in range(depth))
        self.up_conv = nn.ModuleList(DoubleConv(chs[i + 1] + chs[i], chs[i]) for i in reversed(range(depth)))
        self.outc = nn.Conv2d(chs[0], out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = [self.inc(x)]
        for d in self.down:
            skips.append(d(F.max_pool2d(skips[-1], 2)))
        y = skips.pop()
        for conv in self.up_conv:
            skip = skips.pop()
            y = F.interpolate(y, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            y = conv(torch.cat([skip, y], dim=1))
        return self.outc(y)


# --- Losses & metrics ---------------------------------------------------------------------


class DiceBCELoss(nn.Module):
    """BCE (pixel-wise calibration) + soft Dice (robust to small lesions / class imbalance)."""

    def __init__(self, bce_weight: float = 0.5, smooth: float = 1.0):
        super().__init__()
        self.bce_weight, self.smooth = bce_weight, smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, target)
        p = torch.sigmoid(logits).flatten(1)
        t = target.flatten(1)
        dice = (2 * (p * t).sum(1) + self.smooth) / (p.sum(1) + t.sum(1) + self.smooth)
        return self.bce_weight * bce + (1 - self.bce_weight) * (1 - dice.mean())


@torch.no_grad()
def dice_score(logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5, eps: float = 1e-6) -> float:
    pred = (torch.sigmoid(logits) > threshold).float().flatten(1)
    t = target.flatten(1)
    inter = (pred * t).sum(1)
    dice = (2 * inter + eps) / (pred.sum(1) + t.sum(1) + eps)
    return float(dice.mean())


@torch.no_grad()
def iou_score(logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5, eps: float = 1e-6) -> float:
    pred = (torch.sigmoid(logits) > threshold).float().flatten(1)
    t = target.flatten(1)
    inter = (pred * t).sum(1)
    return float(((inter + eps) / (pred.sum(1) + t.sum(1) - inter + eps)).mean())


# --- Explainability for images: Grad-CAM (Selvaraju et al., 2017) -------------------------


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None):
        self.model = model.eval()
        self.layer = target_layer or [m for m in model.modules() if isinstance(m, nn.Conv2d)][-1]
        self._acts: torch.Tensor | None = None
        self._grads: torch.Tensor | None = None

    def __call__(self, x: torch.Tensor, class_idx: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (heat-map in [0,1] resized to input, class probabilities)."""
        handles = [
            self.layer.register_forward_hook(lambda _m, _i, o: setattr(self, "_acts", o)),
            self.layer.register_full_backward_hook(lambda _m, _gi, go: setattr(self, "_grads", go[0])),
        ]
        try:
            x = x.clone().requires_grad_(True)
            logits = self.model(x)
            probs = logits.softmax(1).detach()
            idx = int(probs.argmax(1)[0]) if class_idx is None else class_idx
            self.model.zero_grad()
            logits[0, idx].backward()
        finally:
            for h in handles:
                h.remove()
        weights = self._grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self._acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.detach(), probs[0]
