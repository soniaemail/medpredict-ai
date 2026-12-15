"""Imaging inference service: CNN classification with Grad-CAM + U-Net lesion segmentation."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from medpredict.config import get_settings
from medpredict.vision.data import load_image, normalise
from medpredict.vision.models import GradCAM, UNet, build_classifier


@dataclass
class ImagingResult:
    label: str
    probability: float
    probabilities: dict[str, float]
    heatmap: np.ndarray | None = None
    mask: np.ndarray | None = None
    lesion_area_px: int = 0
    lesion_fraction: float = 0.0
    n_components: int = 0
    image: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, include_arrays: bool = False) -> dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if not isinstance(v, np.ndarray)}
        if include_arrays:
            d.update({k: (v.round(3).tolist() if isinstance(v, np.ndarray) else None) for k, v in
                      (("heatmap", self.heatmap), ("mask", self.mask))})
        return d


def _components(mask: np.ndarray) -> int:
    try:
        from scipy.ndimage import label

        return int(label(mask > 0.5)[1])
    except ImportError:  # pragma: no cover
        return int(mask.any())


class ImagingService:
    _lock = threading.Lock()

    def __init__(self):
        d = get_settings().models_dir / "imaging"
        self.cls_path, self.seg_path = d / "classifier.pt", d / "unet.pt"
        self.classifier = self.unet = None
        self.cfg: dict[str, Any] = {}
        self.seg_cfg: dict[str, Any] = {}

    @property
    def ready(self) -> bool:
        return self.cls_path.exists() and self.seg_path.exists()

    def ensure_models(self, on_epoch=None) -> None:
        from medpredict.vision.train import train_phantom_classifier, train_phantom_unet

        with self._lock:
            if not self.cls_path.exists():
                train_phantom_classifier(on_epoch=on_epoch)
            if not self.seg_path.exists():
                train_phantom_unet(on_epoch=on_epoch)

    def _load(self) -> None:
        if self.classifier is None and self.cls_path.exists():
            ck = torch.load(self.cls_path, map_location="cpu", weights_only=True)
            self.cfg = ck["config"]
            self.classifier = build_classifier(self.cfg.get("arch", "lesionnet"), len(self.cfg.get("classes", [0, 1])))
            self.classifier.load_state_dict(ck["state_dict"])
            self.classifier.eval()
        if self.unet is None and self.seg_path.exists():
            ck = torch.load(self.seg_path, map_location="cpu", weights_only=True)
            self.seg_cfg = ck["config"]
            self.unet = UNet(1, 1, base=self.seg_cfg.get("base", 16), depth=self.seg_cfg.get("depth", 3))
            self.unet.load_state_dict(ck["state_dict"])
            self.unet.eval()

    def analyse(self, data: bytes | np.ndarray, filename: str = "") -> ImagingResult:
        self._load()
        if self.classifier is None or self.unet is None:
            raise RuntimeError("Imaging models are not trained yet — call ensure_models()")
        size = self.cfg.get("size", 96)
        if isinstance(data, np.ndarray):
            from medpredict.vision.data import resize

            arr, meta = resize(data.astype(np.float32), size), {"Modality": "OT"}
        else:
            arr, meta = load_image(data, filename, size)
        x = normalise(arr)[None]

        cam, probs = GradCAM(self.classifier)(x)
        classes = self.cfg.get("classes", ["normal", "lesion"])
        idx = int(probs.argmax())
        with torch.no_grad():
            mask = (torch.sigmoid(self.unet(x))[0, 0] > 0.5).float().numpy()
        return ImagingResult(
            label=classes[idx], probability=float(probs[idx]),
            probabilities={c: float(p) for c, p in zip(classes, probs.tolist(), strict=True)},
            heatmap=cam.numpy(), mask=mask, lesion_area_px=int(mask.sum()), lesion_fraction=float(mask.mean()),
            n_components=_components(mask), image=arr, meta=meta,
        )
