"""Image I/O (DICOM / PNG / JPEG), CT windowing, datasets and a synthetic phantom generator.

Real-data drop-in: ``ImageFolderDataset`` expects ``root/<class_name>/*.png|dcm`` (e.g. NIH
ChestX-ray14, CBIS-DDSM, ISIC) and ``SegmentationDataset`` expects ``images/`` + ``masks/``
with identical file names (e.g. BraTS slices, LIDC-IDRI, ISIC masks).
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".dcm"}

# Hounsfield windows (centre, width) for CT
CT_WINDOWS = {"lung": (-600, 1500), "mediastinum": (40, 400), "brain": (40, 80), "bone": (400, 1800), "abdomen": (60, 400)}


def apply_window(hu: np.ndarray, centre: float, width: float) -> np.ndarray:
    lo, hi = centre - width / 2, centre + width / 2
    return ((np.clip(hu, lo, hi) - lo) / (hi - lo)).astype(np.float32)


def read_dicom(data: bytes | str | Path, window: str | None = None) -> tuple[np.ndarray, dict]:
    """Read a DICOM slice → float32 [0,1]. Applies RescaleSlope/Intercept (HU) and windowing.
    Returns pixel array and *non-identifying* metadata only (PHI tags are dropped)."""
    import pydicom

    ds = pydicom.dcmread(io.BytesIO(data) if isinstance(data, bytes) else data)
    arr = ds.pixel_array.astype(np.float32)
    arr = arr * float(getattr(ds, "RescaleSlope", 1)) + float(getattr(ds, "RescaleIntercept", 0))
    if window and getattr(ds, "Modality", "") == "CT":
        arr = apply_window(arr, *CT_WINDOWS[window])
    else:
        arr = (arr - arr.min()) / (np.ptp(arr) + 1e-8)
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        arr = 1.0 - arr
    meta = {k: str(getattr(ds, k, "")) for k in ("Modality", "BodyPartExamined", "PixelSpacing", "SliceThickness", "Rows", "Columns")}
    return arr, meta


def load_image(data: bytes | str | Path, filename: str = "", size: int | None = 128) -> tuple[np.ndarray, dict]:
    """Load any supported image as a single-channel float32 array in [0,1]."""
    name = (filename or str(data) if not isinstance(data, bytes) else filename).lower()
    if name.endswith(".dcm"):
        arr, meta = read_dicom(data)
    else:
        from PIL import Image

        img = Image.open(io.BytesIO(data) if isinstance(data, bytes) else data).convert("L")
        arr = np.asarray(img, dtype=np.float32) / 255.0
        meta = {"Modality": "OT", "Rows": arr.shape[0], "Columns": arr.shape[1]}
    if size:
        arr = resize(arr, size)
    return arr, meta


def resize(arr: np.ndarray, size: int) -> np.ndarray:
    t = torch.from_numpy(arr)[None, None]
    return torch.nn.functional.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)[0, 0].numpy()


def normalise(arr: np.ndarray) -> torch.Tensor:
    """[0,1] array → standardised 1×H×W tensor (per-image z-score, robust to scanner differences)."""
    t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))[None]
    return (t - t.mean()) / (t.std() + 1e-6)


# --- Synthetic phantoms ------------------------------------------------------------------------

def synthetic_phantom(size: int = 128, lesion: bool | None = None, rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray, int]:
    """Chest-CT-like phantom: body ellipse, two 'lungs', vessels, Gaussian noise, optional
    irregular nodule. Returns (image [0,1], binary mask, label)."""
    rng = rng or np.random.default_rng()
    lesion = bool(rng.random() < 0.5) if lesion is None else lesion
    yy, xx = np.mgrid[0:size, 0:size] / size
    img = np.zeros((size, size), np.float32)
    body = ((xx - 0.5) / 0.44) ** 2 + ((yy - 0.5) / 0.36) ** 2 < 1
    img[body] = 0.55
    for cx in (0.33, 0.67):
        lung = ((xx - cx) / rng.uniform(0.13, 0.16)) ** 2 + ((yy - 0.5) / rng.uniform(0.24, 0.28)) ** 2 < 1
        img[lung] = 0.15
    for _ in range(rng.integers(6, 12)):  # vessels: small bright dots inside lungs
        cx, cy, r = rng.uniform(0.22, 0.78), rng.uniform(0.3, 0.7), rng.uniform(0.006, 0.02)  # confounders
        img[((xx - cx) ** 2 + (yy - cy) ** 2) < r**2] += rng.uniform(0.1, 0.25)
    mask = np.zeros((size, size), np.float32)
    if lesion:
        cx = rng.choice([0.33, 0.67]) + rng.uniform(-0.06, 0.06)
        cy = rng.uniform(0.35, 0.65)
        r = rng.uniform(0.018, 0.055)
        theta = np.arctan2(yy - cy, xx - cx)
        radius = r * (1 + 0.25 * np.sin(rng.integers(3, 7) * theta + rng.uniform(0, 6.28)))  # spiculated border
        mask = (np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) < radius).astype(np.float32)
        img = img + mask * rng.uniform(0.12, 0.32)  # low-contrast nodules
    img = img + rng.normal(0, 0.07, img.shape).astype(np.float32)
    img = np.clip(img, 0, 1)
    return img.astype(np.float32), mask, int(lesion)


class PhantomDataset(Dataset):
    def __init__(self, n: int = 800, size: int = 96, seed: int = 0, task: str = "classification"):
        rng = np.random.default_rng(seed)
        self.items = [synthetic_phantom(size, rng=rng) for _ in range(n)]
        self.task = task

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        img, mask, label = self.items[i]
        x = normalise(img)
        if self.task == "segmentation":
            return x, torch.from_numpy(mask)[None]
        return x, label


class ImageFolderDataset(Dataset):
    def __init__(self, root: str | Path, size: int = 224, augment: bool = False):
        root = Path(root)
        self.classes = sorted(p.name for p in root.iterdir() if p.is_dir())
        self.samples = [(f, i) for i, c in enumerate(self.classes) for f in (root / c).rglob("*") if f.suffix.lower() in IMG_EXT]
        self.size, self.augment = size, augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        path, label = self.samples[i]
        arr, _ = load_image(path, path.name, self.size)
        if self.augment:
            arr = _augment(arr)
        return normalise(arr), label


class SegmentationDataset(Dataset):
    def __init__(self, root: str | Path, size: int = 256, augment: bool = False):
        root = Path(root)
        self.images = sorted(f for f in (root / "images").iterdir() if f.suffix.lower() in IMG_EXT)
        self.mask_dir, self.size, self.augment = root / "masks", size, augment

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int):
        img, _ = load_image(self.images[i], self.images[i].name, self.size)
        mask, _ = load_image(self.mask_dir / self.images[i].name, self.images[i].name, self.size)
        if self.augment and np.random.random() < 0.5:
            img, mask = img[:, ::-1], mask[:, ::-1]
        return normalise(img), torch.from_numpy((mask > 0.5).astype(np.float32).copy())[None]


def _augment(arr: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng()
    if rng.random() < 0.5:
        arr = arr[:, ::-1]
    arr = np.clip(arr * rng.uniform(0.9, 1.1) + rng.uniform(-0.05, 0.05), 0, 1)  # intensity jitter
    return arr.copy()
