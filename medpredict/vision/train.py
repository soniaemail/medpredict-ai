"""Generic PyTorch training loop for classification and segmentation.

AdamW + cosine LR, mixed precision on CUDA, gradient clipping, early stopping on the
validation metric, best-checkpoint saving (``weights_only``-safe) and MLflow tracking.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from medpredict.config import get_settings
from medpredict.mlops.tracking import ExperimentTracker
from medpredict.vision.data import PhantomDataset
from medpredict.vision.models import DiceBCELoss, UNet, build_classifier, dice_score, iou_score

log = logging.getLogger(__name__)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    return float((logits.argmax(1) == y).float().mean())


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    loss_fn: nn.Module,
    metric_fn: Callable[[torch.Tensor, torch.Tensor], float],
    epochs: int = 20,
    lr: float = 1e-3,
    patience: int = 5,
    checkpoint: Path | None = None,
    config: dict[str, Any] | None = None,
    on_epoch: Callable[[int, dict[str, float]], None] | None = None,
) -> dict[str, Any]:
    device = get_device()
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best, wait, history = -1.0, 0, []

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=use_amp):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            train_loss += loss.item() * len(x)
        sched.step()

        model.eval()
        val_loss, val_metric, n = 0.0, 0.0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                val_loss += loss_fn(out, y).item() * len(x)
                val_metric += metric_fn(out, y) * len(x)
                n += len(x)
        row = {"epoch": epoch, "train_loss": train_loss / len(train_loader.dataset), "val_loss": val_loss / n,
               "val_metric": val_metric / n, "seconds": time.perf_counter() - t0}
        history.append(row)
        if on_epoch:
            on_epoch(epoch, row)
        log.info("epoch %d %s", epoch, row)
        if row["val_metric"] > best + 1e-4:
            best, wait = row["val_metric"], 0
            if checkpoint:
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"state_dict": model.state_dict(), "config": config or {}, "val_metric": best}, checkpoint)
        else:
            wait += 1
            if wait >= patience:
                break
    return {"best_val_metric": best, "history": history}


def train_phantom_classifier(n: int = 1000, size: int = 96, epochs: int = 6, arch: str = "lesionnet", on_epoch=None) -> dict[str, Any]:
    ds = PhantomDataset(n, size, seed=1, task="classification")
    tr, va = random_split(ds, [int(0.8 * n), n - int(0.8 * n)], generator=torch.Generator().manual_seed(0))
    model = build_classifier(arch, num_classes=2, in_channels=1)
    ckpt = get_settings().models_dir / "imaging" / "classifier.pt"
    tracker = ExperimentTracker("medpredict-imaging")
    with tracker.run(f"cnn-{arch}", tags={"task": "classification"}) as run:
        res = fit(model, DataLoader(tr, 32, shuffle=True), DataLoader(va, 64), nn.CrossEntropyLoss(), _accuracy,
                  epochs=epochs, checkpoint=ckpt, config={"arch": arch, "size": size, "classes": ["normal", "lesion"]},
                  on_epoch=on_epoch)
        run.params.update({"arch": arch, "n": n, "size": size, "epochs": epochs})
        run.metrics["val_accuracy"] = res["best_val_metric"]
    return res


def train_phantom_unet(n: int = 800, size: int = 96, epochs: int = 8, base: int = 16, on_epoch=None) -> dict[str, Any]:
    ds = PhantomDataset(n, size, seed=2, task="segmentation")
    tr, va = random_split(ds, [int(0.8 * n), n - int(0.8 * n)], generator=torch.Generator().manual_seed(0))
    model = UNet(1, 1, base=base, depth=3)
    ckpt = get_settings().models_dir / "imaging" / "unet.pt"
    tracker = ExperimentTracker("medpredict-imaging")
    with tracker.run("unet", tags={"task": "segmentation"}) as run:
        res = fit(model, DataLoader(tr, 16, shuffle=True), DataLoader(va, 32), DiceBCELoss(), dice_score,
                  epochs=epochs, lr=2e-3, checkpoint=ckpt, config={"base": base, "depth": 3, "size": size}, on_epoch=on_epoch)
        model.load_state_dict(torch.load(ckpt, weights_only=True)["state_dict"])
        model.eval()
        with torch.no_grad():
            xs, ys = next(iter(DataLoader(va, len(va))))
            res["val_iou"] = iou_score(model(xs.to(get_device())).cpu(), ys)
        run.params.update({"n": n, "size": size, "epochs": epochs, "base": base})
        run.metrics.update({"val_dice": res["best_val_metric"], "val_iou": res["val_iou"]})
    return res
