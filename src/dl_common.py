"""Shared PyTorch machinery for the 1D and 2D CNNs.

* experiment-level train / validation / test split (validation is used for
  early stopping and checkpoint selection ONLY; the test welds are touched once,
  at the end),
* global input standardisation fitted on training windows only,
* class-weighted cross-entropy (imbalance), AdamW,
* early stopping on validation loss with checkpointing of the best weights,
* training / validation loss and accuracy curves,
* evaluation through the same code as the tree models
  (``training_common.evaluate_predictions``) so results are comparable.

Checkpoint format (``models/<name>.pt``)
----------------------------------------
Only primitive Python types and tensors are stored, so the file can be loaded
with ``torch.load(..., weights_only=True)``: ``state_dict``, ``arch`` (model
hyper-parameters), ``classes``, ``norm_mean``, ``norm_std``, ``input_shape``,
``extra`` (sampling rate, window / spectrogram settings, split IDs, flags).
"""

from __future__ import annotations

import logging
import random
import shutil
import tempfile
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .config import Config
from .evaluation import EXPERIMENTAL_WARNING
from .feature_extraction import feature_columns  # noqa: F401  (re-exported for callers)
from .training_common import (
    InsufficientDataError,
    SplitResult,
    assess_dataset,
    evaluate_predictions,
    grouped_split,
    load_features,
    prepare_supervised_table,
    write_assessment,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Utilities
# --------------------------------------------------------------------------- #
def resolve_device(pref: str = "auto") -> torch.device:
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


def set_torch_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ArrayDataset(Dataset):
    """In-memory tensors ``X`` (float32) and integer labels ``y``."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        self.y = torch.from_numpy(np.array(y, dtype=np.int64))

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, i: int):
        return self.X[i], self.y[i]


def class_weights_from_labels(y: np.ndarray, n_classes: int) -> torch.Tensor:
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    w = np.where(counts > 0, len(y) / (n_classes * np.maximum(counts, 1)), 0.0)
    return torch.tensor(w, dtype=torch.float32)


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


# --------------------------------------------------------------------------- #
# Training loop
# --------------------------------------------------------------------------- #
def _epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module,
           device: torch.device, optimizer: Optional[torch.optim.Optimizer] = None
           ) -> Tuple[float, float]:
    train = optimizer is not None
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    with torch.set_grad_enabled(train):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            loss = criterion(out, yb)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            n = int(yb.shape[0])
            total += n
            loss_sum += float(loss.item()) * n
            correct += int((out.argmax(dim=1) == yb).sum().item())
    return loss_sum / max(total, 1), correct / max(total, 1)


def fit_classifier(model: nn.Module, X_tr: np.ndarray, y_tr: np.ndarray,
                   X_va: np.ndarray, y_va: np.ndarray, dl: Any, n_classes: int,
                   ckpt_path: Path, ckpt_meta: Dict[str, Any]) -> Dict[str, Any]:
    """Train with early stopping; the best (lowest validation loss) weights are
    written to ``ckpt_path`` and restored into ``model``.

    ``dl`` is a ``CNN1DConfig`` / ``CNN2DConfig`` (epochs, batch_size,
    learning_rate, weight_decay, patience, seed, device).
    """
    set_torch_seed(dl.seed)
    device = resolve_device(dl.device)
    model.to(device)
    weights = class_weights_from_labels(y_tr, n_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=dl.learning_rate,
                                  weight_decay=dl.weight_decay)
    gen = torch.Generator().manual_seed(dl.seed)
    # BatchNorm cannot train on a final batch of size 1
    drop_last = len(y_tr) > dl.batch_size and len(y_tr) % dl.batch_size == 1
    tr_loader = DataLoader(ArrayDataset(X_tr, y_tr), batch_size=dl.batch_size, shuffle=True,
                           generator=gen, drop_last=drop_last)
    va_loader = DataLoader(ArrayDataset(X_va, y_va), batch_size=dl.batch_size, shuffle=False)

    hist: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "train_acc": [],
                                    "val_acc": []}
    best, best_epoch, bad = float("inf"), 0, 0
    ckpt_path = Path(ckpt_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path.unlink(missing_ok=True)       # never fall back on a stale checkpoint
    stopped = dl.epochs
    for epoch in range(1, dl.epochs + 1):
        tl, ta = _epoch(model, tr_loader, criterion, device, optimizer)
        vl, va = _epoch(model, va_loader, criterion, device)
        for k, v in zip(hist, (tl, vl, ta, va)):
            hist[k].append(float(v))
        logger.info("epoch %03d  train %.4f/%.3f  val %.4f/%.3f", epoch, tl, ta, vl, va)
        if vl < best - 1e-6:
            best, best_epoch, bad = vl, epoch, 0
            state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save({"state_dict": state, "best_epoch": epoch, "val_loss": float(vl),
                        **ckpt_meta}, ckpt_path)
        else:
            bad += 1
            if bad >= dl.patience:
                stopped = epoch
                break
    if not ckpt_path.exists():
        raise FloatingPointError(
            "training diverged: no epoch produced a finite validation loss "
            "(try a smaller learning_rate)")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return {"history": hist, "best_epoch": best_epoch, "stopped_epoch": stopped,
            "best_val_loss": best, "device": str(device)}


@torch.no_grad()
def predict_proba(model: nn.Module, X: np.ndarray, batch_size: int = 64,
                  device: Optional[torch.device] = None) -> np.ndarray:
    """Softmax probabilities, shape ``(N, n_classes)``."""
    device = device or next(model.parameters()).device
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + batch_size], dtype=np.float32))
        out.append(torch.softmax(model(xb.to(device)), dim=1).cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.zeros((0, 0))


def plot_history(hist: Dict[str, Sequence[float]], title: str, best_epoch: Optional[int] = None
                 ) -> Figure:
    fig = Figure(figsize=(9, 3.4), constrained_layout=True)
    a1, a2 = fig.subplots(1, 2)
    ep = np.arange(1, len(hist["train_loss"]) + 1)
    a1.plot(ep, hist["train_loss"], label="train")
    a1.plot(ep, hist["val_loss"], label="validation")
    a2.plot(ep, hist["train_acc"], label="train")
    a2.plot(ep, hist["val_acc"], label="validation")
    for a, yl in ((a1, "loss"), (a2, "accuracy")):
        if best_epoch:
            a.axvline(best_epoch, color="gray", ls=":", label="best epoch")
        a.set_xlabel("epoch")
        a.set_ylabel(yl)
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.suptitle(title, fontsize=10)
    return fig


def load_checkpoint(path: Path) -> Dict[str, Any]:
    """Load a checkpoint written by :func:`fit_classifier` (tensors + primitives)."""
    return torch.load(Path(path), map_location="cpu", weights_only=True)


# --------------------------------------------------------------------------- #
# End-to-end runner
# --------------------------------------------------------------------------- #
def run_deep_learning(name: str, cfg: Config, dl: Any, features: Optional[pd.DataFrame],
                      make_inputs: Callable[[pd.DataFrame], np.ndarray],
                      build_model: Callable[[int, Tuple[int, ...]], nn.Module],
                      data_description: Dict[str, Any], save: bool = True
                      ) -> Dict[str, Any]:
    """Split by experiment, train with early stopping, evaluate on test welds.

    ``make_inputs(df)`` returns the network input array for the rows of ``df``
    (waveforms ``(N, L)`` or spectrograms ``(N, F, T)``), in row order.
    Returns a dict with ``model``, ``payload``, ``history``, ``split``, ``classes``,
    ``checkpoint``.
    """
    if features is None:
        features = load_features(cfg.paths.features_csv)
    assessment = assess_dataset(features, cfg)
    write_assessment(assessment, cfg)
    table, classes = prepare_supervised_table(features, cfg, assessment)
    n_classes = len(classes)
    if dl.n_classes is not None and dl.n_classes != n_classes:
        raise ValueError(f"configured n_classes={dl.n_classes} but the data contain "
                         f"{n_classes} eligible classes {classes}")
    split: SplitResult = grouped_split(table, cfg, need_val=True)
    to_int = {c: i for i, c in enumerate(classes)}
    y_tr = split.train["y_label"].map(to_int).to_numpy()
    y_va = split.val["y_label"].map(to_int).to_numpy()

    X_tr = make_inputs(split.train)
    X_va = make_inputs(split.val)
    X_te = make_inputs(split.test)
    mean, std = float(X_tr.mean()), float(X_tr.std())
    std = std if std > 1e-12 else 1.0
    X_tr, X_va, X_te = ((X - mean) / std for X in (X_tr, X_va, X_te))

    set_torch_seed(dl.seed)
    model = build_model(n_classes, tuple(X_tr.shape[1:]))
    # With save=False nothing may touch models/: train against a throw-away checkpoint.
    tmp_dir: Optional[Path] = None if save else Path(tempfile.mkdtemp(prefix="laser_weld_acoustics_"))
    ckpt_path = (cfg.paths.models if save else tmp_dir) / f"{name}.pt"   # type: ignore[operator]
    data_description = {**data_description,
                        "sample_rate_hz": float(table["sample_rate_hz"].iloc[0])}
    meta = {
        "arch": asdict(dl), "classes": list(classes), "norm_mean": mean, "norm_std": std,
        "input_shape": [int(v) for v in X_tr.shape[1:]], "name": name,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "is_synthetic": bool(table["is_synthetic"].all()) if "is_synthetic" in table else False,
        "train_experiments": split.ids()["train"], "val_experiments": split.ids()["val"],
        "train_groups": split.group_ids()["train"] + split.group_ids()["val"],
        "test_experiments": split.ids()["test"], "extra": data_description,
        "config": cfg.to_dict(), "notice": EXPERIMENTAL_WARNING,
    }
    try:
        fit = fit_classifier(model, X_tr, y_tr, X_va, y_va, dl, n_classes, ckpt_path, meta)
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    proba = predict_proba(model, X_te)

    payload = evaluate_predictions(
        name, split.test, proba, classes, cfg, write=save, extra_payload={
            "dataset": {"n_train_windows": len(split.train), "n_val_windows": len(split.val),
                        "n_test_windows": len(split.test), "classes": classes,
                        "input_shape": meta["input_shape"],
                        "n_parameters": count_parameters(model), **data_description},
            "split": split.ids(),
            "hyperparameters": asdict(dl),
            "training": {k: fit[k] for k in ("best_epoch", "stopped_epoch", "best_val_loss",
                                             "device")},
            "notes": ["Validation welds were used for early stopping / checkpoint choice; "
                      "test welds only for the final evaluation.",
                      EXPERIMENTAL_WARNING],
        })
    if save:
        cfg.paths.reports.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(fit["history"]).rename_axis("epoch").reset_index().assign(
            epoch=lambda d: d["epoch"] + 1).to_csv(
            cfg.paths.reports / f"{name}_history.csv", index=False)
        plot_history(fit["history"], f"{name}: training curves", fit["best_epoch"]).savefig(
            cfg.paths.figures / f"{name}_training_curves.png", dpi=130)
    return {"model": model, "payload": payload, "history": fit["history"], "split": split,
            "classes": classes, "checkpoint": ckpt_path if save else None}


__all__ = [
    "ArrayDataset", "InsufficientDataError", "class_weights_from_labels", "fit_classifier",
    "load_checkpoint", "plot_history", "predict_proba", "resolve_device",
    "run_deep_learning", "set_torch_seed", "count_parameters",
]
