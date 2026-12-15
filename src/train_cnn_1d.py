"""1D CNN on raw waveform windows (PyTorch).

Input : the cleaned (or raw, ``features.source``) audio, cut into the windows
        listed in ``features.csv``; each window is a ``(samples,)`` vector.
Output: ``models/cnn_1d.pt`` (best-validation checkpoint),
        ``reports/cnn_1d_*`` and ``reports/figures/cnn_1d_{training_curves,
        confusion_*}.png``.

Architecture (``cfg.cnn1d``)
----------------------------
``len(channels)`` blocks of  Conv1d -> BatchNorm1d (optional) -> ReLU ->
MaxPool1d,  then global average pooling, then dense layers with ReLU and
dropout, then a linear layer with ``n_classes`` outputs (inferred from the data
unless set, and then it must match). Global pooling makes the network
independent of the window length.

Training: class-weighted cross-entropy, AdamW, early stopping on validation
loss, checkpoint of the best epoch. Inputs are standardised with a single
mean/std computed on the training windows only.

Memory: all windows are held in RAM as float32
(``windows x samples x 4 bytes``; e.g. 5000 windows of 0.5 s at 45 kS/s is
about 450 MB).

CLI: ``python -m src.train_cnn_1d [--set cnn1d.epochs=30]``
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn

from .cli_utils import parse_with_config
from .config import CNN1DConfig, Config
from .dl_common import run_deep_learning
from .segmentation import load_waveform_windows

logger = logging.getLogger(__name__)
NAME = "cnn_1d"


class WaveformCNN1D(nn.Module):
    """Configurable 1D CNN. Input ``(B, L)`` -> logits ``(B, n_classes)``."""

    def __init__(self, n_classes: int, channels: Sequence[int], kernel_sizes: Sequence[int],
                 pool_sizes: Sequence[int], dense_units: Sequence[int], dropout: float,
                 batch_norm: bool, input_length: Optional[int] = None):
        super().__init__()
        if not (len(channels) == len(kernel_sizes) == len(pool_sizes)) or not channels:
            raise ValueError("channels, kernel_sizes and pool_sizes must be non-empty and "
                             "have equal length")
        if n_classes < 2:
            raise ValueError("n_classes must be >= 2")
        if input_length is not None:
            total_pool = int(np.prod(pool_sizes))
            if input_length < total_pool * 2:
                raise ValueError(f"input length {input_length} too short for total pooling "
                                 f"factor {total_pool}")
        layers: List[nn.Module] = []
        in_ch = 1
        for ch, k, p in zip(channels, kernel_sizes, pool_sizes):
            layers.append(nn.Conv1d(in_ch, ch, kernel_size=k, padding=k // 2,
                                    bias=not batch_norm))
            if batch_norm:
                layers.append(nn.BatchNorm1d(ch))
            layers.append(nn.ReLU(inplace=True))
            if p > 1:
                layers.append(nn.MaxPool1d(p))
            in_ch = ch
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        head: List[nn.Module] = []
        prev = in_ch
        for u in dense_units:
            head += [nn.Linear(prev, u), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            prev = u
        if not dense_units:
            head.append(nn.Dropout(dropout))
        head.append(nn.Linear(prev, n_classes))
        self.head = nn.Sequential(*head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        z = self.pool(self.features(x)).flatten(1)
        return self.head(z)


def build_model(n_classes: int, input_shape: Tuple[int, ...], dl: CNN1DConfig | Dict[str, Any]
                ) -> WaveformCNN1D:
    g = (lambda k: getattr(dl, k)) if not isinstance(dl, dict) else (lambda k: dl[k])
    return WaveformCNN1D(n_classes, g("channels"), g("kernel_sizes"), g("pool_sizes"),
                         g("dense_units"), g("dropout"), g("batch_norm"),
                         input_length=int(input_shape[0]))


def train(cfg: Config, features: Optional[pd.DataFrame] = None, save: bool = True
          ) -> Dict[str, Any]:
    dl = cfg.cnn1d

    def make_inputs(df: pd.DataFrame) -> np.ndarray:
        return load_waveform_windows(df, cfg)

    fs = float(features["sample_rate_hz"].iloc[0]) if features is not None and len(features) else None
    desc = {"input": "raw waveform window", "window_s": cfg.segmentation.window_s,
            "overlap": cfg.segmentation.overlap, "audio_source": cfg.features.source,
            "sample_rate_hz": fs}
    return run_deep_learning(NAME, cfg, dl, features, make_inputs,
                             lambda k, shp: build_model(k, shp, dl), desc, save=save)


def main(argv: Optional[Sequence[str]] = None) -> int:
    _, cfg = parse_with_config("Train the 1D CNN on raw waveform windows", argv)
    res = train(cfg)
    p = res["payload"]
    print(f"{NAME}: window macro-F1 = {p['window_level']['f1_macro']:.3f}, "
          f"weld macro-F1 = {p['weld_level']['f1_macro']:.3f} ({p['n_test_welds']} test welds); "
          f"best epoch {p['training']['best_epoch']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
