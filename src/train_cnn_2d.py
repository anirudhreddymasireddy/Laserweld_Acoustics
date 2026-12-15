"""2D CNN on STFT spectrograms (PyTorch).

Input : one fixed-size dB spectrogram per window
        (``SpectrogramConfig.target_shape``, default 128 x 128), built by
        ``spectrogram_generation`` from the cleaned audio. ``representation`` is
        ``stft`` (linear frequency, default) or ``mel``; train both to compare
        rather than assuming Mel is better for industrial sound.
Output: ``models/cnn_2d.pt``, ``reports/cnn_2d_*``,
        ``reports/figures/cnn_2d_{training_curves,confusion_*}.png``.

Architecture (``cfg.cnn2d``)
----------------------------
``len(channels)`` blocks of  Conv2d(kernel_size) -> BatchNorm2d (optional) ->
ReLU -> MaxPool2d(pool_size), adaptive average pooling to 4 x 4, dense layers
with ReLU and dropout, linear classifier. Early stopping and checkpointing on
validation loss; images are standardised with one mean/std fitted on training
windows only.

CLI: ``python -m src.train_cnn_2d [--set spectrogram.representation=mel]``
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn

from .cli_utils import parse_with_config
from .config import CNN2DConfig, Config
from .dl_common import run_deep_learning
from .spectrogram_generation import build_spectrograms

logger = logging.getLogger(__name__)
NAME = "cnn_2d"


class SpectrogramCNN2D(nn.Module):
    """Configurable 2D CNN. Input ``(B, F, T)`` -> logits ``(B, n_classes)``."""

    def __init__(self, n_classes: int, channels: Sequence[int], kernel_size: int,
                 pool_size: int, dense_units: Sequence[int], dropout: float,
                 batch_norm: bool, input_shape: Optional[Tuple[int, int]] = None):
        super().__init__()
        if not channels:
            raise ValueError("channels must not be empty")
        if n_classes < 2:
            raise ValueError("n_classes must be >= 2")
        if input_shape is not None and pool_size > 1:
            if min(input_shape) // (pool_size ** len(channels)) < 1:
                raise ValueError(f"{len(channels)} pooling stages of {pool_size} reduce a "
                                 f"{tuple(input_shape)} input to nothing; use fewer blocks")
        layers: List[nn.Module] = []
        in_ch = 1
        for ch in channels:
            layers.append(nn.Conv2d(in_ch, ch, kernel_size=kernel_size,
                                    padding=kernel_size // 2, bias=not batch_norm))
            if batch_norm:
                layers.append(nn.BatchNorm2d(ch))
            layers.append(nn.ReLU(inplace=True))
            if pool_size > 1:
                layers.append(nn.MaxPool2d(pool_size))
            in_ch = ch
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        head: List[nn.Module] = []
        prev = in_ch * 16
        for u in dense_units:
            head += [nn.Linear(prev, u), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            prev = u
        if not dense_units:
            head.append(nn.Dropout(dropout))
        head.append(nn.Linear(prev, n_classes))
        self.head = nn.Sequential(*head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        return self.head(self.pool(self.features(x)).flatten(1))


def build_model(n_classes: int, input_shape: Tuple[int, ...], dl: CNN2DConfig | Dict[str, Any]
                ) -> SpectrogramCNN2D:
    g = (lambda k: getattr(dl, k)) if not isinstance(dl, dict) else (lambda k: dl[k])
    return SpectrogramCNN2D(n_classes, g("channels"), g("kernel_size"), g("pool_size"),
                            g("dense_units"), g("dropout"), g("batch_norm"),
                            input_shape=(int(input_shape[0]), int(input_shape[1])))


def train(cfg: Config, features: Optional[pd.DataFrame] = None, save: bool = True
          ) -> Dict[str, Any]:
    dl = cfg.cnn2d

    def make_inputs(df: pd.DataFrame) -> np.ndarray:
        return build_spectrograms(df, cfg)

    sc = cfg.spectrogram
    fs = float(features["sample_rate_hz"].iloc[0]) if features is not None and len(features) else None
    desc = {"input": f"{sc.representation} spectrogram (dB)",
            "window_s": cfg.segmentation.window_s, "overlap": cfg.segmentation.overlap,
            "audio_source": cfg.features.source, "sample_rate_hz": fs,
            "spectrogram": {"representation": sc.representation, "n_fft": sc.n_fft,
                            "hop_length": sc.hop_length, "target_shape": list(sc.target_shape),
                            "db_floor": sc.db_floor, "n_mels": sc.n_mels,
                            "f_max_hz": sc.f_max_hz}}
    return run_deep_learning(NAME, cfg, dl, features, make_inputs,
                             lambda k, shp: build_model(k, shp, dl), desc, save=save)


def main(argv: Optional[Sequence[str]] = None) -> int:
    _, cfg = parse_with_config("Train the 2D CNN on STFT spectrograms", argv)
    res = train(cfg)
    p = res["payload"]
    print(f"{NAME}: window macro-F1 = {p['window_level']['f1_macro']:.3f}, "
          f"weld macro-F1 = {p['weld_level']['f1_macro']:.3f} ({p['n_test_welds']} test welds); "
          f"best epoch {p['training']['best_epoch']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
