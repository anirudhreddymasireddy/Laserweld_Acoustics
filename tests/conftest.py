"""Shared fixtures. All data used by the tests is SYNTHETIC (software tests only)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import Config  # noqa: E402
from src.synthetic_data import SyntheticSpec, generate_synthetic_dataset, synthetic_config  # noqa: E402

TEST_FS = 16_000.0


def tone(freq: float, amp: float, dur: float, fs: float = TEST_FS, phase: float = 0.0
         ) -> np.ndarray:
    t = np.arange(int(round(dur * fs))) / fs
    return amp * np.sin(2 * np.pi * freq * t + phase)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)


def fast_config(root: Path) -> Config:
    """Synthetic-project config with small, fast settings."""
    cfg = synthetic_config(root)
    cfg.features.include_wavelet_packet = True
    cfg.features.n_mels = 40
    cfg.random_forest.n_estimators = 40
    cfg.random_forest.tune = False
    cfg.xgboost.n_estimators = 30
    cfg.xgboost.tune = False
    cfg.anomaly.n_estimators = 60
    cfg.spectrogram.target_shape = [32, 32]
    cfg.spectrogram.max_images = 1
    return cfg


def build_project(root: Path, spec: SyntheticSpec) -> Config:
    """Generate synthetic data and run clean -> window -> features."""
    from src import pipeline as P
    cfg = fast_config(root)
    generate_synthetic_dataset(root, spec)
    P.stage_clean(cfg)
    P.stage_window(cfg)
    P.stage_features(cfg)
    return cfg


@pytest.fixture(scope="session")
def synth_spec() -> SyntheticSpec:
    return SyntheticSpec(n_normal=8, n_porosity=4, n_incomplete_penetration=4,
                         n_unlabelled=2, sample_rate_hz=TEST_FS, duration_s=5.5,
                         lead_s=1.0, tail_s=0.5, seed=1)


@pytest.fixture(scope="session")
def synth_project(tmp_path_factory, synth_spec) -> Config:
    """Cleaned + windowed + featurised synthetic project (built once)."""
    return build_project(tmp_path_factory.mktemp("synth_project"), synth_spec)


@pytest.fixture(scope="session")
def features(synth_project):
    from src.training_common import load_features
    return load_features(synth_project.paths.features_csv)
