"""1D / 2D CNNs: architecture validation, early stopping, checkpointing, no leakage."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src import dl_common  # noqa: E402
from src import train_cnn_1d, train_cnn_2d  # noqa: E402
from src.config import CNN1DConfig, CNN2DConfig  # noqa: E402
from src.inference import analyse_recording, load_bundle  # noqa: E402
from src.training_common import InsufficientDataError  # noqa: E402

pytestmark = pytest.mark.slow


def small_cfg(cfg):
    c = cfg.copy()
    c.cnn1d = CNN1DConfig(channels=[4, 8], kernel_sizes=[15, 7], pool_sizes=[8, 4],
                          dense_units=[8], dropout=0.2, batch_norm=True, batch_size=32,
                          epochs=4, patience=2, learning_rate=3e-3, seed=0, device="cpu")
    c.cnn2d = CNN2DConfig(channels=[4, 8], kernel_size=3, pool_size=2, dense_units=[8],
                          dropout=0.2, batch_norm=True, batch_size=32, epochs=4, patience=2,
                          learning_rate=3e-3, seed=0, device="cpu")
    return c


# ------------------------------------------------------------ architectures
def test_1d_forward_shapes_and_configurability():
    m = train_cnn_1d.WaveformCNN1D(3, [4, 8, 8], [15, 7, 3], [4, 4, 2], [16, 8], 0.3, True)
    out = m(torch.randn(5, 4000))
    assert out.shape == (5, 3)
    assert m(torch.randn(2, 1, 6000)).shape == (2, 3)             # also accepts (B, 1, L)
    no_bn = train_cnn_1d.WaveformCNN1D(2, [4], [9], [4], [], 0.1, False)
    assert not any(isinstance(x, torch.nn.BatchNorm1d) for x in no_bn.modules())
    assert any(isinstance(x, torch.nn.Dropout) for x in no_bn.modules())
    assert dl_common.count_parameters(m) > dl_common.count_parameters(no_bn)


@pytest.mark.parametrize("kwargs", [
    dict(channels=[4, 8], kernel_sizes=[3], pool_sizes=[2, 2]),     # mismatched lengths
    dict(channels=[], kernel_sizes=[], pool_sizes=[]),
])
def test_1d_rejects_inconsistent_layer_lists(kwargs):
    with pytest.raises(ValueError):
        train_cnn_1d.WaveformCNN1D(2, dense_units=[4], dropout=0.1, batch_norm=True, **kwargs)


def test_1d_rejects_too_short_input_and_single_class():
    with pytest.raises(ValueError, match="too short"):
        train_cnn_1d.WaveformCNN1D(2, [4], [3], [64], [4], 0.1, True, input_length=100)
    with pytest.raises(ValueError, match="n_classes"):
        train_cnn_1d.WaveformCNN1D(1, [4], [3], [2], [4], 0.1, True)


def test_2d_forward_shapes_and_validation():
    m = train_cnn_2d.SpectrogramCNN2D(4, [4, 8], 3, 2, [8], 0.2, True, input_shape=(32, 32))
    assert m(torch.randn(3, 32, 32)).shape == (3, 4)
    assert m(torch.randn(3, 1, 40, 24)).shape == (3, 4)            # adaptive pooling: any size
    with pytest.raises(ValueError, match="reduce"):
        train_cnn_2d.SpectrogramCNN2D(2, [4] * 7, 3, 2, [8], 0.2, True, input_shape=(32, 32))
    with pytest.raises(ValueError):
        train_cnn_2d.SpectrogramCNN2D(2, [], 3, 2, [8], 0.2, True)


def test_class_weights_balance_the_classes():
    y = np.array([0] * 8 + [1] * 2)
    w = dl_common.class_weights_from_labels(y, 2).numpy()
    assert w[1] == pytest.approx(4 * w[0])
    assert (w * np.bincount(y)).tolist() == pytest.approx([5.0, 5.0])


# --------------------------------------------------------------- training
@pytest.fixture(scope="module")
def trained_1d(features, synth_project):
    cfg = small_cfg(synth_project)
    return cfg, train_cnn_1d.train(cfg, features)


@pytest.fixture(scope="module")
def trained_2d(features, synth_project):
    cfg = small_cfg(synth_project)
    return cfg, train_cnn_2d.train(cfg, features)


def _check_dl(cfg, res, name):
    p = res["payload"]
    h = res["history"]
    n = len(h["train_loss"])
    assert 1 <= n <= 4 and all(len(v) == n for v in h.values())
    assert np.isfinite(h["train_loss"]).all() and np.isfinite(h["val_loss"]).all()
    assert p["training"]["best_epoch"] == int(np.argmin(h["val_loss"])) + 1
    assert p["training"]["stopped_epoch"] <= 4
    ck = dl_common.load_checkpoint(cfg.paths.models / f"{name}.pt")
    assert ck["name"] == name and ck["best_epoch"] == p["training"]["best_epoch"]
    assert ck["val_loss"] == pytest.approx(min(h["val_loss"]), rel=1e-6)
    assert ck["classes"] == res["classes"] and ck["norm_std"] > 0
    assert "EXPERIMENTAL" in ck["notice"] and ck["is_synthetic"] is True
    ids = {k: set(v) for k, v in p["split"].items()}
    assert not (ids["train"] & ids["val"]) and not (ids["train"] & ids["test"])
    assert not (ids["val"] & ids["test"]) and ids["val"] and ids["test"]
    assert set(ck["test_experiments"]) == ids["test"]
    for level in ("window_level", "weld_level"):
        assert 0 <= p[level]["f1_macro"] <= 1
    assert p["dataset"]["n_parameters"] > 0
    assert (cfg.paths.figures / f"{name}_training_curves.png").exists()
    assert (cfg.paths.reports / f"{name}_history.csv").exists()
    assert (cfg.paths.reports / f"{name}_metrics.json").exists()


def test_1d_cnn_training_checkpoint_and_split(trained_1d):
    cfg, res = trained_1d
    _check_dl(cfg, res, "cnn_1d")
    assert res["payload"]["dataset"]["input_shape"] == [8000]


def test_2d_cnn_training_checkpoint_and_split(trained_2d):
    cfg, res = trained_2d
    _check_dl(cfg, res, "cnn_2d")
    assert res["payload"]["dataset"]["input_shape"] == [32, 32]
    ck = dl_common.load_checkpoint(cfg.paths.models / "cnn_2d.pt")
    assert ck["extra"]["spectrogram"]["target_shape"] == [32, 32]


def test_best_weights_are_restored_after_training(trained_1d, features):
    cfg, res = trained_1d
    ck = dl_common.load_checkpoint(cfg.paths.models / "cnn_1d.pt")
    for k, v in res["model"].state_dict().items():
        torch.testing.assert_close(v.cpu(), ck["state_dict"][k])


def test_early_stopping_halts_when_validation_does_not_improve(features, synth_project):
    cfg = small_cfg(synth_project)
    cfg.cnn2d.epochs = 12
    cfg.cnn2d.patience = 1
    cfg.cnn2d.learning_rate = 0.0           # weights never change -> no improvement after epoch 1
    cfg.cnn2d.batch_norm = False            # (BatchNorm running statistics would still drift)
    res = train_cnn_2d.train(cfg, features, save=False)
    assert len(res["history"]["val_loss"]) == 2
    assert res["payload"]["training"]["stopped_epoch"] == 2
    assert res["payload"]["training"]["best_epoch"] == 1


def test_save_false_never_touches_existing_models(trained_2d, features, synth_project):
    cfg, _ = trained_2d
    path = cfg.paths.models / "cnn_2d.pt"
    before = path.read_bytes()
    train_cnn_2d.train(small_cfg(synth_project), features, save=False)
    assert path.exists() and path.read_bytes() == before


def test_configured_class_count_must_match_the_data(features, synth_project):
    cfg = small_cfg(synth_project)
    cfg.cnn2d.n_classes = 5
    with pytest.raises(ValueError, match="n_classes"):
        train_cnn_2d.train(cfg, features, save=False)


def test_deep_learning_refuses_unsupported_datasets(features, synth_project):
    d = features.copy()
    d["labels"] = "normal"
    with pytest.raises(InsufficientDataError):
        train_cnn_1d.train(small_cfg(synth_project), d, save=False)


def test_predictions_are_probabilities(trained_2d, features):
    cfg, res = trained_2d
    ck = dl_common.load_checkpoint(cfg.paths.models / "cnn_2d.pt")
    model = train_cnn_2d.build_model(len(ck["classes"]), tuple(ck["input_shape"]), ck["arch"])
    model.load_state_dict(ck["state_dict"])
    p = dl_common.predict_proba(model, np.random.default_rng(0).standard_normal((5, 32, 32)))
    assert p.shape == (5, len(ck["classes"]))
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-5)


def test_inference_with_cnn_checkpoints(trained_1d, trained_2d, synth_project):
    for name in ("cnn_1d", "cnn_2d"):
        b = load_bundle(synth_project.paths.models / f"{name}.pt")
        assert b["kind"] == "dl" and b["sample_rate_hz"] == 16000.0
    paths = [synth_project.paths.models / "cnn_1d.pt", synth_project.paths.models / "cnn_2d.pt"]
    res = analyse_recording(synth_project.paths.raw / "SYNTH_I001.wav", paths, synth_project)
    assert set(res.models_run) == {"cnn_1d", "cnn_2d"}
    for name in ("cnn_1d", "cnn_2d"):
        assert res.windows[f"{name}_confidence"].between(0, 1).all()
        assert res.windows[f"{name}_pred"].isin(["normal", "porosity",
                                                  "incomplete_penetration"]).all()
