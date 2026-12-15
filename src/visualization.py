"""Core plots (Matplotlib only) for inspecting welding recordings.

Every function returns a ``matplotlib.figure.Figure`` (or draws onto a given
``Axes``) and never calls ``plt.show()``, so it works in notebooks, scripts
and the Streamlit dashboard.

Plots
-----
* waveform                    - amplitude vs. time
* amplitude envelope          - moving RMS and peak vs. time
* frequency spectrum          - single-sided FFT magnitude (dB)
* PSD                         - Welch power spectral density
* spectrogram                 - STFT, linear frequency axis
* amplitude distribution      - histogram with Gaussian reference
* overview                    - all six together
* original vs. processed      - waveform, PSD and spectrogram comparison

Frequencies are limited to the recording's true Nyquist frequency. The
configured *effective* bandwidth (anti-alias guard) is drawn as a dashed line
so that content near Nyquist is not over-interpreted.

CLI
---
python -m src.visualization path/to/recording.wav [--out reports/figures]
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import numpy as np
from scipy import signal as sps

from matplotlib.figure import Figure

from .config import Config, default_config
from .data_loader import AudioRecording, load_audio

_EPS = 1e-20


# --------------------------------------------------------------------------- #
# Numerical helpers (also reused by other modules / tests)
# --------------------------------------------------------------------------- #
def compute_fft_spectrum(x: np.ndarray, fs: float,
                         window: str = "hann") -> Tuple[np.ndarray, np.ndarray]:
    """Single-sided amplitude spectrum.

    Returns ``(freqs_hz, amplitude)`` with amplitude corrected for the window's
    coherent gain, so a sine of amplitude A shows a peak of ~A.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    if n < 2:
        raise ValueError("Need at least 2 samples for an FFT")
    w = sps.get_window(window, n)
    spec = np.fft.rfft((x - x.mean()) * w)
    amp = np.abs(spec) * 2.0 / w.sum()
    amp[0] /= 2.0
    return np.fft.rfftfreq(n, 1.0 / fs), amp


def compute_psd(x: np.ndarray, fs: float, nperseg: int = 2048
                ) -> Tuple[np.ndarray, np.ndarray]:
    """Welch PSD (units^2/Hz). ``nperseg`` is capped at the signal length."""
    x = np.asarray(x, dtype=np.float64)
    nperseg = int(min(nperseg, x.size))
    if nperseg < 8:
        raise ValueError("Signal too short for a PSD estimate")
    return sps.welch(x, fs=fs, nperseg=nperseg, noverlap=nperseg // 2,
                     detrend="constant", scaling="density")


def compute_spectrogram(x: np.ndarray, fs: float, n_fft: int = 1024,
                        hop: int = 256) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Power spectrogram. Returns ``(freqs, times, Sxx)`` (power, linear)."""
    x = np.asarray(x, dtype=np.float64)
    n_fft = int(min(n_fft, max(8, x.size)))
    hop = int(max(1, min(hop, n_fft // 2)))
    f, t, sxx = sps.spectrogram(x, fs=fs, window="hann", nperseg=n_fft,
                                noverlap=n_fft - hop, detrend="constant",
                                scaling="density", mode="psd")
    return f, t, sxx


def moving_rms(x: np.ndarray, fs: float, frame_s: float = 0.01,
               hop_s: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Frame RMS and the centre time of each frame."""
    frame = max(1, int(round(frame_s * fs)))
    hop = max(1, int(round((hop_s or frame_s / 2) * fs)))
    if x.size < frame:
        return np.array([np.sqrt(np.mean(x ** 2))]), np.array([x.size / 2 / fs])
    n = 1 + (x.size - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    rms = np.sqrt(np.mean(x[idx] ** 2, axis=1))
    centres = (hop * np.arange(n) + frame / 2) / fs
    return rms, centres


def _db(p: np.ndarray) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(p, _EPS))


def _mark_bandwidth(ax, cfg: Config, fs: float) -> None:
    bw = cfg.hardware.effective_bandwidth_hz(fs)
    ax.axvline(bw, color="tab:red", ls="--", lw=0.8,
               label=f"effective bandwidth {bw / 1000:.1f} kHz")


def _new_fig(nrows=1, ncols=1, size=(8, 3.2)) -> Tuple[Figure, np.ndarray]:
    fig = Figure(figsize=(size[0] * ncols, size[1] * nrows), constrained_layout=True)
    axes = fig.subplots(nrows, ncols, squeeze=False)
    return fig, axes


# --------------------------------------------------------------------------- #
# Axis-level plotting functions
# --------------------------------------------------------------------------- #
def plot_waveform(ax, x: np.ndarray, fs: float, title: str = "Waveform",
                  color: str = "tab:blue", max_points: int = 200_000,
                  label: Optional[str] = None) -> None:
    """Amplitude vs time. Long signals are min/max-decimated, not subsampled,
    so short transients stay visible."""
    t = np.arange(x.size) / fs
    if x.size > max_points:
        k = int(np.ceil(x.size / (max_points / 2)))
        n = (x.size // k) * k
        blocks = x[:n].reshape(-1, k)
        tb = t[:n].reshape(-1, k)[:, 0]
        ax.fill_between(tb, blocks.min(axis=1), blocks.max(axis=1),
                        color=color, lw=0, label=label)
    else:
        ax.plot(t, x, color=color, lw=0.5, label=label)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude (a.u.)")
    ax.set_title(title)
    ax.set_xlim(0, x.size / fs)
    ax.grid(alpha=0.3)


def plot_envelope(ax, x: np.ndarray, fs: float, frame_s: float = 0.01,
                  title: str = "Signal amplitude over time") -> None:
    rms, tc = moving_rms(x, fs, frame_s)
    peak = np.array([np.max(np.abs(x[int(max(0, (t - frame_s / 2) * fs)):
                                      int((t + frame_s / 2) * fs) + 1]))
                     for t in tc]) if tc.size < 20_000 else None
    ax.plot(tc, rms, color="tab:green", lw=0.9, label=f"RMS ({frame_s * 1000:.0f} ms)")
    if peak is not None:
        ax.plot(tc, peak, color="tab:orange", lw=0.6, alpha=0.7, label="peak |x|")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude (a.u.)")
    ax.set_title(title)
    ax.set_xlim(0, x.size / fs)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=7)


def plot_spectrum(ax, x: np.ndarray, fs: float, cfg: Optional[Config] = None,
                  title: str = "Frequency spectrum (FFT)", color: str = "tab:purple",
                  label: Optional[str] = None, log_freq: bool = False) -> None:
    cfg = cfg or default_config()
    f, a = compute_fft_spectrum(x, fs)
    ax.plot(f[1:], 20 * np.log10(np.maximum(a[1:], 1e-12)), color=color, lw=0.6,
            label=label)
    _mark_bandwidth(ax, cfg, fs)
    ax.set_xlim(f[1] if log_freq else 0, fs / 2)
    if log_freq:
        ax.set_xscale("log")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude (dB re 1 a.u.)")
    ax.set_title(title)
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="upper right", fontsize=7)


def plot_psd(ax, x: np.ndarray, fs: float, cfg: Optional[Config] = None,
             nperseg: int = 2048, title: str = "Power spectral density (Welch)",
             color: str = "tab:red", label: Optional[str] = None) -> None:
    cfg = cfg or default_config()
    f, p = compute_psd(x, fs, nperseg)
    ax.plot(f, _db(p), color=color, lw=0.8, label=label)
    _mark_bandwidth(ax, cfg, fs)
    ax.set_xlim(0, fs / 2)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (dB re 1 a.u.²/Hz)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=7)


def plot_spectrogram(ax, x: np.ndarray, fs: float, cfg: Optional[Config] = None,
                     n_fft: int = 1024, hop: int = 256, dynamic_range_db: float = 90.0,
                     title: str = "Spectrogram (STFT, linear frequency)",
                     colorbar_fig: Optional[Figure] = None):
    cfg = cfg or default_config()
    f, t, sxx = compute_spectrogram(x, fs, n_fft, hop)
    db = _db(sxx)
    vmax = float(np.percentile(db, 99.9))
    mesh = ax.pcolormesh(t, f, db, shading="auto", vmin=vmax - dynamic_range_db,
                         vmax=vmax, cmap="magma", rasterized=True)
    ax.axhline(cfg.hardware.effective_bandwidth_hz(fs), color="white", ls="--", lw=0.6)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(title)
    if colorbar_fig is not None:
        cb = colorbar_fig.colorbar(mesh, ax=ax, pad=0.01)
        cb.set_label("dB re 1 a.u.²/Hz")
    return mesh


def plot_amplitude_distribution(ax, x: np.ndarray, bins: int = 120,
                                title: str = "Amplitude distribution") -> None:
    x = np.asarray(x)
    ax.hist(x, bins=bins, density=True, color="tab:gray", alpha=0.8,
            label="samples")
    mu, sd = float(np.mean(x)), float(np.std(x))
    if sd > 0:
        g = np.linspace(x.min(), x.max(), 400)
        ax.plot(g, np.exp(-0.5 * ((g - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi)),
                color="tab:red", lw=1, label="Gaussian (same μ, σ)")
    ax.set_yscale("log")
    ax.set_xlabel("Amplitude (a.u.)")
    ax.set_ylabel("Density (log)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)


# --------------------------------------------------------------------------- #
# Figure-level functions
# --------------------------------------------------------------------------- #
def plot_overview(rec: AudioRecording, cfg: Optional[Config] = None,
                  title: Optional[str] = None,
                  weld_interval_s: Optional[Tuple[float, float]] = None) -> Figure:
    """Six-panel overview of one recording."""
    cfg = cfg or default_config()
    x, fs = rec.samples, rec.sample_rate
    fig, axes = _new_fig(3, 2, size=(7.5, 3.1))
    name = title or (rec.path.name if rec.path else "recording")
    fig.suptitle(f"{name}   |   fs = {fs:g} Hz, Nyquist = {fs / 2:g} Hz, "
                 f"duration = {rec.duration_s:.2f} s", fontsize=10)
    plot_waveform(axes[0, 0], x, fs, "Original waveform")
    plot_envelope(axes[0, 1], x, fs)
    plot_spectrum(axes[1, 0], x, fs, cfg)
    plot_psd(axes[1, 1], x, fs, cfg, nperseg=cfg.features.welch_nperseg)
    plot_spectrogram(axes[2, 0], x, fs, cfg, colorbar_fig=fig)
    plot_amplitude_distribution(axes[2, 1], x)
    if weld_interval_s is not None:
        for ax in (axes[0, 0], axes[0, 1], axes[2, 0]):
            ax.axvspan(*weld_interval_s, color="tab:orange", alpha=0.12)
    return fig


def plot_comparison(original: np.ndarray, processed: np.ndarray, fs: float,
                    cfg: Optional[Config] = None, description: str = "",
                    noise_interval_s: Optional[Tuple[float, float]] = None) -> Figure:
    """Original vs. processed: waveform, PSD overlay and both spectrograms.

    ``description`` should state which processing was applied.
    """
    cfg = cfg or default_config()
    fig, axes = _new_fig(3, 2, size=(7.5, 3.1))
    fig.suptitle(f"Original vs processed\n{description}", fontsize=9)
    plot_waveform(axes[0, 0], original, fs, "Original", color="tab:blue")
    plot_waveform(axes[0, 1], processed, fs, "Processed", color="tab:green")
    ylim = axes[0, 0].get_ylim()
    axes[0, 1].set_ylim(ylim)           # same scale so changes are visible
    # PSD overlay
    ax = axes[1, 0]
    plot_psd(ax, original, fs, cfg, label="original", color="tab:blue",
             title="PSD overlay")
    f, p = compute_psd(processed, fs, cfg.features.welch_nperseg)
    ax.plot(f, _db(p), color="tab:green", lw=0.8, label="processed")
    ax.legend(fontsize=7, loc="upper right")
    # Difference in dB
    f1, p1 = compute_psd(original, fs, cfg.features.welch_nperseg)
    f2, p2 = compute_psd(processed, fs, cfg.features.welch_nperseg)
    axes[1, 1].plot(f1, _db(p2) - _db(p1), color="tab:purple", lw=0.8)
    axes[1, 1].axhline(0, color="k", lw=0.5)
    axes[1, 1].set_xlim(0, fs / 2)
    axes[1, 1].set_xlabel("Frequency (Hz)")
    axes[1, 1].set_ylabel("Processed - original (dB)")
    axes[1, 1].set_title("Spectral change (negative = attenuated)")
    axes[1, 1].grid(alpha=0.3)
    # Spectrograms with shared colour scale
    f_, t_, s1 = compute_spectrogram(original, fs)
    _, _, s2 = compute_spectrogram(processed, fs)
    vmax = float(np.percentile(_db(s1), 99.9))
    for ax, s, ttl in ((axes[2, 0], s1, "Original spectrogram"),
                       (axes[2, 1], s2, "Processed spectrogram")):
        m = ax.pcolormesh(t_, f_, _db(s), shading="auto", vmin=vmax - 90, vmax=vmax,
                          cmap="magma", rasterized=True)
        ax.set_title(ttl)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Frequency (Hz)")
    fig.colorbar(m, ax=axes[2, :], pad=0.01).set_label("dB re 1 a.u.²/Hz")
    if noise_interval_s is not None:
        for ax in (axes[0, 0], axes[0, 1]):
            ax.axvspan(*noise_interval_s, color="tab:gray", alpha=0.25)
    return fig


def plot_noise_vs_signal_psd(noise: np.ndarray, weld: np.ndarray, fs: float,
                             cfg: Optional[Config] = None,
                             title: str = "Background noise vs welding PSD") -> Figure:
    """Compare the background-noise reference with the welding signal spectrum."""
    cfg = cfg or default_config()
    fig, axes = _new_fig(1, 1, size=(8, 3.8))
    ax = axes[0, 0]
    nper = cfg.features.welch_nperseg
    plot_psd(ax, weld, fs, cfg, nperseg=nper, color="tab:red", label="welding",
             title=title)
    f, p = compute_psd(noise, fs, min(nper, noise.size))
    ax.plot(f, _db(p), color="tab:blue", lw=0.8, label="background noise")
    ax.legend(fontsize=7)
    return fig


def plot_event_timeline(times_s: np.ndarray, scores: np.ndarray,
                        threshold: Optional[float] = None,
                        events: Sequence[Tuple[float, float]] = (),
                        title: str = "Anomaly score vs time",
                        ylabel: str = "Anomaly score (higher = more unusual)") -> Figure:
    fig, axes = _new_fig(1, 1, size=(9, 3.2))
    ax = axes[0, 0]
    ax.plot(times_s, scores, color="tab:blue", lw=1)
    if threshold is not None:
        ax.axhline(threshold, color="tab:red", ls="--", lw=1, label="threshold")
    for i, (a, b) in enumerate(events):
        ax.axvspan(a, b, color="tab:orange", alpha=0.3,
                   label="flagged event" if i == 0 else None)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper right")
    return fig


def save_figure(fig: Figure, path: Union[str, Path], dpi: int = 130) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    return path


# --------------------------------------------------------------------------- #
# CLI: inspect one recording
# --------------------------------------------------------------------------- #
def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Inspect a welding recording")
    p.add_argument("path", help="audio file")
    p.add_argument("--channel", default="0", help="channel index or 'mean'")
    p.add_argument("--out", default=None, help="output directory for the PNG")
    args = p.parse_args(argv)
    cfg = default_config()
    ch = args.channel if args.channel == "mean" else int(args.channel)
    rec = load_audio(args.path, ch)
    fig = plot_overview(rec, cfg)
    out_dir = Path(args.out) if args.out else cfg.paths.figures
    out = save_figure(fig, out_dir / f"{Path(args.path).stem}_overview.png")
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
