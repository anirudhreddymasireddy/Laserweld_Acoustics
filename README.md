# Laser Weld Acoustics

Acoustic monitoring of laser welding with machine learning.

A modular Python research platform for analysing microphone recordings of laser welding
(TRUMPF TruLaser Station 5005, 250-500 W, SINUS Apollo Box; the first recordings are 51.2 kS/s): inspection, noise handling,
windowing, feature extraction, anomaly detection, classification, evaluation, explainability, a Streamlit dashboard
and a clean path towards later real-time use.

> **EXPERIMENTAL RESEARCH SOFTWARE.** Nothing here is validated for production. An acoustic **anomaly** is not a
> confirmed weld **defect**. Outputs must never be connected to machine control, emergency-stop or other safety
> circuits; any such integration needs approval of the equipment manufacturer and qualified safety personnel.

## Status and verification (read this first)

| | |
|---|---|
| Code | ~7,800 lines in `src/`, `main.py`, `dashboard/`; ~2,700 lines of tests (~225 test functions). |
| Checked | Syntax, `ruff` (undefined names, bugs) and `pyright` (cross-module call signatures and attributes) pass. `src/config.py` was executed, and the 130 standard-library-only tests (`test_labelling_parse.py`, `test_inventory.py`, `test_interference_intervals.py`) were run and pass. Everything that needs numpy, pandas, scikit-learn or PyTorch is untested. |
| **Not yet executed** | The development sandbox had **no network access**, so NumPy, SciPy, librosa, scikit-learn, PyTorch etc. could not be installed. **The test suite and all numerical code have never been run.** Expect some first-run failures (tolerances, library-version differences). |
| First step for you | `pip install -r requirements.txt && pytest -x -q` and send me the failures; see [Testing](#testing). |
| No results included | There are no example plots or evaluation reports in this repository, because producing them requires running the code. Section [Quick start](#quick-start-synthetic-data) generates them from **synthetic** data (software test only). No result has been produced from real welds. |

## Scientific stance (design rules)

* **Anomaly detection and defect classification are separate.** The Isolation Forest says "unlike the normal welds I
  was trained on"; only supervised models trained on inspection-confirmed labels can name a defect type, and even then
  only for the conditions covered by the training data.
* **Labels come from experiment records and independent inspection**, recorded with `label_source`. Nothing infers a
  defect label from sound.
* **No leakage.** Splits are by *complete welding experiment* (`experiment_id`): all windows of a weld are in the same
  partition. Imputation, variance filtering, scaling and feature selection live inside scikit-learn pipelines fitted on
  training data only; CNN input statistics come from training windows only; the anomaly threshold is calibrated on
  *held-out normal welds*. Leakage checks are unit-tested.
* **The data decide what may be trained.** `main.py assess` explains whether labels and sample counts support the
  planned experiments. Unsupported models are refused with a reason (for example: only normal welds -> no supervised
  classifier; anomaly detection only).
* **Honest weld-level reporting.** Metrics are reported per window and per weld, always with the number of test welds.
  With few welds the weld-level numbers are very uncertain.
* **Synthetic data are labelled as such** everywhere (files, metadata, models, reports, dashboard) and are never mixed
  with real data.
* **Sampling rate is read from every file.** The first recordings are 51 200 Hz (Nyquist 25.6 kHz); features and plots
  never use content above the *effective bandwidth* (Nyquist x anti-alias guard, default 0.9 -> 23.04 kHz). The microphone's ~100 kHz capability
  cannot extend the band beyond what the recorded rate carries.

## Install

Python 3.11 (3.10-3.12 should work).

```bash
cd laser-weld-acoustics
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# optional, smaller CPU-only PyTorch:
# pip install torch --index-url https://download.pytorch.org/whl/cpu
```

`soundfile` wheels bundle libsndfile on common platforms. PyTorch, SHAP, XGBoost, Streamlit and `noisereduce` are only
imported by the parts that need them; the rest works without them.

## Quick start (synthetic data)

Synthetic recordings are generated into `synthetic_demo/` (separate from your real data) for **software testing only**.

```bash
python main.py all --synthetic --models decision_tree random_forest xgboost anomaly   # a few minutes
python main.py all --synthetic                                                        # also trains both CNNs
```

This runs: generate -> inspect -> clean -> window -> features -> spectrograms -> assess -> train -> explain -> compare.
Look at `synthetic_demo/reports/` (`dataset_assessment.md`, `model_comparison.md`, `*_report.md`) and
`synthetic_demo/reports/figures/`. Every report carries a banner that the data are synthetic.

## Real data

```bash
python main.py init                  # creates folders and an empty data/metadata.csv
# put WAV exports in data/raw/ (condition and power in file or folder names, see
# docs/LABELLING_AND_PROCESSING.md), then draft the metadata from the names:
python main.py label-draft           # -> data/metadata_draft.csv + data/label_review.csv (never overwrites metadata.csv)
# check the draft against your experiment log, then: cp data/metadata_draft.csv data/metadata.csv
python main.py inspect               # metadata consistency + quality of every recording
python main.py clean                 # noise handling -> data/cleaned + per-file processing log
python main.py window
python main.py features              # -> data/processed/features.csv
python main.py assess                # are labels and sample counts sufficient?  READ THIS BEFORE TRAINING
python main.py train --models decision_tree random_forest xgboost anomaly
python main.py train --models cnn_1d cnn_2d
python main.py explain               # permutation importance + SHAP
python main.py compare
python main.py compare-groups        # MFCC (Mel) vs LFCC (linear) vs other families, grouped CV
python main.py infer path/to/new_recording.wav
streamlit run dashboard/app.py
```

Importing recordings from the Apollo software: [docs/IMPORTING_APOLLO_RECORDINGS.md](docs/IMPORTING_APOLLO_RECORDINGS.md).
Labelling normal / out-of-focus / overline welds at several powers: [docs/LABELLING_AND_PROCESSING.md](docs/LABELLING_AND_PROCESSING.md).
Open hardware and experiment questions: [docs/ASSUMPTIONS_AND_OPEN_QUESTIONS.md](docs/ASSUMPTIONS_AND_OPEN_QUESTIONS.md).

Settings: `--config configs/example_config.yaml` and/or `--set section.key=value` (repeatable, value parsed as YAML),
e.g. `--set segmentation.window_s=0.25 --set segmentation.overlap=0.75 --set noise.enabled=false`.

## Project layout

```
laser-weld-acoustics/
├── main.py                  command-line entry point (stages listed above)
├── configs/example_config.yaml
├── data/  raw/ cleaned/ processed/ spectrograms/ metadata.csv metadata_example.csv
├── notebooks/               01_data_exploration ... 05_model_comparison
├── src/                     all code (table below)
├── dashboard/app.py         Streamlit dashboard
├── models/                  trained models (.joblib sklearn/anomaly, .pt CNN checkpoints)
├── reports/                 generated metrics, reports, figures
├── docs/                    Apollo import guide, assumptions and open questions
├── tests/                   pytest suite (synthetic signals)
└── requirements.txt
```

## Metadata (`data/metadata.csv`)

One row per welding experiment. Required: `experiment_id`, `filename`. Everything else is optional but valuable.

| column | meaning |
|---|---|
| `amplitude_scale` | per-file factor to undo an export normalisation (read from `(x)` at the end of the file name by `label-draft`); applied only with `load.amplitude_scale=from_metadata` |
| `exclude_intervals_s` | stretches to leave out, in seconds, e.g. `12.0-13.5;20-21` (a voice, a bump); windows overlapping them are excluded |
| `group_id` | independent unit for train/test splits, e.g. the experiment (`EXP-201`) that produced many recordings; blank = the recording is its own group |
| `labels` | `;`-separated inspection-confirmed labels; **empty = unlabelled** (usable for anomaly detection only) |
| `label_source` | how the label was obtained (CT, metallography ...); a warning is issued if missing |
| `laser_power_w`, `weld_speed_mm_s`, `material`, `shield_gas`, `focus_position_mm` | process record (the real power per weld, not the nominal 500 W) |
| `sample_rate_hz` | informational; cross-checked against the file (the file wins; mismatch is an error) |
| `channel` | channel index or `mean` for multichannel files (default: `load.channel`) |
| `weld_start_s`, `weld_end_s` | weld interval; detected from the signal when blank |
| `noise_ref_start_s`, `noise_ref_end_s` | background-only interval; searched automatically when blank |
| `defect_onset_s`, `defect_end_s` | defect timing from inspection (enables detection-latency metrics) |
| `is_synthetic` | `True` only for generated test data |

Labels (configurable): `normal, process_anomaly, out_of_focus, overline, porosity, lack_of_fusion,
incomplete_penetration, crack, spatter, burn_through, other_defect`. `process_anomaly`, `out_of_focus` and `overline` are
**process-condition** labels (from the logged experimental setting, not from inspection); the rest are meant for
inspection-confirmed defects. Several defects in one weld: `porosity;crack`. They are stored as multi-label; single-label
training excludes such welds by default (`split.multilabel_policy`), so multi-label classification can be added later
without changing the data schema.

## Modules

| Module | Purpose | Main inputs -> outputs | Example |
|---|---|---|---|
| `config.py` | all settings, YAML/CLI overrides, validation | YAML / `--set` -> `Config` | `Config.from_file("configs/example_config.yaml")` |
| `data_loader.py` | load WAV/FLAC, channels, quality checks (empty, corrupt, NaN, clipping, DC), metadata validation | file -> `AudioRecording`; metadata -> issues | `load_audio("data/raw/W1.wav", channel=0)` |
| `visualization.py` | waveform, envelope, FFT, Welch PSD, spectrogram, amplitude histogram, original-vs-processed | recording -> figures | `python -m src.visualization data/raw/W1.wav` |
| `noise_reduction.py` | DC removal, HP/LP/BP/notch, noise reference, SNR, spectral gate / subtraction / Wiener / `noisereduce`, processing log | signal -> `NoiseReductionResult` | `reduce_noise(x, fs, cfg.noise, row=row)` |
| `preprocessing.py` | raw -> cleaned dataset, resampling, side-car logs | metadata -> `data/cleaned`, log CSV | `python -m src.preprocessing --overwrite` |
| `segmentation.py` | sliding windows, weld-interval detection, window tables | signal -> window table | `build_window_table(meta, cfg)` |
| `feature_extraction.py` | time / frequency / time-frequency / temporal features | windows -> `features.csv` | `window_features(x, fs, cfg)` |
| `spectrogram_generation.py` | fixed-size STFT or Mel dB spectrograms, cache | windows -> `(N, F, T)` | `build_spectrograms(table, cfg)` |
| `anomaly_detection.py` | Isolation Forest on normal welds, calibrated threshold, events | features -> model, scores, events | `python -m src.anomaly_detection` |
| `train_decision_tree.py` | interpretable baseline, tree plot and rules | features -> model, report | `python -m src.train_decision_tree --set decision_tree.max_depth=4` |
| `train_random_forest.py` | RF, group-aware tuning, OOB, importance, feature-family comparison | features -> model, report | `python -m src.train_random_forest --compare-groups` |
| `train_xgboost.py` | XGBoost, group-aware tuning, gain importance | features -> model, report | `python -m src.train_xgboost --no-tune` |
| `train_cnn_1d.py` | 1D CNN on raw waveform windows | windows -> `.pt`, curves | `python -m src.train_cnn_1d --set cnn1d.epochs=20` |
| `train_cnn_2d.py` | 2D CNN on fixed-size spectrograms | windows -> `.pt`, curves | `python -m src.train_cnn_2d --set spectrogram.representation=mel` |
| `training_common.py`, `dl_common.py` | assessment, grouped splits, pipelines, evaluation hooks; PyTorch loop, early stopping | | |
| `evaluation.py` | metrics, FPR/FNR, ROC/PR AUC, weld-level aggregation, detection latency, reports | predictions -> JSON/Markdown | |
| `explainability.py` | importance plots, permutation importance, SHAP | model bundle -> CSV/PNG | `python main.py explain` |
| `inference.py` | batch analysis of a new file; streaming scaffold | file -> `InferenceResult` | `python -m src.inference rec.wav` |
| `inventory.py` | read-only inventory of a recordings folder (file types, names, WAV headers); standard library only | folder -> `inventory_report.txt` | `python -m src.inventory /path/to/data` |
| `final_training.py` | train tree models on ALL data in `data/raw` (only with a separate test set) | features -> `models/<model>_final.joblib` | `python main.py train-final` |
| `external_test.py` | score models on a separate labelled test folder, with a check that its experiments were not used for training | folder -> `reports/external_test/` | `python main.py evaluate-test --dir ...` |
| `model_compare.py` | right/wrong per model for a recording with known condition; ranking with 95 % intervals; standard library only | verdicts -> table | `main.py infer --true-label`, `evaluate-test --labels` |
| `power_model.py` | estimate the laser power from the sound (random-forest regression), evaluated leave-one-group-out | features -> `models/power_rf.joblib`, `reports/power_model_evaluation.md` | `python main.py power-model` |
| `power_cv.py` | leave-one-power-out evaluation: train on the other laser powers, test on the held-out one | features -> `leave_one_power_out_<model>.{csv,md}` | `python main.py power-cv` |
| `interference.py` | voice (speech-like) detection, manual exclusion intervals, window exclusion; interval helpers use only the standard library | signal -> flagged intervals | `python main.py clean` |
| `labelling.py` | draft metadata (labels, laser power, focus) from file/folder names, with a review list | folder -> `metadata_draft.csv`, `label_review.csv` | `python main.py label-draft` |
| `synthetic_data.py` | clearly labelled synthetic recordings | -> `synthetic_demo/` | `python -m src.synthetic_data` |
| `pipeline.py`, `cli_utils.py` | stage functions, shared CLI options | | |

## Noise handling

Every step is optional and individually configured in `NoiseConfig`; **by default no low-, high- or band-pass filter is
applied** so possibly informative high-frequency content is not discarded blindly. Defaults: DC removal and a spectral
gate **only if a valid noise-only reference exists** (metadata interval, or an automatically found quiet section before
weld onset with a clear step up to the weld). Without a reference the spectral methods are skipped and the reason is
logged: the weld itself is never used as its noise estimate.

* Basic: DC removal, Butterworth high/low/band-pass (cut-offs validated against the file's own Nyquist), IIR notch,
  optional automatic mains-line detection (notch only lines that stand out by >= 10 dB; reported even if not applied).
* Estimation: noise profile from the reference (per-bin mean/std/power), SNR (`P_signal+noise - P_noise` over `P_noise`),
  band-wise energy change (processed vs original) to check that useful bands were not attenuated.
* Reduction: spectral gate (soft, smoothed mask), spectral subtraction (over-subtraction + floor), Wiener
  (decision-directed), optional `noisereduce`. Deep-learning denoising is deliberately not included (needs paired data).
* The noise profile uses the quiet stretch **before and after** the weld (`noise.use_trailing_reference`) and is applied to
  the whole recording; a warning appears if the noise before and after differs by more than 6 dB.
* **Voices** are detected anywhere in the recording (`src/interference.py`, heuristic). The audio is not altered; the
  stretches are listed, kept out of the noise profile, and windows overlapping them are excluded from training,
  evaluation and alarms. You can also mark stretches in `metadata.csv` (`exclude_intervals_s`, e.g. `12.0-13.5;20-21`).
* `noise.enabled=false` disables everything. Causal filtering (`noise.zero_phase=false`) is available for real-time use.
* Raw files are never modified; cleaned copies are in `data/cleaned/<name>.wav` with `<name>.processing.json` stating in
  plain language which technique was applied (and which were skipped, and why). `data/processed/preprocessing_log.csv`
  summarises all files. Figures comparing original and processed signals go to `reports/figures/cleaning_*.png`.

## Segmentation

Default 0.5 s windows, 50 % overlap (both configurable, other sizes supported). Only complete windows are produced (no
zero padding). Each window row stores experiment ID, window number, start/end time (and sample), sampling frequency,
phase (`pre`/`weld`/`post`), the weld's labels, timed-defect information and an `in_defect_interval` flag. Training uses
weld-phase windows. Window labels are inherited from the weld (a known limitation).

## Features (`features.csv`, ~170 columns)

Prefix `td_` time domain (mean, RMS, peak, min/max, std, variance, crest factor, zero-crossing rate, skewness, kurtosis,
peak-to-peak, transient count); `fd_` frequency domain (Welch PSD: dominant frequency, strongest peaks, centroid,
bandwidth, roll-off, flatness, entropy, total energy, configurable band energies and ratios); `tf_` time-frequency
(MFCC + delta + delta-delta on Mel; **LFCC on a linear scale for comparison**; in-window spectral flux; wavelet and
wavelet-packet energy); `tp_` temporal context across consecutive windows of one weld (moving RMS/std, change of dominant
frequency/centroid, spectral flux between windows, spectral-energy change, moving transient count, rate of change,
duration of abnormal runs). Temporal features are strictly causal. Band edges follow the actual recording bandwidth.
Every row keeps `experiment_id`, `start_s`, `end_s`.

## Models

| Model | Input | Notes |
|---|---|---|
| Decision tree | features | configurable depth / min samples; tree plot, text rules, importance; balanced class weights |
| Random forest | features | configurable trees/depth; group-aware grid search; OOB score (flagged as optimistic) |
| XGBoost | features | configurable learning rate / depth / estimators / subsampling; group-aware grid search; balanced weights |
| Isolation Forest | features | trained on normal welds; threshold from held-out normal welds; events with timestamps |
| 1D CNN | raw waveform windows | configurable conv blocks, BN, pooling, dropout, dense layers; early stopping, checkpoint, curves |
| 2D CNN | STFT (or Mel) spectrograms, fixed size | same options; spectrogram parameters in `SpectrogramConfig` |

## Evaluation

Per model, at window and weld level: accuracy, balanced accuracy, precision/recall/F1 (macro, per class), confusion
matrix, per-class false-positive and false-negative rates, ROC-AUC and PR-AUC (one-vs-rest), plus a "not normal vs
normal" monitoring view that foregrounds **false negatives**, and **detection latency** relative to known defect onsets
(measured to the end of the first flagged window; excludes acquisition/compute delay) with the false-alarm rate on
normal welds. `reports/model_comparison.{csv,md}` collects everything; all models use the same experiment-level split
(`reports/split_manifest.json`).

## Explainability

Decision-tree plot, RF/XGBoost importances, permutation importance on the held-out test welds, SHAP (tree models).
Importance describes what the model used, **not** physical causation; correlated features share importance.

## Dashboard

`streamlit run dashboard/app.py`: upload a recording; see waveform, spectrum, spectrogram, original-vs-processed
signals, features, predictions with confidence, anomaly score timeline, timestamps of flagged events, processing log,
model comparison and dataset assessment. A permanent banner marks everything experimental/unvalidated; synthetic-trained
models are flagged. By default the processing settings stored in the model are reused so inference matches training.

## Preparing for real-time use

Batch code is organised so that a stream can reuse it: causal filtering option; `StreamWindower` (chunks -> the same
windows as batch segmentation, tested for equality); `OnlineMonitor` (causal per-window scoring, alert after N
consecutive flags, verified against batch scoring in tests). Planned chain: *microphone -> Apollo -> approved data
interface -> Python stream -> buffering -> preprocessing -> features -> model -> anomaly alert*. **No Apollo SDK or live
interface is implemented or assumed**; the monitor consumes NumPy chunks and returns dictionaries for a human or logger.
Before use: confirm an approved interface exists, measure latency, validate causal conditioning against the offline
pipeline, and never wire outputs to machine control.

## Testing

```bash
pytest -q                 # everything (synthetic data only)
pytest -q -m "not slow"   # skip model training
pytest tests/test_features.py -q
```

Covers: audio loading, sampling-rate handling, empty/corrupt/NaN/clipped files, filtering, noise reference and
reduction, segmentation, features (checked against analytic signals), spectrograms, metadata consistency, missing
labels, insufficient samples, class imbalance, mixed rates / synthetic-vs-real, **train/test leakage**, training of every
model, inference, streaming equivalence, CLI behaviour. Deep-learning tests are skipped if PyTorch is missing.
Because the suite has not been run yet (see Status), treat first failures as expected and report them.

## Limitations

* Results on a handful of welds cannot establish a detector. Minimum counts in the code are software guards, not
  statistical adequacy. Plan independent test sessions.
* Window labels are weak; weld-level metrics rest on few welds.
* The weld-interval detector, noise-reference finder and mains detector are heuristics.
* Hardware properties (anti-aliasing, calibration, microphone response) are unknown; see the open-questions document.
* CNN training holds all windows in RAM (a 0.5 s window at 51.2 kS/s is ~100 KB as float32).
* No deep-learning denoising, transformers or pretrained audio models in this first version, by design.
