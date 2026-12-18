# Importing Apollo (SINUS) recordings

> **What is and is not known.** This project was written without access to the Apollo Box, its software or its
> documentation. It assumes only what you stated: the recordings can be exported from the Apollo/SINUS software to a
> WAV file. Menu names, export options, scaling and calibration behaviour of that software were **not verified**.
> Confirm each "check" below in the SINUS documentation or with the manufacturer. No Apollo SDK or live interface is
> assumed anywhere in the code.

## 1. Export

1. Record the weld **together with a short background-only lead-in** (0.5-1 s before the laser starts, same
   microphone position and gain). The spectral noise-reduction methods need it; without it they are skipped
   (the log says so).
2. Export each recording as an uncompressed **WAV** file (FLAC/AIFF/OGG are also readable). One weld per file.
3. **Check:** the exported file's sampling rate. The code reads it from the file and never assumes one. The first
   recordings are 51 200 Hz, 32-bit float, mono, so the rate is not the 45 kS/s that was first quoted for the Apollo; find
   out which device and which setting produced it. If a hardware maximum is known, set `hardware.apollo_max_sample_rate_hz`
   and the loader will flag files above it (a file reporting a higher rate suggests the export resampled
   the data; the loader flags this.
4. **Check:** bit depth and scaling. Find out what a full-scale WAV value (+/-1.0) corresponds to
   (volts at the input? pascals after calibration?). Until that is known, amplitudes are in arbitrary units and
   absolute levels must not be compared between sessions with different gain settings.
5. **Check:** whether the export applies any filtering, normalisation, resampling or high-pass/DC blocking.
   Disable automatic normalisation if the software offers it: per-file normalisation destroys level information.
6. **Check:** channel layout when more than one channel is exported (microphone, laser trigger, other sensors).
   Set `load.channel` (or the `channel` column in `metadata.csv`) to the microphone channel.

## 2. Place files

```
laser-weld-acoustics/data/raw/W001.wav
laser-weld-acoustics/data/raw/W002.wav
...
```

Do not edit or rename files after they are referenced in `metadata.csv`. The project never modifies `data/raw/`.

## 3. Describe each weld in `data/metadata.csv`

Start from a draft (labels stay empty on purpose):

```python
from src.data_loader import draft_metadata_from_directory, save_metadata
from src.config import Config
cfg = Config()
save_metadata(draft_metadata_from_directory(cfg.paths.raw), cfg.paths.metadata_csv)
```

If the files are named by condition and power, `python main.py label-draft` fills most of this automatically
(see [LABELLING_AND_PROCESSING.md](LABELLING_AND_PROCESSING.md)). Then fill in from your **experiment records and inspection results** (see `data/metadata_example.csv`):

| column | meaning |
|---|---|
| `experiment_id` | unique ID; windows of one ID are always kept in one data partition |
| `filename` | file name inside `data/raw/` |
| `labels` | inspection-confirmed label(s), `;`-separated for several defects; **empty = unlabelled** |
| `label_source` | how the label was obtained (CT, X-ray, metallography, visual ...) |
| `laser_power_w` | the *actual* power used for this weld (nominal ~500 W is only a default) |
| `weld_start_s`, `weld_end_s` | optional; otherwise detected from the signal (heuristic) |
| `noise_ref_start_s`, `noise_ref_end_s` | optional; interval of background-only signal |
| `defect_onset_s`, `defect_end_s` | optional; time of a defect from inspection (enables latency metrics) |
| `is_synthetic` | must be `False` for real recordings |

Allowed labels: `normal, process_anomaly, out_of_focus, overline, porosity, lack_of_fusion, incomplete_penetration,
crack, spatter, burn_through, other_defect` (editable in `src/config.py`). `process_anomaly` records a *process* deviation (for
example a deliberate gas-flow interruption); it is not an inspection-confirmed defect.

Never assign a defect label because the recording "sounds wrong".

## 4. Validate, then process

```bash
python main.py inspect      # metadata consistency + quality of every recording (clipping, DC offset, rate ...)
python main.py clean        # noise reduction -> data/cleaned (raw untouched), one processing log per file
python main.py window
python main.py features
python main.py assess       # are the labels / sample counts sufficient for the planned experiments?
```

`inspect` reports, per recording: sampling rate, Nyquist and effective bandwidth, duration, channels, clipping,
DC offset, silent/NaN/empty/corrupt files. Fix errors before continuing; `clean` refuses to run with metadata errors.

## 5. If the recordings have different sampling rates

Features and CNN inputs depend on the rate, so training refuses mixed rates. Either process groups separately or set
`preprocess.target_sample_rate_hz` to resample everything to one rate (anti-aliased polyphase resampling; upsampling
cannot add real bandwidth).

## 6. Later: live acquisition

Not implemented, because no acquisition interface is known. `src/inference.py` contains a chunk-in / window-out
streaming scaffold (`StreamWindower`, `OnlineMonitor`) that accepts NumPy chunks from any source. See
`docs/ASSUMPTIONS_AND_OPEN_QUESTIONS.md` for what must be clarified first.
