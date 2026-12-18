# Assumptions and unresolved hardware / experiment questions

## A. Assumptions made in the code (all configurable)

| # | Assumption | Where | Why it matters |
|---|---|---|---|
| A1 | The sampling rate of each recording is the one stored in its file. | `data_loader` | Never assumed; flagged if above the stated Apollo maximum (45 kS/s). |
| A2 | Only the lowest **90 %** of Nyquist is trusted (`hardware.anti_alias_guard_fraction`). At 51.2 kS/s: 23.04 kHz of 25.6 kHz. | `config.HardwareConfig` | The Apollo anti-aliasing filter response is unknown. Set 1.0 only if the manufacturer confirms a flat response to Nyquist. |
| A3 | The microphone's ~100 kHz capability does **not** extend the usable band beyond Nyquist at the recorded rate. | `HardwareConfig.effective_bandwidth_hz` | Frequencies above Nyquist do not exist in the data (and any energy there that was not filtered before sampling is aliased into the band). |
| A4 | Microphone bandwidth is not known (`microphone_bandwidth_hz = None`). | config | Must be verified from the datasheet. |
| A5 | WAV values are in arbitrary units. | everywhere | Absolute levels are comparable only within one fixed gain/calibration setup. |
| A6 | A recording starts with a quiet background-only section. If not, spectral noise reduction is skipped. | `noise_reduction` | The weld signal is never used as its own noise estimate. |
| A7 | The weld interval is the longest active section by frame RMS unless given in metadata. | `segmentation` | A heuristic; give `weld_start_s/weld_end_s` when timing matters. |
| A8 | Window labels are inherited from the weld label. | `segmentation` | A porous weld may contain mostly normal-sounding windows; window-level metrics are weak-label metrics. |
| A9 | Welds with several labels are excluded from single-label training (`split.multilabel_policy`). | `training_common` | Multi-label modelling is a future step; the schema already stores all labels. |
| A10 | Minimum counts (4 welds and 30 windows per class, 6 normal welds for anomaly detection) are *software* minimums. | `SplitConfig` | They prevent degenerate splits; they do **not** make results scientifically adequate. |
| A11 | Synthetic and real data are never mixed in one model. | `training_common.assess_dataset` | Prevents misleading results. |
| A12 | Mel scaling is not assumed better than linear frequency. | features, 2D CNN | MFCC and LFCC are both computed; `main.py compare-groups` compares them. |
| A13 | Python 3.11 with current releases of the libraries in `requirements.txt`. | all | The code was **not executed** during development (see README, status). |
| A14 | Voices are detected as voiced speech (periodic at 75-400 Hz, unusual for that recording). Detected stretches are excluded, not erased. | `interference` | Heuristic, not tuned on real recordings; misses whispering and quiet talking under loud welding. Needs checking by listening. |
| A15 | Machine noise is stationary enough to be described by one profile built from the quiet stretches before and after the weld. | `noise_reduction` | A warning appears when before and after differ by more than 6 dB. |

## A2. What the first real recordings show (from the folder inventory)

* 200 WAV files, 78 MB; **every sampled file is 2.0 s, 51 200 Hz, mono, 32-bit float**.
* Powers 250, 300, 400 and 500 W. Conditions: `successful` (all powers), `fail/out of focus` and `fail/over line`
  (300, 400, 500 W only; 15 files each).
* The same experiment number is reused across powers (EXP-201 at 300, 400 and 500 W; 250 W uses ExpID009/100/200/201 with
  5 files each). **Therefore the independent unit is the experiment at one power ("EXP-201@500W")**, and each failure class
  has only three groups (one per power).
* File names carry a repeated base name, a timestamp and `CH1_7929_BNC_1_(x)`.
* **All 200 files are peak-normalised** (peak exactly 1.0). The bracket number correlates -0.92 (Spearman) with the
  normalised RMS, which fits "bracket = original peak". Not confirmed; restoration is optional (`load.amplitude_scale`).

## B. Unresolved hardware / acquisition questions

0. **Which device recorded this?** The files are 51 200 Hz and named `CH1_7929_BNC_1_(...)`; the Apollo maximum was quoted as
   45 kS/s. And **what is the number in brackets** at the end of every file name (0.008 ... 9.09)? If it is a per-file scaling
   or gain factor, the WAV amplitudes are normalised per file and absolute levels cannot be compared between files until it
   is applied. This must be answered before amplitude features are trusted.
1. **Microphone:** model, datasheet frequency response (and tolerance), sensitivity, maximum SPL, polarisation/phantom
   power, orientation, distance and angle to the weld, windshield, mounting (airborne vs. contact?).
2. **Calibration:** is there a calibrator recording? What does +/-1.0 in the exported WAV correspond to?
3. **Apollo Box:** anti-aliasing filter type and cut-off, input range / gain / coupling (AC/DC, built-in high-pass),
   ADC resolution, clock accuracy, behaviour at 45 kS/s vs lower rates, whether higher rates are possible with other
   hardware (needed if content above 22.5 kHz matters; a 100 kHz-capable microphone is wasted at 45 kS/s).
4. **Software export:** does the export scale, normalise, filter or resample? Which formats and metadata fields exist?
5. **Synchronisation:** how is the recording start related to laser on/off and to the position along the seam?
   Without a trigger channel, weld timing is inferred from the sound (heuristic). Defect locations from inspection can
   only be converted to `defect_onset_s` if this synchronisation is known.
6. **Live interface:** is there an SDK, driver, network stream or file-streaming mode for live data? None is assumed.
   Latency, buffering and drop-out behaviour are unknown.
7. **Interference:** extraction fans, shield-gas flow, other machines, mains hum (50/60 Hz and harmonics), cable
   pick-up, reflections inside the TruLaser Station enclosure.
8. **Laser settings:** actual power, speed, focus position, pulse/continuous mode, gas type and flow, for each weld
   (only ~500 W nominal is known). Process parameters are confounders: an acoustic change due to power is not a defect.

## C. Unresolved experiment-design questions

1. **Labels:** which inspection methods (X-ray/CT, metallography, visual, dye penetrant, tensile test) provide the
   labels, with what detection limits, and who verified them? Labels are only as good as the inspection.
2. **Sample size:** how many welds per class can be produced? Few welds (e.g. < 10-20 per class) give very wide
   uncertainty on weld-level metrics regardless of how many windows they yield. Windows from one weld are strongly
   correlated and do not add independent information.
3. **Defect localisation:** can defects be located along the seam to produce `defect_onset_s/defect_end_s`? This
   enables latency metrics and cleaner window labels.
4. **Variation to cover:** materials, thickness, speeds, powers, gas settings, operators, days (domain shift), and
   deliberately provoked defects versus naturally occurring ones.
5. **Validation:** a model that works on one session must be tested on a later, independent session before any claim
   is made.

## D. Safety statement

Outputs of this project are research results. They must not be connected to machine control, emergency-stop or other
safety circuits. Any future integration needs approval by the equipment manufacturer and qualified safety personnel,
and a validated, independent safety function.
