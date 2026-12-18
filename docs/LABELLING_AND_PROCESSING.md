# From recordings to labelled data: normal, out-of-focus and overline welds

This guide covers the first experiment: **successful welds at several laser powers** (for example 500, 400, 300 W)
and **deliberately failed welds** (**out of focus**, **overline**) at several powers. Other defect types come later.

## 1. What the labels mean

The classes come from the **process condition that was set and logged**, not from inspecting the finished weld:

| label | meaning |
|---|---|
| `normal` | the successful welds |
| `out_of_focus` | welds made with a deliberate focus offset |
| `overline` | welds made with the "overline" condition (see the open question below) |

So a model trained on this data learns to **recognise the condition from sound**. That is useful (for example "focus has
drifted"), but it is not the same as detecting a physically defective weld. If the failed welds were also inspected, add
that result to the metadata (`notes`, or use `label_source`); if some "failed" welds turned out fine, or some "good" welds
turned out bad, the labels need correcting before training.

## 2. First, find out what you have (read-only)

Run this on the computer that holds the data. It needs only Python, no `pip install`, and changes nothing:

```bash
python -m src.inventory "C:\\path\\to\\data"        # Windows
python -m src.inventory /path/to/data               # macOS / Linux
python -m src.inventory /path/to/data --peek        # also show the first lines of small text files
```

It prints and saves `inventory_report.txt`: file types and counts, folder layout, example names and, for WAV files,
sampling rate, channels, bit depth and duration. Read it before sharing, since it contains file names.

## 3. The file format

Your recordings are already WAV: **51 200 Hz, mono, 32-bit float, 2.0 s each** (from the inventory). The code reads WAV
(also FLAC, AIFF, OGG) and takes the sampling rate from each file. If you ever add recordings in the acquisition software's
own format, export them to WAV first (see [IMPORTING_APOLLO_RECORDINGS.md](IMPORTING_APOLLO_RECORDINGS.md)).

## 4. Put the files where the project expects them

**Your layout works as it is.** Copy the folders below `Laser_audio/data/` (`250W`, `300W`, ...) into
`laser-weld-acoustics/data/raw/`, keeping the sub-folders:

```
data/raw/500W/successful/201/EXP-201_successful_500_030EXP-201_...(9.09081).wav  -> normal, 500 W, group EXP-201@500W
data/raw/500W/fail/over line/EXP-401_fail_500_004EXP-401_...(7.2211).wav        -> overline, 500 W, group EXP-401@500W
data/raw/300W/fail/out of focus/EXP-400_fail_300_006EXP-400_...(1.51349).wav    -> out_of_focus, 300 W, group EXP-400@300W
data/raw/250W/successful/009/ExpID009_success_250_006ExpID009_...(0.008).wav    -> normal, 250 W, group EXP-9@250W
```

The power comes from the `NNNW` folder, the condition from `successful` / `success` / `over line` / `out of focus`, and the
experiment from `EXP-nnn`, `ExpID-nnn` or `ExpID0nn` in the file name. The recording ID is the shortened name
(`EXP-201_successful_500_030`): the repeated base name, the timestamp and the `CH1_7929_BNC_1_(...)` tail are dropped.
`fail` alone is only a marker: a file under `fail` with no type, or a path that says both `fail` and `successful`, is
listed for review instead of being labelled.

Other naming schemes work too, as long as the condition and power appear in the file or folder names:
`500W_normal_01.wav`, `400W_out_of_focus_2mm_03.wav`, `300W/overline/run02.wav`.

### What is a "group"? (read this: it decides what can be tested)

In your data the same experiment number is reused at several powers (`EXP-201` at 300, 400 and 500 W; `EXP-400` and
`EXP-401` likewise), and 250 W uses `ExpID009`, `ExpID-100`, ... Each power is its own run series, so **the group is the
experiment at one power**, e.g. `EXP-201@500W`. The names are read as the same experiment whether written `EXP-9`,
`ExpID009` or `exp_9`.


Recordings from one experiment (all the `EXP-201` files) are very likely similar to each other: same plate, same setup,
often consecutive pieces of one run. If some of them were used for training and others for testing, the test result would
look far better than it really is, because the model would only have to recognise a setup it has already heard.
Therefore **the unit that is split is the group (`group_id`, here the experiment), never the single file.**

Consequences:

* What limits training is the number of **independent groups per class**, not the number of files. 30 files from one
  experiment still count as one. `assess` and the draft summary show both numbers.
* A class needs at least 2 groups to be split at all, and the default minimum is 4 (`split.min_experiments_per_class`).
  With fewer, the standard training is refused with the reason. **Your failure classes have 3 groups each (300, 400, 500 W),
  so the standard split will refuse them. Use leave-one-power-out instead** (next section): it trains on two powers and tests
  on the third, for each power in turn, which is also the most useful question for this data (does it work at a power it
  has not heard?). More independent experiments (other plates, other days) would be needed for a conventional split.
* If the numbered files of one experiment are in fact separate, independent welds, say so and I will make each file its
  own group. The safe default is to keep an experiment together.

Recognised by default: power as `500W`, `500 w` or `P500`; condition words `normal / good / ok / success`,
`out_of_focus / defocus / defocused / unfocused` (any capitalisation or separators), `overline`; optional focus offset as
`2mm` (read as a magnitude, never a sign). Keywords match whole words only (`ok` does not match `book`). Your naming
will differ: copy `configs/label_rules.yaml`, add your own words, and pass `--rules`.

## 5. Draft the metadata, then check it

```bash
python main.py label-draft                  # or: --rules configs/label_rules.yaml
```

This writes two files and **never touches `data/metadata.csv`**:

* `data/metadata_draft.csv` proposed rows: labels, group (experiment), laser power, focus offset, sampling rate (read from each file).
* `data/label_review.csv` every file the rules could not settle, with the reason: no keyword, conflicting keywords (for
  example `normal` and `overline` in one name), missing or conflicting power, unreadable file.

Nothing is guessed: unsettled fields stay empty. The printed summary shows **welds per label and power**, which you should
compare with your experiment log. Then fix the review list in the draft and save it as the real file:

```bash
cp data/metadata_draft.csv data/metadata.csv      # after checking and editing
```

Fields the names cannot give (weld speed, material, gas, weld start/end, background interval) can be added by hand.

## 6. Level: the files are peak-normalised

Every one of the first 200 files has a peak of exactly 1.0, so the export scaled each file to full scale. The number in
brackets at the end of each name (`(9.09081)`, range 0.0034 to 9.17) correlates strongly and negatively with the RMS of
the normalised file (Spearman -0.92). That fits the reading **bracket = original peak**, i.e. `samples x bracket` gives
the recorded level back. This is inferred from the numbers, not confirmed: check the export settings.

* `label-draft` stores the bracket as `amplitude_scale` (it also lists files that were recorded far more quietly than
  the rest; listen to those, they may contain no weld).
* By default the factor is **not applied** (`load.amplitude_scale: none`). Level features (RMS, energies, band
  energies) then describe the export normalisation, not the weld; shape features (spectral centroid, ratios, flatness,
  most MFCCs) are unaffected.
* Once the meaning is confirmed: `--set load.amplitude_scale=from_metadata` (or in the config). Cleaned files are then
  rewritten automatically, and new recordings in inference take the factor from their file name.

## 7. Machine noise and voices

**Every laser power and every experiment goes through the same steps.** Nothing in the code is tied to 500 W or to
particular experiment numbers: the power is read from any `NNNW` folder or name, the experiment from any `EXP-nnn`.

### Machine noise (fans, extraction, idle machine)

The noise profile is learned from the **quiet stretch before the weld and the quiet stretch after it** (both are found
automatically, or you can give the "before" interval in the metadata). The profile is then applied to the **whole
recording**: before the weld, during it, and after it. During the weld this removes the steady machine noise underneath
the process sound without touching anything above the learned noise level.

* If the noise before and after the weld differs by more than 6 dB (median over frequency), the log says so: the profile
  is an average of both, and something drifted or switched on.
* If a recording has no quiet stretch at either end, the spectral cleaning is **skipped for that file** and the log says
  why. Record 0.5 to 1 s of background before every weld (and ideally a little after).
* Check the result: `python main.py clean` writes a comparison plot for the first recordings
  (`reports/figures/cleaning_*.png`) and a plain-language log per file (`data/cleaned/<name>.processing.json`).

### Voices (someone talks in the room)

Speech is detected anywhere in the recording (before, during or after the weld) and handled like this:

1. The stretch is **listed** (`data/cleaned/<name>.processing.json`, and printed by `python main.py clean`).
2. Windows that overlap it by 10 % or more are marked `excluded` and are **left out of training, evaluation and alarms**.
3. It is **kept out of the noise profile**, so a voice in the quiet lead-in does not teach the filter to remove speech
   frequencies from the weld.
4. **The audio is not changed.** I deliberately do not try to erase a voice from the welding sound. A voice and the process
   sound overlap in frequency, so any filter that removes the voice also changes the weld sound the models are supposed to
   learn, and it would do so differently in every recording. Excluding the affected windows is safer. If you need audio
   without the voice for listening or documentation, the listed intervals can be cut in an audio editor.

How to mark voices yourself (always works, and overrides doubts about the detector): add the stretch to the
`exclude_intervals_s` column of `metadata.csv`, in seconds, for example `12.0-13.5;20-21`.

**Limits of the automatic detector.** It looks for voiced speech (periodic between 75 and 400 Hz, analysed on the 70-600 Hz band) that stands out
from the rest of that recording; a strong steady tone below 600 Hz that is present only during the weld can hide voices. It will miss whispering, unvoiced consonants, and quiet talking under loud welding; it can react to
other periodic bursts (a squealing tool); and it cannot work when people talk through most of a recording. It has not been
tuned on your recordings. **Please listen to the flagged stretches of the first files, and tell me about recordings with
voices that were missed** (ideally send me the file name and the time).

## 8. Process

```bash
python main.py inspect            # metadata consistency, sampling rate, clipping, DC offset ...
python main.py clean              # machine-noise cleaning + voice detection (raw files untouched); a log per file
python main.py window
python main.py features           # -> data/processed/features.csv
python main.py assess             # READ THIS: can the data support the planned experiments?
python main.py train --models decision_tree random_forest xgboost anomaly
python main.py explain
python main.py compare
```

### Leave-one-power-out (for this dataset)

```bash
python main.py power-cv                     # random forest (default)
python main.py power-cv --model decision_tree
```

For each laser power: train on all recordings at the other powers, test on that power. A power with only normal welds
(250 W here) shows only the false-alarm rate. Results go to `reports/leave_one_power_out_<model>.{csv,md}`. They are
exploratory: with three powers each fold trains on only two.

### Laser power from the sound

```bash
python main.py power-model        # evaluate (leave one experiment series out), then train models\power_rf.joblib
python main.py infer "C:\\path\\to\\recording.wav" --true-power 400
```

The power model is trained on every recording with a known power, whatever its condition. `infer` then also prints
e.g. `power_rf: about 410 W (windows 380-440 W; nearest trained level 400 W)`, and with `--true-power` the error.
`evaluate-test` reports the power error per test recording.

What it can and cannot do with the current data:

* It only answers between the lowest and highest trained power (250-500 W) and has heard only 250, 300, 400 and 500 W.
  A value in between (for example 350 W) is an interpolation that was never tested.
* **Power and recording session are confounded**: each power was recorded in its own time block (500 W 10:15-10:56,
  400 W 10:58-11:20, 300 W 11:10-11:24, 250 W on another day). The model may recognise the session (warm-up, room noise,
  setup) instead of the power, and no evaluation on this data can tell the two apart. Recording the powers in a random,
  interleaved order would.
* The files are peak-normalised, so the overall loudness, probably the strongest cue, is missing until
  `load.amplitude_scale` is switched on.

### A separate test folder

If you have recordings that were kept apart (for example `Laser_audio\test`), **do not copy them into `data\raw`**.
Train on everything in `data\raw` and evaluate on the folder in place:

```bash
python main.py train-final --models random_forest decision_tree
python main.py train --models anomaly
python main.py evaluate-test --dir "C:\\Users\\hp\\Downloads\\Laser Accoustics Daten\\Laser_audio\\test"
```

**Test files with other names.** If the names do not say the condition, write a labels template, fill in the true
condition per file, and pass it in:

```bash
python main.py evaluate-test --dir "C:\\...\\test" --write-template
# edit reports\external_test\test_labels_template.csv: fill the 'labels' column
python main.py evaluate-test --dir "C:\\...\\test" --labels reports\external_test\test_labels_template.csv
```

The report then ranks the models ("Which model did best") by how many test recordings each got right, with a 95 %
interval. If the intervals of the best two overlap, the test set is too small to say which is better, and the report
says so. (Even 7 of 7 correct is compatible with a true accuracy of about 65 %.)

`evaluate-test` reads labels, power and experiment from the names exactly like `label-draft`, runs every file through
the processing stored in the model, and writes `reports/external_test/summary.md`. It first checks whether test
experiments (experiment@power) were used for training; **if they were, the result is not a fair test** and is marked
"(check)". Look at the test set only after all choices (features, settings, models) are made, otherwise it stops being
a test set.

### One recording: what do the models say?

```bash
python main.py infer "C:\\path\\to\\recording.wav"              # every model in models\
python main.py infer "C:\\path\\to\\recording.wav" --models models\random_forest_final.joblib
```

If you know the real condition, add `--true-label overline` (or `normal`, `out_of_focus`): each model is then
marked RIGHT or WRONG, with the share of windows that agreed. One recording cannot show which model is better in
general.

For each model it prints one verdict for the whole recording: for the classifiers the condition with the highest
mean probability over the welding windows, plus how the windows voted; for the anomaly model whether the recording
left the learned normal range. The verdict and the per-window table are saved in `reports\inference\`. A classifier
can only answer with a condition it was trained on (normal / out_of_focus / overline); for anything else it still
picks the closest of those.

## 9. Design the recordings so power does not decide the result

Laser power changes the sound a lot. If, for example, all failed welds were made at 300 W and all good welds at 500 W,
a model could "detect failure" just by hearing the power. `assess` therefore prints a table of **welds per class and
laser power** and warns (`CONFOUNDING`) when two classes share no power. The aim is every class at every power:

|  | 300 W | 400 W | 500 W |
|---|---|---|---|
| normal | n | n | n |
| out_of_focus | n | n | n |
| overline | n | n | n |

with several independent welds in each cell (not one long recording cut into pieces; windows of one weld are not
independent). Splits are by whole weld, so the held-out test welds are unseen runs; they are not yet unseen **powers**.

## 10. What each model answers here

* **Isolation Forest** (trained on `normal` welds only): "does this sound unlike the normal welds I learned?" It can
  flag out-of-focus and overline welds without being told what they are. Normal welds at all the powers you will use
  must be in its training data, or a normal weld at a new power will look abnormal.
* **Decision tree / random forest / XGBoost / CNNs**: "which of the recorded conditions does this sound like?" They only
  know the classes in the training data.

## Open questions

1. **Confirm the number in brackets** (`(9.09081)`): the files are peak-normalised (peak = 1.0 in all 200), and the
   bracket behaves like the original peak (see section 6). Is that what the export does, and in which unit?
2. **Which device recorded this?** The files are 51.2 kS/s; the Apollo maximum was quoted as 45 kS/s.
3. **What is one 2.0 s file?** One complete weld pass, or a cut-out of a longer run? Does it contain quiet stretches before
   and after the weld (needed for the machine-noise cleaning)? The first overview plots will show this.
4. **What exactly is "overline"** and how was it produced? Which focus offset was used for "out of focus" (size and
   direction; direction is not read from names)?
5. **Why does 250 W have only successful welds** (4 experiments with 5 files each)? Are failures planned at 250 W?
6. Were the failed welds inspected afterwards, and were they actually defective?
7. Are the numbered files within one experiment and power consecutive passes on the same plate? (Assumed here; that is why
   they form one group.)
