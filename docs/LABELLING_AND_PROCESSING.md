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

## 3. Get the WAV files out of the Apollo / SINUS software

The code reads WAV files (also FLAC, AIFF, OGG). It cannot read the Apollo native format, and no Apollo interface is
assumed. Export every recording to **WAV** from the Apollo software first (see
[IMPORTING_APOLLO_RECORDINGS.md](IMPORTING_APOLLO_RECORDINGS.md) for what to check: sampling rate, scaling, no automatic
normalisation, the microphone channel). If the software cannot export WAV, tell me what formats it offers.

## 4. Organise the files so the condition can be read from the names

Either put the condition and power in the file name, or in folders (or both):

```
data/raw/500W_normal_01.wav            data/raw/500W/normal/run01.wav
data/raw/400W_out_of_focus_2mm_03.wav  data/raw/400W/out_of_focus/run03.wav
data/raw/300W_overline_02.wav          data/raw/300W/overline/run02.wav
```

Recognised by default: power as `500W`, `500 w` or `P500`; condition words `normal / good / ok / success`,
`out_of_focus / defocus / defocused / unfocused` (any capitalisation or separators), `overline`; optional focus offset as
`2mm` (read as a magnitude, never a sign). Keywords match whole words only (`ok` does not match `book`). Your naming
will differ: copy `configs/label_rules.yaml`, add your own words, and pass `--rules`.

## 5. Draft the metadata, then check it

```bash
python main.py label-draft                  # or: --rules configs/label_rules.yaml
```

This writes two files and **never touches `data/metadata.csv`**:

* `data/metadata_draft.csv` proposed rows: labels, laser power, focus offset, sampling rate (read from each file).
* `data/label_review.csv` every file the rules could not settle, with the reason: no keyword, conflicting keywords (for
  example `normal` and `overline` in one name), missing or conflicting power, unreadable file.

Nothing is guessed: unsettled fields stay empty. The printed summary shows **welds per label and power**, which you should
compare with your experiment log. Then fix the review list in the draft and save it as the real file:

```bash
cp data/metadata_draft.csv data/metadata.csv      # after checking and editing
```

Fields the names cannot give (weld speed, material, gas, weld start/end, background interval) can be added by hand.

## 6. Process

```bash
python main.py inspect            # metadata consistency, sampling rate, clipping, DC offset ...
python main.py clean              # noise handling (raw files untouched); a log per file says what was applied
python main.py window
python main.py features           # -> data/processed/features.csv
python main.py assess             # READ THIS: can the data support the planned experiments?
python main.py train --models decision_tree random_forest xgboost anomaly
python main.py explain
python main.py compare
```

## 7. Design the recordings so power does not decide the result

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

## 8. What each model answers here

* **Isolation Forest** (trained on `normal` welds only): "does this sound unlike the normal welds I learned?" It can
  flag out-of-focus and overline welds without being told what they are. Normal welds at all the powers you will use
  must be in its training data, or a normal weld at a new power will look abnormal.
* **Decision tree / random forest / XGBoost / CNNs**: "which of the recorded conditions does this sound like?" They only
  know the classes in the training data.

## Open questions

1. **What exactly is "overline"** and how was it produced? (Beam moved off the seam, a second pass over an existing line,
   something else?) It decides how the label is described and whether other labels apply.
2. How many welds exist per condition and power, and are repeats independent runs?
3. Were the failed welds inspected afterwards, and were they actually defective?
4. Which focus offsets were used (size and direction)? Direction is not read from file names.
5. Does every recording start with 0.5-1 s of background-only sound before the laser starts? (Needed for spectral noise
   reduction; without it that step is skipped.)
