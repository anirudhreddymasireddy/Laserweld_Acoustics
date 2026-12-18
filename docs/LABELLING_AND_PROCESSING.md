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

## 4. Put the files where the project expects them

**Your layout works as it is.** Copy the folders below `Laser_audio/data/` (`500W`, `400W`, ...) into
`laser-weld-acoustics/data/raw/`, keeping the sub-folders:

```
data/raw/500W/successful/201/EXP-201_successful_500_030....wav        -> normal, 500 W, group EXP-201
data/raw/500W/fail/over line/EXP-401_fail_500_015....wav              -> overline, 500 W, group EXP-401
data/raw/500W/fail/out of focus/EXP-400_fail_500_001....wav           -> out_of_focus, 500 W, group EXP-400
```

The power comes from the `500W` folder, the condition from `successful` / `over line` / `out of focus`, and the
experiment from `EXP-nnn` in the file name. `fail` alone is only a marker: a file under `fail` with no type, or a path
that says both `fail` and `successful`, is listed for review instead of being labelled.

Other naming schemes work too, as long as the condition and power appear in the file or folder names:
`500W_normal_01.wav`, `400W_out_of_focus_2mm_03.wav`, `300W/overline/run02.wav`.

### What is a "group"?

Recordings from one experiment (all the `EXP-201` files) are very likely similar to each other: same plate, same setup,
often consecutive pieces of one run. If some of them were used for training and others for testing, the test result would
look far better than it really is, because the model would only have to recognise a setup it has already heard.
Therefore **the unit that is split is the group (`group_id`, here the experiment), never the single file.**

Consequences:

* What limits training is the number of **independent groups per class**, not the number of files. 30 files from one
  experiment still count as one. `assess` and the draft summary show both numbers.
* A class needs at least 2 groups to be split at all, and the default minimum is 4 (`split.min_experiments_per_class`).
  With fewer, training is refused with the reason. Then more independent experiments are needed (other plates, other days,
  other powers); no code change can replace them.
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

## 6. Machine noise and voices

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

**Limits of the automatic detector.** It looks for voiced speech (periodic between 75 and 400 Hz) that stands out from the
rest of that recording. It will miss whispering, unvoiced consonants, and quiet talking under loud welding; it can react to
other periodic bursts (a squealing tool); and it cannot work when people talk through most of a recording. It has not been
tuned on your recordings. **Please listen to the flagged stretches of the first files, and tell me about recordings with
voices that were missed** (ideally send me the file name and the time).

## 7. Process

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

## 8. Design the recordings so power does not decide the result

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

## 9. What each model answers here

* **Isolation Forest** (trained on `normal` welds only): "does this sound unlike the normal welds I learned?" It can
  flag out-of-focus and overline welds without being told what they are. Normal welds at all the powers you will use
  must be in its training data, or a normal weld at a new power will look abnormal.
* **Decision tree / random forest / XGBoost / CNNs**: "which of the recorded conditions does this sound like?" They only
  know the classes in the training data.

## Open questions

1. **What exactly is "overline"** and how was it produced? (Beam moved off the seam, a second pass over an existing line,
   something else?) It decides how the label is described and whether other labels apply.
2. **What is one `EXP-nnn`, and what is one numbered file inside it?** One plate with 15 to 30 separate welds, or one
   run cut into pieces? How many different EXP numbers exist per power and condition? (This sets how many independent
   groups there are.)
3. Were the failed welds inspected afterwards, and were they actually defective?
4. Which focus offsets were used (size and direction)? Direction is not read from file names.
5. Does every recording start with 0.5-1 s of background-only sound before the laser starts? (Needed for spectral noise
   reduction; without it that step is skipped.)
