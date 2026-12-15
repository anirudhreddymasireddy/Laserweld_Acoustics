# data/

| folder / file | content |
|---|---|
| `raw/` | Original exports from the Apollo / SINUS software. **Never edited by this project.** |
| `cleaned/` | Processed copies (`<name>.wav`, float32) plus `<name>.processing.json` stating exactly which processing was applied. |
| `processed/` | Tables: `windows.csv`, `features.csv`, `weld_intervals.csv`, `preprocessing_log.csv`, `recording_inspection.csv`. |
| `spectrograms/` | Cached fixed-size spectrograms (`<id>.npz`) and example images. |
| `metadata.csv` | One row per welding experiment (header only until you fill it in). |
| `metadata_example.csv` | **Illustrative** rows showing every column, multi-label welds, a timed defect and an unlabelled weld. All values are invented. |

See the main README ("Metadata") for the column reference.
Labels must come from experiment records and independent weld inspection, never from listening to the recording.
