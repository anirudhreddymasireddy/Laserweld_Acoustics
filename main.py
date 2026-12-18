#!/usr/bin/env python
"""Command-line entry point for the welding acoustic-analysis project.

Examples
--------
# Real data: put WAV files in data/raw/, describe them in data/metadata.csv
python main.py init
python main.py label-draft       # drafts data/metadata_draft.csv + data/label_review.csv from names
# review the draft against the experiment log, then:  cp data/metadata_draft.csv data/metadata.csv
python main.py inspect
python main.py clean
python main.py window
python main.py features
python main.py assess            # explains what the data can (not) support
python main.py train --models decision_tree random_forest xgboost anomaly
python main.py explain
python main.py power-cv          # train on other laser powers, test on the held-out one
python main.py train-final       # train on ALL of data/raw (only with a separate test set)
python main.py evaluate-test --dir "C:\\...\\Laser_audio\\test"   # score on the separate test folder
python main.py compare

# Software test with SYNTHETIC data (never report these results as welding performance)
python main.py all --synthetic

# Analyse one new recording with trained models
python main.py infer path/to/recording.wav

# Interactive dashboard (needs: pip install streamlit)
streamlit run dashboard/app.py

Global options: --root PATH, --config FILE.yaml, --set section.key=value (repeatable)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

from src.cli_utils import add_common_args, config_from_args
from src.config import Config
from src import pipeline as P


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="main.py", description="AI-based acoustic monitoring of laser welding "
        "(EXPERIMENTAL research software; not for machine control or safety use)",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    def add(name: str, help_: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_)
        add_common_args(p)
        p.add_argument("--synthetic", action="store_true",
                       help="use the SYNTHETIC test dataset under synthetic_demo/ "
                            "(generated if missing)")
        return p

    add("init", "create folders and a metadata.csv template")
    p = add("label-draft", "draft metadata.csv (labels, power) from file/folder names")
    p.add_argument("--rules", default=None, help="YAML/JSON label rules (default: built-in)")
    add("synth", "generate the SYNTHETIC test dataset")
    p = add("inspect", "validate metadata and quality-check recordings")
    p.add_argument("--plots", type=int, default=3, help="overview plots to save")
    p = add("clean", "noise reduction / cleaning of raw recordings")
    p.add_argument("--overwrite", action="store_true")
    add("window", "segment recordings into windows")
    add("features", "extract features -> data/processed/features.csv")
    add("spectrograms", "generate fixed-size spectrograms")
    add("assess", "explain whether the data support the planned experiments")
    p = add("train", "train models")
    p.add_argument("--models", nargs="+", default=list(P.ALL_MODELS), choices=list(P.ALL_MODELS))
    add("explain", "feature importance and SHAP for trained tree models")
    add("compare", "model comparison table")
    p = add("train-final", "train tree models on ALL data (evaluate them on a separate test folder)")
    p.add_argument("--models", nargs="+", default=["random_forest", "decision_tree"],
                   choices=["random_forest", "decision_tree", "xgboost"])
    p = add("evaluate-test", "score trained models on a separate labelled test folder")
    p.add_argument("--dir", required=True, help="test folder (read in place, never copied)")
    p.add_argument("--models", nargs="*", default=None, help="model files (default: all in models/)")
    p.add_argument("--rules", default=None, help="YAML/JSON label rules")
    p.add_argument("--labels", default=None,
                   help="CSV with the true condition per file (columns: filename, labels, ...)")
    p.add_argument("--write-template", action="store_true",
                   help="only write a labels template for the folder, then stop")
    add("power-model", "estimate laser power from sound: evaluate (leave one group out), then train")
    p = add("power-cv", "leave-one-power-out evaluation (train on other powers, test on one)")
    p.add_argument("--model", default="random_forest", choices=["random_forest", "decision_tree", "xgboost"])
    p = add("compare-groups", "compare feature families (e.g. MFCC vs LFCC) with grouped CV")
    p = add("all", "run every stage")
    p.add_argument("--models", nargs="+", default=list(P.ALL_MODELS), choices=list(P.ALL_MODELS))
    p.add_argument("--overwrite", action="store_true")
    p = add("infer", "analyse one recording with trained models")
    p.add_argument("recording")
    p.add_argument("--models", nargs="*", default=None, help="model files (default: all in models/)")
    p.add_argument("--true-power", type=float, default=None,
                   help="the real laser power in W: shows the power model's error")
    p.add_argument("--true-label", default=None,
                   help="the real condition of this recording (e.g. overline): marks each model "
                        "right or wrong")
    return ap


def resolve_config(args: argparse.Namespace) -> Config:
    cfg = config_from_args(args)
    if getattr(args, "synthetic", False) and not args.root:
        from src.synthetic_data import SYNTHETIC_ROOT
        cfg.paths.root = SYNTHETIC_ROOT
    if getattr(args, "synthetic", False):
        from src.evaluation import SYNTHETIC_WARNING
        print(f"*** {SYNTHETIC_WARNING}\n")
        if not cfg.paths.metadata_csv.exists():
            from src.synthetic_data import SyntheticSpec, generate_synthetic_dataset
            generate_synthetic_dataset(cfg.paths.root, SyntheticSpec())
            print(f"generated synthetic dataset in {cfg.paths.root}")
    return cfg


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = resolve_config(args)
    cmd = args.command
    try:
        if cmd == "init":
            P.stage_init(cfg)
        elif cmd == "label-draft":
            P.stage_label_draft(cfg, args.rules)
        elif cmd == "synth":
            from src.synthetic_data import SYNTHETIC_ROOT
            P.stage_synth(Path(args.root) if args.root else SYNTHETIC_ROOT)
        elif cmd == "inspect":
            P.stage_inspect(cfg, args.plots)
        elif cmd == "clean":
            P.stage_clean(cfg, overwrite=args.overwrite or None)
        elif cmd == "window":
            P.stage_window(cfg)
        elif cmd == "features":
            P.stage_features(cfg)
        elif cmd == "spectrograms":
            P.stage_spectrograms(cfg)
        elif cmd == "assess":
            P.stage_assess(cfg)
        elif cmd == "train":
            res = P.stage_train(cfg, args.models)
            return 0 if any(r["status"] == "trained" for r in res.values()) else 2
        elif cmd == "explain":
            P.stage_explain(cfg)
        elif cmd == "compare":
            P.stage_compare(cfg)
        elif cmd == "train-final":
            res = P.stage_train_final(cfg, args.models)
            return 0 if any(r["status"] == "trained" for r in res.values()) else 2
        elif cmd == "evaluate-test":
            P.stage_evaluate_test(cfg, args.dir, args.models, args.rules, args.labels,
                                  args.write_template)
        elif cmd == "power-model":
            P.stage_power_model(cfg)
        elif cmd == "power-cv":
            P.stage_power_cv(cfg, args.model)
        elif cmd == "compare-groups":
            from src.train_random_forest import compare_feature_groups
            print(compare_feature_groups(cfg).to_string(index=False))
        elif cmd == "all":
            P.stage_all(cfg, args.models, overwrite=args.overwrite)
        elif cmd == "infer":
            from src.inference import analyse_recording, list_models
            models = args.models if args.models is not None else list_models(cfg.paths.models)
            if not models:
                print("no trained models found in models/ (run train-final / train first)")
            if args.true_label and args.true_label not in cfg.labels:
                raise ValueError(f"unknown label {args.true_label!r}; allowed: {cfg.labels}")
            res = analyse_recording(args.recording, models, cfg)
            print("\n".join(res.summary_lines()))
            comparison = None
            if args.true_label or args.true_power is not None:
                from src.model_compare import compare_verdicts
                comparison = compare_verdicts(res.model_verdicts(), args.true_label,
                                              true_power=args.true_power)
                if args.true_label:
                    print(f"\nTrue condition: {args.true_label}")
                if args.true_power is not None:
                    print(f"True power: {args.true_power:g} W")
                for c in comparison:
                    if c["kind"] == "power":
                        verdict = ("nearest trained level right" if c["correct"] else
                                   "nearest trained level wrong" if c["correct"] is False else
                                   "true power is not a trained level")
                        print(f"  {c['model']}: estimate {c['prediction']:.0f} W, error "
                              f"{c['error_w']:+.0f} W ({verdict})")
                        continue
                    mark = "RIGHT" if c["correct"] else "WRONG"
                    extra = ("" if c["agreement"] is None else
                             f", {c['agreement']:.0%} of windows agreed")
                    if not c["known_label"]:
                        extra += " (this model was never trained on that condition)"
                    print(f"  {mark}  {c['model']}: {c['prediction']}{extra}")
                print("One recording cannot show which model is better in general; use "
                      "evaluate-test on a labelled folder for that.")
            out = cfg.paths.reports / "inference"
            out.mkdir(parents=True, exist_ok=True)
            res.windows.to_csv(out / f"{res.name}_windows.csv", index=False)
            from src.evaluation import save_json
            save_json({"recording": str(args.recording), "verdicts": res.model_verdicts(),
                       "true_label": args.true_label, "comparison": comparison,
                       "warnings": res.warnings, "processing": res.processing.description(),
                       "events": res.events.to_dict(orient="records")},
                      out / f"{res.name}_verdict.json")
            print(f"\nsaved: {out / (res.name + '_verdict.json')}")
    except (FileNotFoundError, ValueError, P.InsufficientDataError) as exc:
        print(f"\nSTOPPED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
