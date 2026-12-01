"""Phase B: controls for the Chronos-2 scores (Step B6 evaluates them next to it).

A Chronos-2 number alone cannot answer two questions:

  1. Is it more than time? The literal Forecast Fallback rule's scores grew
     with time since its run started (rank correlation 0.91 on the laptop's
     128x32 run), and ranking rows by that time alone scored a higher ROC-AUC.
       clock          score = seconds since the current run of rows started:
                      a run of validation rows of the Normal file, or the
                      Attack file before / after its 82 s recording gap.
                      No model and no sensor value.
  2. Is it more than the detector? The same detector at the same settings,
     with a forecaster that has no skill in place of Chronos-2:
       last_value     every sensor stays at its last value (the copy failure
                      in its purest form)
       context_mean   every sensor returns to its mean over the context
     each run plain (Step B4's code, run_swat_chronos2.run_setting) and with
     Forecast Fallback, every variant (Step B5's code, run_swat_chronos2_ff.
     run_setting): same rows, same fallback-threshold procedure on the same
     training rows, same clamp range, same outputs.
If a control scores as well as Chronos-2, that Chronos-2 number is not
evidence of the model's skill.

Only joint mode is run: both forecasters treat every sensor on its own, so
the per-sensor mode would give the same forecasts.

Ranking metrics only for the clock: tau is its largest validation value (the
longest validation run, 150 minutes: two validation blocks back to back), so
it raises one alarm that runs from 150 minutes into each Attack-file run to
the end of it. Its attacks
detected and false alarms say nothing; its VUS-PR and ROC-AUC are the control.

What it writes (results/ is git-ignored)
----------------------------------------
  results/tsfm/controls/clock/            val_scores.npy, test_scores.npy, summary.json
  results/tsfm/controls/<forecaster>/<setting>/              as Step B4
  results/tsfm/controls/<forecaster>_ff/<setting>/<variant>/ as Step B5
  results/tsfm/controls/run_log.txt       everything printed
Anything whose summary.json exists is skipped. CPU (numpy) only; it can run
on the laptop while the lab PC runs Chronos-2.

Run from the repo root:

    python experiments/tsfm/run_swat_controls.py                     # everything below
    python experiments/tsfm/run_swat_controls.py --parts clock
    python experiments/tsfm/run_swat_controls.py --parts ff --ff-settings 128x1
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from ics_tsfm.data.swat import is_attack_mask, load_swat_attack, load_swat_normal
from ics_tsfm.data.swat_preprocess import prepare_swat
from ics_tsfm.data.windows import ONE_SECOND
from ics_tsfm.models.tsfm import ContextMeanForecaster, LastValueForecaster

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_swat_chronos2 as plain  # noqa: E402
import run_swat_chronos2_ff as ff  # noqa: E402

OUT_DIR = plain.REPO_ROOT / "results" / "tsfm" / "controls"
FORECASTERS = {"last_value": LastValueForecaster, "context_mean": ContextMeanForecaster}
# where Chronos-2 has been run: plain, Step B4's whole grid; with fallback, the
# horizon 16 and 32 settings (horizon 1 costs about 7 hours per variant there)
PLAIN_SETTINGS = ["all"]
FF_SETTINGS = [f"{c}x{h}" for c in (32, 64, 128) for h in (16, 32)]


def seconds_into_runs(timestamps, keep):
    """For each kept row, the seconds since the first row of its run (kept
    rows one second apart, no gap); NaN for rows not kept.

    Worked example, keep = rows 1-5, a gap between rows 3 and 4:
        row        0    1  2  3 | 4  5  6
        keep       F    T  T  T | T  T  F
        seconds    NaN  0  1  2 | 0  1  NaN
    """
    t, keep = np.asarray(timestamps), np.asarray(keep, bool)
    continues = np.r_[False, keep[:-1] & (np.diff(t) == ONE_SECOND)]
    starts = keep & ~continues
    first = np.maximum.accumulate(np.where(starts, np.arange(len(t)), 0))
    return np.where(keep, (t - t[first]) / np.timedelta64(1, "s"), np.nan)


def run_clock(split, raw_labels, out):
    if (out / "summary.json").exists():
        print("\nclock: already done, skipped")
        return
    out.mkdir(parents=True, exist_ok=True)
    val = seconds_into_runs(split.normal_timestamps, split.is_val)
    test = seconds_into_runs(split.test_timestamps, np.ones(len(split.test), bool))
    np.save(out / "val_scores.npy", val)
    np.save(out / "test_scores.npy", test)
    val_rows, test_rows = np.flatnonzero(~np.isnan(val)), np.flatnonzero(~np.isnan(test))
    summary = {"control": "clock", "score": "seconds since the current run of rows started",
               "val_rows": int(len(val_rows)), "test_rows": int(len(test_rows)),
               "val_score_max": float(val[val_rows].max()),
               "sanity": plain.sanity(test, test_rows, split.test_is_attack, raw_labels)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    s = summary["sanity"]
    print(f"\nclock: sanity ROC-AUC {s['roc_auc']:.3f} (original labels {s['roc_auc_original_labels']:.3f}) "
          f"| longest validation run {summary['val_score_max'] / 60:.0f} min")


def control(name):
    """A trivial forecaster carrying what the run scripts record about Chronos-2."""
    forecaster = FORECASTERS[name]()
    forecaster.dtype, forecaster.batch_size, forecaster.device = "float32", None, "cpu (numpy)"
    return forecaster


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--parts", nargs="+", choices=["clock", "plain", "ff"], default=["clock", "plain", "ff"])
    parser.add_argument("--forecasters", nargs="+", choices=list(FORECASTERS), default=list(FORECASTERS))
    parser.add_argument("--plain-settings", nargs="+", default=PLAIN_SETTINGS,
                        help="as run_swat_chronos2.py --settings (default: all)")
    parser.add_argument("--ff-settings", nargs="+", default=FF_SETTINGS,
                        help="as run_swat_chronos2_ff.py --settings (default: the horizon 16 and 32 settings)")
    parser.add_argument("--variants", nargs="+", choices=list(ff.VARIANTS), default=list(ff.VARIANTS))
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sys.stdout = plain.Tee(OUT_DIR / "run_log.txt")
    print(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')}  {' '.join(sys.argv[1:]) or '(defaults)'}")
    print(f"Loading and preprocessing SWaT from {plain.SWAT_DIR} (about 2 minutes)...")
    attack_df = load_swat_attack(plain.SWAT_DIR)
    split = prepare_swat(load_swat_normal(plain.SWAT_DIR), attack_df)
    raw_labels = is_attack_mask(attack_df).to_numpy()

    start = time.perf_counter()
    if "clock" in args.parts:
        run_clock(split, raw_labels, OUT_DIR / "clock")
    for name in args.forecasters:
        forecaster = control(name)
        if "plain" in args.parts:
            for context, horizon in plain.parse_settings(args.plain_settings):
                print(f"\n[{name}]", end="")
                plain.run_setting(split, raw_labels, forecaster, "joint", context, horizon, None,
                                  out_dir=OUT_DIR / name)
        if "ff" in args.parts:
            for context, horizon in plain.parse_settings(args.ff_settings):
                print(f"\n[{name}]", end="")
                ff.run_setting(split, raw_labels, forecaster, "joint", context, horizon, args.variants, None,
                               out_dir=OUT_DIR / f"{name}_ff")
    print(f"\nAll requested controls done in {(time.perf_counter() - start) / 60:.1f} min.")


if __name__ == "__main__":
    main()
