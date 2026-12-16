"""Gapped Chronos-2: does Chronos-2 detect better when it gets the cross-sensor detector's view?

Asked for by Afjal after the final report; design agreed with Tanishk on
2026-12-14, before any result.

The question
------------
The cross-sensor detector W2 judges each sensor from the other sensors' last
50 s and its own value from 30-60 s ago. The gap stops it from copying an
attacker's value; the other sensors (the witnesses) tell it what the sensor
should read now. Chronos-2 so far saw each sensor's own recent past and
scored like "repeat the last value". Here it gets the same two ingredients
(src/ics_tsfm/models/tsfm/gapped.py), in a 2 x 2 fixed before running:

    arm  own values seen        other 35 columns    what it isolates
    A    1-10 s old (no gap)    hidden              plain forecasting, in blocks of 10
    B    31-40 s old (gap)      hidden              the gap alone
    C    1-10 s old (no gap)    known covariates    the witnesses alone
    D    31-40 s old (gap)      known covariates    both, the W2 view: the main arm

    D_exact  own value exactly 30 s old, covariates, one forecast per judged
             row, so nothing after the judged row is seen (D sees up to 9 s
             past it). A confirmation run if D looks promising, about ten
             times D's cost; not in the default run.

Fixed: blocks of 10, zero-shot Chronos-2 in float32, the 17 continuous
sensors judged. The 19 on/off columns are covariates only: when a pump
switches is a controller decision, not something to forecast.

Context: 1024 s, run in the order D, B, A, C so the main comparison comes
first. Planned at 128 s; changed on 2026-12-14, before any attack-file
result, on benign evidence only. Chronos-2 learns how the columns relate
from the context itself, and at 128 s it barely used them (validation rows:
mean |error| B 0.127, D 0.125), while on a toy tank (level = running sum of
inflow - outflow) the flows helped behind the gap at 1024 s and not at 128 s.
At 1024 s every attack and swap segment is still judged. Arm A at 128 s is
kept as the cross-machine check against the laptop's run.

Scores (written by --export): each sensor's |error| divided by its normal
spread at that position in the block (validation rows of the Normal file),
the row scored by its largest one, as for W2; and Lowe et al.'s mean |error|
over the sensors as a second view.

What gets scored
----------------
  normal       the whole Normal file. Validation rows give the spreads and the
               threshold; training rows are where the drift variants' trailing
               baselines come from, as for every model in confirm_w2.py.
  attack       the Attack file.
  swap, swap_lagged, swap_mlp
               the three nonlinear-swap files (results/injection/). Only tasks
               whose inputs touch an injected row are forecast again; every
               other forecast is the Attack file's (the same inputs), so the
               paired comparison carries no GPU rounding noise.

What it writes (results/ is git-ignored)
----------------------------------------
  results/tsfm/chronos2_gapped/<arm>_I<context>_float32/
      <file>_errors.npy     (rows of the file, 17) actual - forecast; NaN = not judged
      <file>_position.npy   (rows of the file,) position in the block, 0-9: the
                            own value is min_age + position s old; -1 = not judged
      <file>_info.json      origins, rows judged, forecasts, minutes
      cache_<file>/         forecast chunks; an interrupted run resumes from them
      spread.npy            (block, 17) normal spread per position and sensor
      summary.json          settings, rows, time, sanity numbers
  results/tsfm/chronos2_gapped/run_log.txt
A file whose errors exist is skipped, so rerunning the same command only does
the unfinished work. --forecaster last_value writes the same layout to
results/tsfm/controls_gapped/ (CPU, minutes): "the value min_age s ago", the
no-skill reference. It ignores covariates, so run it for A and B only.
--forecaster chronos2_ft scores with Chronos-2 fine-tuned on the normal week
(finetune_swat_chronos2_gapped.py; one model per arm, the one its
results/tsfm/chronos2_finetuned/<arm>_I<context>/selected.json names) and
writes the same layout to results/tsfm/chronos2_gapped_ft/.

--pack (on the lab PC) zips the finished results without the forecast caches
into chronos2_gapped_lab.zip at the repo root, to bring back to the laptop.

--export (no GPU, on the laptop once the lab folders are copied back) writes
for each finished arm the per-sensor errors the evaluation scripts read:
  results/drift/sensor_errors/chronos2_gapped_<arm>_I<context>/      |error| / spread, combined by max
  results/drift/sensor_errors/chronos2_gapped_<arm>_I<context>_mae/  |error|, combined by mean (Lowe)

Sessions and smoke test
-----------------------
--max-hours / --stop-at stop cleanly between chunks (a chunk is a few
minutes); the same command continues later. --smoke times every arm on a few
dozen origins around attack 28's onset and on validation rows, estimates
each arm's full run, sweeps the batch size, and checks the covariate input
against the pipeline's own dict input on real SWaT tasks. Writes
results/tsfm_smoke/gapped_smoke_report.json.

Run from the repo root:

    python experiments/tsfm/run_swat_chronos2_gapped.py --smoke
    python experiments/tsfm/run_swat_chronos2_gapped.py                  # context 1024: arms D B A C, every file
    python experiments/tsfm/run_swat_chronos2_gapped.py --max-hours 12   # a 12-hour session
    python experiments/tsfm/run_swat_chronos2_gapped.py --context 128 --arms A   # the cross-machine check
    python experiments/tsfm/run_swat_chronos2_gapped.py --forecaster last_value --arms A B
    python experiments/tsfm/run_swat_chronos2_gapped.py --pack       # lab: zip the results to bring back
    python experiments/tsfm/run_swat_chronos2_gapped.py --export     # laptop: files for the evaluation scripts
    python experiments/tsfm/run_swat_chronos2_gapped.py --forecaster chronos2_ft --context 128 --arms D C B A
    python experiments/tsfm/run_swat_chronos2_gapped.py --forecaster chronos2_ft --pack   # results + fine-tuning logs
    python experiments/tsfm/run_swat_chronos2_gapped.py --forecaster chronos2_ft --context 128 --arms D C B A --export
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from ics_tsfm.data.split import assign_blocks
from ics_tsfm.data.swat import is_attack_mask, load_swat_attack, load_swat_normal
from ics_tsfm.data.swat_preprocess import BLOCK_ROWS, VAL_SHARE, is_actuator, prepare_swat
from ics_tsfm.models.tsfm import (GappedForecastDetector, LastValueTargetForecaster, TimeLimitReached,
                                  position_spread, standardise)
from ics_tsfm.models.tsfm.forecast import replace_file

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_swat_chronos2 import SWAT_DIR, Tee, device_of, stop_time  # noqa: E402

RESULTS = REPO_ROOT / "results"
OUT_DIRS = {"chronos2": RESULTS / "tsfm" / "chronos2_gapped", "last_value": RESULTS / "tsfm" / "controls_gapped",
            "chronos2_ft": RESULTS / "tsfm" / "chronos2_gapped_ft"}
EXPORT_PREFIX = {"chronos2": "chronos2_gapped", "last_value": "last_value_gapped", "chronos2_ft": "chronos2_gapped_ft"}
LABELS = {"chronos2": "Chronos-2", "last_value": "Last value", "chronos2_ft": "Chronos-2 fine-tuned"}
FINETUNED_DIR = RESULTS / "tsfm" / "chronos2_finetuned"   # finetune_swat_chronos2_gapped.py
ERRORS_DIR = RESULTS / "drift" / "sensor_errors"
SMOKE_DIR = RESULTS / "tsfm_smoke"
SWAPS = {"swap": RESULTS / "injection" / "nonlinear_swap",
         "swap_lagged": RESULTS / "injection" / "nonlinear_swap_lagged",
         "swap_mlp": RESULTS / "injection" / "nonlinear_swap_mlp"}
FILES = ("normal", "attack", *SWAPS)
ARMS = {"A": {"min_age": 1, "block": 10, "covariates": False, "label": "own values 1-10 s old, no covariates"},
        "B": {"min_age": 31, "block": 10, "covariates": False, "label": "own values 31-40 s old, no covariates"},
        "C": {"min_age": 1, "block": 10, "covariates": True, "label": "own values 1-10 s old, other columns as covariates"},
        "D": {"min_age": 31, "block": 10, "covariates": True,
              "label": "own values 31-40 s old, other columns as covariates"},
        "D_exact": {"min_age": 30, "block": 1, "covariates": True,
                    "label": "own value exactly 30 s old, other columns as covariates, nothing after the judged row"}}
DEFAULT_ARMS = ("D", "B", "A", "C")   # the main arm first; then the gap alone, plain, the witnesses alone
SPLIT_SEED = 0          # the validation blocks every evaluation script uses
MAX_SWAP_DIFF = 1e-9    # a swap file may differ from this machine's Attack file only in its injected rows


def rel(path):
    return Path(path).relative_to(REPO_ROOT).as_posix()


def arm_name(arm, context, dtype):
    return f"{arm}_I{context}_{dtype}"


def sensor_targets(columns):
    """The 17 continuous sensors, in file order (the W2 detector's targets)."""
    return [i for i, c in enumerate(columns) if not is_actuator(c)]


def code_version():
    """The git commit the run used, marked if the working tree had changes."""
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
        return head + (" + uncommitted changes" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def save_npy(path, array):
    """np.save, written to a temporary file first: a killed run never leaves half a file."""
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, array)
    replace_file(tmp, path)


def finetuned_checkpoint(arm, context):
    """The checkpoint finetune_swat_chronos2_gapped.py selected for this arm and context."""
    selected = FINETUNED_DIR / f"{arm}_I{context}" / "selected.json"
    if not selected.exists():
        raise SystemExit(f"{rel(selected)} is missing: fine-tune first with\n    python experiments/tsfm/"
                         f"finetune_swat_chronos2_gapped.py --arms {arm} --context {context}")
    return selected.parent / json.loads(selected.read_text())["checkpoint"]


def make_forecaster(args, arm=None):
    """The forecaster for a run; a fine-tuned one belongs to one arm (its tasks)."""
    if args.forecaster == "last_value":
        forecaster = LastValueTargetForecaster()
        forecaster.dtype, forecaster.batch_size, forecaster.device = "float32", None, "cpu (numpy)"
        return forecaster
    from ics_tsfm.models.tsfm.chronos2 import Chronos2Forecaster
    if args.forecaster == "chronos2_ft":
        return Chronos2Forecaster(batch_size=args.batch_series, dtype=args.dtype,
                                  model_id=finetuned_checkpoint(arm, args.context), revision=None)
    return Chronos2Forecaster(batch_size=args.batch_series, dtype=args.dtype)


def detector(forecaster, columns, arm, args, deadline=None, verbose=True):
    spec = ARMS[arm]
    return GappedForecastDetector(forecaster, sensor_targets(columns), args.context, spec["min_age"], spec["block"],
                                  spec["covariates"], batch_origins=args.batch_origins,
                                  chunk_origins=args.chunk_origins, deadline=deadline, verbose=verbose)


# ------------------------------------------------------------------ swap files
def swap_input(split, name):
    """The swap file as this machine's Attack file with the injected rows put
    in. The injection changes only those rows; the check below makes sure the
    saved file agrees with this machine's preprocessing everywhere else."""
    folder = SWAPS[name]
    path = folder / "test_x.npy"
    if not path.exists():
        raise SystemExit(f"{rel(path)} is missing: copy the folder {rel(folder)} from the laptop "
                         "(or leave this file out with --files)")
    swap = np.load(path, mmap_mode="r")
    if swap.shape != split.test.shape:
        raise SystemExit(f"{rel(path)} has shape {swap.shape}, the Attack file {split.test.shape}: rebuild it")
    injected = np.load(folder / "is_injected.npy")
    outside = 0.0
    for start in range(0, len(swap), 50_000):
        part = slice(start, start + 50_000)
        keep = ~injected[part]
        outside = max(outside, float(np.abs(np.asarray(swap[part])[keep] - split.test[part][keep]).max(initial=0.0)))
    if outside > MAX_SWAP_DIFF:
        raise SystemExit(f"{rel(path)} differs from this machine's Attack file outside its injected rows "
                         f"(by up to {outside:.3g}): the preprocessing differs; do not mix the two")
    x = split.test.copy()
    x[injected] = swap[injected]
    return x, injected, outside


def touching(origins, flagged, context, horizon):
    """True for each origin whose rows [o - context, o + horizon) include a flagged row."""
    counts = np.r_[0, np.cumsum(flagged)]
    return counts[origins + horizon] - counts[origins - context] > 0


# --------------------------------------------------------------------- full runs
def run_arm(split, raw_labels, forecaster, arm, args, deadline):
    name = arm_name(arm, args.context, args.dtype)
    out = OUT_DIRS[args.forecaster] / name
    todo = [f for f in args.files if not (out / f"{f}_errors.npy").exists()]
    if not todo and (out / "summary.json").exists():
        print(f"\n{name}: already done, skipped")
        return
    out.mkdir(parents=True, exist_ok=True)
    det = detector(forecaster, split.columns, arm, args, deadline)
    n_t = len(det.targets)
    print(f"\n{name}: {ARMS[arm]['label']} (horizon {det.horizon}, block {det.block})")
    for f in todo:
        if deadline is not None and time.time() >= deadline:
            raise TimeLimitReached(f"time limit reached before {name}, {f}")
        start = time.perf_counter()
        ts = split.normal_timestamps if f == "normal" else split.test_timestamps
        origins = det.origins(ts)
        info = {"origins": int(len(origins))}
        if f in ("normal", "attack"):
            x = split.normal if f == "normal" else split.test
            print(f"  {f}: {len(origins):,} origins, {len(origins) * n_t:,} forecasts")
            forecasts = det.predict(x, origins, cache_dir=out / f"cache_{f}")
            info["forecasts"] = int(len(origins) * n_t)
        else:
            x, injected, outside = swap_input(split, f)
            ref = det.predict(split.test, origins, cache_dir=out / "cache_attack")   # saved chunks: just loaded
            changed = det.changed_tasks(split.test, x, origins)
            if not touching(origins, injected, det.context, det.horizon)[changed.any(axis=1)].all():
                raise RuntimeError(f"{f}: a changed task does not touch an injected row")
            print(f"  {f}: {int(changed.any(axis=1).sum()):,} of {len(origins):,} origins touch an injected row; "
                  f"{int(changed.sum()):,} forecasts redone, the rest are the Attack file's")
            forecasts = det.predict_changed(split.test, x, origins, ref, cache_dir=out / f"cache_{f}")
            info.update(forecasts=int(changed.sum()), injected_rows=int(injected.sum()),
                        max_diff_outside_injected_rows=outside)
        rows, position, err = det.errors(x, origins, forecasts)
        full = np.full((len(x), n_t), np.nan, np.float32)
        full[rows] = err
        pos = np.full(len(x), -1, np.int8)
        pos[rows] = position
        info.update(rows_judged=int(len(rows)), minutes_this_run=(time.perf_counter() - start) / 60)
        save_npy(out / f"{f}_position.npy", pos)
        (out / f"{f}_info.json").write_text(json.dumps(info, indent=2))
        save_npy(out / f"{f}_errors.npy", full)   # written last: its presence marks the file done
        print(f"  {f}: done ({info['minutes_this_run']:.1f} min)", flush=True)
    write_summary(out, name, arm, det, split, raw_labels, forecaster)


def write_summary(out, name, arm, det, split, raw_labels, forecaster):
    files = [f for f in FILES if (out / f"{f}_errors.npy").exists()]
    summary = {"setting": name, "arm": arm, "description": ARMS[arm]["label"], **det.config(),
               "columns": [split.columns[t] for t in det.targets], "batch_series": forecaster.batch_size,
               "device": device_of(forecaster), "code_version": code_version(),
               "files": {f: json.loads((out / f"{f}_info.json").read_text()) for f in files}}
    if "normal" in files:
        e, pos = np.load(out / "normal_errors.npy"), np.load(out / "normal_position.npy")
        val = split.is_val & (pos >= 0)
        summary["validation_median_abs_error_by_position"] = [
            float(np.median(np.abs(e[val & (pos == p)]))) for p in range(det.block)]
        try:
            spread = position_spread(e, pos, split.is_val, det.block)
        except ValueError as err:   # recorded, not raised: the forecasts are saved; --export refuses until fixed
            summary["spread_error"] = str(err)
            spread = None
        if spread is not None:
            np.save(out / "spread.npy", spread)
            score = {f: standardise(np.load(out / f"{f}_errors.npy"), np.load(out / f"{f}_position.npy"),
                                    spread).max(axis=1) for f in files}
            v = score["normal"][val]
            summary.update(val_score_p99_9=float(np.percentile(v, 99.9)), val_score_max=float(v.max()))
            if "attack" in files:
                judged = np.isfinite(score["attack"])
                s, y, y_raw = score["attack"][judged], split.test_is_attack[judged], raw_labels[judged]
                summary["sanity"] = {"roc_auc": float(roc_auc_score(y, s)),
                                     "roc_auc_original_labels": float(roc_auc_score(y_raw, s)),
                                     "mean_score_attack_rows": float(s[y].mean()),
                                     "mean_score_normal_rows": float(s[~y].mean()),
                                     "test_rows_above_val_max": float((s > v.max()).mean())}
                for f in files:
                    if f in SWAPS:
                        r = np.flatnonzero(np.load(SWAPS[f] / "is_injected.npy") & judged)
                        summary["sanity"][f"{f}_paired_auc"] = float(roc_auc_score(
                            np.r_[np.zeros(len(r)), np.ones(len(r))], np.r_[score["attack"][r], score[f][r]]))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    s = summary.get("sanity")
    if s:
        swaps = ", ".join(f"{k.removesuffix('_paired_auc')} {v:.3f}" for k, v in s.items() if k.endswith("paired_auc"))
        print(f"  sanity: ROC-AUC {s['roc_auc']:.3f} (original labels {s['roc_auc_original_labels']:.3f}); "
              f"mean score attack {s['mean_score_attack_rows']:.2f} vs normal {s['mean_score_normal_rows']:.2f}"
              + (f"; swap paired AUC {swaps}" if swaps else ""))


# ------------------------------------------------------------------------ export
def export_arm(run, errors_dir, slug, label):
    """Per-sensor error files for the evaluation scripts, from one finished
    arm: standardised |error| (combined by max) and |error| (by mean)."""
    if not (run / "summary.json").exists():
        print(f"  {rel(run)}: not finished, skipped")
        return
    summary = json.loads((run / "summary.json").read_text())
    files = [f for f in FILES if (run / f"{f}_errors.npy").exists()]
    if not {"normal", "attack"} <= set(files):
        raise SystemExit(f"{rel(run)} lacks the Normal or Attack file's errors")
    e, pos = np.load(run / "normal_errors.npy"), np.load(run / "normal_position.npy")
    recomputed = position_spread(e, pos, assign_blocks(len(e), BLOCK_ROWS, VAL_SHARE, SPLIT_SEED), summary["block"])
    spread = np.load(run / "spread.npy")   # the run's own; another machine may round its last digit differently
    if not np.allclose(recomputed, spread, rtol=1e-9, atol=0):
        raise SystemExit(f"{rel(run)}: the spreads do not reproduce the run's own")
    info = {k: summary[k] for k in ("arm", "description", "context", "min_age", "block", "covariates")}
    for suffix, combine, what in (("", "max", "|error| / its validation spread at that position in the block"),
                                  ("_mae", "mean", "|error|")):
        out = errors_dir / f"{slug}{suffix}"
        out.mkdir(parents=True, exist_ok=True)
        for f in files:
            e, pos = np.load(run / f"{f}_errors.npy"), np.load(run / f"{f}_position.npy")
            values = standardise(e, pos, spread) if combine == "max" else np.abs(e).astype(np.float32)
            np.save(out / f"{f}.npy", values)
        (out / "summary.json").write_text(json.dumps({
            "model": f"{label}{' (mean |error|)' if combine == 'mean' else ''}", "combine": combine,
            "columns": summary["columns"], "source": rel(run), "values": what, **info}, indent=2))
        print(f"  wrote {rel(out)}/ ({', '.join(files)})")


def pack(args):
    """Zip what the laptop needs from a lab run: every arm's errors,
    positions, spreads, info and summaries, and the run log. The forecast
    caches stay behind (they only serve to resume a run)."""
    import zipfile
    root = OUT_DIRS[args.forecaster]
    path = REPO_ROOT / f"{EXPORT_PREFIX[args.forecaster]}_lab.zip"
    files = sorted(p for p in root.rglob("*") if p.is_file() and not any(part.startswith("cache_") for part in
                                                                          p.relative_to(root).parts))
    if args.forecaster == "chronos2_ft":   # the fine-tuning logs too; the checkpoints stay on the lab
        files += sorted(p for p in FINETUNED_DIR.rglob("*") if p.suffix in (".json", ".txt")
                        and "finetuned-ckpt" not in p.parts)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, rel(p))
    with zipfile.ZipFile(path) as z:
        bad = z.testzip()
    if bad:
        raise SystemExit(f"{path.name}: {bad} failed its check")
    arms = sorted({p.relative_to(root).parts[0] for p in files if len(p.relative_to(root).parts) > 1})
    print(f"wrote {path.name}: {len(files)} files, {path.stat().st_size / 2**20:.0f} MB (arms: {', '.join(arms)})")


def export(args):
    root = OUT_DIRS[args.forecaster]
    for arm in args.arms:
        run = root / arm_name(arm, args.context, args.dtype)
        export_arm(run, ERRORS_DIR, f"{EXPORT_PREFIX[args.forecaster]}_{arm}_I{args.context}",
                   f"{LABELS[args.forecaster]} gapped {arm} ({ARMS[arm]['label']})")


# ------------------------------------------------------------------------- smoke
def timed(fn):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    out = fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return out, time.perf_counter() - start


def smoke_origins(det, split, n):
    """n origins judging just before the onset of the longest attack and n
    judging from it on (Attack file); 2n whose first judged row is a
    validation row (Normal file)."""
    y = split.test_is_attack.astype(int)
    starts, ends = np.flatnonzero(np.diff(y) == 1) + 1, np.flatnonzero(np.diff(y) == -1) + 1
    onset = starts[np.argmax(ends - starts)]
    test = det.origins(split.test_timestamps)
    k = np.searchsorted(test + det.min_age - 1, onset)   # first origin whose block starts at or after the onset
    normal = det.origins(split.normal_timestamps)
    val = normal[split.is_val[normal + det.min_age - 1]]
    return test[max(k - n, 0):k + n], val[:2 * n], onset


def run_smoke(split, args):
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    forecaster = make_forecaster(args)
    n = args.smoke_origins
    report = {"device": device_of(forecaster), "batch_series": forecaster.batch_size, "dtype": args.dtype,
              "forecaster": args.forecaster, "code_version": code_version(), "arms": [], "batch_sweep": [],
              "covariate_input_check": None}
    injected = {f: np.load(SWAPS[f] / "is_injected.npy") for f in args.files if f in SWAPS
                and (SWAPS[f] / "is_injected.npy").exists()}

    print(f"\n1. Every arm: {2 * n} Attack-file origins around the onset of the longest attack "
          f"and {2 * n} validation origins")
    val_error = {}
    for arm in args.arms:
        det = detector(forecaster, split.columns, arm, args, verbose=False)
        test_o, val_o, onset = smoke_origins(det, split, n)
        det.predict(split.test, test_o[:2])   # warm-up
        f_test, t_test = timed(lambda: det.predict(split.test, test_o))
        f_val, t_val = timed(lambda: det.predict(split.normal, val_o))
        per_origin = (t_test + t_val) / (len(test_o) + len(val_o))
        full = {"normal": len(det.origins(split.normal_timestamps)), "attack": len(det.origins(split.test_timestamps))}
        all_test = det.origins(split.test_timestamps)
        for f, flagged in injected.items():   # an upper bound: origins whose rows touch an injected row
            full[f] = int(touching(all_test, flagged, det.context, det.horizon).sum())
        rows, _, e_test = det.errors(split.test, test_o, f_test)
        _, vpos, e_val = det.errors(split.normal, val_o, f_val)
        val_error[arm] = float(np.abs(e_val).mean())
        row = {"arm": arm, "setting": arm_name(arm, args.context, args.dtype), "horizon": det.horizon,
               "ms_per_origin": 1000 * per_origin, "ms_per_forecast": 1000 * per_origin / len(det.targets),
               "origins_full_run": full, "hours_full_run": sum(full.values()) * per_origin / 3600,
               "val_mean_abs_error": val_error[arm],
               "val_mean_abs_error_first_position": float(np.abs(e_val[vpos == 0]).mean()),
               "val_mean_abs_error_last_position": float(np.abs(e_val[vpos == det.block - 1]).mean()),
               "mean_abs_error_before_onset": float(np.abs(e_test[rows < onset]).mean()),
               "mean_abs_error_from_onset": float(np.abs(e_test[rows >= onset]).mean()),
               "finite": bool(np.isfinite(f_test).all() and np.isfinite(f_val).all())}
        report["arms"].append(row)
        print(f"  {row['setting']:18s} {row['ms_per_origin']:8.1f} ms per origin ({len(det.targets)} forecasts) -> "
              f"full run {row['hours_full_run']:5.2f} h | validation |error| {row['val_mean_abs_error']:.3f} "
              f"(first position {row['val_mean_abs_error_first_position']:.3f}, last "
              f"{row['val_mean_abs_error_last_position']:.3f}) | attack 28 onset: before "
              f"{row['mean_abs_error_before_onset']:.3f}, from {row['mean_abs_error_from_onset']:.3f}")
    for plain, with_cov in (("A", "C"), ("B", "D")):
        if plain in val_error and with_cov in val_error:
            print(f"  covariates: validation |error| {plain} {val_error[plain]:.3f} -> {with_cov} {val_error[with_cov]:.3f}")

    if args.forecaster != "chronos2":
        _save_smoke(report)
        return
    arm = "D" if "D" in args.arms else args.arms[-1]
    det = detector(forecaster, split.columns, arm, args, verbose=False)
    test_o, _, _ = smoke_origins(det, split, n)
    print(f"\n2. Batch-size sweep (series per forward pass), arm {arm}, {len(test_o)} origins")
    for batch in (144, 288, 576, 1152):
        forecaster.batch_size = batch
        try:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            det.predict(split.test, test_o[:2])
            _, sec = timed(lambda: det.predict(split.test, test_o))
            peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
            series = len(test_o) * len(det.targets) * (len(split.columns) if det.covariates else 1)
            row = {"arm": arm, "batch_series": batch, "series_per_s": series / sec, "peak_gb": peak}
            print(f"  batch {batch:5d}: {row['series_per_s']:9.0f} series/s, peak GPU memory {peak:.1f} GB")
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            row = {"arm": arm, "batch_series": batch, "series_per_s": None}
            print(f"  batch {batch:5d}: out of GPU memory")
        report["batch_sweep"].append(row)
    forecaster.batch_size = args.batch_series

    print("\n3. Covariate input check: our pre-processed tasks vs the pipeline's own dict input, "
          "real SWaT tasks")
    det = detector(forecaster, split.columns, "D", args, verbose=False)
    test_o, _, _ = smoke_origins(det, split, 1)
    target, past, future = det.task_inputs(split.test, test_o)
    ours = forecaster.predict_target(target, det.horizon, past, future)
    names = [f"c{i:02d}" for i in range(past.shape[1])]   # sorted() keeps this order, as ours does
    dicts = [{"target": target[i], "past_covariates": dict(zip(names, past[i])),
              "future_covariates": dict(zip(names, future[i]))} for i in range(len(target))]
    official = forecaster.pipeline.predict(dicts, prediction_length=det.horizon, batch_size=forecaster.batch_size,
                                           context_length=det.context)
    official = np.stack([f[0, forecaster._median].float().numpy() for f in official])
    diff = float(np.abs(ours - official).max())
    report["covariate_input_check"] = {"tasks": len(target), "max_abs_diff": diff}
    print(f"  {len(target)} tasks with {past.shape[1]} covariates: largest difference {diff:.2e}"
          f" ({'same forecasts' if diff <= 1e-5 else 'DIFFERENT: do not run'})")
    _save_smoke(report)


def _save_smoke(report):
    path = SMOKE_DIR / "gapped_smoke_report.json"
    path.write_text(json.dumps(report, indent=2))
    print(f"\nSmoke report saved to {rel(path)}")


# -------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(DEFAULT_ARMS))
    parser.add_argument("--files", nargs="+", choices=FILES, default=list(FILES))
    parser.add_argument("--context", type=int, default=1024, help="seconds of history (see the docstring)")
    parser.add_argument("--forecaster", choices=list(OUT_DIRS), default="chronos2")
    parser.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    parser.add_argument("--batch-series", type=int, default=288,
                        help="series per forward pass (a task with covariates is 36 series)")
    parser.add_argument("--batch-origins", type=int, default=128, help="origins per call of the forecaster")
    parser.add_argument("--chunk-origins", type=int, default=2048, help="origins per saved chunk")
    parser.add_argument("--max-hours", type=float, default=None,
                        help="stop cleanly after this many hours (rerun the same command to continue)")
    parser.add_argument("--stop-at", default=None, help="stop cleanly at this clock time, HH:MM")
    parser.add_argument("--smoke", action="store_true", help="quick timing and sanity run, see above")
    parser.add_argument("--smoke-origins", type=int, default=24,
                        help="origins on EACH side of the attack onset per arm in --smoke")
    parser.add_argument("--export", action="store_true",
                        help="write the finished arms' per-sensor errors for the evaluation scripts (no GPU)")
    parser.add_argument("--pack", action="store_true",
                        help="zip the finished results (without the forecast caches) to bring back from the lab")
    args = parser.parse_args()
    args.files = [f for f in FILES if f in args.files]   # Attack before the swap files, which reuse its forecasts

    if args.export:
        export(args)
        return
    if args.pack:
        pack(args)
        return
    missing = [rel(SWAPS[f] / name) for f in args.files if f in SWAPS
               for name in ("test_x.npy", "is_injected.npy") if not (SWAPS[f] / name).exists()]
    if missing:
        raise SystemExit("missing swap files (copy them from the laptop, or leave those files out with --files):\n  "
                         + "\n  ".join(missing))
    log_dir = SMOKE_DIR if args.smoke else OUT_DIRS[args.forecaster]
    log_dir.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(log_dir / ("gapped_smoke_log.txt" if args.smoke else "run_log.txt"))
    print(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')}  {' '.join(sys.argv[1:]) or '(defaults)'}")

    print(f"Loading and preprocessing SWaT from {SWAT_DIR} (about 2 minutes)...")
    attack_df = load_swat_attack(SWAT_DIR)
    split = prepare_swat(load_swat_normal(SWAT_DIR), attack_df)
    raw_labels = is_attack_mask(attack_df).to_numpy()
    del attack_df
    if not np.array_equal(split.is_val, assign_blocks(len(split.normal), BLOCK_ROWS, VAL_SHARE, SPLIT_SEED)):
        raise SystemExit("the validation blocks differ from the evaluation scripts' (seed 0)")
    print(f"  {split.normal.shape[0]:,} Normal rows ({split.is_val.sum():,} validation), "
          f"{split.test.shape[0]:,} Attack rows, {len(sensor_targets(split.columns))} sensors judged")

    if args.smoke:
        if args.forecaster == "chronos2_ft":
            raise SystemExit("--smoke times the zero-shot model; finetune_swat_chronos2_gapped.py --smoke covers fine-tuning")
        run_smoke(split, args)
        return
    deadline = stop_time(args.max_hours, args.stop_at)
    if deadline is not None:
        print(f"Will stop cleanly by about {time.strftime('%Y-%m-%d %H:%M', time.localtime(deadline))} "
              "(the chunk in progress finishes first: at most a few minutes)")
    forecaster = None if args.forecaster == "chronos2_ft" else make_forecaster(args)
    try:
        for arm in args.arms:
            run_arm(split, raw_labels, forecaster or make_forecaster(args, arm), arm, args, deadline)
    except TimeLimitReached as stop:
        print(f"\nSTOPPED: {stop}. Everything finished so far is saved.\n"
              f"To continue later, run exactly the same command again:\n"
              f"    python experiments/tsfm/run_swat_chronos2_gapped.py {' '.join(sys.argv[1:])}")
        return
    print("\nAll requested arms done. Run the same script with --pack and bring the zip back to the laptop.")


if __name__ == "__main__":
    main()
