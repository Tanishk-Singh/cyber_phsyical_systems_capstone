"""Can accumulating evidence and per-sensor thresholds turn sensitivity into detection?

On the nonlinear swap the cross-sensor detector's scores rise (paired AUC
0.56, 0.67 recentred) but it catches 0 of 30 segments: the rise is small next
to a threshold set by the noisiest second of the noisiest sensor. Two
classical remedies from process monitoring, fixed before running
(2026-12-04):

  accumulation   each sensor's error averaged over the trailing window
                 (causal: only rows before and at t), 5 or 10 minutes; none
                 = the reference. A small but sustained shift adds up while
                 noise averages out.
  thresholds     shared: one threshold on the model's own combined score (as
                 everywhere so far); per-sensor: each sensor is divided by its
                 own highest validation value and the row scores the largest
                 ratio, so a sensor alarms when it exceeds its own normal
                 range rather than the noisiest sensor's. Per-sensor maxima
                 below 1% of the median sensor's are raised to that floor
                 (columns that never move on validation would otherwise
                 divide by about zero).
  drift          A0 (as they are) and A2 (per-sensor recentring, 1 h window,
                 30 min lag), the drift ablation's headline.

Every variant is label-free: tau = the highest validation score of that
variant (zero validation alarms), alarm after w = 10 seconds above it. Every
model with saved per-sensor errors gets the same variants: cross-sensor,
windowed and plain PCA, the CNN seeds and Chronos-2 joint 128x32.

Read for each: on the swap file, REAL detections (segments caught minus those
'caught' at the same spots in the original file, where an alarm that is on
anyway also fires) and the paired AUC;
on the real attacks, attacks caught, false-alarm events per day, the share of
normal time under alarm and ROC-AUC without attack 28. A variant that
catches swap segments but floods the real file with alarms is not a win.

Writes results/baselines_compare/accumulation.csv. Run from the repo root:

    python experiments/baselines/accumulate_evidence.py
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ics_tsfm.data.split import assign_blocks
from ics_tsfm.data.swat_corrections import CORRECTED_ATTACK_RANGES
from ics_tsfm.data.swat_preprocess import BLOCK_ROWS, VAL_SHARE
from ics_tsfm.detect.recentre import COMBINE, recentre
from ics_tsfm.detect.rule import DEFAULT_PERSISTENCE, alarms, zero_alarm_threshold
from ics_tsfm.metrics.alarms import score_alarms
from ics_tsfm.metrics.threshold_free import roc_auc

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS = REPO_ROOT / "results"
ERRORS_DIR = RESULTS / "drift" / "sensor_errors"
SWAP_DIR = RESULTS / "injection" / "nonlinear_swap"
OUT_DIR = RESULTS / "baselines_compare"
MODELS = {"cross_sensor": "Cross-sensor", "cross_sensor_w1": "Cross-sensor W1 (others' past)",
          "cross_sensor_w2": "Cross-sensor W2 (+ own past after a gap)",
          "cross_sensor_w3": "Cross-sensor W3 (+ own recent past)",
          "pca_windowed_w50": "Windowed PCA (w=50)", "pca_plain": "Plain PCA",
          **{f"cnn_seed{s}": f"CNN seed {s}" for s in (0, 1, 2)}, "chronos2_joint_128x32": "Chronos-2 joint 128x32"}
WINDOWS = {"none": 1, "5 min": 300, "10 min": 600}
RECENTRE = (3600, 1800, 600)
FLOOR = 0.01
SPLIT_SEED = 0


def trailing_mean(e, window):
    """Mean of each column over rows (t - window, t], skipping NaN; NaN where
    fewer than half the window's rows are scored. window = 1 returns e."""
    if window <= 1:
        return e
    return pd.DataFrame(e).rolling(window, min_periods=window // 2).mean().to_numpy()


def scores_for(errors, combine, window, per_sensor, is_val):
    """{file: one score per row} for one variant, and its per-sensor scale."""
    smooth = {f: trailing_mean(e, window) for f, e in errors.items()}
    if not per_sensor:
        return {f: COMBINE[combine](s) for f, s in smooth.items()}
    val_max = np.nanmax(smooth["normal"][is_val], axis=0)
    scale = np.maximum(val_max, FLOOR * np.nanmedian(val_max))
    return {f: (s / scale).max(axis=1) for f, s in smooth.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--swap-dir", default=str(SWAP_DIR.relative_to(REPO_ROOT)),
                        help="the injected file's folder (labels and segments)")
    parser.add_argument("--swap-file", default="swap.npy",
                        help="each model's per-sensor errors on it, e.g. swap_lagged.npy")
    args = parser.parse_args()
    swap_dir = REPO_ROOT / args.swap_dir
    tag = "" if args.swap_file == "swap.npy" else "_" + args.swap_file.removeprefix("swap_").removesuffix(".npy")
    out_csv = OUT_DIR / f"accumulation{tag}.csv"
    print(f"swap file: {swap_dir.relative_to(REPO_ROOT)}, per-sensor errors {args.swap_file}")
    is_injected = np.load(swap_dir / "is_injected.npy")
    real_attack = np.load(swap_dir / "real_attack.npy")
    segments = json.loads((swap_dir / "segments.json").read_text())
    seg_ranges = [(d["start"], d["end"], d["segment"]) for d in segments]
    injected_rows = np.concatenate([np.arange(d["start"], d["end"]) for d in segments])
    n = len(is_injected)
    is_attack = np.zeros(n, bool)
    not_28 = np.ones(n, bool)
    for start, end, number in CORRECTED_ATTACK_RANGES:
        is_attack[start:end] = True
        if number == 28:
            not_28[start:end] = False

    variants = [(drift, w, per) for drift in ("A0", "A2") for w in WINDOWS for per in (False, True)]
    all_scores, rows = {}, []
    for slug, name in MODELS.items():
        d = ERRORS_DIR / slug
        if not (d / "summary.json").exists():
            print(f"  {name}: no per-sensor errors, skipped")
            continue
        combine = json.loads((d / "summary.json").read_text())["combine"]
        if not (d / args.swap_file).exists():
            print(f"  {name}: no {args.swap_file}, skipped")
            continue
        raw = {f: np.load(d / (args.swap_file if f == "swap" else f"{f}.npy")).astype(np.float64)
               for f in ("normal", "attack", "swap")}
        is_val = assign_blocks(len(raw["normal"]), BLOCK_ROWS, VAL_SHARE, SPLIT_SEED)
        recentred = {f: recentre(e, *RECENTRE) for f, e in raw.items()}
        for drift, w, per in variants:
            errors = raw if drift == "A0" else recentred
            all_scores[(name, drift, w, per)] = scores_for(errors, combine, WINDOWS[w], per, is_val)
            all_scores[(name, drift, w, per)]["is_val"] = is_val
        print(f"  {name}: scored", flush=True)

    # rows every variant of every model can score (the 10-minute window needs history)
    scored = np.logical_and.reduce([~np.isnan(s[f]) for s in all_scores.values() for f in ("attack", "swap")])
    ranges = [r for r in CORRECTED_ATTACK_RANGES if scored[r[0]:r[1]].any()]
    swap_scored = scored & ~real_attack
    if any(not swap_scored[s:e].all() for s, e, _ in seg_ranges):
        raise RuntimeError("a swap segment has rows some variant cannot score")
    print(f"{scored.sum():,} rows compared, {len(ranges)} real attacks, {len(segments)} swap segments")

    for (name, drift, w, per), s in all_scores.items():
        val = np.where(s["is_val"], s["normal"], np.nan)
        tau = zero_alarm_threshold(val, w=1)
        swap_ev = score_alarms(alarms(np.where(swap_scored, s["swap"], np.nan), tau, DEFAULT_PERSISTENCE),
                               is_injected, swap_scored, seg_ranges)
        # the same positions in the ORIGINAL file: an alarm that is on anyway 'catches' a segment there too
        clean_ev = score_alarms(alarms(np.where(swap_scored, s["attack"], np.nan), tau, DEFAULT_PERSISTENCE),
                                is_injected, swap_scored, seg_ranges)
        caught = {a["attack"] for a in swap_ev["per_attack"] if a["detected"]}
        caught_clean = {a["attack"] for a in clean_ev["per_attack"] if a["detected"]}
        alarm = alarms(np.where(scored, s["attack"], np.nan), tau, DEFAULT_PERSISTENCE)
        real_ev = score_alarms(alarm, is_attack, scored, ranges)
        keep28 = scored & not_28
        rows.append({"model": name, "drift": drift, "window": w, "thresholds": "per-sensor" if per else "shared",
                     "tau": tau,
                     "swap_segments_caught": len(caught), "swap_caught_without_attack": len(caught_clean),
                     "swap_real_detections": len(caught - caught_clean), "swap_segments": len(segments),
                     "swap_paired_auc": roc_auc(np.r_[s["attack"][injected_rows], s["swap"][injected_rows]],
                                                np.r_[np.zeros(len(injected_rows)), np.ones(len(injected_rows))]),
                     "real_attacks_caught": real_ev["attacks_detected"], "real_attacks": len(ranges),
                     "false_alarms_per_day": real_ev["false_alarm_events_per_day"],
                     "normal_time_alarmed": float(alarm[scored & ~is_attack].mean()),
                     "roc_auc_no28": roc_auc(s["attack"][keep28], is_attack[keep28])})

    table = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    table["swap"] = (table.swap_real_detections.astype(str) + "/30 real (" + table.swap_segments_caught.astype(str)
                     + " caught, " + table.swap_caught_without_attack.astype(str) + " without attack; paired "
                     + table.swap_paired_auc.round(3).astype(str) + ")")
    table["real"] = (table.real_attacks_caught.astype(str) + " / " + table.false_alarms_per_day.round(1).astype(str)
                     + " / " + (100 * table.normal_time_alarmed).round(1).astype(str) + "%")
    print("\nswap = real detections = caught on the swap file minus caught at the same spots without the attack;"
          " real = attacks caught / false alarms per day / normal time alarmed;"
          " thresholds label-free (zero validation alarms)")
    print(table[["model", "drift", "window", "thresholds", "swap", "real", "roc_auc_no28"]].round(3).to_string(index=False))
    print(f"\nwrote {out_csv.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
