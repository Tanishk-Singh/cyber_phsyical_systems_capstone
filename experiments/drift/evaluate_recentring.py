"""Drift ablation, step 2: does per-sensor recentring help, and whom?

The question: is drift what holds our detectors back, and for which kind of
model? Each model's per-sensor errors (score_sensor_errors.py) are scored
two ways, everything else identical:

  A0  as before: the errors combined as the model always combines them
  A2  per-sensor recentred first (src/ics_tsfm/detect/recentre.py): each
      sensor's error minus its median over the trailing window, lagged,
      one-sided, then combined the same way

Fixed BEFORE any result (2026-12-03; a preview on the nonlinear swap had
already used the headline values, which the sensitivity grid makes visible):
  headline  window 3600 rows (1 h, about one plant cycle), lag 1800 rows
            (30 min), min_periods window / 6, one-sided
  grid      window {1800, 3600, 7200} x lag {0, 1800, 3600}, reported as a
            table, never used to pick a winner
  rule      as Step B6: tau = the highest validation score of THAT variant
            (validation recentred the same way), alarm after w = 10 seconds
            above it; rows compared = those every model and every variant can
            score (lag + min_periods rows of history: attacks 1 and 2 drop
            out, as in B6's history-4096 group)

What is read, per model and variant:
  real attacks   VUS-PR (headline variants only; all attacks and without
                 attack 28, which is 66% of attack rows and the first thing a
                 trailing baseline absorbs), ROC-AUC, AUC-PR, attacks
                 detected by duration (<= 7 min, 7-20 min, > 20 min), false
                 alarm events per day, point-F1
  false alarms   share of false-alarm rows whose largest per-sensor error is
                 on a sensor that drifts within the Normal file (Step 3's
                 drift analysis, test-free): the deferred drift false-alarm
                 check, before and after recentring
  nonlinear swap paired AUC (the injected rows' scores against the same rows
                 of the original file, same variant) and segments detected
  sanity         A0's combined errors must reproduce the model's earlier
                 Attack-file scores

Writes results/drift/recentring/{headline.csv, sensitivity.csv,
per_attack.csv, false_alarm_sensors.csv, cache/}. Run from the repo root:

    python experiments/drift/evaluate_recentring.py --workers 2
"""
import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from ics_tsfm.data.split import assign_blocks
from ics_tsfm.data.swat_attacks import load_attack_types
from ics_tsfm.data.swat_corrections import CORRECTED_ATTACK_RANGES
from ics_tsfm.data.swat_preprocess import BLOCK_ROWS, VAL_SHARE
from ics_tsfm.detect.recentre import COMBINE, recentre, trailing_median
from ics_tsfm.detect.rule import DEFAULT_PERSISTENCE, alarms, zero_alarm_threshold
from ics_tsfm.metrics.alarms import score_alarms
from ics_tsfm.metrics.threshold_free import auc_pr, roc_auc, vus

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "codebase"))
from swat_cycle_analysis import SWAT_DIR  # noqa: E402

RESULTS = REPO_ROOT / "results"
ERRORS_DIR = RESULTS / "drift" / "sensor_errors"
SWAP_DIR = RESULTS / "injection" / "nonlinear_swap"
OUT_DIR = RESULTS / "drift" / "recentring"
CACHE = OUT_DIR / "cache"
HEADLINE = (3600, 1800)
WINDOWS, LAGS = (1800, 3600, 7200), (0, 1800, 3600)
SPLIT_SEED = 0
# sensors that drift WITHIN the Normal file (Step 3, codebase/swat_drift_analysis.py): known without test data
DRIFTING = {"FIT503", "PIT503", "PIT501", "FIT501", "FIT401", "AIT504", "FIT504", "FIT502", "FIT601", "FIT201",
            "AIT202", "DPIT301"}
DURATIONS = {"<=7 min": (0, 420), "7-20 min": (421, 1200), ">20 min": (1201, 10 ** 9)}
ATTACK_28 = 28


def variant_name(v):
    return "A0" if v is None else f"A2 w{v[0] // 60}m lag{v[1] // 60}m"


VARIANTS = [None] + [(w, lag) for w in WINDOWS for lag in LAGS]
HEADLINE_VARIANTS = (None, HEADLINE)


def vus_job(key, scores, labels):
    return key, vus(scores, labels)


def per_sensor(errors, v, medians):
    """The per-sensor errors of variant v (None = as they are)."""
    if v is None:
        return errors
    window, lag = v
    return recentre(errors, window, lag, max(1, window // 6), median=medians[window])


def combined_scores(summary, model_dir):
    """{variant: {file: combined score series}} for every variant."""
    combine = COMBINE[summary["combine"]]
    out = {v: {} for v in VARIANTS}
    for file in ("normal", "attack", "swap"):
        e = np.load(model_dir / f"{file}.npy").astype(np.float64)
        medians = {w: trailing_median(e, w, max(1, w // 6)) for w in WINDOWS}
        for v in VARIANTS:
            out[v][file] = combine(per_sensor(e, v, medians)).astype(np.float32)   # float32: fits the laptop's RAM
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=2, help="parallel VUS computations (about 2 GB each)")
    args = parser.parse_args()

    models = {d.name: json.loads((d / "summary.json").read_text())
              for d in sorted(ERRORS_DIR.iterdir()) if (d / "summary.json").exists()}
    print(f"{len(models)} models; variants: A0 and A2 on a {len(WINDOWS)} x {len(LAGS)} grid, "
          f"headline {variant_name(HEADLINE)}")

    scores = {}
    for slug, s in models.items():
        print(f"  recentring {s['model']}...", flush=True)
        scores[slug] = combined_scores(s, ERRORS_DIR / slug)

    n_attack = len(next(iter(scores.values()))[None]["attack"])
    n_normal = len(next(iter(scores.values()))[None]["normal"])
    is_val = assign_blocks(n_normal, BLOCK_ROWS, VAL_SHARE, SPLIT_SEED)
    is_attack = np.zeros(n_attack, bool)
    for start, end, _ in CORRECTED_ATTACK_RANGES:
        is_attack[start:end] = True
    is_injected = np.load(SWAP_DIR / "is_injected.npy")
    real_attack = np.load(SWAP_DIR / "real_attack.npy")
    segments = json.loads((SWAP_DIR / "segments.json").read_text())
    types = load_attack_types(SWAT_DIR)

    # rows every model and variant can score
    scored = np.logical_and.reduce([~np.isnan(sc[v][f]) for sc in scores.values() for v in VARIANTS
                                    for f in ("attack", "swap")])
    ranges = [r for r in CORRECTED_ATTACK_RANGES if scored[r[0]:r[1]].any()]
    dropped = [int(r[2]) for r in CORRECTED_ATTACK_RANGES if r not in ranges]
    not_28 = scored.copy()
    for start, end, number in CORRECTED_ATTACK_RANGES:
        if number == ATTACK_28:
            not_28[start:end] = False
    swap_scored = scored & ~real_attack
    seg_ranges = [(d["start"], d["end"], d["segment"]) for d in segments]
    if any(not swap_scored[s:e].all() for s, e, _ in seg_ranges):
        raise RuntimeError("a swap segment has rows some variant cannot score")
    mask_id = hashlib.sha1(np.packbits(scored)).hexdigest()[:10]
    print(f"{scored.sum():,} Attack-file rows compared, {(scored & is_attack).sum():,} attack rows, "
          f"{len(ranges)} attacks" + (f" (left out, no scored row: {dropped})" if dropped else ""))

    # sanity: A0 reproduces each model's earlier Attack-file scores
    for slug, s in models.items():
        ref_file = REPO_ROOT / s["source"] / "test_scores.npy"
        if ref_file.exists():
            ref, mine = np.load(ref_file), scores[slug][None]["attack"]
            both = ~np.isnan(ref) & ~np.isnan(mine)
            diff = np.max(np.abs(mine[both] - ref[both]) / np.maximum(np.abs(ref[both]), 1e-9))
            flag = "" if diff < 1e-4 else "  <- differs (expected only for GPU fallback runs)"
            print(f"  sanity {s['model']}: A0 vs earlier run, largest relative difference {diff:.1e}{flag}")

    # VUS for the headline variants
    jobs = {}
    for slug in models:
        for v in HEADLINE_VARIANTS:
            for part, keep in (("all", scored), ("no28", not_28)):
                key = f"{slug}_{variant_name(v).replace(' ', '')}_{part}_{mask_id}"
                if not (CACHE / f"{key}.json").exists():
                    jobs[key] = (scores[slug][v]["attack"][keep], is_attack[keep])
    if jobs:
        CACHE.mkdir(parents=True, exist_ok=True)
        print(f"\nComputing {len(jobs)} VUS series with {args.workers} workers (about 1-2 min each)...", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(vus_job, k, *a) for k, a in jobs.items()]
            for i, f in enumerate(as_completed(futures), 1):
                key, result = f.result()
                (CACHE / f"{key}.json").write_text(json.dumps(result))
                print(f"  {i}/{len(jobs)} done", flush=True)

    rows, per_attack, fa_sensors = [], [], []
    injected_rows = {n: np.concatenate([np.arange(d["start"], d["end"]) for d in segments
                                        if n is None or d["length_s"] == n]) for n in (None, 120, 600, 1800)}
    for slug, s in models.items():
        for v in VARIANTS:
            sc = scores[slug][v]
            val = np.where(is_val, sc["normal"], np.nan)
            tau = zero_alarm_threshold(val, w=1)
            alarm = alarms(np.where(scored, sc["attack"], np.nan), tau, DEFAULT_PERSISTENCE)
            ev = score_alarms(alarm, is_attack, scored, ranges)
            row = {"model": s["model"], "variant": variant_name(v), "window_min": v[0] // 60 if v else None,
                   "lag_min": v[1] // 60 if v else None, "tau": tau,
                   "ROC-AUC": roc_auc(sc["attack"][scored], is_attack[scored]),
                   "AUC-PR": auc_pr(sc["attack"][scored], is_attack[scored]),
                   "ROC-AUC no28": roc_auc(sc["attack"][not_28], is_attack[not_28]),
                   "attacks_detected": ev["attacks_detected"], "attacks_total": ev["attacks_total"],
                   "false_alarm_events_per_day": ev["false_alarm_events_per_day"], "point_f1": ev["point_f1"]}
            for bucket, (lo, hi) in DURATIONS.items():
                group = [a for a in ev["per_attack"] if lo <= a["length_s"] <= hi]
                row[f"detected {bucket}"] = f"{sum(a['detected'] for a in group)}/{len(group)}"
            if v in HEADLINE_VARIANTS:
                for part in ("all", "no28"):
                    key = f"{slug}_{variant_name(v).replace(' ', '')}_{part}_{mask_id}"
                    row[f"VUS-PR {part}"] = json.loads((CACHE / f"{key}.json").read_text())[0]
            # nonlinear swap: paired AUC and segments detected (tau of this variant)
            for n, r in injected_rows.items():
                label = "all" if n is None else f"{n // 60} min"
                row[f"swap paired AUC {label}"] = roc_auc(np.r_[sc["attack"][r], sc["swap"][r]],
                                                          np.r_[np.zeros(len(r)), np.ones(len(r))])
            swap_alarm = alarms(np.where(swap_scored, sc["swap"], np.nan), tau, DEFAULT_PERSISTENCE)
            swap_ev = score_alarms(swap_alarm, is_injected, swap_scored, seg_ranges)
            row["swap segments detected"] = f"{swap_ev['attacks_detected']}/{swap_ev['attacks_total']}"
            if v in HEADLINE_VARIANTS:
                per_attack += [{"model": s["model"], "variant": variant_name(v),
                                "type": types.loc[a["attack"], "type"] if a["attack"] in types.index else "", **a}
                               for a in ev["per_attack"]]
                row["_alarm"] = alarm
            rows.append(row)

        # false-alarm rows: which sensor is the largest contributor (headline variants only)
        e = np.load(ERRORS_DIR / slug / "attack.npy").astype(np.float64)
        medians = {HEADLINE[0]: trailing_median(e, HEADLINE[0], max(1, HEADLINE[0] // 6))}
        for v in HEADLINE_VARIANTS:
            alarm = next(r["_alarm"] for r in rows if r["model"] == s["model"] and r["variant"] == variant_name(v))
            fa = np.flatnonzero(alarm & ~is_attack & scored)
            entry = {"model": s["model"], "variant": variant_name(v), "false_alarm_rows": int(len(fa))}
            if len(fa):
                contrib = per_sensor(e, v, medians)[fa]
                top = np.array(s["columns"])[np.nanargmax(np.nan_to_num(contrib, nan=-np.inf), axis=1)]
                counts = pd.Series(top).value_counts()
                entry["share_on_drifting_sensors"] = float(np.isin(top, list(DRIFTING)).mean())
                entry["top_sensors"] = ", ".join(f"{k} {c / len(fa):.0%}" for k, c in counts.head(3).items())
            fa_sensors.append(entry)
    for r in rows:
        r.pop("_alarm", None)

    table, per_attack, fa_sensors = map(pd.DataFrame, (rows, per_attack, fa_sensors))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    headline = table[table.variant.isin([variant_name(v) for v in HEADLINE_VARIANTS])]
    headline.to_csv(OUT_DIR / "headline.csv", index=False)
    table.to_csv(OUT_DIR / "sensitivity.csv", index=False)
    per_attack.to_csv(OUT_DIR / "per_attack.csv", index=False)
    fa_sensors.to_csv(OUT_DIR / "false_alarm_sensors.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    cols = ["model", "variant", "VUS-PR all", "VUS-PR no28", "ROC-AUC", "attacks_detected", "detected <=7 min",
            "detected 7-20 min", "detected >20 min", "false_alarm_events_per_day", "swap paired AUC all",
            "swap segments detected"]
    print(f"\n=== headline: A0 vs {variant_name(HEADLINE)} (real attacks; swap = nonlinear-swap file) ===")
    print(headline[cols].round(3).to_string(index=False))
    print("\n=== false-alarm rows by largest per-sensor error (drifting = drifts within the Normal file) ===")
    print(fa_sensors.round(3).to_string(index=False))
    print("\n=== sensitivity (no VUS): ROC-AUC / attacks detected / false alarms per day / swap paired AUC ===")
    for metric in ("ROC-AUC", "attacks_detected", "false_alarm_events_per_day", "swap paired AUC all"):
        grid = table[table.variant != "A0"].pivot_table(index="model", columns=["window_min", "lag_min"],
                                                         values=metric)
        grid.insert(0, "A0", table[table.variant == "A0"].set_index("model")[metric])
        print(f"\n{metric}:")
        print(grid.round(3).to_string())
    print(f"\nwrote {OUT_DIR.relative_to(REPO_ROOT)}/")


if __name__ == "__main__":
    main()
