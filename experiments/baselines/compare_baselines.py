"""Does the cross-sensor detector beat the strongest simple baselines?

One table, real SWaT attacks, every model under the Step B6 rule, on the rows
every model can score (history 200, as B6's main group):

  Plain PCA, Windowed PCA (w=50)       Phase A
  CNN seeds 0-2                        Phase A (Fung et al.'s CNN)
  AE-Fung, AE-TSBAD seeds 0-2          run_swat_ae_mcd.py
  MCD                                  run_swat_ae_mcd.py
  Cross-sensor                         experiments/injection/score_nonlinear_swap.py

Read per model:
  ranking     VUS-PR (headline), ROC-AUC, AUC-PR, each with all attacks and
              without attack 28 (66% of attack rows; whoever catches it looks
              good on every row-based metric)
  B6 rule     tau = highest validation score, alarm after w = 10 seconds:
              attacks detected, false-alarm events per day, point-F1
  budgets     attacks caught at most 0 / 0.5 / 1 / 2 / 5 / 10 false-alarm
              events per day, best threshold per budget (151 thresholds from
              the model's scores on normal test rows). Uses test labels: an
              evaluation curve showing each model's potential, like VUS-PR,
              never a way to set tau
  swap        paired AUC on the nonlinear-swap segments, when the model was
              scored on the swap file

Writes results/baselines_compare/{overall.csv, budgets.csv, cache/}. Run
from the repo root:

    python experiments/baselines/compare_baselines.py --workers 2
"""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from ics_tsfm.data.swat_corrections import CORRECTED_ATTACK_RANGES
from ics_tsfm.detect.rule import DEFAULT_PERSISTENCE, alarms, zero_alarm_threshold
from ics_tsfm.metrics.alarms import score_alarms
from ics_tsfm.metrics.threshold_free import auc_pr, roc_auc, vus

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS = REPO_ROOT / "results"
SWAP_DIR = RESULTS / "injection" / "nonlinear_swap"
OUT_DIR = RESULTS / "baselines_compare"
CACHE = OUT_DIR / "cache"
MODELS = {"Plain PCA": "pca/plain", "Windowed PCA (w=50)": "pca/windowed_w50",
          **{f"CNN seed {s}": f"cnn/seed{s}" for s in (0, 1, 2)},
          **{f"AE-Fung seed {s}": f"ae/fung_seed{s}" for s in (0, 1, 2)},
          **{f"AE-TSBAD seed {s}": f"ae/tsbad_seed{s}" for s in (0, 1, 2)},
          "MCD": "mcd", "Cross-sensor": "cross_sensor"}
BUDGETS = (0, 0.5, 1, 2, 5, 10)
ATTACK_28 = 28


def vus_job(key, scores, labels):
    return key, vus(scores, labels)


def budget_curve(scores, is_attack, scored, ranges):
    """Most attacks caught at each false-alarm budget, over 151 thresholds."""
    normal = scores[scored & ~is_attack]
    taus = np.unique(np.quantile(normal, np.r_[np.linspace(0.95, 0.999, 50), np.linspace(0.999, 1.0, 101)]))
    curve = []
    for tau in taus:
        ev = score_alarms(alarms(np.where(scored, scores, np.nan), tau, DEFAULT_PERSISTENCE), is_attack, scored, ranges)
        curve.append((ev["false_alarm_events_per_day"], ev["attacks_detected"]))
    curve = np.array(curve)
    return {b: int(curve[curve[:, 0] <= b, 1].max()) if (curve[:, 0] <= b).any() else 0 for b in BUDGETS}


def swap_paired_auc(folder):
    """Paired AUC on all swap segments, or NaN if the model has no swap scores."""
    d = SWAP_DIR / "scores" / folder.replace("/", "_")      # e.g. pca/plain -> pca_plain
    if not (d / "test_scores.npy").exists():
        return np.nan
    segs = json.loads((SWAP_DIR / "segments.json").read_text())
    rows = np.concatenate([np.arange(s["start"], s["end"]) for s in segs])
    new, old = np.load(d / "test_scores.npy"), np.load(RESULTS / folder / "test_scores.npy")
    return roc_auc(np.r_[old[rows], new[rows]], np.r_[np.zeros(len(rows)), np.ones(len(rows))])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=2, help="parallel VUS computations (about 2 GB each)")
    args = parser.parse_args()

    found = {m: f for m, f in MODELS.items() if (RESULTS / f / "test_scores.npy").exists()}
    missing = [m for m in MODELS if m not in found]
    if missing:
        print(f"not found (run their scripts first): {missing}")
    scores = {m: (np.load(RESULTS / f / "val_scores.npy"), np.load(RESULTS / f / "test_scores.npy"))
              for m, f in found.items()}
    n = len(next(iter(scores.values()))[1])
    is_attack, not_28 = np.zeros(n, bool), np.ones(n, bool)
    for start, end, number in CORRECTED_ATTACK_RANGES:
        is_attack[start:end] = True
        if number == ATTACK_28:
            not_28[start:end] = False
    scored = np.logical_and.reduce([~np.isnan(t) for _, t in scores.values()])
    not_28 &= scored
    ranges = [r for r in CORRECTED_ATTACK_RANGES if scored[r[0]:r[1]].any()]
    mask_id = hashlib.sha1(np.packbits(scored)).hexdigest()[:10]
    print(f"{len(found)} models, {scored.sum():,} rows, {(scored & is_attack).sum():,} attack rows, {len(ranges)} attacks")

    jobs = {}
    for m in found:
        for part, keep in (("all", scored), ("no28", not_28)):
            key = f"{found[m].replace('/', '_')}_{part}_{mask_id}"
            if not (CACHE / f"{key}.json").exists():
                jobs[key] = (scores[m][1][keep], is_attack[keep])
    if jobs:
        CACHE.mkdir(parents=True, exist_ok=True)
        print(f"Computing {len(jobs)} VUS series with {args.workers} workers (about 1-2 min each)...", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(vus_job, k, *a) for k, a in jobs.items()]
            for i, f in enumerate(as_completed(futures), 1):
                key, result = f.result()
                (CACHE / f"{key}.json").write_text(json.dumps(result))
                print(f"  {i}/{len(jobs)} done", flush=True)

    rows, budgets = [], []
    for m, folder in found.items():
        val, test = scores[m]
        tau = zero_alarm_threshold(val, w=1)
        ev = score_alarms(alarms(np.where(scored, test, np.nan), tau, DEFAULT_PERSISTENCE), is_attack, scored, ranges)
        row = {"model": m}
        for part, keep in (("all", scored), ("no28", not_28)):
            suffix = "" if part == "all" else " no28"
            row[f"VUS-PR{suffix}"] = json.loads((CACHE / f"{folder.replace('/', '_')}_{part}_{mask_id}.json").read_text())[0]
            row[f"ROC-AUC{suffix}"] = roc_auc(test[keep], is_attack[keep])
            row[f"AUC-PR{suffix}"] = auc_pr(test[keep], is_attack[keep])
        row.update({"attacks_detected": ev["attacks_detected"], "attacks_total": ev["attacks_total"],
                    "false_alarm_events_per_day": ev["false_alarm_events_per_day"], "point_f1": ev["point_f1"],
                    "swap_paired_auc": swap_paired_auc(folder)})
        rows.append(row)
        budgets.append({"model": m, **{f"<= {b}/day": v for b, v in budget_curve(test, is_attack, scored, ranges).items()}})

    overall, budgets = pd.DataFrame(rows), pd.DataFrame(budgets)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    overall.to_csv(OUT_DIR / "overall.csv", index=False)
    budgets.to_csv(OUT_DIR / "budgets.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\n=== real attacks (B6 rule; 'no28' = without attack 28) ===")
    print(overall.round(3).to_string(index=False))
    print("\n=== attacks caught at a matched false-alarm budget (evaluation curve, uses labels) ===")
    print(budgets.to_string(index=False))
    print(f"\nwrote {OUT_DIR.relative_to(REPO_ROOT)}/")


if __name__ == "__main__":
    main()
