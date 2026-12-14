"""Does a window of history make the cross-sensor detector stronger?

Windowed PCA sees each sensor's last 50 seconds; judged sensor by sensor it
caught the stealthy swap through the tank's mass balance (level now = level
then + inflow - outflow), which the same-second cross-sensor detector cannot
see. Four versions of the detector, fixed before running (2026-12-04):

  W0  same second        each sensor from the other sensors now (the detector so far)
  W1  others' past       ... from the other sensors' last 50 s (lags 0, 10, ..., 50)
  W2  + own past, gap    W1 + the sensor's own value 30, 40, 50 and 60 s ago: the
                         mass balance, while a spoof shorter than the gap cannot be copied
  W3  + own recent past  W1 + its own value 1, 5 and 10 s ago: the copying case

Added 2026-12-05 to attribute W2's gain: the same inputs with the linear part
only (no trees on its residual), and W0 linear only.

  W2-lin  W2's inputs, linear regression only
  W0-lin  W0's inputs (same second), linear regression only

Added later on 2026-12-05 so the window ablation uses one model throughout
(the linear detector is the one kept): W1 and W3 with the linear part only.

  W1-lin  W1's inputs, linear regression only
  W3-lin  W3's inputs, linear regression only

Added 2026-12-14 (Afjal: same inputs, a different model): W0 and W2 with a
64-64 ReLU network on the linear part's residual instead of the trees, so the
inputs stay fixed and only the model class changes.

  W0-mlp  W0's inputs, linear + network
  W2-mlp  W2's inputs, linear + network

Each is fit like every model here: on Normal-file training rows (purged so no
window crosses a seam; a random 150,000 of them, for memory), each sensor's
error standardised by its validation spread, the row scored by its largest
error. Per-sensor errors are saved for the Normal file, the Attack file and
both swap files (tree-built and lag-aware), in results/drift/sensor_errors/
cross_sensor_w{1,2,3}/, so accumulate_evidence.py evaluates them like the rest.

Printed here, label-free (tau = highest validation score, w = 10):
real attacks: VUS-PR and ROC-AUC with and without attack 28, attacks caught,
false alarms per day; both swaps: paired AUC of the standard score.

Run from the repo root (about an hour on the laptop: 17 sensors x 3 windows):

    python experiments/baselines/cross_sensor_windows.py
"""
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ics_tsfm.data.swat import load_swat_attack, load_swat_normal
from ics_tsfm.data.swat_corrections import CORRECTED_ATTACK_RANGES
from ics_tsfm.data.swat_preprocess import is_actuator, prepare_swat
from ics_tsfm.data.windows import contiguous_anchors
from ics_tsfm.detect.rule import DEFAULT_PERSISTENCE, alarms, zero_alarm_threshold
from ics_tsfm.metrics.alarms import score_alarms
from ics_tsfm.metrics.threshold_free import roc_auc, vus
from ics_tsfm.models.cross_sensor import CrossSensorDetector

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "codebase"))
from swat_cycle_analysis import SWAT_DIR  # noqa: E402

RESULTS = REPO_ROOT / "results"
ERRORS_DIR = RESULTS / "drift" / "sensor_errors"
SWAPS = {"swap": RESULTS / "injection" / "nonlinear_swap", "swap_lagged": RESULTS / "injection" / "nonlinear_swap_lagged"}
OUT_CSV = RESULTS / "baselines_compare" / "cross_sensor_windows.csv"
OTHERS = (0, 10, 20, 30, 40, 50)
WINDOWS = {"w1": ("Cross-sensor W1 (others' past)", OTHERS, (), "gbt"),
           "w2": ("Cross-sensor W2 (+ own past after a gap)", OTHERS, (30, 40, 50, 60), "gbt"),
           "w3": ("Cross-sensor W3 (+ own recent past)", OTHERS, (1, 5, 10), "gbt"),
           "w2lin": ("Cross-sensor W2, linear only", OTHERS, (30, 40, 50, 60), "none"),
           "w0lin": ("Cross-sensor W0, linear only", (0,), (), "none"),
           "w1lin": ("Cross-sensor W1, linear only", OTHERS, (), "none"),
           "w3lin": ("Cross-sensor W3, linear only", OTHERS, (1, 5, 10), "none"),
           "w0mlp": ("Cross-sensor W0, linear + network", (0,), (), "mlp"),
           "w2mlp": ("Cross-sensor W2, linear + network", OTHERS, (30, 40, 50, 60), "mlp")}
TRAIN_ROWS = 150_000


def fit_and_save(split, swaps, key):
    name, lags, own, nonlinear = WINDOWS[key]
    out = ERRORS_DIR / f"cross_sensor_{key}"
    if (out / "summary.json").exists():
        print(f"  {name}: already done, skipped")
        return
    start = time.perf_counter()
    targets = [i for i, c in enumerate(split.columns) if not is_actuator(c)]
    det = CrossSensorDetector(targets, lags=lags, own_lags=own, nonlinear=nonlinear)
    train, val = split.anchors(det.history)
    train = np.sort(np.random.default_rng(0).permutation(train)[:TRAIN_ROWS])
    det.fit(split.normal, train, val)
    out.mkdir(parents=True, exist_ok=True)
    files = {"normal": (split.normal, split.normal_timestamps), "attack": (split.test, split.test_timestamps),
             **{k: (x, split.test_timestamps) for k, x in swaps.items()}}
    for f, (x, ts) in files.items():
        rows = np.flatnonzero(contiguous_anchors(ts, det.history))
        full = np.full((len(x), len(targets)), np.nan, np.float32)
        full[rows] = det.errors(x, rows)
        np.save(out / f"{f}.npy", full)
    (out / "summary.json").write_text(json.dumps({
        "model": name, "combine": "max", "columns": [split.columns[t] for t in targets], "source": None,
        "lags": list(lags), "own_lags": list(own), "nonlinear": nonlinear, "train_rows": int(len(train)),
        "minutes": (time.perf_counter() - start) / 60}, indent=2))
    print(f"  {name}: done ({(time.perf_counter() - start) / 60:.1f} min)", flush=True)


def vus_job(scores, labels):
    return vus(scores, labels)[0]


def main():
    warnings.simplefilter("ignore")
    print("Loading SWaT and running Step 3 preprocessing...")
    split = prepare_swat(load_swat_normal(SWAT_DIR), load_swat_attack(SWAT_DIR))
    swaps = {k: np.load(d / "test_x.npy") for k, d in SWAPS.items()}
    for key in WINDOWS:
        fit_and_save(split, swaps, key)
    del swaps

    # the headline comparison, W0 (the saved same-second errors) included
    versions = {"cross_sensor": "Cross-sensor W0 (same second)",
                **{f"cross_sensor_{k}": v[0] for k, v in WINDOWS.items()}}
    is_val = split.is_val
    score = {s: {f: np.load(ERRORS_DIR / s / f"{f}.npy").max(axis=1) for f in ("normal", "attack", *SWAPS)}
             for s in versions}
    n = len(split.test)
    is_attack, not_28 = np.zeros(n, bool), np.ones(n, bool)
    for a, b, number in CORRECTED_ATTACK_RANGES:
        is_attack[a:b] = True
        if number == 28:
            not_28[a:b] = False
    scored = np.logical_and.reduce([~np.isnan(score[s][f]) for s in versions for f in ("attack", *SWAPS)])
    ranges = [r for r in CORRECTED_ATTACK_RANGES if scored[r[0]:r[1]].any()]
    keep28 = scored & not_28
    with ProcessPoolExecutor(max_workers=2) as pool:
        vus_all = {s: pool.submit(vus_job, score[s]["attack"][scored], is_attack[scored]) for s in versions}
        vus_no28 = {s: pool.submit(vus_job, score[s]["attack"][keep28], is_attack[keep28]) for s in versions}
        vus_all = {s: f.result() for s, f in vus_all.items()}
        vus_no28 = {s: f.result() for s, f in vus_no28.items()}

    rows = []
    for s, name in versions.items():
        tau = zero_alarm_threshold(np.where(is_val, score[s]["normal"], np.nan), w=1)
        ev = score_alarms(alarms(np.where(scored, score[s]["attack"], np.nan), tau, DEFAULT_PERSISTENCE),
                          is_attack, scored, ranges)
        row = {"model": name, "VUS-PR": vus_all[s], "VUS-PR no28": vus_no28[s],
               "ROC-AUC": roc_auc(score[s]["attack"][scored], is_attack[scored]),
               "ROC-AUC no28": roc_auc(score[s]["attack"][keep28], is_attack[keep28]),
               "attacks_caught": ev["attacks_detected"], "attacks_total": len(ranges),
               "false_alarms_per_day": ev["false_alarm_events_per_day"]}
        for k, d in SWAPS.items():
            segs = json.loads((d / "segments.json").read_text())
            r = np.concatenate([np.arange(g["start"], g["end"]) for g in segs])
            row[f"paired AUC {k}"] = roc_auc(np.r_[score[s]["attack"][r], score[s][k][r]],
                                             np.r_[np.zeros(len(r)), np.ones(len(r))])
        rows.append(row)
    table = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_CSV, index=False)
    pd.set_option("display.width", 250)
    print(f"\n{scored.sum():,} rows, {len(ranges)} real attacks; label-free thresholds")
    print(table.round(3).to_string(index=False))
    print(f"\nwrote {OUT_CSV.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
