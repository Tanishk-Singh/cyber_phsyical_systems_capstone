"""Gapped Chronos-2, step 6: does the W2 view make Chronos-2 a detector?

Evaluates the arms of run_swat_chronos2_gapped.py (after --export) next to
the cross-sensor detector W2 (linear), windowed and plain PCA, and the
last-value control, exactly as confirm_w2.py evaluates W2:

  rows        the SAME rows for every model and variant: those all of them
              can score on the Attack file and both swap files
  variants    drift A0 (as they are) or A2 (per-sensor recentring, 1 h
              window, 30 min lag) x shared or per-sensor thresholds; A0
              shared is the standard score
  thresholds  label-free: tau = the highest validation score (zero (B6)) or
              a budget of 2 false-alarm events per validation day; alarm after
              10 s above tau
  read        real attacks: caught (of 32), false alarms per day, normal time
              alarmed, ROC-AUC without attack 28; both swaps: REAL detections
              (caught minus caught at the same spots of the original file)
              and the paired AUC; VUS-PR with and without attack 28 for the
              standard score (threshold-free)

Writes results/baselines_compare/gapped_chronos2.csv and
gapped_chronos2_vus.csv. Run from the repo root (the alarm table in a few
minutes, VUS-PR about 15 more on the laptop):

    python experiments/tsfm/evaluate_chronos2_gapped.py
    python experiments/tsfm/evaluate_chronos2_gapped.py --context 1024    # the 1024 s arms, when run
"""
import argparse
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ics_tsfm.data.split import assign_blocks
from ics_tsfm.data.swat_corrections import CORRECTED_ATTACK_RANGES
from ics_tsfm.data.swat_preprocess import BLOCK_ROWS, VAL_SHARE
from ics_tsfm.detect.recentre import recentre
from ics_tsfm.detect.rule import DEFAULT_PERSISTENCE, alarms, zero_alarm_threshold
from ics_tsfm.metrics.alarms import score_alarms
from ics_tsfm.metrics.threshold_free import roc_auc, vus

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "experiments" / "baselines"))
from accumulate_evidence import RECENTRE, SPLIT_SEED, scores_for  # noqa: E402
from budget_thresholds import budget_thresholds  # noqa: E402

RESULTS = REPO_ROOT / "results"
ERRORS_DIR = RESULTS / "drift" / "sensor_errors"
OUT_DIR = RESULTS / "baselines_compare"
SWAPS = {"swap": RESULTS / "injection" / "nonlinear_swap", "swap_lagged": RESULTS / "injection" / "nonlinear_swap_lagged"}
REFERENCES = {"cross_sensor_w2lin": "Cross-sensor W2, linear (ours)", "pca_windowed_w50": "Windowed PCA (w=50)",
              "pca_plain": "Plain PCA"}
VARIANTS = [(drift, per) for drift in ("A0", "A2") for per in (False, True)]


def models(context):
    arms = {"D": "gap + other sensors", "B": "gap only", "C": "other sensors only", "A": "plain (no gap, no others)"}
    out = {f"chronos2_gapped_{a}_I{context}": f"Chronos-2 {a}: {label}" for a, label in arms.items()}
    out.update({f"chronos2_gapped_ft_{a}_I{context}": f"Chronos-2 fine-tuned {a}: {label}" for a, label in arms.items()})
    out.update({f"chronos2_gapped_{a}_I{context}_mae": f"Chronos-2 {a}, mean |error| (Lowe)" for a in ("D", "A")})
    out.update({f"last_value_gapped_{a}_I{context}": f"Last value {a}" for a in ("B", "A")})
    return {**out, **REFERENCES}


def variant_name(drift, per):
    return f"{drift} {'per-sensor' if per else 'shared'}"


def vus_job(scores, labels):
    return vus(scores, labels)[0]


def evaluate(names, tag, workers=2):
    """Evaluate {sensor_errors folder: label} on the same rows; writes <tag>.csv and <tag>_vus.csv, returns both."""
    warnings.simplefilter("ignore")
    print("Loading per-sensor errors...")
    scores = {}
    for slug, name in names.items():
        d = ERRORS_DIR / slug
        files = ("normal", "attack", *SWAPS)
        if not (d / "summary.json").exists() or not all((d / f"{f}.npy").exists() for f in files):
            print(f"  {name}: missing, skipped")
            continue
        combine = json.loads((d / "summary.json").read_text())["combine"]
        raw = {f: np.load(d / f"{f}.npy").astype(np.float64) for f in files}
        is_val = assign_blocks(len(raw["normal"]), BLOCK_ROWS, VAL_SHARE, SPLIT_SEED)
        recentred = {f: recentre(e, *RECENTRE) for f, e in raw.items()}
        for drift, per in VARIANTS:
            scores[(name, variant_name(drift, per))] = scores_for(raw if drift == "A0" else recentred, combine, 1,
                                                                  per, is_val)
        del raw, recentred
        print(f"  {name}: scored", flush=True)

    n = len(next(iter(scores.values()))["attack"])
    is_attack, not_28 = np.zeros(n, bool), np.ones(n, bool)
    for a, b, number in CORRECTED_ATTACK_RANGES:
        is_attack[a:b] = True
        if number == 28:
            not_28[a:b] = False
    swaps = {}
    for k, d in SWAPS.items():
        segs = json.loads((d / "segments.json").read_text())
        swaps[k] = {"is_injected": np.load(d / "is_injected.npy"), "real_attack": np.load(d / "real_attack.npy"),
                    "segs": [(g["start"], g["end"], g["segment"]) for g in segs],
                    "rows": np.concatenate([np.arange(g["start"], g["end"]) for g in segs])}
    scored = np.logical_and.reduce([np.isfinite(s[f]) for s in scores.values() for f in ("attack", *SWAPS)])
    for k, sw in swaps.items():
        if not (scored & ~sw["real_attack"])[sw["rows"]].all():
            raise RuntimeError(f"a {k} segment has rows some model cannot score")
    ranges = [r for r in CORRECTED_ATTACK_RANGES if scored[r[0]:r[1]].any()]
    keep28 = scored & not_28
    print(f"{scored.sum():,} identical rows, {len(ranges)} real attacks, 30 segments per swap file")

    rows = []
    for (model, variant), s in scores.items():
        val = np.where(is_val, s["normal"], np.nan)
        rules = {"zero (B6)": zero_alarm_threshold(val, w=1), "2/day": budget_thresholds(val, (2,))[2]}
        for rule, tau in rules.items():
            real_alarm = alarms(np.where(scored, s["attack"], np.nan), tau, DEFAULT_PERSISTENCE)
            ev = score_alarms(real_alarm, is_attack, scored, ranges)
            row = {"model": model, "variant": variant, "rule": rule, "tau": tau,
                   "real_attacks_caught": ev["attacks_detected"], "real_attacks": len(ranges),
                   "false_alarms_per_day": ev["false_alarm_events_per_day"],
                   "normal_time_alarmed": float(real_alarm[scored & ~is_attack].mean()),
                   "roc_auc": roc_auc(s["attack"][scored], is_attack[scored]),
                   "roc_auc_no28": roc_auc(s["attack"][keep28], is_attack[keep28])}
            for k, sw in swaps.items():
                ms = scored & ~sw["real_attack"]
                swap_alarm = alarms(np.where(ms, s[k], np.nan), tau, DEFAULT_PERSISTENCE)
                clean_alarm = alarms(np.where(ms, s["attack"], np.nan), tau, DEFAULT_PERSISTENCE)
                hit = {a["attack"] for a in score_alarms(swap_alarm, sw["is_injected"], ms, sw["segs"])["per_attack"]
                       if a["detected"]}
                hit_clean = {a["attack"] for a in score_alarms(clean_alarm, sw["is_injected"], ms, sw["segs"])["per_attack"]
                             if a["detected"]}
                r = sw["rows"]
                row[f"{k}_real_detections"] = len(hit - hit_clean)
                row[f"{k}_paired_auc"] = roc_auc(np.r_[s["attack"][r], s[k][r]], np.r_[np.zeros(len(r)), np.ones(len(r))])
            rows.append(row)
    table = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_DIR / f"{tag}.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    t = table.copy()
    t["real"] = (t.real_attacks_caught.astype(str) + "/" + t.real_attacks.astype(str) + " / "
                 + t.false_alarms_per_day.round(1).astype(str) + " / " + (100 * t.normal_time_alarmed).round(1).astype(str) + "%")
    for k in SWAPS:
        t[k] = t[f"{k}_real_detections"].astype(str) + "/30 (" + t[f"{k}_paired_auc"].round(3).astype(str) + ")"
    cols = ["model", "variant", "real", "roc_auc", "roc_auc_no28", *SWAPS]
    print("\nreal = attacks caught / false alarms per day / normal time alarmed; "
          "swaps = real detections (paired AUC); every threshold label-free")
    for rule in ("2/day", "zero (B6)"):
        print(f"\n=== threshold {rule} ===")
        print(t[t.rule == rule][cols].round(3).to_string(index=False))
    print(f"\nwrote {(OUT_DIR / f'{tag}.csv').relative_to(REPO_ROOT)}", flush=True)

    print("\nVUS-PR of the standard score (A0 shared), the same rows...", flush=True)
    jobs = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for (model, variant), s in scores.items():
            if variant != "A0 shared":
                continue
            for label, keep in (("all", scored), ("no28", keep28)):
                jobs[(model, label)] = pool.submit(vus_job, s["attack"][keep], is_attack[keep])
        vus_rows = [{"model": m, "attacks": lab, "vus_pr": f.result()} for (m, lab), f in jobs.items()]
    vus_table = pd.DataFrame(vus_rows).pivot(index="model", columns="attacks", values="vus_pr")
    vus_table = vus_table.reindex([m for m in dict.fromkeys(k[0] for k in scores)])
    vus_table.to_csv(OUT_DIR / f"{tag}_vus.csv")
    print(vus_table.round(3).to_string())
    print(f"\nwrote {(OUT_DIR / f'{tag}_vus.csv').relative_to(REPO_ROOT)}")
    return table, vus_table


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--workers", type=int, default=2, help="VUS-PR processes (about 2 GB each)")
    args = parser.parse_args()
    evaluate(models(args.context), f"gapped_chronos2{'' if args.context == 128 else f'_I{args.context}'}", args.workers)


if __name__ == "__main__":
    main()
