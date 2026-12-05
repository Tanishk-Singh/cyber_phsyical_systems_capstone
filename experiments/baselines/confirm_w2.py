"""Is the W2 cross-sensor result solid? Three checks, fixed before running (2026-12-05).

cross_sensor_windows.py found that the cross-sensor detector with W2 inputs
(the other sensors' last 50 s plus the sensor's own value 30-60 s ago) beats
windowed PCA on the real attacks (VUS-PR 0.926 vs 0.792) and, with per-sensor
thresholds, really detects 29 of the 30 swap segments. Three ways that could
mislead, and the check for each:

  1. Rows. The W variants score from row 61 of each run, the others from
     their own history, so the earlier tables compared slightly different
     rows. Here every model is scored on the SAME rows: those every model
     can score on the Attack file and both swap files.
  2. Selection. The 29/30 is the best of 12 variants, picked after seeing
     the test file. The Attack file is cut in two halves at its middle (moved
     to the nearest row outside every attack and swap segment) and the same
     frozen variants are scored on each half. Then each model's variant is
     chosen on one half and read on the other, by a rule fixed here: the most
     real swap detections (tree-built swap) among the variants with at most
     5 false alarms per day on that half's real attacks, ties to fewer false
     alarms.
  3. Thresholds. Every result so far uses tau = the highest validation score
     (zero validation alarms). Here the thresholds are also set at a
     false-alarm budget of 1, 2 and 5 events per day on validation
     (budget_thresholds.py's rule, no labels) and carried to the test file
     unchanged.

Models: cross-sensor W0 (same second), W1, W2, W3, W2 linear only, W0 linear
only (the attribution: do the trees matter once the inputs carry history?),
windowed and plain PCA, the 3 CNN seeds. Variants (no averaging: the 5 and 10
minute windows flooded the real file with false alarms in
accumulate_evidence.py): drift A0 (as they are) or A2 (per-sensor
recentring) x shared or per-sensor thresholds. A0 shared is the standard
score.

Read: on the real attacks, attacks caught, false alarms per day, the share of
normal time under alarm, VUS-PR and ROC-AUC (with and without attack 28;
VUS-PR for the A0 variants); on both swaps, REAL detections (caught minus
caught at the same spots of the original file) and the paired AUC.

Writes results/baselines_compare/confirm_w2.csv (every model, variant,
threshold rule and part) and confirm_w2_vus.csv. Run from the repo root
(about an hour on the laptop, mostly VUS-PR):

    python experiments/baselines/confirm_w2.py
"""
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from accumulate_evidence import RECENTRE, SPLIT_SEED, scores_for  # noqa: E402
from budget_thresholds import budget_thresholds  # noqa: E402

RESULTS = REPO_ROOT / "results"
ERRORS_DIR = RESULTS / "drift" / "sensor_errors"
OUT_DIR = RESULTS / "baselines_compare"
SWAPS = {"swap": RESULTS / "injection" / "nonlinear_swap", "swap_lagged": RESULTS / "injection" / "nonlinear_swap_lagged"}
MODELS = {"cross_sensor": "Cross-sensor W0 (same second)", "cross_sensor_w1": "Cross-sensor W1",
          "cross_sensor_w2": "Cross-sensor W2", "cross_sensor_w3": "Cross-sensor W3",
          "cross_sensor_w2lin": "Cross-sensor W2, linear only", "cross_sensor_w0lin": "Cross-sensor W0, linear only",
          "pca_windowed_w50": "Windowed PCA (w=50)", "pca_plain": "Plain PCA",
          **{f"cnn_seed{s}": f"CNN seed {s}" for s in (0, 1, 2)}}
VARIANTS = [(drift, per) for drift in ("A0", "A2") for per in (False, True)]
BUDGETS = (1, 2, 5)
SELECT_MAX_FA = 5


def variant_name(drift, per):
    return f"{drift} {'per-sensor' if per else 'shared'}"


def load_scores():
    """{(model, variant): {file: score per row}} and the validation mask."""
    out, is_val = {}, None
    for slug, name in MODELS.items():
        d = ERRORS_DIR / slug
        files = {"normal": "normal.npy", "attack": "attack.npy", "swap": "swap.npy", "swap_lagged": "swap_lagged.npy"}
        if not (d / "summary.json").exists() or not all((d / f).exists() for f in files.values()):
            print(f"  {name}: missing per-sensor errors, skipped")
            continue
        combine = json.loads((d / "summary.json").read_text())["combine"]
        raw = {f: np.load(d / p).astype(np.float64) for f, p in files.items()}
        is_val = assign_blocks(len(raw["normal"]), BLOCK_ROWS, VAL_SHARE, SPLIT_SEED)
        recentred = {f: recentre(e, *RECENTRE) for f, e in raw.items()}
        for drift, per in VARIANTS:
            out[(name, variant_name(drift, per))] = scores_for(raw if drift == "A0" else recentred, combine, 1, per,
                                                               is_val)
        del raw, recentred
        print(f"  {name}: scored", flush=True)
    return out, is_val


def split_point(n, busy):
    """The row nearest the middle that no attack or swap segment covers."""
    free = np.flatnonzero(~busy)
    return int(free[np.argmin(np.abs(free - n // 2))])


def vus_job(scores, labels):
    return vus(scores, labels)[0]


def main():
    warnings.simplefilter("ignore")
    print("Loading per-sensor errors...")
    scores, is_val = load_scores()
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

    # 1. identical rows: every model and variant scores them on all three files
    scored = np.logical_and.reduce([np.isfinite(s[f]) for s in scores.values() for f in ("attack", *SWAPS)])
    for k, sw in swaps.items():
        if not (scored & ~sw["real_attack"])[sw["rows"]].all():
            raise RuntimeError(f"a {k} segment has rows some model cannot score")
    busy = is_attack | np.logical_or.reduce([sw["is_injected"] for sw in swaps.values()])
    cut = split_point(n, busy)
    parts = {"full": np.ones(n, bool), "half 1": np.arange(n) < cut, "half 2": np.arange(n) >= cut}
    print(f"{scored.sum():,} identical rows; halves cut at row {cut:,}")

    rows = []
    for (model, variant), s in scores.items():
        val = np.where(is_val, s["normal"], np.nan)
        rules = {"zero (B6)": zero_alarm_threshold(val, w=1),
                 **{f"{b}/day": t for b, t in budget_thresholds(val, BUDGETS).items()}}
        for rule, tau in rules.items():
            real_alarm = alarms(np.where(scored, s["attack"], np.nan), tau, DEFAULT_PERSISTENCE)
            swap_alarm = {k: alarms(np.where(scored & ~sw["real_attack"], s[k], np.nan), tau, DEFAULT_PERSISTENCE)
                          for k, sw in swaps.items()}
            clean_alarm = {k: alarms(np.where(scored & ~sw["real_attack"], s["attack"], np.nan), tau,
                                     DEFAULT_PERSISTENCE) for k, sw in swaps.items()}
            for part, mask in parts.items():
                m = scored & mask
                ranges = [r for r in CORRECTED_ATTACK_RANGES if m[r[0]:r[1]].any()]
                ev = score_alarms(real_alarm, is_attack, m, ranges)
                keep28 = m & not_28
                row = {"model": model, "variant": variant, "rule": rule, "part": part, "tau": tau,
                       "real_attacks_caught": ev["attacks_detected"], "real_attacks": len(ranges),
                       "false_alarms_per_day": ev["false_alarm_events_per_day"],
                       "normal_time_alarmed": float(real_alarm[m & ~is_attack].mean()),
                       "roc_auc": roc_auc(s["attack"][m], is_attack[m]),
                       "roc_auc_no28": roc_auc(s["attack"][keep28], is_attack[keep28])}
                for k, sw in swaps.items():
                    ms = m & ~sw["real_attack"]
                    segs = [g for g in sw["segs"] if mask[g[0]]]
                    hit = {a["attack"] for a in score_alarms(swap_alarm[k], sw["is_injected"], ms, segs)["per_attack"]
                           if a["detected"]}
                    hit_clean = {a["attack"] for a in
                                 score_alarms(clean_alarm[k], sw["is_injected"], ms, segs)["per_attack"] if a["detected"]}
                    r = sw["rows"][mask[sw["rows"]]]
                    row[f"{k}_real_detections"] = len(hit - hit_clean)
                    row[f"{k}_segments"] = len(segs)
                    row[f"{k}_paired_auc"] = roc_auc(np.r_[s["attack"][r], s[k][r]],
                                                     np.r_[np.zeros(len(r)), np.ones(len(r))])
                rows.append(row)
        print(f"  {model}, {variant}: thresholds applied", flush=True)
    table = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_DIR / "confirm_w2.csv", index=False)

    # VUS-PR, A0 variants (threshold-free, so one value per score and part)
    jobs = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for (model, variant), s in scores.items():
            if not variant.startswith("A0"):
                continue
            for part, mask in parts.items():
                for label, keep in (("all", scored & mask), ("no28", scored & mask & not_28)):
                    jobs[(model, variant, part, label)] = pool.submit(vus_job, s["attack"][keep], is_attack[keep])
        vus_rows = [{"model": m, "variant": v, "part": p, "attacks": lab, "vus_pr": f.result()}
                    for (m, v, p, lab), f in jobs.items()]
    vus_table = pd.DataFrame(vus_rows)
    vus_table.to_csv(OUT_DIR / "confirm_w2_vus.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    t = table.copy()
    t["real"] = (t.real_attacks_caught.astype(str) + "/" + t.real_attacks.astype(str) + " / "
                 + t.false_alarms_per_day.round(1).astype(str) + " / " + (100 * t.normal_time_alarmed).round(1).astype(str) + "%")
    for k in SWAPS:
        t[k] = (t[f"{k}_real_detections"].astype(str) + "/" + t[f"{k}_segments"].astype(str) + " ("
                + t[f"{k}_paired_auc"].round(3).astype(str) + ")")
    cols = ["model", "variant", "real", "roc_auc_no28", *SWAPS]
    print("\nreal = attacks caught / false alarms per day / normal time alarmed; swaps = real detections (paired AUC)")
    for rule in ("zero (B6)", "2/day"):
        for part in parts:
            print(f"\n=== {part}, threshold {rule} ===")
            print(t[(t.rule == rule) & (t.part == part)][cols].round(3).to_string(index=False))

    print("\n=== VUS-PR (A0 variants) ===")
    print(vus_table.pivot_table(index=["model", "variant"], columns=["part", "attacks"], values="vus_pr",
                                sort=False).round(3).to_string())

    print(f"\n=== selection check: variant chosen on one half (most swap real detections with at most "
          f"{SELECT_MAX_FA} false alarms/day there, zero-alarm threshold), read on the other ===")
    zero = t[t.rule == "zero (B6)"]
    for model in zero.model.unique():
        for pick, read in (("half 1", "half 2"), ("half 2", "half 1")):
            cand = zero[(zero.model == model) & (zero.part == pick) & (zero.false_alarms_per_day <= SELECT_MAX_FA)]
            if cand.empty:
                print(f"  {model}: no variant within {SELECT_MAX_FA}/day on {pick}")
                continue
            best = cand.sort_values(["swap_real_detections", "false_alarms_per_day"], ascending=[False, True]).iloc[0]
            other = zero[(zero.model == model) & (zero.part == read) & (zero.variant == best.variant)].iloc[0]
            print(f"  {model:30s} chosen on {pick}: {best.variant:14s} ({best.swap} / {best.real})"
                  f"  ->  on {read}: swap {other.swap}, lagged {other.swap_lagged}, real {other.real}")
    print(f"\nwrote {(OUT_DIR / 'confirm_w2.csv').relative_to(REPO_ROOT)} and confirm_w2_vus.csv")


if __name__ == "__main__":
    main()
