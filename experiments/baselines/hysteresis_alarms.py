"""Alarm hysteresis: do post-attack recovery alarms explain the false alarms?

With label-free thresholds at a 2/day budget, the drift-recentred
cross-sensor detector still raised about 24 false-alarm events a day on the
Attack file, and 76% of them started within an hour after an attack ended:
the tanks settling back after the attack, rows labelled normal. Alarm
hysteresis (src/ics_tsfm/detect/rule.py, alarms_with_hold) keeps an alarm on
until the score has stayed below tau for `hold` rows, so a recovery that
bounces above and below tau continues the attack's alarm instead of raising
new ones. It uses no labels.

Fixed before running (2026-12-03):
  hold       0 (the current rule), 15 min (headline), 30 min (sensitivity)
  rules      label-free, from validation only: B6 (tau = highest validation
             score) and budgets of 1, 2 and 5 false-alarm events per day,
             calibrated on validation WITH the same hold (identical alarm logic)
  models     every simple baseline and the cross-sensor detector; A0 (as they
             are) and A2 (per-sensor recentred, 1 h window, 30 min lag) where
             per-sensor errors exist (PCA, windowed PCA, CNN, cross-sensor)
  rows       those every variant can score (attacks 1 and 2 drop out, as in
             the drift ablation)
  chance     for the headline hold and the 2 and 5/day budgets: the same
             number of alarm runs, with the same durations, placed at random
             (200 draws); how many attacks would they touch? A detector's
             attack count means little unless it is well above that

Read the share of normal time under alarm next to the event count. A first
run (2026-12-03) showed why: at low thresholds a held alarm rarely switches
off, merges into runs of days, touches every attack, and so counts almost no
'false events' while covering 58-100% of normal operation (e.g. the
recentred cross-sensor detector at the 2/day budget: 23.5 events/day and
2.7% of normal time alarmed without hold, 10.2 events/day but 58.5% with a
15-minute hold). An operator experiences the time alarmed, not the event
count.

Writes results/baselines_compare/hysteresis.csv. Run from the repo root:

    python experiments/baselines/hysteresis_alarms.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ics_tsfm.data.split import assign_blocks
from ics_tsfm.data.swat_corrections import CORRECTED_ATTACK_RANGES
from ics_tsfm.data.swat_preprocess import BLOCK_ROWS, VAL_SHARE
from ics_tsfm.detect.recentre import COMBINE, recentre
from ics_tsfm.detect.rule import DEFAULT_PERSISTENCE, alarms_with_hold, events, zero_alarm_threshold
from ics_tsfm.metrics.alarms import score_alarms

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS = REPO_ROOT / "results"
ERRORS_DIR = RESULTS / "drift" / "sensor_errors"
OUT_DIR = RESULTS / "baselines_compare"
HOLDS = {"none": 0, "15 min": 900, "30 min": 1800}
HEADLINE_HOLD = "15 min"
BUDGETS = (1, 2, 5)
RECENTRE = (3600, 1800, 600)            # window, lag, min_periods: the drift ablation's headline
WITH_ERRORS = {"pca_plain": "Plain PCA", "pca_windowed_w50": "Windowed PCA (w=50)",
               **{f"cnn_seed{s}": f"CNN seed {s}" for s in (0, 1, 2)}, "cross_sensor": "Cross-sensor"}
SCORES_ONLY = {**{f"ae/fung_seed{s}": f"AE-Fung seed {s}" for s in (0, 1, 2)},
               **{f"ae/tsbad_seed{s}": f"AE-TSBAD seed {s}" for s in (0, 1, 2)}, "mcd": "MCD"}
CHANCE_DRAWS = 200
SPLIT_SEED = 0


def variants():
    """{(model, version): (validation series over the Normal file, test series)}."""
    out = {}
    for slug, name in WITH_ERRORS.items():
        s = json.loads((ERRORS_DIR / slug / "summary.json").read_text())
        combine = COMBINE[s["combine"]]
        e = {f: np.load(ERRORS_DIR / slug / f"{f}.npy").astype(np.float64) for f in ("normal", "attack")}
        out[(name, "A0")] = (combine(e["normal"]), combine(e["attack"]))
        out[(name, "A2 recentred")] = tuple(combine(recentre(e[f], *RECENTRE)) for f in ("normal", "attack"))
    for folder, name in SCORES_ONLY.items():
        if (RESULTS / folder / "test_scores.npy").exists():
            out[(name, "A0")] = (np.load(RESULTS / folder / "val_scores.npy"), np.load(RESULTS / folder / "test_scores.npy"))
    return out


def validation_only(val, gap):
    """The validation scores alone, `gap` NaN rows between blocks that were not
    adjacent: at least as long as the hold, so a held alarm cannot jump to the
    next validation block (a training block lies between them)."""
    rows = np.flatnonzero(np.isfinite(val))
    breaks = np.flatnonzero(np.diff(rows) > 1) + 1
    return np.insert(val[rows], np.repeat(breaks, gap), np.nan)


def budget_thresholds(val, hold, budgets):
    """{budget: smallest tau whose validation alarm events, and those of every
    larger tau, stay within budget}, with the same hold as on the test file."""
    v = validation_only(val, max(1, hold + 1))
    finite = v[np.isfinite(v)]
    taus = np.unique(np.r_[np.quantile(finite, np.linspace(0.99, 1.0, 2001)), finite.max()])
    counts = np.array([len(events(alarms_with_hold(v, t, DEFAULT_PERSISTENCE, hold))) for t in taus])
    worst_above = np.maximum.accumulate(counts[::-1])[::-1]
    days = len(finite) / 3600 / 24
    return {b: float(taus[np.flatnonzero(worst_above <= b * days)[0]]) if (worst_above <= b * days).any()
            else float(finite.max()) for b in budgets}


def chance_attacks(alarm, ranges, n, rng):
    """Attacks touched by random alarm runs with the same count and lengths
    (uniform start rows, 200 draws): (mean, 95th percentile)."""
    durations = np.diff(events(alarm), axis=1).ravel()
    if not len(durations):
        return 0.0, 0.0
    starts_a = np.array([r[0] for r in ranges])
    ends_a = np.array([r[1] for r in ranges])
    hits = []
    for _ in range(CHANCE_DRAWS):
        s = rng.integers(0, n - durations, size=len(durations))
        e = s + durations
        touched = (s[:, None] < ends_a[None, :]) & (e[:, None] > starts_a[None, :])
        hits.append(int(touched.any(axis=0).sum()))
    return float(np.mean(hits)), float(np.percentile(hits, 95))


def main():
    series = variants()
    n_normal = len(next(iter(series.values()))[0])
    is_val = assign_blocks(n_normal, BLOCK_ROWS, VAL_SHARE, SPLIT_SEED)
    n = len(next(iter(series.values()))[1])
    is_attack = np.zeros(n, bool)
    for start, end, _ in CORRECTED_ATTACK_RANGES:
        is_attack[start:end] = True
    scored = np.logical_and.reduce([~np.isnan(t) for _, t in series.values()])
    ranges = [r for r in CORRECTED_ATTACK_RANGES if scored[r[0]:r[1]].any()]
    print(f"{len(series)} model versions; {scored.sum():,} rows, {len(ranges)} attacks; holds {list(HOLDS)}; "
          f"budgets {BUDGETS}/day")
    rng = np.random.default_rng(0)

    rows = []
    for (name, version), (normal, test) in series.items():
        val = np.where(is_val, normal, np.nan)
        for hold_name, hold in HOLDS.items():
            rules = {"B6": zero_alarm_threshold(val, w=1),
                     **{f"{b}/day": t for b, t in budget_thresholds(val, hold, BUDGETS).items()}}
            for rule, tau in rules.items():
                alarm = alarms_with_hold(np.where(scored, test, np.nan), tau, DEFAULT_PERSISTENCE, hold)
                ev = score_alarms(alarm, is_attack, scored, ranges)
                row = {"model": name, "version": version, "hold": hold_name, "rule": rule, "tau": tau,
                       "attacks_detected": ev["attacks_detected"], "attacks_total": ev["attacks_total"],
                       "false_alarm_events_per_day": ev["false_alarm_events_per_day"],
                       "false_alarm_hours": ev["false_alarm_seconds"] / 3600,
                       # the honest burden: alarm runs that also touch an attack are not 'false events', so a
                       # held alarm left on for days looks event-free; the share of normal rows under alarm shows it
                       "normal_time_alarmed": float(alarm[scored & ~is_attack].mean()),
                       "longest_alarm_hours": float(np.diff(events(alarm), axis=1).max() / 3600) if alarm.any() else 0.0}
                if hold_name == HEADLINE_HOLD and rule in ("2/day", "5/day"):
                    row["chance_attacks_mean"], row["chance_attacks_p95"] = chance_attacks(alarm, ranges, n, rng)
                rows.append(row)
        print(f"  {name} {version}: done", flush=True)

    table = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_DIR / "hysteresis.csv", index=False)
    pd.set_option("display.width", 250)
    for rule in ("B6", "2/day", "5/day"):
        part = table[table.rule == rule]
        cells = part.assign(cell=part.attacks_detected.astype(str) + " / " + part.false_alarm_events_per_day.round(1).astype(str)
                            + " / " + (100 * part.normal_time_alarmed).round(1).astype(str) + "%")
        wide = cells.pivot_table(index=["model", "version"], columns="hold", values="cell", aggfunc="first")[list(HOLDS)]
        if rule != "B6":
            chance = part[part.hold == HEADLINE_HOLD].set_index(["model", "version"])
            wide["chance at 15 min (mean / p95)"] = (chance.chance_attacks_mean.round(1).astype(str) + " / "
                                                     + chance.chance_attacks_p95.round(0).astype(int).astype(str))
        print(f"\n=== threshold {rule}: attacks caught (of {len(ranges)}) / false-alarm events per day / share of "
              f"normal time under alarm, on the test file ===")
        print(wide.to_string())
    print(f"\nwrote {(OUT_DIR / 'hysteresis.csv').relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
