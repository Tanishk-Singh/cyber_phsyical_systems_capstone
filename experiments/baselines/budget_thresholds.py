"""Label-free thresholds at a false-alarm budget: does the matched-budget lead survive?

compare_baselines.py showed each model's POTENTIAL at a false-alarm budget,
choosing the threshold with test labels. This sets the threshold WITHOUT any
labels, the way an operator could: from validation (benign) scores only,
tau is the lowest threshold at which validation produces at most the budget's
false-alarm events per day (w = 10, as everywhere). Written out:

    tau_b = the smallest tau such that every tau' >= tau gives at most
            b * (validation hours / 24) alarm events on validation

(validation has no attacks, so every alarm there is false; requiring it for
all larger tau too keeps the rule monotone, since merging alarm runs can
lower the event count at a lower tau). Budgets fixed in advance: 1, 2 and 5
events per day. With 26.25 h of validation that allows 1, 2 and 5 events.
The Step B6 rule (tau = the highest validation score) is the strict
reference.

Then each model is applied unchanged to the Attack file: attacks caught and
false-alarm events per day there. If a model's test false alarms stay near
the budget and it catches more attacks, its matched-budget advantage is real
practical value, reached without labels.

Writes results/baselines_compare/budget_thresholds.csv. Run from the repo
root after compare_baselines.py's inputs exist:

    python experiments/baselines/budget_thresholds.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ics_tsfm.data.swat_corrections import CORRECTED_ATTACK_RANGES
from ics_tsfm.detect.rule import DEFAULT_PERSISTENCE, alarms, events, zero_alarm_threshold
from ics_tsfm.metrics.alarms import score_alarms

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_baselines import MODELS, OUT_DIR, RESULTS  # noqa: E402

BUDGETS = (1, 2, 5)


def validation_only(val):
    """The validation scores alone, one NaN between blocks that were not
    adjacent: the same alarm events as the full series (a NaN breaks an alarm
    run there too), on a fifth of the rows."""
    rows = np.flatnonzero(np.isfinite(val))
    breaks = np.flatnonzero(np.diff(rows) > 1) + 1
    return np.insert(val[rows], breaks, np.nan)


def validation_events(val, tau):
    """False-alarm events on the validation rows at threshold tau (val from validation_only)."""
    return len(events(alarms(val, tau, DEFAULT_PERSISTENCE)))


def budget_thresholds(val, budgets):
    """{budget: smallest tau whose validation alarm events, and those of every
    larger tau, stay within the budget (events per day x validation days)}."""
    val = validation_only(val)
    finite = val[np.isfinite(val)]
    taus = np.unique(np.r_[np.quantile(finite, np.linspace(0.99, 1.0, 2001)), finite.max()])
    counts = np.array([validation_events(val, t) for t in taus])
    worst_above = np.maximum.accumulate(counts[::-1])[::-1]       # max over this tau and every larger one
    days = len(finite) / 3600 / 24
    out = {}
    for b in budgets:
        ok = np.flatnonzero(worst_above <= b * days)
        out[b] = float(taus[ok[0]]) if len(ok) else float(finite.max())
    return out


def main():
    found = {m: f for m, f in MODELS.items() if (RESULTS / f / "test_scores.npy").exists()}
    scores = {m: (np.load(RESULTS / f / "val_scores.npy"), np.load(RESULTS / f / "test_scores.npy"))
              for m, f in found.items()}
    n = len(next(iter(scores.values()))[1])
    is_attack = np.zeros(n, bool)
    for start, end, _ in CORRECTED_ATTACK_RANGES:
        is_attack[start:end] = True
    scored = np.logical_and.reduce([~np.isnan(t) for _, t in scores.values()])
    ranges = [r for r in CORRECTED_ATTACK_RANGES if scored[r[0]:r[1]].any()]
    val_days = np.isfinite(next(iter(scores.values()))[0]).sum() / 3600 / 24
    print(f"{len(found)} models; validation {val_days * 24:.2f} h; budgets {BUDGETS} events/day "
          f"(= {[int(b * val_days) for b in BUDGETS]} events allowed on validation)")

    rows = []
    for m, (val, test) in scores.items():
        rules = {"B6 (zero, w=1 max)": zero_alarm_threshold(val, w=1),
                 **{f"{b}/day": t for b, t in budget_thresholds(val, BUDGETS).items()}}
        for rule, tau in rules.items():
            ev = score_alarms(alarms(np.where(scored, test, np.nan), tau, DEFAULT_PERSISTENCE), is_attack, scored,
                              ranges)
            rows.append({"model": m, "rule": rule, "tau": tau,
                         "validation_events": validation_events(validation_only(val), tau),
                         "attacks_detected": ev["attacks_detected"], "attacks_total": ev["attacks_total"],
                         "test_false_alarm_events_per_day": ev["false_alarm_events_per_day"],
                         "point_f1": ev["point_f1"]})
    table = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_DIR / "budget_thresholds.csv", index=False)
    pd.set_option("display.width", 250)
    wide = table.pivot_table(index="model", columns="rule", values=["attacks_detected",
                                                                    "test_false_alarm_events_per_day"],
                             aggfunc="first")
    order = ["B6 (zero, w=1 max)"] + [f"{b}/day" for b in BUDGETS]
    print("\nattacks caught (of %d) / false-alarm events per day ON THE TEST FILE, threshold set label-free:"
          % len(ranges))
    for m in found:
        cells = [f"{int(wide.loc[m, ('attacks_detected', r)]):>2d} / {wide.loc[m, ('test_false_alarm_events_per_day', r)]:5.2f}"
                 for r in order]
        print(f"  {m:22s} " + "   ".join(f"{r}: {c}" for r, c in zip(order, cells)))
    print(f"\nwrote {(OUT_DIR / 'budget_thresholds.csv').relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
