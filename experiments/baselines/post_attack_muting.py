"""Muting alarms after an attack: two versions, one honest comparison.

After an attack the plant takes a while to settle (for the drift-recentred
cross-sensor detector at a 2/day label-free budget, 65% of its false-alarm
events start within 30 minutes after an attack ends). Two ways to mute them:

  V1 recovery view (EVALUATION ONLY)
     normal rows within `mute` after a labelled attack ends are left out of
     the count. Uses the attack labels, so it changes what is counted, not
     what the detector does: the 'stabilising' view of the ablation plan.
     Thresholds stay label-free (validation has no attacks, so V1 does not
     change them).
  V2 refractory period (DEPLOYABLE, LABEL-FREE)
     after each reported alarm starts, alarms starting within the next
     `mute` rows are not reported (src/ics_tsfm/detect/rule.py,
     mute_after_alarm); thresholds are calibrated on validation with the
     same muting. Its cost is counted: attacks that are detected without
     muting but missed with it.

Fixed before running (2026-12-03): mute 30 min (headline) and 40 min
(sensitivity), 0 as the reference; label-free thresholds B6 and budgets of
1, 2 and 5 events per day; every simple baseline and the cross-sensor
detector, A0 and A2 recentred where per-sensor errors exist; the rows every
version can score. Read the share of normal time under alarm next to the
event count (hysteresis_alarms.py shows why).

Writes results/baselines_compare/post_attack_muting.csv. Run from the repo
root:

    python experiments/baselines/post_attack_muting.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ics_tsfm.data.split import assign_blocks
from ics_tsfm.data.swat_corrections import CORRECTED_ATTACK_RANGES
from ics_tsfm.data.swat_preprocess import BLOCK_ROWS, VAL_SHARE
from ics_tsfm.detect.rule import DEFAULT_PERSISTENCE, alarms, events, mute_after_alarm, zero_alarm_threshold
from ics_tsfm.metrics.alarms import score_alarms

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hysteresis_alarms import OUT_DIR, SPLIT_SEED, validation_only, variants  # noqa: E402

MUTES = {"none": 0, "30 min": 1800, "40 min": 2400}
BUDGETS = (1, 2, 5)


def muted_alarms(scores, tau, mute):
    return mute_after_alarm(alarms(scores, tau, DEFAULT_PERSISTENCE), mute)


def budget_thresholds(val, mute, budgets):
    """{budget: smallest tau whose validation events (muted the same way), and
    those of every larger tau, stay within budget}."""
    v = validation_only(val, max(1, mute + 1))     # a mute cannot carry over into the next validation block
    finite = v[np.isfinite(v)]
    taus = np.unique(np.r_[np.quantile(finite, np.linspace(0.99, 1.0, 2001)), finite.max()])
    counts = np.array([len(events(muted_alarms(v, t, mute))) for t in taus])
    worst_above = np.maximum.accumulate(counts[::-1])[::-1]
    days = len(finite) / 3600 / 24
    return {b: float(taus[np.flatnonzero(worst_above <= b * days)[0]]) if (worst_above <= b * days).any()
            else float(finite.max()) for b in budgets}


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
    recovery = {}
    for name, mute in MUTES.items():
        window = np.zeros(n, bool)
        for _, end, _ in CORRECTED_ATTACK_RANGES:
            window[end:end + mute] = True
        recovery[name] = window & ~is_attack            # a following attack's own rows stay counted
    print(f"{len(series)} model versions; {scored.sum():,} rows, {len(ranges)} attacks; mutes {list(MUTES)}")

    rows = []
    for (name, version), (normal, test) in series.items():
        val = np.where(is_val, normal, np.nan)
        test_scored = np.where(scored, test, np.nan)
        for mute_name, mute in MUTES.items():
            plain_rules = {"B6": zero_alarm_threshold(val, w=1),
                           **{f"{b}/day": t for b, t in budget_thresholds(val, 0, BUDGETS).items()}}
            v2_rules = {"B6": plain_rules["B6"],
                        **{f"{b}/day": t for b, t in budget_thresholds(val, mute, BUDGETS).items()}}
            for rule in plain_rules:
                # V1: plain alarms, recovery rows left out of the count
                alarm = alarms(test_scored, plain_rules[rule], DEFAULT_PERSISTENCE)
                keep = scored & ~recovery[mute_name]
                ev1 = score_alarms(alarm, is_attack, keep, ranges)
                # V2: refractory muting, calibrated with the same muting
                alarm2 = muted_alarms(test_scored, v2_rules[rule], mute)
                ev2 = score_alarms(alarm2, is_attack, scored, ranges)
                plain_hit = {a["attack"] for a in score_alarms(alarms(test_scored, v2_rules[rule], DEFAULT_PERSISTENCE),
                                                                is_attack, scored, ranges)["per_attack"] if a["detected"]}
                v2_hit = {a["attack"] for a in ev2["per_attack"] if a["detected"]}
                rows.append({"model": name, "version": version, "mute": mute_name, "rule": rule,
                             "V1_attacks": ev1["attacks_detected"], "V1_fa_per_day": ev1["false_alarm_events_per_day"],
                             "V1_normal_time_alarmed": float(alarm[keep & ~is_attack].mean()),
                             "V2_tau": v2_rules[rule], "V2_attacks": ev2["attacks_detected"],
                             "V2_fa_per_day": ev2["false_alarm_events_per_day"],
                             "V2_normal_time_alarmed": float(alarm2[scored & ~is_attack].mean()),
                             "V2_attacks_lost_to_muting": len(plain_hit - v2_hit), "attacks_total": len(ranges)})
        print(f"  {name} {version}: done", flush=True)

    table = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_DIR / "post_attack_muting.csv", index=False)
    pd.set_option("display.width", 260)
    for rule in ("B6", "2/day", "5/day"):
        part = table[table.rule == rule]
        for label, prefix in (("V1 recovery view (evaluation only)", "V1"), ("V2 refractory period (deployable)", "V2")):
            cell = (part[f"{prefix}_attacks"].astype(str) + " / " + part[f"{prefix}_fa_per_day"].round(1).astype(str)
                    + " / " + (100 * part[f"{prefix}_normal_time_alarmed"]).round(1).astype(str) + "%")
            if prefix == "V2":
                cell = cell + " (-" + part["V2_attacks_lost_to_muting"].astype(str) + ")"
            wide = part.assign(cell=cell).pivot_table(index=["model", "version"], columns="mute", values="cell",
                                                      aggfunc="first")[list(MUTES)]
            print(f"\n=== {rule}, {label}: attacks (of {len(ranges)}) / false-alarm events per day / normal time alarmed"
                  + (" (attacks lost to muting)" if prefix == "V2" else "") + " ===")
            print(wide.to_string())
    print(f"\nwrote {(OUT_DIR / 'post_attack_muting.csv').relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
