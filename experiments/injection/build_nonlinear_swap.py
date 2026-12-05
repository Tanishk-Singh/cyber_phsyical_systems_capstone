"""Phase C, test 1: build the nonlinear-swap version of the SWaT Attack file.

What it does (src/ics_tsfm/injection/nonlinear_swap.py explains the swap):
  1. Eligible rows: normal Attack-file rows at least 30 min from any attack
     row (corrected OR original labels), from the file's ends and from the
     82 s recording gap.
  2. Target screen: for every sensor (not actuators), how much a nonlinear
     model explains beyond a linear one, fit on alternate 75-min blocks of the
     eligible rows and scored on the others. Targets: the sensors with a gain
     of at least 0.1 in R^2, a swappable part at least as big as the noise,
     and that are not flat (a sensor that sits still most of the time would
     simply start moving: that is not stealthy). At most 3, biggest gain first.
  3. Segments: 10 each of 2, 10 and 30 minutes, at least 30 min apart, placed
     by a fixed seed; targets take turns within each length.
  4. The swap, per segment, with a donor block at least 2 h away; the
     nonlinear part as a 601 s moving average, the edges faded over half the
     segment (at most 300 s), values clipped to the sensor's normal range.
  5. Acceptance checks (printed and saved; a failed check is flagged, the
     data is still written so the failure can be inspected; 2-minute
     segments are expected to fail smoothness, see smoothed_nonlinear_part):
       marginal     the injected values are no further from the sensor's
                    normal distribution than the original values of the same
                    rows (KS distance, tolerance 0.05)
       smoothness   99th percentile of the step size within 25% of the
                    original's, largest step no bigger than any normal step
       oracle       the decomposition's own residual separates injected rows
                    from normal ones (ROC-AUC at least 0.75)
     The fourth check, linear blindness (plain and windowed PCA near chance),
     needs the PCA scores: evaluate_nonlinear_swap.py reports it.
  6. The oracle's scores, as a ranking-only reference model.

Writes (results/ is git-ignored):
  results/injection/nonlinear_swap/test_x.npy       the scaled Attack file with the swaps
  results/injection/nonlinear_swap/is_injected.npy  True inside a segment
  results/injection/nonlinear_swap/real_attack.npy  True on attack rows (either label set)
  results/injection/nonlinear_swap/segments.json    start, end, length, target, donor
  results/injection/nonlinear_swap/screen.csv       the target screen
  results/injection/nonlinear_swap/acceptance.json  the checks
  results/injection/nonlinear_swap/scores/oracle/   val_scores.npy, test_scores.npy, summary.json

Attacker model: by default N is gradient-boosted trees, the same model class
as the cross-sensor detector. --attacker mlp builds N with a 64-64 neural
network instead (a smooth function, where trees are piecewise constant), so
the injection no longer shares the detector's view of the physics; with
--targets and the same seed the segments and donor blocks are the same, and
only the model class changes. Output then goes to nonlinear_swap_mlp/.

Driver lags: by default both parts see the other sensors at the same second
only, so the swap keeps every same-second linear relationship. A tank level is
the running total of its flows, though, and a windowed linear model judged
sensor by sensor saw the original swap through that mass balance (2026-12-04).
--lags 0 10 20 30 40 50 lets both parts use the other sensors' last 50 seconds
(windowed PCA's window), so the swap also keeps every linear relationship
across time that windowed PCA can see. Output then goes to nonlinear_swap_lagged/.

Run from the repo root (about 2 minutes to load the data, then about 1):

    python experiments/injection/build_nonlinear_swap.py
    python experiments/injection/build_nonlinear_swap.py --attacker mlp --targets LIT301 LIT101
    python experiments/injection/build_nonlinear_swap.py --lags 0 10 20 30 40 50 --targets LIT301 LIT101
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

from ics_tsfm.data.swat import is_attack_mask, load_swat_attack, load_swat_normal
from ics_tsfm.data.swat_preprocess import BLOCK_ROWS, is_actuator, prepare_swat
from ics_tsfm.injection import (eligible_rows, fit_decomposition, pick_donor, place_segments, screen_target,
                                smoothed_nonlinear_part, swap_segment)

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "codebase"))
from swat_cycle_analysis import SWAT_DIR  # noqa: E402

INJECTION_DIR = REPO_ROOT / "results" / "injection"
SEED = 0
MARGIN = 30 * 60              # rows between any attack row and an eligible row
LENGTHS = (120, 600, 1800)    # 2, 10 and 30 minutes
PER_LENGTH = 10
SPACING = 30 * 60             # rows between two segments
DONOR_DISTANCE = 2 * 3600     # rows between a segment and its donor block
SMOOTH = 601                  # moving average of the nonlinear part, rows
MAX_BLEND = 300               # edge fade: half the segment, at most this many rows at each end
MIN_GAIN, MIN_SHARE, MAX_FLAT, MAX_TARGETS = 0.1, 1.0, 0.5, 3


def screen(x, columns, eligible_idx, attacker, only=None, lags=(0,)):
    """The target screen on alternate 75-min blocks of the eligible rows
    (only the columns in `only`, if given)."""
    in_fit = (eligible_idx // BLOCK_ROWS) % 2 == 0
    fit, held_out = eligible_idx[in_fit], eligible_idx[~in_fit]
    table = []
    for i, c in enumerate(columns):
        if is_actuator(c) or (only and c not in only):
            continue
        steps = np.diff(x[eligible_idx, i])
        table.append({"column": c, **screen_target(x, i, fit, held_out, nonlinear=attacker, lags=lags),
                      "flat_share": float((steps == 0).mean())})
    table = pd.DataFrame(table).sort_values("gain", ascending=False)
    table["target"] = ((table.gain >= MIN_GAIN) & (table.nonlinear_share >= MIN_SHARE)
                       & (table.flat_share < MAX_FLAT))
    table.loc[table.index[table.target.cumsum() > MAX_TARGETS], "target"] = False
    return table


def acceptance(y_orig, y_new, segments, reference, oracle_scores, normal_rows):
    """The three automated checks for one group of segments of one target."""
    rows = np.concatenate([np.arange(s, e) for s, e in segments])
    ks_new = ks_2samp(y_new[rows], y_orig[reference]).statistic
    ks_old = ks_2samp(y_orig[rows], y_orig[reference]).statistic
    # steps from the row before each segment to the row after it, so both edge steps count
    step_new = np.abs(np.concatenate([np.diff(y_new[s - 1:e + 1]) for s, e in segments]))
    step_old = np.abs(np.concatenate([np.diff(y_orig[s - 1:e + 1]) for s, e in segments]))
    max_normal_step = np.abs(np.diff(y_orig))[reference[:-1]].max()
    auc = roc_auc_score(np.r_[np.zeros(len(normal_rows)), np.ones(len(rows))],
                        np.r_[oracle_scores[normal_rows], oracle_scores[rows]])
    checks = {
        "marginal": {"ks_injected": float(ks_new), "ks_original": float(ks_old),
                     "pass": bool(ks_new <= ks_old + 0.05)},
        "smoothness": {"step_p99_injected": float(np.percentile(step_new, 99)),
                       "step_p99_original": float(np.percentile(step_old, 99)),
                       "step_max_injected": float(step_new.max()), "step_max_normal": float(max_normal_step),
                       "pass": bool(np.percentile(step_new, 99) <= 1.25 * np.percentile(step_old, 99)
                                    and step_new.max() <= max_normal_step)},
        "oracle": {"roc_auc": float(auc), "pass": bool(auc >= 0.75)},
    }
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--attacker", choices=("gbt", "mlp"), default="gbt", help="model class of N")
    parser.add_argument("--targets", nargs="+", help="use these targets instead of the screen's choice")
    parser.add_argument("--lags", nargs="+", type=int, default=[0],
                        help="driver lags in rows (seconds) for both parts, e.g. 0 10 20 30 40 50")
    args = parser.parse_args()
    lags = tuple(args.lags)
    out_dir = INJECTION_DIR / ("nonlinear_swap" + ("" if args.attacker == "gbt" else f"_{args.attacker}")
                                + ("" if lags == (0,) else "_lagged"))

    print("Loading SWaT and running Step 3 preprocessing...")
    attack_df = load_swat_attack(SWAT_DIR)
    split = prepare_swat(load_swat_normal(SWAT_DIR), attack_df)
    real_attack = split.test_is_attack | is_attack_mask(attack_df).to_numpy()
    x = split.test
    eligible = eligible_rows(real_attack, split.test_timestamps, MARGIN)
    print(f"{eligible.sum():,} eligible rows (normal, at least {MARGIN // 60} min from any attack)")

    table = screen(x, split.columns, np.flatnonzero(eligible), args.attacker, args.targets, lags)
    print(f"\nTarget screen, attacker model {args.attacker} (R^2 on held-out eligible blocks):")
    print(table.to_string(index=False, float_format="%.3f"))
    targets = args.targets or table.column[table.target].tolist()
    if not targets:
        raise RuntimeError("no sensor passed the target screen")
    print(f"targets: {targets}")

    rng = np.random.default_rng(SEED)
    lengths = [n for n in LENGTHS for _ in range(PER_LENGTH)]
    placed = place_segments(eligible, lengths, SPACING, rng)
    near_segment = np.zeros(len(x), bool)
    for s, e in placed:
        near_segment[max(0, s - SMOOTH):e + SMOOTH] = True
    fit_rows = np.flatnonzero(eligible & ~near_segment)

    x_new = x.copy()
    is_injected = np.zeros(len(x), bool)
    segments, per_target = [], {}
    for t_name in targets:
        t = split.columns.index(t_name)
        dec = fit_decomposition(x, t, fit_rows, seed=SEED, nonlinear=args.attacker, lags=lags)
        nl = smoothed_nonlinear_part(dec, x, SMOOTH)
        value_range = (x[fit_rows, t].min(), x[fit_rows, t].max())
        per_target[t_name] = (t, dec, nl, value_range)
    # targets take turns within each length
    turn = {n: 0 for n in LENGTHS}
    for (s, e), n in zip(placed, lengths):
        t_name = targets[turn[n] % len(targets)]
        turn[n] += 1
        t, dec, nl, value_range = per_target[t_name]
        donor = pick_donor(eligible, (s, e), DONOR_DISTANCE, rng)
        x_new[s:e, t] = swap_segment(x[:, t], nl, (s, e), donor, value_range, min(MAX_BLEND, n // 2))
        is_injected[s:e] = True
        segments.append({"start": int(s), "end": int(e), "length_s": int(n), "target": t_name, "donor": donor})
    segments.sort(key=lambda d: d["start"])
    for i, seg in enumerate(segments, 1):
        seg["segment"] = i

    # the oracle: the largest of the targets' residuals, each in units of its spread on the fit rows
    val_rows = np.flatnonzero(split.is_val)
    oracle_test, oracle_val = [], np.full(len(split.normal), np.nan)
    val_parts = []
    for _, dec, _, _ in per_target.values():
        resid = np.abs(dec.residual(x_new, np.arange(len(x))))
        spread = resid[fit_rows].std()
        oracle_test.append(resid / spread)
        val_parts.append(np.abs(dec.residual(split.normal, val_rows)) / spread)
    oracle_test = np.max(oracle_test, axis=0)
    oracle_val[val_rows] = np.max(val_parts, axis=0)

    normal_rows = np.flatnonzero(eligible & ~near_segment)
    checks = {}
    for t_name, (t, _, _, _) in per_target.items():
        for n in LENGTHS:
            group = [(d["start"], d["end"]) for d in segments if d["target"] == t_name and d["length_s"] == n]
            if group:
                checks[f"{t_name} {n // 60} min"] = acceptance(x[:, t], x_new[:, t], group, fit_rows,
                                                               oracle_test, normal_rows)
    print("\nAcceptance checks:")
    for name, c in checks.items():
        m, sm, o = c["marginal"], c["smoothness"], c["oracle"]
        print(f"  {name:14s} marginal KS {m['ks_injected']:.3f} vs original {m['ks_original']:.3f} "
              f"[{'ok' if m['pass'] else 'FAIL'}] | step p99 {sm['step_p99_injected']:.4f} vs "
              f"{sm['step_p99_original']:.4f}, max {sm['step_max_injected']:.4f} vs normal max "
              f"{sm['step_max_normal']:.4f} [{'ok' if sm['pass'] else 'FAIL'}] | oracle ROC-AUC "
              f"{o['roc_auc']:.3f} [{'ok' if o['pass'] else 'FAIL'}]")

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "test_x.npy", x_new)
    np.save(out_dir / "is_injected.npy", is_injected)
    np.save(out_dir / "real_attack.npy", real_attack)
    table.to_csv(out_dir / "screen.csv", index=False)
    (out_dir / "segments.json").write_text(json.dumps(segments, indent=2))
    (out_dir / "acceptance.json").write_text(json.dumps(checks, indent=2))
    oracle_dir = out_dir / "scores" / "oracle"
    oracle_dir.mkdir(parents=True, exist_ok=True)
    np.save(oracle_dir / "val_scores.npy", oracle_val)
    np.save(oracle_dir / "test_scores.npy", oracle_test)
    (oracle_dir / "summary.json").write_text(json.dumps({
        "model": "Oracle (attacker's decomposition)", "ranking_only": True, "targets": targets,
        "note": "fit on normal Attack-file rows away from the segments; its threshold means nothing"}, indent=2))
    (out_dir / "summary.json").write_text(json.dumps({
        "attacker": args.attacker, "lags": list(lags), "seed": SEED, "margin_rows": MARGIN, "lengths_s": LENGTHS, "per_length": PER_LENGTH,
        "spacing_rows": SPACING, "donor_distance_rows": DONOR_DISTANCE, "smooth_rows": SMOOTH,
        "max_blend_rows": MAX_BLEND, "targets": targets, "eligible_rows": int(eligible.sum()),
        "fit_rows": int(len(fit_rows)), "injected_rows": int(is_injected.sum()),
        "all_checks_pass": all(c[k]["pass"] for c in checks.values() for k in c)}, indent=2))
    print(f"\n{len(segments)} segments, {is_injected.sum():,} injected rows; wrote {out_dir.relative_to(REPO_ROOT)}/")


if __name__ == "__main__":
    main()
