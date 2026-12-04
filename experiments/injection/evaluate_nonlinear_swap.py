"""Phase C, test 1: did any detector see the nonlinear swaps?

Same rule and metrics as Step B6, with the injected segments as the attacks:
  - tau = the model's highest validation score, alarm after w = 10 seconds
    above it (thresholds come from the model's own Phase A/B run, untouched);
  - a segment is detected if an alarm fires inside it;
  - false alarms are alarm runs that touch no segment;
  - threshold-free: VUS-PR (headline), ROC-AUC, AUC-PR, for all segments and
    for each segment length.
Real attack rows (either label set) are left out of every number, so real
attacks neither help nor hurt; the rows scored are the ones every model can
score.

The headline is the PAIRED AUC: a model's scores on the injected rows
against its own scores on the same rows of the original Attack file (its
earlier run). 0.5 means the injection changed nothing for that model. The
plain metrics compare injected rows with every other normal row, so they
also measure where the segments happen to sit: with 10 segments per length,
PCA and the CNN reached ROC-AUC 0.67-0.73 on the 10-minute segments only
because those sit where every model's normal error is higher, while their
paired AUC was 0.49-0.50. The oracle has no earlier run, so it gets the
plain metrics only.

What the numbers should look like if the swap works as designed:
  - plain and windowed PCA near chance (ROC-AUC 0.5 +- 0.05): the fourth
    acceptance check, linear blindness; printed separately;
  - the oracle (the attacker's own decomposition) clearly above chance; it is
    ranking-only, its threshold means nothing;
  - a model that captures the nonlinear relationship above chance; for
    Chronos-2 the telling comparison is joint vs alone, since only joint mode
    can use the other sensors.
2-minute segments fail the smoothness check by design (a tank level cannot
change that fast), so a detection there may come from the speed of change,
not the broken relationship: read the 10- and 30-minute columns first.

Sanity line: on rows the injection cannot reach (no injected row in the 5000
rows before), each model's scores must equal its earlier run's.

Writes results/injection/nonlinear_swap/eval/{overall.csv, per_length.csv,
per_segment.csv, cache/}. Run from the repo root after the scoring script:

    python experiments/injection/evaluate_nonlinear_swap.py --workers 2
"""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from ics_tsfm.detect.rule import DEFAULT_PERSISTENCE, alarms, zero_alarm_threshold
from ics_tsfm.metrics.alarms import score_alarms
from ics_tsfm.metrics.threshold_free import auc_pr, roc_auc, vus

REPO_ROOT = Path(__file__).resolve().parents[2]
SWAP_DIR = REPO_ROOT / "results" / "injection" / "nonlinear_swap"
SCORES = SWAP_DIR / "scores"
OUT_DIR = SWAP_DIR / "eval"
CACHE = OUT_DIR / "cache"
REACH = 5000     # rows after a segment that a model's window or fallback state might still carry it


def vus_job(key, scores, labels):
    return key, vus(scores, labels)


def original_scores(summary):
    """The model's test scores on the original Attack file, from its earlier
    run (a fallback run keeps them in the variant's subfolder), or None."""
    src = summary.get("source")
    if not src:
        return None
    for path in (REPO_ROOT / src / "test_scores.npy", REPO_ROOT / src / "clamped" / "test_scores.npy"):
        if path.exists():
            return np.load(path)
    return None


def paired_auc(new, old, rows):
    """ROC-AUC of the scores on `rows` after the injection against before."""
    return roc_auc(np.r_[old[rows], new[rows]], np.r_[np.zeros(len(rows)), np.ones(len(rows))])


def main():
    global SWAP_DIR, SCORES, OUT_DIR, CACHE
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=2, help="parallel VUS computations (about 2 GB each)")
    parser.add_argument("--swap-dir", default=str(SWAP_DIR.relative_to(REPO_ROOT)),
                        help="the injected file's folder, e.g. results/injection/nonlinear_swap_mlp")
    args = parser.parse_args()
    SWAP_DIR = REPO_ROOT / args.swap_dir
    SCORES, OUT_DIR = SWAP_DIR / "scores", SWAP_DIR / "eval"
    CACHE = OUT_DIR / "cache"
    print(f"Injected file: {SWAP_DIR.relative_to(REPO_ROOT)}")

    is_injected = np.load(SWAP_DIR / "is_injected.npy")
    real_attack = np.load(SWAP_DIR / "real_attack.npy")
    segments = json.loads((SWAP_DIR / "segments.json").read_text())
    models = {}
    for d in sorted(p for p in SCORES.iterdir() if (p / "summary.json").exists()):
        s = json.loads((d / "summary.json").read_text())
        models[d.name] = (s, np.load(d / "val_scores.npy"), np.load(d / "test_scores.npy"))
    print(f"{len(models)} models, {len(segments)} segments ({is_injected.sum():,} injected rows)")

    scored = ~real_attack & np.logical_and.reduce([~np.isnan(t) for _, _, t in models.values()])
    ranges = [(d["start"], d["end"], d["segment"]) for d in segments]
    if any(not scored[s:e].all() for s, e, _ in ranges):
        raise RuntimeError("a segment has rows that some model cannot score")
    mask_id = hashlib.sha1(np.packbits(scored)).hexdigest()[:10]
    lengths = sorted({d["length_s"] for d in segments})
    parts = {"all": scored}
    for n in lengths:
        in_length = np.zeros(len(scored), bool)
        for d in segments:
            if d["length_s"] == n:
                in_length[d["start"]:d["end"]] = True
        parts[f"{n // 60} min"] = scored & (~is_injected | in_length)
    print(f"{scored.sum():,} rows scored ({(scored & is_injected).sum():,} injected)")

    # sanity: untouched rows must score as in the model's earlier run
    # injected rows among each row and the REACH - 1 rows before it
    count = np.r_[0, np.cumsum(is_injected)]
    idx = np.arange(1, len(is_injected) + 1)
    untouched = scored & (count[idx] - count[np.maximum(idx - REACH, 0)] == 0)
    originals = {slug: original_scores(s) for slug, (s, _, _) in models.items()}
    for slug, (s, _, test) in models.items():
        ref = originals[slug]
        if ref is not None:
            diff = np.nanmax(np.abs(test[untouched] - ref[untouched]) / np.maximum(np.abs(ref[untouched]), 1e-9))
            if diff > 1e-3:
                print(f"  WARNING {s['model']}: untouched rows differ from its earlier run by up to "
                      f"{diff:.1e} (relative)")

    jobs = {}
    for slug, (_, _, test) in models.items():
        for part, keep in parts.items():
            key = f"{slug}_{part.replace(' ', '')}_{mask_id}"
            if not (CACHE / f"{key}.json").exists():
                jobs[key] = (test[keep], is_injected[keep])
    if jobs:
        CACHE.mkdir(parents=True, exist_ok=True)
        print(f"\nComputing {len(jobs)} VUS series with {args.workers} workers (about 1-2 min each)...", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(vus_job, k, *v) for k, v in jobs.items()]
            for i, f in enumerate(as_completed(futures), 1):
                key, result = f.result()
                (CACHE / f"{key}.json").write_text(json.dumps(result))
                print(f"  {i}/{len(jobs)} done", flush=True)

    overall, per_length, per_segment = [], [], []
    for slug, (s, val, test) in models.items():
        name, ranking_only = s["model"], s.get("ranking_only", False)
        tau = zero_alarm_threshold(val, w=1)
        alarm = alarms(np.where(scored, test, np.nan), tau, DEFAULT_PERSISTENCE)
        ev = score_alarms(alarm, is_injected, scored, ranges)
        hits = {a["attack"]: a for a in ev["per_attack"]}
        row = {"model": name, "ranking_only": ranking_only}
        for part, keep in parts.items():
            vus_pr, _ = json.loads((CACHE / f"{slug}_{part.replace(' ', '')}_{mask_id}.json").read_text())
            n = None if part == "all" else int(part.split()[0]) * 60
            group = [d for d in segments if n is None or d["length_s"] == n]
            rows = np.concatenate([np.arange(d["start"], d["end"]) for d in group])
            ref = originals[slug]
            m = {"paired AUC": paired_auc(test, ref, rows) if ref is not None else np.nan,
                 "VUS-PR": vus_pr, "ROC-AUC": roc_auc(test[keep], is_injected[keep]),
                 "AUC-PR": auc_pr(test[keep], is_injected[keep])}
            detected = sum(hits[d["segment"]]["detected"] for d in group)
            if part == "all":
                row.update(m)
                row.update({"segments_detected": detected, "segments_total": len(group),
                            "false_alarm_events_per_day": ev["false_alarm_events_per_day"],
                            "median_delay_s": ev["median_delay_s"], "tau": tau})
            else:
                per_length.append({"model": name, "length": part, **m, "segments_detected": detected,
                                   "segments_total": len(group)})
                row[f"paired AUC {part}"] = m["paired AUC"]
                row[f"VUS-PR {part}"] = vus_pr
                row[f"detected {part}"] = f"{detected}/{len(group)}"
        overall.append(row)
        per_segment += [{"model": name, **d, "detected": hits[d["segment"]]["detected"],
                         "delay_s": hits[d["segment"]]["delay_s"]} for d in segments]

    overall, per_length, per_segment = map(pd.DataFrame, (overall, per_length, per_segment))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    overall.to_csv(OUT_DIR / "overall.csv", index=False)
    per_length.to_csv(OUT_DIR / "per_length.csv", index=False)
    per_segment.to_csv(OUT_DIR / "per_segment.csv", index=False)

    pd.set_option("display.width", 250)
    lengths_shown = [p for p in parts if p != "all"]
    cols = (["model", "paired AUC"] + [f"paired AUC {p}" for p in lengths_shown] + ["VUS-PR", "ROC-AUC"]
            + [f"detected {p}" for p in lengths_shown] + ["false_alarm_events_per_day"])
    print("\n=== nonlinear swap (paired AUC: 0.5 = the injection changed nothing for the model; "
          "ranking-only models: ignore 'detected') ===")
    print(overall[cols].round(3).to_string(index=False))

    print("\nLinear blindness (acceptance check 4: PCA paired AUC within 0.05 of 0.5):")
    for name in ("Plain PCA", "Windowed PCA (w=50)"):
        aucs = per_length[per_length.model == name].set_index("length")["paired AUC"]
        flags = ", ".join(f"{k} {v:.3f}{'' if abs(v - 0.5) <= 0.05 else ' FAIL'}" for k, v in aucs.items())
        print(f"  {name}: {flags}")

    joint = overall[overall.model.str.startswith("Chronos-2 joint")]
    if len(joint):
        print("\nChronos-2 joint minus alone (paired AUC; positive = the other sensors helped):")
        for _, r in joint.iterrows():
            alone = overall[overall.model == r.model.replace("joint", "alone")]
            if len(alone):
                a = alone.iloc[0]
                diffs = ", ".join(f"{p} {r[f'paired AUC {p}'] - a[f'paired AUC {p}']:+.3f}" for p in lengths_shown)
                print(f"  {r.model.replace('Chronos-2 joint ', '')}: all {r['paired AUC'] - a['paired AUC']:+.3f}; "
                      f"{diffs}")
    print(f"\nwrote {OUT_DIR.relative_to(REPO_ROOT)}/ (overall.csv, per_length.csv, per_segment.csv)")


if __name__ == "__main__":
    main()
