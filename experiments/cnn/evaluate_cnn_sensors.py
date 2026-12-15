"""One-sensor CNN, the gap test: does hiding the target's recent values help the CNN?

Evaluates the three steps of run_swat_cnn_sensors.py, three seeds each, next
to the cross-sensor detector W2 (linear) and windowed and plain PCA, exactly
as evaluate_chronos2_gapped.py evaluates gapped Chronos-2 (the same rows for
every model, label-free thresholds, both swap files, VUS-PR):

  step 0  the original CNN (one network, all 36 columns out), rescored per
          sensor as W2
  step 1  one CNN per sensor, nothing hidden (newest own value 1 s old)
  step 2  one CNN per sensor, gapped (newest own value 30 s old)
  step 3  one CNN per sensor, W2's window: the other columns over the last
          60 s and at the judged second, its own values 30 to 60 s old

Steps 0-2 read 200 s; every step has the original CNN's training and scores
a row by its largest standardised error over the 17 sensors. A step not run
yet is skipped. Ends with the seed means.

Writes results/baselines_compare/cnn_sensors.csv and cnn_sensors_vus.csv.
Run from the repo root (about 20 minutes on the laptop):

    python experiments/cnn/evaluate_cnn_sensors.py
"""
import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "experiments" / "tsfm"))
from evaluate_chronos2_gapped import REFERENCES, evaluate  # noqa: E402

SEEDS = (0, 1, 2)
STEPS = {"cnn_original_h200": "CNN 0: original", "cnn_sensors_standard_h200": "CNN 1: one per sensor, no gap",
         "cnn_sensors_gapped_h200": "CNN 2: one per sensor, gap",
         "cnn_sensors_matched_h60": "CNN 3: one per sensor, W2's window"}


def models():
    out = {f"{slug}_seed{s}": f"{label}, seed {s}" for slug, label in STEPS.items() for s in SEEDS}
    return {**out, **REFERENCES}


def step(model):
    return model.rsplit(", seed", 1)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=2, help="VUS-PR processes (about 2 GB each)")
    args = parser.parse_args()
    table, vus_table = evaluate(models(), "cnn_sensors", args.workers)

    standard = table[(table.variant == "A0 shared") & (table.rule == "2/day")].set_index("model")
    summary = vus_table.join(standard[["real_attacks_caught", "false_alarms_per_day", "swap_real_detections",
                                       "swap_paired_auc", "swap_lagged_paired_auc"]])
    summary.index = summary.index.map(step)
    grouped = summary.groupby(level=0, sort=False)
    print("\nSeed means of the standard score (A0 shared): VUS-PR, then the 2/day budget and the swaps")
    print(grouped.mean().round(3).to_string())
    print("\nSeed range of VUS-PR (min, max)")
    print(grouped[["all", "no28"]].agg(["min", "max"]).round(3).to_string())


if __name__ == "__main__":
    main()
