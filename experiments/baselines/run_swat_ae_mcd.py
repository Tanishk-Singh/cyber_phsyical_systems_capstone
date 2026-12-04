"""Two more simple baselines for SWaT: the autoencoder and MCD.

In TSB-AD (Liu & Paparrizos 2024), the fairest multivariate benchmark found,
a plain autoencoder (0.58) and MCD (0.54) beat PCA (0.45) on SWaT (VUS-PR).
Before claiming the cross-sensor detector beats the strongest simple
baselines, both belong in the comparison (compare_baselines.py):

  ae_fung    Fung et al.'s autoencoder (5 layers, compression 2; their
             SWaT/BATADAL reference), seeds 0, 1, 2
  ae_tsbad   TSB-AD's tuned autoencoder (128-64, batch norm, dropout 0.2,
             weight decay 1e-5), seeds 0, 1, 2
  mcd        robust covariance, support fraction 0.8 (TSB-AD's tuned value)
src/ics_tsfm/models/autoencoder.py and mcd.py give the details and the
deliberate differences from those implementations. All three are point-wise
(history 0) and trained on the same leak-free training rows as every model;
the autoencoders early-stop on the validation rows.

Writes (results/ is git-ignored):
  results/ae/<config>_seed<n>/   model.pt, val_scores.npy, test_scores.npy, summary.json
  results/mcd/                   val_scores.npy, test_scores.npy, summary.json
and, when the nonlinear-swap file exists, each model's scores on it in
results/injection/nonlinear_swap/scores/<model>/ (picked up by
experiments/injection/evaluate_nonlinear_swap.py). Anything already written
is skipped.

Run from the repo root (about 2 minutes to load the data, a few minutes per
autoencoder on a GTX 1660 Ti, about a minute for MCD):

    python experiments/baselines/run_swat_ae_mcd.py
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from ics_tsfm.data.swat import load_swat_attack, load_swat_normal
from ics_tsfm.data.swat_preprocess import prepare_swat
from ics_tsfm.models.autoencoder import AutoencoderDetector
from ics_tsfm.models.mcd import MCDDetector

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "codebase"))
from swat_cycle_analysis import SWAT_DIR  # noqa: E402

RESULTS = REPO_ROOT / "results"
SWAP_DIR = RESULTS / "injection" / "nonlinear_swap"
AE_CONFIGS = {
    "fung": ("AE-Fung", {"layers": 5, "cf": 2.0}),
    "tsbad": ("AE-TSBAD", {"hidden": (128, 64), "batch_norm": True, "dropout": 0.2, "weight_decay": 1e-5}),
}
SEEDS = (0, 1, 2)


def write_scores(out, name, val, test, swap_x, score_fn, rows, **info):
    """Save val/test scores and the summary; also the swap file's scores."""
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "val_scores.npy", val)
    np.save(out / "test_scores.npy", test)
    (out / "summary.json").write_text(json.dumps({"model": name, **info}, indent=2))
    if swap_x is not None:
        swap_out = SWAP_DIR / "scores" / out.relative_to(RESULTS).as_posix().replace("/", "_")
        swap_out.mkdir(parents=True, exist_ok=True)
        np.save(swap_out / "val_scores.npy", val)
        np.save(swap_out / "test_scores.npy", score_fn(swap_x, rows))
        (swap_out / "summary.json").write_text(json.dumps(
            {"model": name, "source": out.relative_to(REPO_ROOT).as_posix()}, indent=2))


def main():
    warnings.simplefilter("ignore")
    print("Loading SWaT and running Step 3 preprocessing...")
    split = prepare_swat(load_swat_normal(SWAT_DIR), load_swat_attack(SWAT_DIR))
    swap_x = np.load(SWAP_DIR / "test_x.npy") if (SWAP_DIR / "test_x.npy").exists() else None
    train, val = split.anchors(0)
    rows = split.test_rows([0])
    y = split.test_is_attack[rows]

    for key, (label, params) in AE_CONFIGS.items():
        for seed in SEEDS:
            out = RESULTS / "ae" / f"{key}_seed{seed}"
            name = f"{label} seed {seed}"
            if (out / "summary.json").exists():
                print(f"{name}: already done, skipped")
                continue
            print(f"\n{name}")
            start = time.perf_counter()
            det = AutoencoderDetector(seed=seed, verbose=False, **params).fit(split.normal, train, val)
            minutes = (time.perf_counter() - start) / 60
            out.mkdir(parents=True, exist_ok=True)
            det.save(out / "model.pt")
            test = det.score_series(split.test, rows)
            write_scores(out, name, det.score_series(split.normal, val), test, swap_x, det.score_series, rows,
                         config=det.config(), epochs_run=len(det.history_), best_epoch=det.best_epoch_,
                         best_val_loss=det.history_[det.best_epoch_ - 1]["val_loss"], train_minutes=minutes,
                         sanity_roc_auc=float(roc_auc_score(y, test[rows])))
            print(f"  {len(det.history_)} epochs (best {det.best_epoch_}), {minutes:.1f} min, "
                  f"sanity ROC-AUC {roc_auc_score(y, test[rows]):.3f}")

    out = RESULTS / "mcd"
    if (out / "summary.json").exists():
        print("MCD: already done, skipped")
    else:
        print("\nMCD")
        start = time.perf_counter()
        det = MCDDetector().fit(split.normal, train)
        test = det.score_series(split.test, rows)
        write_scores(out, "MCD", det.score_series(split.normal, val), test, swap_x, det.score_series, rows,
                     support_fraction=det.support_fraction, max_rows=det.max_rows,
                     constant_columns=[c for c, k in zip(split.columns, det.constant_) if k],
                     minutes=(time.perf_counter() - start) / 60,
                     sanity_roc_auc=float(roc_auc_score(y, test[rows])))
        print(f"  {(time.perf_counter() - start) / 60:.1f} min, sanity ROC-AUC {roc_auc_score(y, test[rows]):.3f}")


if __name__ == "__main__":
    main()
