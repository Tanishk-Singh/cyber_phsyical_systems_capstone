"""Phase C, test 1: score the nonlinear-swap Attack file with every detector.

Every detector is the one from Phases A and B, unchanged: same training,
same thresholds, same settings. Only the Attack file is new, so only its
scores are computed; each model's validation scores (and so its threshold
tau) and the fallback thresholds are read from that model's earlier run:

  pca          plain and windowed PCA, refit (deterministic, 1.5 min)
  cnn          the 3 saved CNN seeds (results/cnn/seed*/model.pt)
  controls     last value and context mean, joint, plain and with clamped
               Forecast Fallback (results/tsfm/controls/)
  chronos2     Chronos-2 joint and alone, plain, and joint with clamped
               Forecast Fallback (results/tsfm/chronos2*/); needs a GPU
  cross_sensor the fair version of the oracle (ics_tsfm.models.cross_sensor):
               every continuous sensor predicted from the other columns,
               fit on Normal-file training rows like every other detector,
               told nothing about the attack; new, so it also scores the
               original Attack file (results/cross_sensor/), the reference
               of its paired AUC (1-2 min, CPU)
Chronos-2 and the controls run at two settings, 128x32 and 64x16. The oracle
was scored by build_nonlinear_swap.py.

Writes results/injection/nonlinear_swap/scores/<model>/{val_scores.npy,
test_scores.npy, summary.json}; a model whose summary.json exists is skipped.

Run from the repo root after build_nonlinear_swap.py:

    python experiments/injection/score_nonlinear_swap.py                    # pca cnn controls cross_sensor ae mcd
    python experiments/injection/score_nonlinear_swap.py --swap-dir results/injection/nonlinear_swap_mlp
    python experiments/injection/score_nonlinear_swap.py --parts chronos2
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

from ics_tsfm.data.swat import load_swat_attack, load_swat_normal
from ics_tsfm.data.swat_preprocess import is_actuator, prepare_swat
from ics_tsfm.models.autoencoder import AutoencoderDetector
from ics_tsfm.models.cnn import CNNDetector
from ics_tsfm.models.cross_sensor import CrossSensorDetector
from ics_tsfm.models.mcd import MCDDetector
from ics_tsfm.models.pca import PCADetector
from ics_tsfm.models.tsfm import ContextMeanForecaster, ForecastDetector, LastValueForecaster

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "experiments" / "tsfm"))
import run_swat_chronos2 as plain  # noqa: E402
import run_swat_chronos2_ff as ff  # noqa: E402
from run_swat_chronos2 import SWAT_DIR  # noqa: E402

RESULTS = REPO_ROOT / "results"
SWAP_DIR = RESULTS / "injection" / "nonlinear_swap"
SCORES = SWAP_DIR / "scores"
SETTINGS = [(128, 32), (64, 16)]
CONTROLS = {"last_value": ("Last value", LastValueForecaster),
            "context_mean": ("Context mean", ContextMeanForecaster)}
PARTS = ("pca", "cnn", "controls", "chronos2", "cross_sensor", "ae", "mcd")
CROSS_SENSOR_DIR = RESULTS / "cross_sensor"
AE_RUNS = {"fung": "AE-Fung", "tsbad": "AE-TSBAD"}    # experiments/baselines/run_swat_ae_mcd.py


def save(slug, name, val, test, **info):
    out = SCORES / slug
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "val_scores.npy", val)
    np.save(out / "test_scores.npy", test)
    (out / "summary.json").write_text(json.dumps({"model": name, **info}, indent=2))
    print(f"  {name}: done ({info.get('minutes', 0):.1f} min)", flush=True)


def done(slug):
    return (SCORES / slug / "summary.json").exists()


def run_pca(split, x):
    for slug, name, window, src in (("pca_plain", "Plain PCA", 1, "plain"),
                                    ("pca_windowed_w50", "Windowed PCA (w=50)", 50, "windowed_w50")):
        if done(slug):
            continue
        start = time.perf_counter()
        det = PCADetector(window=window)
        train, val = split.anchors(det.history)
        det.fit(split.normal, train)
        save(slug, name, det.score_series(split.normal, val),
             det.score_series(x, split.test_rows([det.history])),
             source=f"results/pca/{src}", window=window, k=det.k_, minutes=(time.perf_counter() - start) / 60)


def run_cnn(split, x):
    for seed in (0, 1, 2):
        slug, src = f"cnn_seed{seed}", RESULTS / "cnn" / f"seed{seed}"
        if done(slug):
            continue
        start = time.perf_counter()
        det = CNNDetector.load(src / "model.pt", split.normal.shape[1])
        save(slug, f"CNN seed {seed}", np.load(src / "val_scores.npy"),
             det.score_series(x, split.test_rows([det.history])),
             source=str(src.relative_to(REPO_ROOT)), minutes=(time.perf_counter() - start) / 60)


def run_cross_sensor(split, x):
    slug = "cross_sensor"
    if done(slug):
        return
    start = time.perf_counter()
    targets = [i for i, c in enumerate(split.columns) if not is_actuator(c)]
    train, val = split.anchors(0)
    det = CrossSensorDetector(targets).fit(split.normal, train, val)
    rows = split.test_rows([0])
    val_scores = det.score_series(split.normal, val)
    # the original Attack file: the reference for the paired AUC (and a Phase-A-style run of its own)
    CROSS_SENSOR_DIR.mkdir(parents=True, exist_ok=True)
    np.save(CROSS_SENSOR_DIR / "val_scores.npy", val_scores)
    np.save(CROSS_SENSOR_DIR / "test_scores.npy", det.score_series(split.test, rows))
    info = {"targets": [split.columns[t] for t in targets], "spread_on_validation": det.spread_.tolist()}
    (CROSS_SENSOR_DIR / "summary.json").write_text(json.dumps({"model": "Cross-sensor (fair oracle)", **info},
                                                              indent=2))
    save(slug, "Cross-sensor (fair oracle)", val_scores, det.score_series(x, rows),
         source=str(CROSS_SENSOR_DIR.relative_to(REPO_ROOT)), **info,
         minutes=(time.perf_counter() - start) / 60)


def run_ae(split, x):
    """The saved autoencoders (run_swat_ae_mcd.py), each seed."""
    for key, label in AE_RUNS.items():
        for seed in (0, 1, 2):
            slug, src = f"ae_{key}_seed{seed}", RESULTS / "ae" / f"{key}_seed{seed}"
            if done(slug) or not (src / "model.pt").exists():
                continue
            start = time.perf_counter()
            det = AutoencoderDetector.load(src / "model.pt", split.normal.shape[1])
            save(slug, f"{label} seed {seed}", np.load(src / "val_scores.npy"),
                 det.score_series(x, split.test_rows([0])), source=src.relative_to(REPO_ROOT).as_posix(),
                 minutes=(time.perf_counter() - start) / 60)


def run_mcd(split, x):
    """MCD, refit (deterministic with its seed, about 10 seconds)."""
    if done("mcd"):
        return
    start = time.perf_counter()
    det = MCDDetector().fit(split.normal, split.anchors(0)[0])
    save("mcd", "MCD", np.load(RESULTS / "mcd" / "val_scores.npy"), det.score_series(x, split.test_rows([0])),
         source="results/mcd", minutes=(time.perf_counter() - start) / 60)


def run_forecaster(split, x, forecaster, label, slug_prefix, plain_dirs, ff_dir):
    """Plain (each mode in plain_dirs) and clamped-fallback (joint) scores of
    one forecaster at every setting. plain_dirs: {mode: folder holding that
    mode's earlier runs}; ff_dir: folder holding the fallback runs."""
    clamp = ff.training_range(split)
    for context, horizon in SETTINGS:
        setting = plain.setting_name("joint", context, horizon, "float32")
        _, test_rows = plain.scored_rows(split, context)
        for mode, folder in plain_dirs.items():
            slug = f"{slug_prefix}_{mode}_{context}x{horizon}"
            if done(slug):
                continue
            src = folder / plain.setting_name(mode, context, horizon, "float32")
            start = time.perf_counter()
            det = ForecastDetector(forecaster, context, horizon, joint=(mode == "joint"), verbose=False)
            save(slug, f"{label} {mode} {context}x{horizon}", np.load(src / "val_scores.npy"),
                 det.score_series(x, test_rows), source=str(src.relative_to(REPO_ROOT)),
                 minutes=(time.perf_counter() - start) / 60)
        slug = f"{slug_prefix}_ff_clamped_joint_{context}x{horizon}"
        if done(slug):
            continue
        src = ff_dir / setting
        saved = json.loads((src / "thresholds.json").read_text())
        thresholds = np.array(saved["shared"]), np.array(saved["per_lead"])
        start = time.perf_counter()
        det = ff.detector(forecaster, "joint", context, horizon, thresholds, "clamped", clamp, verbose=False)
        pred, fallback = det.run(x, test_rows)
        save(slug, f"{label} FF-clamped joint {context}x{horizon}", np.load(src / "clamped" / "val_scores.npy"),
             ff.row_scores(len(x), test_rows, pred, x), source=str(src.relative_to(REPO_ROOT)),
             rows_with_fallback=float(fallback.any(axis=1).mean()), minutes=(time.perf_counter() - start) / 60)


def main():
    global SWAP_DIR, SCORES
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parts", nargs="+", choices=PARTS,
                        default=["pca", "cnn", "controls", "cross_sensor", "ae", "mcd"])
    parser.add_argument("--swap-dir", default=str(SWAP_DIR.relative_to(REPO_ROOT)),
                        help="the injected file's folder, e.g. results/injection/nonlinear_swap_mlp")
    args = parser.parse_args()
    warnings.simplefilter("ignore")
    SWAP_DIR = REPO_ROOT / args.swap_dir
    SCORES = SWAP_DIR / "scores"
    print(f"Injected file: {SWAP_DIR.relative_to(REPO_ROOT)}")

    print("Loading SWaT and running Step 3 preprocessing...")
    split = prepare_swat(load_swat_normal(SWAT_DIR), load_swat_attack(SWAT_DIR))
    x = np.load(SWAP_DIR / "test_x.npy")
    if x.shape != split.test.shape:
        raise ValueError(f"test_x.npy is {x.shape}, the Attack file is {split.test.shape}")
    changed = np.flatnonzero((x != split.test).any(axis=1))
    print(f"  injected Attack file: {len(changed):,} rows differ from the original")

    if "pca" in args.parts:
        print("\nPCA")
        run_pca(split, x)
    if "cnn" in args.parts:
        print("\nCNN")
        run_cnn(split, x)
    if "controls" in args.parts:
        for key, (label, cls) in CONTROLS.items():
            print(f"\n{label}")
            folder = RESULTS / "tsfm" / "controls"
            run_forecaster(split, x, plain_control(cls), label, key, {"joint": folder / key},
                           folder / f"{key}_ff")
    if "cross_sensor" in args.parts:
        print("\nCross-sensor (fair oracle)")
        run_cross_sensor(split, x)
    if "ae" in args.parts:
        print("\nAutoencoders")
        run_ae(split, x)
    if "mcd" in args.parts:
        print("\nMCD")
        run_mcd(split, x)
    if "chronos2" in args.parts:
        from ics_tsfm.models.tsfm.chronos2 import Chronos2Forecaster
        print("\nChronos-2")
        run_forecaster(split, x, Chronos2Forecaster(batch_size=144, dtype="float32"), "Chronos-2", "chronos2",
                       {m: RESULTS / "tsfm" / "chronos2" for m in ("joint", "alone")},
                       RESULTS / "tsfm" / "chronos2_ff")


def plain_control(cls):
    """A trivial forecaster carrying the attributes the run code reads."""
    forecaster = cls()
    forecaster.dtype, forecaster.batch_size, forecaster.device = "float32", None, "cpu (numpy)"
    return forecaster


if __name__ == "__main__":
    main()
