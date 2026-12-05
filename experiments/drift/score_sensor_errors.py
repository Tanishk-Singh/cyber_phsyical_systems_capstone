"""Drift ablation, step 1: save every model's errors per sensor.

The earlier runs saved one score per row (the errors already combined), so
per-sensor recentring (src/ics_tsfm/detect/recentre.py) cannot be applied to
them. This reruns each model's scoring, unchanged (same fitted or saved
models, same settings, same fallback thresholds), and keeps the errors per
sensor, on three files:

  normal   every row of the Normal file a model can score, training rows
           included: a validation row's baseline reaches back over the
           75-minute blocks into the training rows before it
  attack   the original Attack file (real attacks; Step B6's data)
  swap     the nonlinear-swap Attack file (results/injection/nonlinear_swap/)

Models (how each combines its per-sensor errors into its score):
  pca          plain and windowed PCA (sum), refit, deterministic
  cnn          the 3 saved CNN seeds (mean)
  cross_sensor the fair cross-sensor detector, its 17 sensors (max)
  controls     last value and context mean, joint, plain and clamped
               Forecast Fallback, 128x32 and 64x16 (mean); CPU
  chronos2     Chronos-2 joint and alone, plain, and joint clamped Forecast
               Fallback, 128x32 and 64x16 (mean); GPU, run on the lab PC

The fallback runs now cover the Normal file as one long run (validation and
training rows together) instead of one run per validation block, so their
validation scores differ from Step B5's; the ablation compares recentred and
not recentred versions of THESE runs, so the comparison stays like for like.

Writes results/drift/sensor_errors/<model>/{normal,attack,swap}.npy (float32,
(rows of the file, sensors), NaN = not scored) and summary.json (combine rule,
columns, the earlier run the combined errors must reproduce). A model whose
summary.json exists is skipped.

Run from the repo root:

    python experiments/drift/score_sensor_errors.py                     # pca cnn cross_sensor controls
    python experiments/drift/score_sensor_errors.py --parts chronos2    # lab PC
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
from ics_tsfm.data.windows import contiguous_anchors
from ics_tsfm.models.cnn import CNNDetector
from ics_tsfm.models.cross_sensor import CrossSensorDetector
from ics_tsfm.models.pca import PCADetector
from ics_tsfm.models.tsfm import ContextMeanForecaster, ForecastDetector, LastValueForecaster

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "experiments" / "tsfm"))
import run_swat_chronos2 as plain  # noqa: E402
import run_swat_chronos2_ff as ff  # noqa: E402
from run_swat_chronos2 import SWAT_DIR  # noqa: E402

RESULTS = REPO_ROOT / "results"
OUT_DIR = RESULTS / "drift" / "sensor_errors"
SWAP_X = RESULTS / "injection" / "nonlinear_swap" / "test_x.npy"
SETTINGS = [(128, 32), (64, 16)]
CONTROLS = {"last_value": ("Last value", LastValueForecaster),
            "context_mean": ("Context mean", ContextMeanForecaster)}
PARTS = ("pca", "cnn", "cross_sensor", "controls", "chronos2")


def rel(path):
    return Path(path).relative_to(REPO_ROOT).as_posix()


class Files:
    """The three files every model is scored on, and the rows it can score
    in each for a given history."""

    def __init__(self, split, swap_x=SWAP_X, swap_only=False):
        self.split = split
        swap = np.load(swap_x)
        if swap.shape != split.test.shape:
            raise ValueError("the swap file does not match the Attack file; rebuild it")
        self.x = {"swap": swap} if swap_only else {"normal": split.normal, "attack": split.test, "swap": swap}
        self.timestamps = {"normal": split.normal_timestamps, "attack": split.test_timestamps,
                           "swap": split.test_timestamps}

    def rows(self, name, history):
        return np.flatnonzero(contiguous_anchors(self.timestamps[name], history))


def save(files, slug, name, combine, columns, errors, source, started, **info):
    """errors: {file: (rows, per-sensor errors)}; written one row per row of the file."""
    out = OUT_DIR / slug
    out.mkdir(parents=True, exist_ok=True)
    for file, (rows, e) in errors.items():
        full = np.full((len(files.x[file]), e.shape[1]), np.nan, np.float32)
        full[rows] = e
        np.save(out / (f"swap_{SWAP_TAG}.npy" if SWAP_TAG else f"{file}.npy"), full)
    if not SWAP_TAG:     # another swap file adds its errors beside the model's own files
        (out / "summary.json").write_text(json.dumps({
            "model": name, "combine": combine, "columns": columns, "source": source,
            "minutes": (time.perf_counter() - started) / 60, **info}, indent=2))
    print(f"  {name}: done ({(time.perf_counter() - started) / 60:.1f} min)", flush=True)


SWAP_TAG = None     # set by --swap-dir: score only that swap file, saved as swap_<tag>.npy


def done(slug):
    if SWAP_TAG:
        return (OUT_DIR / slug / f"swap_{SWAP_TAG}.npy").exists()
    return (OUT_DIR / slug / "summary.json").exists()


def run_pca(files):
    split = files.split
    for slug, name, window, src in (("pca_plain", "Plain PCA", 1, "plain"),
                                    ("pca_windowed_w50", "Windowed PCA (w=50)", 50, "windowed_w50")):
        if done(slug):
            continue
        started = time.perf_counter()
        det = PCADetector(window=window)
        det.fit(split.normal, split.anchors(det.history)[0])
        errors = {f: (r, det.sensor_errors(files.x[f], r)) for f in files.x
                  for r in [files.rows(f, det.history)]}
        save(files, slug, name, "sum", split.columns, errors, f"results/pca/{src}", started, k=det.k_)


def run_cnn(files):
    split = files.split
    for seed in (0, 1, 2):
        slug, src = f"cnn_seed{seed}", RESULTS / "cnn" / f"seed{seed}"
        if done(slug):
            continue
        started = time.perf_counter()
        det = CNNDetector.load(src / "model.pt", split.normal.shape[1])
        errors = {f: (r, det.sensor_errors(files.x[f], r)) for f in files.x
                  for r in [files.rows(f, det.history)]}
        save(files, slug, f"CNN seed {seed}", "mean", split.columns, errors, rel(src), started)


def run_cross_sensor(files):
    split = files.split
    if done("cross_sensor"):
        return
    started = time.perf_counter()
    targets = [i for i, c in enumerate(split.columns) if not is_actuator(c)]
    train, val = split.anchors(0)
    det = CrossSensorDetector(targets).fit(split.normal, train, val)
    errors = {f: (r, det.errors(files.x[f], r)) for f in files.x for r in [files.rows(f, 0)]}
    save(files, "cross_sensor", "Cross-sensor (fair oracle)", "max", [split.columns[t] for t in targets], errors,
         "results/cross_sensor", started)


def run_forecaster(files, forecaster, label, slug_prefix, plain_dirs, ff_dir):
    """Per-sensor absolute errors of one forecaster: plain in each mode of
    plain_dirs ({mode: folder of the earlier runs}), and clamped fallback in
    joint mode (thresholds from ff_dir)."""
    split = files.split
    clamp = ff.training_range(split)
    for context, horizon in SETTINGS:
        for mode, folder in plain_dirs.items():
            slug = f"{slug_prefix}_{mode}_{context}x{horizon}"
            if done(slug):
                continue
            started = time.perf_counter()
            det = ForecastDetector(forecaster, context, horizon, joint=(mode == "joint"), verbose=False)
            errors = {f: (r, det.errors(files.x[f], r)) for f in files.x for r in [files.rows(f, context)]}
            save(files, slug, f"{label} {mode} {context}x{horizon}", "mean", split.columns, errors,
                 rel(folder / plain.setting_name(mode, context, horizon, "float32")), started)
        slug = f"{slug_prefix}_ff_clamped_joint_{context}x{horizon}"
        if done(slug):
            continue
        src = ff_dir / plain.setting_name("joint", context, horizon, "float32")
        saved = json.loads((src / "thresholds.json").read_text())
        thresholds = np.array(saved["shared"]), np.array(saved["per_lead"])
        started = time.perf_counter()
        det = ff.detector(forecaster, "joint", context, horizon, thresholds, "clamped", clamp, verbose=False)
        errors = {}
        for f in files.x:
            r = files.rows(f, context)
            pred, _ = det.run(files.x[f], r)
            errors[f] = (r, np.abs(pred.astype(np.float64) - files.x[f][r]))
        save(files, slug, f"{label} FF-clamped joint {context}x{horizon}", "mean", split.columns, errors,
             rel(src / "clamped"), started)


def control(cls):
    """A trivial forecaster carrying the attributes the run code reads."""
    forecaster = cls()
    forecaster.dtype, forecaster.batch_size, forecaster.device = "float32", None, "cpu (numpy)"
    return forecaster


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parts", nargs="+", choices=PARTS, default=["pca", "cnn", "cross_sensor", "controls"])
    parser.add_argument("--swap-dir", help="another swap file's folder (e.g. results/injection/nonlinear_swap_lagged): "
                                           "score only that file, saved as swap_<folder suffix>.npy beside each "
                                           "model's existing errors")
    args = parser.parse_args()
    warnings.simplefilter("ignore")
    global SWAP_TAG
    swap_x = SWAP_X
    if args.swap_dir:
        swap_dir = REPO_ROOT / args.swap_dir
        swap_x = swap_dir / "test_x.npy"
        SWAP_TAG = swap_dir.name.removeprefix("nonlinear_swap_") or swap_dir.name
        print(f"Only the swap file {rel(swap_x)}, saved as swap_{SWAP_TAG}.npy")

    print("Loading SWaT and running Step 3 preprocessing...")
    files = Files(prepare_swat(load_swat_normal(SWAT_DIR), load_swat_attack(SWAT_DIR)), swap_x,
                  swap_only=bool(args.swap_dir))
    tsfm = RESULTS / "tsfm"
    if "pca" in args.parts:
        print("\nPCA")
        run_pca(files)
    if "cnn" in args.parts:
        print("\nCNN")
        run_cnn(files)
    if "cross_sensor" in args.parts:
        print("\nCross-sensor")
        run_cross_sensor(files)
    if "controls" in args.parts:
        for key, (label, cls) in CONTROLS.items():
            print(f"\n{label}")
            run_forecaster(files, control(cls), label, key, {"joint": tsfm / "controls" / key},
                           tsfm / "controls" / f"{key}_ff")
    if "chronos2" in args.parts:
        from ics_tsfm.models.tsfm.chronos2 import Chronos2Forecaster
        print("\nChronos-2")
        run_forecaster(files, Chronos2Forecaster(batch_size=144, dtype="float32"), "Chronos-2", "chronos2",
                       {m: tsfm / "chronos2" for m in ("joint", "alone")}, tsfm / "chronos2_ff")
    print(f"\nwrote {rel(OUT_DIR)}/")


if __name__ == "__main__":
    main()
