"""Did the gap help the CNN? One CNN per sensor, with and without the gap.

Afjal's input-versus-architecture test for a deep model, agreed with Tanishk
on 2026-12-14. A chain in which every step changes one thing (see
src/ics_tsfm/models/cnn/sensor.py):

    step 0  original   the Phase A CNN (every column in, every column out),
                       its 17 sensors scored like W2: free, laptop
    step 1  standard   the same network, one per sensor, nothing hidden
    step 2  gapped     the same, with the sensor's own last 29 s hidden: its
                       newest visible value is 30 s old, as W2's own lag 30

Steps 1 and 2 differ only in the gap, so they answer "did the gap help the
CNN?"; step 1 against step 0 shows what predicting one sensor at a time does
on its own. Everything else is the original's: 8 conv layers x 32 filters,
history 200 (rows [i - 200, i), nothing at row i), the same leak-free
training windows, Adam, batch 512, early stopping, seeds 0, 1, 2. A version
with W2's exact window (60 s, the other sensors at row i too) comes later.

Scores: each sensor's signed error (actual - prediction) divided by its
spread on the validation rows; the row scores its largest one, as W2.

What it writes (results/ is git-ignored)
----------------------------------------
  results/cnn_sensors/<version>_h200/seed<s>/<sensor>.pt     the 17 trained networks
  results/cnn_sensors/<version>_h200/seed<s>/<file>_errors.npy
                        (rows of the file, 17) signed errors, NaN = not scored
  results/drift/sensor_errors/cnn_sensors_<version>_h200_seed<s>/
                        normal, attack, swap, swap_lagged: standardised |error|
                        (combined by max) and summary.json, read by the
                        evaluation scripts
  results/cnn_sensors/run_log.txt
Step 0 writes results/drift/sensor_errors/cnn_original_h200_seed<s>/ the same
way, from results/cnn/seed<s>/model.pt. Trained networks and finished files
are kept, so rerunning the same command only does the unfinished work; seed
0 (both versions) comes first, so a stopped session leaves whole seeds.

Run from the repo root:

    python experiments/cnn/run_swat_cnn_sensors.py --smoke           # time one training, estimate the rest
    python experiments/cnn/run_swat_cnn_sensors.py --max-hours 12    # lab: steps 1 and 2, 102 networks
    python experiments/cnn/run_swat_cnn_sensors.py --parts original  # laptop: step 0
    python experiments/cnn/run_swat_cnn_sensors.py --pack            # lab: zip what the laptop needs
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from ics_tsfm.data.swat import load_swat_attack, load_swat_normal
from ics_tsfm.data.swat_preprocess import is_actuator, prepare_swat
from ics_tsfm.data.windows import contiguous_anchors
from ics_tsfm.models.cnn import CNNDetector, SensorCNNDetector
from ics_tsfm.models.tsfm.forecast import replace_file

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "experiments" / "tsfm"))
from run_swat_chronos2 import SWAT_DIR, Tee, stop_time  # noqa: E402

RESULTS = REPO_ROOT / "results"
OUT_DIR = RESULTS / "cnn_sensors"
ERRORS_DIR = RESULTS / "drift" / "sensor_errors"
SWAPS = {"swap": RESULTS / "injection" / "nonlinear_swap", "swap_lagged": RESULTS / "injection" / "nonlinear_swap_lagged"}
FILES = ("normal", "attack", *SWAPS)
VERSIONS = {"standard": 1, "gapped": 30}   # min_age: the age of the newest own value the network sees
SEEDS = (0, 1, 2)
HISTORY = 200


class StopNow(Exception):
    """The time limit passed between two networks; everything finished is saved."""


def rel(path):
    return Path(path).relative_to(REPO_ROOT).as_posix()


def save_npy(path, array):
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, array)
    replace_file(tmp, path)


def load_files(split):
    """{file: (x, timestamps)}; the swap files are the Attack file with their injected rows."""
    files = {"normal": (split.normal, split.normal_timestamps), "attack": (split.test, split.test_timestamps)}
    for name, folder in SWAPS.items():
        swap = np.load(folder / "test_x.npy", mmap_mode="r")
        if swap.shape != split.test.shape:
            raise SystemExit(f"{rel(folder)}/test_x.npy does not match the Attack file")
        injected = np.load(folder / "is_injected.npy")
        x = split.test.copy()
        x[injected] = swap[injected]
        if np.abs(np.asarray(swap[~injected]) - split.test[~injected]).max(initial=0.0) > 1e-9:
            raise SystemExit(f"{rel(folder)}/test_x.npy differs from this machine's Attack file outside its "
                             "injected rows: the preprocessing differs")
        files[name] = (x, split.test_timestamps)
    return files


def export(per_sensor, columns, is_val, slug, label, source, info):
    """Standardise each sensor's signed errors by its validation spread and
    write the evaluation scripts' per-sensor error files."""
    normal = per_sensor["normal"]
    use = is_val & np.isfinite(normal).all(axis=1)
    spread = normal[use].astype(np.float64).std(axis=0)
    if not (spread > 0).all():
        raise RuntimeError(f"{slug}: a sensor has no spread on the validation rows")
    out = ERRORS_DIR / slug
    out.mkdir(parents=True, exist_ok=True)
    for f, e in per_sensor.items():
        np.save(out / f"{f}.npy", (np.abs(e) / spread).astype(np.float32))
    (out / "summary.json").write_text(json.dumps({
        "model": label, "combine": "max", "columns": columns, "source": source,
        "values": "|actual - prediction| / its spread on the validation rows", "spread": spread.tolist(),
        **info}, indent=2))
    print(f"  wrote {rel(out)}/", flush=True)


# ----------------------------------------------------------------- steps 1 and 2
def run_sensors(split, files, targets, args, deadline):
    columns = [split.columns[t] for t in targets]
    train, val = split.anchors(HISTORY)
    for seed in args.seeds:
        for version in args.versions:
            min_age = VERSIONS[version]
            folder = OUT_DIR / f"{version}_h{HISTORY}" / f"seed{seed}"
            slug = f"cnn_sensors_{version}_h{HISTORY}_seed{seed}"
            if (ERRORS_DIR / slug / "summary.json").exists():
                print(f"\n{version}, seed {seed}: already done, skipped")
                continue
            folder.mkdir(parents=True, exist_ok=True)
            print(f"\n=== {version} (newest own value {min_age} s old), seed {seed} ===", flush=True)
            detectors, minutes = [], {}
            for t, name in zip(targets, columns):
                path = folder / f"{name}.pt"
                if path.exists():
                    detectors.append(SensorCNNDetector.load(path, split.normal.shape[1]))
                    continue
                if deadline is not None and time.time() >= deadline:
                    raise StopNow(f"time limit reached before {version} seed {seed} {name}")
                start = time.perf_counter()
                det = SensorCNNDetector(t, min_age, history=HISTORY, seed=seed, verbose=False)
                det.fit(split.normal, train, val)
                det.save(path)
                minutes[name] = (time.perf_counter() - start) / 60
                print(f"  {name}: {len(det.history_)} epochs, kept {det.best_epoch_}, validation loss "
                      f"{det.history_[det.best_epoch_ - 1]['val_loss']:.5f} ({minutes[name]:.1f} min)", flush=True)
                detectors.append(det)
            per_sensor = {}
            for f, (x, ts) in files.items():
                path = folder / f"{f}_errors.npy"
                if path.exists():
                    per_sensor[f] = np.load(path)
                    continue
                rows = np.flatnonzero(contiguous_anchors(ts, HISTORY))
                e = np.full((len(x), len(targets)), np.nan, np.float32)
                for j, det in enumerate(detectors):
                    e[rows, j] = det.signed_errors(x, rows)
                save_npy(path, e)
                per_sensor[f] = e
            export(per_sensor, columns, split.is_val, slug, f"CNN, one per sensor, {version}, seed {seed}",
                   rel(folder), {"version": version, "min_age": min_age, "history": HISTORY, "seed": seed,
                                 "epochs": {d.target: len(d.history_) for d in detectors},
                                 "minutes_this_run": minutes})


# ------------------------------------------------------------------------ step 0
@torch.no_grad()
def original_signed_errors(det, x, rows, targets, batch_size=8192):
    """actual - prediction of the original CNN for the given columns."""
    det.model_.eval()
    x_dev = det._to_device(x)
    a_dev = torch.as_tensor(rows, device=det.device)
    out = np.empty((len(rows), len(targets)), np.float32)
    for start in range(0, len(rows), batch_size):
        windows, actual = det._gather(x_dev, a_dev[start:start + batch_size])
        out[start:start + len(windows)] = (actual - det.model_(windows))[:, targets].cpu().numpy()
    return out


def run_original(split, files, targets, args):
    columns = [split.columns[t] for t in targets]
    for seed in args.seeds:
        slug = f"cnn_original_h{HISTORY}_seed{seed}"
        src = RESULTS / "cnn" / f"seed{seed}" / "model.pt"
        if (ERRORS_DIR / slug / "summary.json").exists():
            print(f"\noriginal CNN, seed {seed}: already done, skipped")
            continue
        if not src.exists():
            raise SystemExit(f"{rel(src)} is missing: step 0 runs where the Phase A CNN was trained")
        print(f"\n=== original CNN, seed {seed}: its 17 sensors, scored like W2 ===", flush=True)
        det = CNNDetector.load(src, split.normal.shape[1])
        per_sensor = {}
        for f, (x, ts) in files.items():
            rows = np.flatnonzero(contiguous_anchors(ts, HISTORY))
            e = np.full((len(x), len(targets)), np.nan, np.float32)
            e[rows] = original_signed_errors(det, x, rows, targets)
            per_sensor[f] = e
        export(per_sensor, columns, split.is_val, slug, f"CNN, original (all columns out), seed {seed}",
               rel(src), {"version": "original", "history": HISTORY, "seed": seed})


# ------------------------------------------------------------------------ smoke
def run_smoke(split, targets, args):
    """Train one network per version for two epochs on the full training
    set, score one file, and estimate the full run."""
    train, val = split.anchors(HISTORY)
    t = split.columns.index("LIT301")
    rows = np.flatnonzero(contiguous_anchors(split.test_timestamps, HISTORY))
    report = {"device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "versions": {}}
    for version in args.versions:
        det = SensorCNNDetector(t, VERSIONS[version], history=HISTORY, seed=0, max_epochs=2, patience=99,
                                verbose=False)
        start = time.perf_counter()
        det.fit(split.normal, train, val)
        per_epoch = (time.perf_counter() - start) / 2
        start = time.perf_counter()
        det.signed_errors(split.test, rows)
        score_file = time.perf_counter() - start
        # the Phase A CNN ran 12-17 epochs (patience 3); 15 is the estimate here
        hours = len(targets) * len(args.seeds) * (15 * per_epoch + 4 * score_file) / 3600
        report["versions"][version] = {"seconds_per_epoch": per_epoch, "seconds_to_score_a_file": score_file,
                                       "hours_full_run": hours}
        print(f"  {version}: {per_epoch:.1f} s per epoch, {score_file:.1f} s to score a file -> about "
              f"{hours:.1f} h for {len(targets)} sensors x {len(args.seeds)} seeds", flush=True)
    print(f"  total about {sum(v['hours_full_run'] for v in report['versions'].values()):.1f} h")
    path = RESULTS / "tsfm_smoke" / "cnn_sensors_smoke_report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
    print(f"wrote {rel(path)}")


def pack():
    """Zip the evaluation files, networks and log: what the laptop needs."""
    import zipfile
    path = REPO_ROOT / "cnn_sensors_lab.zip"
    files = sorted(p for p in (ERRORS_DIR).glob("cnn_sensors_*/*") if p.is_file())
    files += sorted(p for p in OUT_DIR.rglob("*") if p.is_file() and not p.name.endswith("_errors.npy"))
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, rel(p))
    with zipfile.ZipFile(path) as z:
        if z.testzip():
            raise SystemExit(f"{path.name} failed its check")
    print(f"wrote {path.name}: {len(files)} files, {path.stat().st_size / 2**20:.0f} MB")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--parts", nargs="+", choices=["sensors", "original"], default=["sensors"])
    parser.add_argument("--versions", nargs="+", choices=list(VERSIONS), default=list(VERSIONS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--max-hours", type=float, default=None)
    parser.add_argument("--stop-at", default=None, help="stop cleanly at this clock time, HH:MM")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    if args.pack:
        pack()
        return
    warnings.simplefilter("ignore")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(OUT_DIR / ("smoke_log.txt" if args.smoke else "run_log.txt"))
    print(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')}  {' '.join(sys.argv[1:]) or '(defaults)'}")
    print(f"Loading and preprocessing SWaT from {SWAT_DIR} (about 2 minutes)...")
    split = prepare_swat(load_swat_normal(SWAT_DIR), load_swat_attack(SWAT_DIR))
    targets = [i for i, c in enumerate(split.columns) if not is_actuator(c)]
    if args.smoke:
        run_smoke(split, targets, args)
        return
    deadline = stop_time(args.max_hours, args.stop_at)
    files = load_files(split)
    try:
        if "original" in args.parts:
            run_original(split, files, targets, args)
        if "sensors" in args.parts:
            run_sensors(split, files, targets, args, deadline)
    except StopNow as stop:
        print(f"\nSTOPPED: {stop}. Everything finished is saved; run the same command again to continue:\n"
              f"    python experiments/cnn/run_swat_cnn_sensors.py {' '.join(sys.argv[1:])}")
        return
    print("\nDone." + (" Run --pack and bring cnn_sensors_lab.zip back to the laptop." if "sensors" in args.parts
                       else ""))


if __name__ == "__main__":
    main()
