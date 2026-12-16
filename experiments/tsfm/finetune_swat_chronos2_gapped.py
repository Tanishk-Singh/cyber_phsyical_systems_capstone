"""Fine-tuned gapped Chronos-2: Chronos-2 trained on the normal week with the gapped detector's own tasks.

Agreed with Tanishk on 2026-12-15, after zero-shot gapped Chronos-2 scored
like "the value 31-40 s ago" (VUS-PR 0.10 at 128 s) and got used to the
long attack 28: zero-shot, it works out how the columns relate from its
context alone. W2 learns the relationships once from the normal week and
keeps them. Fine-tuning gives Chronos-2 the same: relationships learned
from normal data, with W2's view of the plant.

What is fixed (src/ics_tsfm/models/tsfm/finetune.py has the details)
--------------------------------------------------------------------
  arms        the same 2 x 2 as zero-shot, each its own model (the arm
              decides the tasks):
                  D  gap + the other 35 columns (the W2 view)   C  no gap + the other columns
                  B  the gap alone                              A  neither
              D against C: does the gap help a fine-tuned model? D against B:
              do the other columns? Run in the order D, C, B, A.
  context     128 s by default: zero-shot A-D at 128 s are done on every
              file, so fine-tuning is the only difference. --context 1024
              once the zero-shot 1024 s run is back.
  tasks       exactly the detector's: forecast min_age - 1 + block rows ahead
              (40 with the gap, 10 without; the loss covers all of them, the
              last 10 are judged).
  data        training windows from the 86 training blocks of the Normal
              file, never touching a validation row; validation windows
              from the 21 validation blocks.
  training    full fine-tuning (LoRA needs peft, which is not installed)
              with Chronos-2's own trainer: AdamW, linear decay to 0,
              bfloat16 and TF32 on cards that have them, --steps steps,
              full contexts only. The validation loss is computed at step 0
              (the zero-shot model) and every --eval-every steps; the best
              step's weights are kept.
  choice      one run per learning rate in --lrs; the run with the lowest
              validation loss is selected (selected.json). No labels anywhere.
  check       on the validation windows, through GappedForecastDetector
              itself: mean |error| at each judged position, zero-shot
              against the selected model.

What it writes (results/ is git-ignored)
----------------------------------------
  results/tsfm/chronos2_finetuned/<arm>_I<context>/
      lr<rate>/finetuned-ckpt/   the best model of that run (about 480 MB)
      lr<rate>/log.json          training and validation loss per step, settings
      selected.json              the chosen run, the zero-shot validation loss,
                                 the judged-position check
  results/tsfm/chronos2_finetuned/finetune_log.txt
A finished learning-rate run is skipped, so rerunning continues.

Then score every file with the fine-tuned models, exactly like zero-shot
(run_swat_chronos2_gapped.py picks up selected.json), and bring the results
and these logs back:

    python experiments/tsfm/run_swat_chronos2_gapped.py --forecaster chronos2_ft --context 128 --arms D C B A
    python experiments/tsfm/run_swat_chronos2_gapped.py --forecaster chronos2_ft --pack

Run from the repo root:

    python experiments/tsfm/finetune_swat_chronos2_gapped.py --smoke    # 6 steps: the whole path, timing, memory
    python experiments/tsfm/finetune_swat_chronos2_gapped.py            # D C B A at 128 s, learning rates 1e-6 and 1e-5

If the lab card runs out of memory, halve --batch-series (576) for both.
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from ics_tsfm.data.split import assign_blocks
from ics_tsfm.data.swat import load_swat_attack, load_swat_normal
from ics_tsfm.data.swat_preprocess import BLOCK_ROWS, VAL_SHARE, prepare_swat
from ics_tsfm.models.tsfm.finetune import SpanTasks, block_spans, finetune, window_starts, window_tasks

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_swat_chronos2 import SWAT_DIR, Tee  # noqa: E402
from run_swat_chronos2_gapped import (ARMS, FINETUNED_DIR, SMOKE_DIR, SPLIT_SEED, code_version, detector,  # noqa: E402
                                      rel, sensor_targets)

DEFAULT_ARMS = ("D", "C", "B", "A")   # the gap comparison (D vs C) first; B and A complete the 2 x 2
FULL_STEPS, FULL_EVAL_EVERY = 2000, 100   # the defaults; the smoke run estimates a run with them


def run_name(lr):
    return f"lr{lr:g}"


def judged_errors(forecaster, split, arm, origins, args):
    """(rows, position, errors) of GappedForecastDetector on the Normal file at these origins."""
    det = detector(forecaster, split.columns, arm, args, verbose=False)
    forecasts = det.predict(split.normal, origins)
    return det.errors(split.normal, origins, forecasts)


def position_table(position, errors, block):
    """Mean |error| over the sensors at each position in the block, and overall."""
    by = [float(np.abs(errors[position == p]).mean()) for p in range(block)]
    return {"by_position": by, "overall": float(np.abs(errors).mean())}


def train_arm(split, arm, args, out_root):
    from chronos import Chronos2Pipeline

    from ics_tsfm.models.tsfm.chronos2 import MODEL_ID, REVISION, Chronos2Forecaster

    spec = ARMS[arm]
    horizon = spec["min_age"] - 1 + spec["block"]
    length = args.context + horizon
    targets = sensor_targets(split.columns)
    out = out_root / f"{arm}_I{args.context}"
    out.mkdir(parents=True, exist_ok=True)
    train_spans = block_spans(split.is_val, BLOCK_ROWS, validation=False)
    val_starts = window_starts(block_spans(split.is_val, BLOCK_ROWS, validation=True), length, args.val_windows)
    train = SpanTasks(split.normal, targets, train_spans, spec["covariates"])
    val = window_tasks(split.normal, targets, val_starts, length, spec["covariates"])
    print(f"\n=== {arm}: {spec['label']}; context {args.context}, horizon {horizon} ===")
    print(f"  training: {len(train_spans)} blocks x {len(targets)} sensors = {len(train)} task series; "
          f"validation: {len(val_starts)} windows x {len(targets)} sensors = {len(val)} tasks")

    runs = {}
    for lr in args.lrs:
        run = out / run_name(lr)
        ckpt, log_path = run / "finetuned-ckpt", run / "log.json"
        if ckpt.is_dir() and log_path.exists():
            print(f"  learning rate {lr:g}: already done, skipped")
            runs[lr] = json.loads(log_path.read_text())
            continue
        print(f"  learning rate {lr:g}: {args.steps} steps, validation every {args.eval_every}", flush=True)
        base = Chronos2Pipeline.from_pretrained(MODEL_ID, revision=REVISION,
                                                device_map="cuda" if torch.cuda.is_available() else "cpu")
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        tuned, history, timing = finetune(base, train, val, args.context, horizon, run, learning_rate=lr,
                                          steps=args.steps, batch_series=args.batch_series,
                                          eval_every=args.eval_every, seed=args.seed)
        evals = [e for e in history if "eval_loss" in e]
        saved = [e for e in evals if e["step"] > 0]   # step 0 is not a saved checkpoint
        best = min(saved, key=lambda e: e["eval_loss"])
        record = {"arm": arm, "context": args.context, "horizon": horizon, "learning_rate": lr, "steps": args.steps,
                  "eval_every": args.eval_every, "batch_series": args.batch_series, "seed": args.seed,
                  "train_task_series": len(train), "val_tasks": len(val), "val_windows": int(len(val_starts)),
                  "zero_shot_eval_loss": evals[0]["eval_loss"] if evals and evals[0]["step"] == 0 else None,
                  "best_step": best["step"], "best_eval_loss": best["eval_loss"],
                  "minutes": (time.perf_counter() - start) / 60, **timing,
                  "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None,
                  "code_version": code_version(), "history": history}
        log_path.write_text(json.dumps(record, indent=2))
        zero = record["zero_shot_eval_loss"]
        print(f"  learning rate {lr:g}: best step {best['step']}, validation loss {best['eval_loss']:.5f} "
              f"(zero-shot {'n/a' if zero is None else f'{zero:.5f}'}), {record['minutes']:.1f} min", flush=True)
        if record["peak_gpu_gb"] is not None:
            print(f"    peak GPU memory {record['peak_gpu_gb']:.1f} GB")
        if timing["train_step_seconds"] and timing["validation_seconds"]:
            full = (FULL_STEPS * timing["train_step_seconds"]
                    + (FULL_STEPS // FULL_EVAL_EVERY + 2) * timing["validation_seconds"]) / 60
            print(f"    {timing['train_step_seconds']:.2f} s per training step, {timing['validation_seconds']:.1f} s "
                  f"per validation pass ({len(val)} tasks): a {FULL_STEPS}-step run with validation every "
                  f"{FULL_EVAL_EVERY} would take about {full:.0f} min per learning rate", flush=True)
        runs[lr] = record
        del base, tuned
        gc.collect()
        torch.cuda.empty_cache()

    chosen = min(runs, key=lambda lr: runs[lr]["best_eval_loss"])
    print(f"  selected: learning rate {chosen:g} (validation loss {runs[chosen]['best_eval_loss']:.5f})")
    origins = val_starts + args.context
    check = {}
    for name, model_id, revision in (("zero_shot", MODEL_ID, REVISION),
                                     ("fine_tuned", out / run_name(chosen) / "finetuned-ckpt", None)):
        forecaster = Chronos2Forecaster(batch_size=args.batch_series, model_id=model_id, revision=revision)
        _, position, errors = judged_errors(forecaster, split, arm, origins, args)
        check[name] = position_table(position, errors, spec["block"])
        del forecaster
        gc.collect()
        torch.cuda.empty_cache()
    z, f = check["zero_shot"]["overall"], check["fine_tuned"]["overall"]
    print(f"  judged positions on the validation windows: mean |error| zero-shot {z:.4f}, fine-tuned {f:.4f} "
          f"({100 * (f - z) / z:+.1f}%)")
    (out / "selected.json").write_text(json.dumps({
        "arm": arm, "context": args.context, "horizon": horizon, "checkpoint": f"{run_name(chosen)}/finetuned-ckpt",
        "learning_rate": chosen, "best_step": runs[chosen]["best_step"],
        "best_eval_loss": runs[chosen]["best_eval_loss"], "zero_shot_eval_loss": runs[chosen]["zero_shot_eval_loss"],
        "runs": {run_name(lr): {k: r[k] for k in ("best_step", "best_eval_loss", "minutes")} for lr, r in runs.items()},
        "judged_position_check": check, "code_version": code_version()}, indent=2))
    print(f"  wrote {rel(out / 'selected.json')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(DEFAULT_ARMS))
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--lrs", nargs="+", type=float, default=[1e-6, 1e-5],
                        help="one run per learning rate; the lowest validation loss is selected")
    parser.add_argument("--steps", type=int, default=FULL_STEPS)
    parser.add_argument("--eval-every", type=int, default=FULL_EVAL_EVERY)
    parser.add_argument("--batch-series", type=int, default=1152,
                        help="series per training step (a task with covariates is 36 series: 32 tasks)")
    parser.add_argument("--val-windows", type=int, default=200,
                        help="validation windows, spread evenly over the validation blocks (x 17 sensors)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true",
                        help="arm D, 6 steps, the chosen batch size: timing and peak memory, results in "
                             "results/tsfm_smoke/finetune/")
    args = parser.parse_args()
    # what detector() reads besides the arm (the scoring settings of run_swat_chronos2_gapped.py)
    args.batch_origins, args.chunk_origins = 128, 2048
    if args.smoke:   # the batch size and validation windows stay as given, so the timing is the real run's
        args.arms, args.lrs, args.steps, args.eval_every = ["D"], [1e-5], 6, 3
    out_root = SMOKE_DIR / "finetune" if args.smoke else FINETUNED_DIR
    out_root.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(out_root / "finetune_log.txt")
    print(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')}  {' '.join(sys.argv[1:]) or '(defaults)'}")
    print(f"Loading and preprocessing SWaT from {SWAT_DIR} (about 2 minutes)...")
    split = prepare_swat(load_swat_normal(SWAT_DIR), load_swat_attack(SWAT_DIR))
    if not np.array_equal(split.is_val, assign_blocks(len(split.normal), BLOCK_ROWS, VAL_SHARE, SPLIT_SEED)):
        raise SystemExit("the validation blocks differ from the evaluation scripts' (seed 0)")
    print(f"  device {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}; "
          f"code {code_version()}; output {rel(out_root)}")
    for arm in args.arms:
        train_arm(split, arm, args, out_root)
    print("\nDone." + ("" if args.smoke else " Next, score with the fine-tuned models:\n    python experiments/tsfm/"
                       f"run_swat_chronos2_gapped.py --forecaster chronos2_ft --context {args.context} "
                       f"--arms {' '.join(args.arms)}"))


if __name__ == "__main__":
    main()
