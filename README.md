# Copy, Hide, Predict

**Foundation Models, Stealthy Nonlinear Attacks, and Cross-Sensor Detection for Water Treatment Security**

MS Data Science capstone, University of Arizona (College of Information Science), Fall 2026.
Author: Tanishk Singh. Advisor: Prof. Rozhin Yasaei (MITHRA Lab). Guidance: Afjal Sarower (MITHRA Lab).

## About

Industrial control systems (ICS), such as water treatment plants, are attacked by
spoofing sensor readings or forcing actuators, often for hours at a time. The
usual defence learns how the plant behaves normally and raises an alarm when the
live data stop matching. Pretrained time-series foundation models (TSFMs) promise
to do this without plant-specific training, and a recent technique, Forecast
Fallback (Lowe, Fung and Bauer, ICML 2026 workshop), was proposed to fix their
main weakness on long attacks. Neither had been compared fairly against the
simple detectors that dominate this field.

This project runs that comparison on the Secure Water Treatment (SWaT) testbed
under a strict, label-free protocol, explains the results with controlled
ablations, introduces a stealthy synthetic attack that linear detectors cannot
see by construction, and arrives at a simple detector that outperforms the
strongest classical baseline where it matters to an operator: alarms whose
thresholds can be set on normal data alone.

## Findings

The results follow one principle: **a detector that sees the value it is judging
can copy the attacker.** Forecasters copy through their context window, and
reconstruction models copy because the attacked value is part of their input. A
detector that predicts each sensor from the other sensors, without the sensor's
own recent value, cannot copy.

**COPY: foundation models copy the attacker.** Zero-shot Chronos-2 scores below
random scores on VUS-PR and is indistinguishable from a forecaster that repeats
the last value. Forecast Fallback lifts it a long way, but forecasters with no
skill at all gain exactly as much, so the gain comes from the fallback mechanism,
not from the foundation model.

**HIDE: a stealthy swap that standard detectors miss.** We swap only the
nonlinear part of a tank level's relationship to the other sensors, which keeps
every linear relationship intact. PCA, windowed PCA, CNNs, autoencoders, a robust
covariance detector and Chronos-2 do not react to it.

**PREDICT: a gapped-window cross-sensor detector.** A plain linear regression
predicts each of the 17 continuous sensors from the other sensors' last 50
seconds and from its own value 30 to 60 seconds earlier, never its last 30
seconds. With thresholds set from normal data only, it catches 27 of 32 real
attacks at 1.3 false alarms per day, against 15 of 32 at 3.3 per day for windowed
PCA, in both halves of the test data, and it catches 29 of 30 stealthy swap
segments. The delayed own value gives the model the tank's mass balance (level
now = level then + inflow - outflow) while the gap keeps a spoof from being
copied into the prediction.

### Real attacks, label-free thresholds

Every detector is scored on the same 447,119 test rows (32 attacks). The
threshold is set so that benign validation data produce at most 2 false-alarm
events per day; the table shows what that threshold delivers on the test file.

| Detector | Attacks caught | False alarms per day (test) | Normal time under alarm | VUS-PR | VUS-PR without attack 28 |
|---|---|---|---|---|---|
| **Cross-sensor, gapped window (linear)** | **27 / 32** | **1.3** | 0.54% | 0.914 | 0.642 |
| Windowed PCA (50 s) | 15 / 32 | 3.3 | 0.26% | 0.800 | 0.374 |
| Plain PCA | 14 / 32 | 3.5 | 0.16% | 0.791 | 0.320 |
| 1D-CNN (3 seeds) | 30 to 31 / 32 | 56 to 98 | 50 to 62% | 0.69 to 0.74 | 0.24 to 0.30 |
| Same linear model, same-second inputs | 17 / 32 | 89.1 | 15.4% | 0.723 | 0.280 |

The result repeats in each half of the test file (gapped window: 14 of 18 at 1.2
per day and 13 of 14 at 1.4 per day; windowed PCA: 10 of 18 at 2.0 and 5 of 14 at
4.7). An honest qualification: windowed PCA scored sensor by sensor reaches a
similar threshold-free ranking (VUS-PR without attack 28: 0.724), but its
normal-data thresholds produce about 330 false alarms per day on test. The
advantage of the cross-sensor detector is calibration, not ranking alone.

### Foundation models

| Forecaster (number of settings) | VUS-PR, plain | VUS-PR, with clamped Forecast Fallback |
|---|---|---|
| Chronos-2 (9 joint, 9 single-sensor) | 0.075 to 0.079 | 0.588 to 0.644 |
| Repeat the last value (9) | 0.074 to 0.077 | 0.607 to 0.637 |
| Context mean (9) | 0.079 to 0.087 | 0.639 to 0.662 |
| Random scores | about 0.12 | |
| Plain PCA / windowed PCA | 0.779 / 0.792 | |

Chronos-2's ROC-AUC on SWaT (0.219 to 0.228 with the original labels)
reproduces Lowe et al.'s 0.239 to 0.252: attack rows score lower than normal
rows. The literal Forecast Fallback rule makes forecasts diverge on benign data,
and its high ROC-AUC on SWaT is largely explained by a clock score (seconds since
the run started). Joint and single-sensor modes give the same results.

### Stealthy nonlinear swap

Thirty segments of 2, 10 and 30 minutes on tank levels LIT301 and LIT101.
Paired AUC compares each detector's scores on the swapped rows with its scores
on the same rows of the unmodified file (0.5 = no reaction).

| Detector | Paired AUC (standard score) | Caught, standard threshold | Caught, per-sensor thresholds |
|---|---|---|---|
| **Cross-sensor, gapped window (linear)** | **0.787** | 0 / 30 | **29 / 30**, at 3.3 false alarms per day on real data |
| Cross-sensor, same second | 0.563 | 0 / 30 | 0 / 30 |
| Windowed PCA | 0.512 | 0 / 30 | 8 / 30, at about 330 false alarms per day |
| Plain PCA, CNN | 0.50 to 0.51 | 0 / 30 | at most 1 / 30 |
| Autoencoders, MCD | 0.50 to 0.51 | not measured | not measured |
| Chronos-2, with or without fallback | 0.49 to 0.50 | 0 / 30 | not measured |
| The attacker's own model (unpaired ROC-AUC) | 0.804 | | |

The standard threshold is the highest validation score. With a 2 per day
validation budget instead, the gapped-window detector's standard score catches
15 of 30.

A second finding came from this experiment: a tank level is an integrator, so
any change to the level alone breaks its short-term mass balance. A single
spoofed tank level therefore cannot be made invisible to a windowed linear check
judged sensor by sensor; a truly stealthy attack would need to spoof the flows
too.

### Window ablation

Same linear model, four views of the data (VUS-PR on the 447,119 shared rows):

| Inputs | VUS-PR | Without attack 28 |
|---|---|---|
| W0: other sensors, same second | 0.723 | 0.280 |
| W1: other sensors, last 50 s | 0.782 | 0.322 |
| W3: W1 + own value 1 to 10 s ago | 0.793 | 0.325 |
| **W2: W1 + own value 30 to 60 s ago** | **0.914** | **0.642** |

Adding gradient-boosted trees on the linear residual adds little once the window
carries history (W2: 0.927) and breaks the threshold calibration (8.1 false
alarms per day at the 2 per day budget), so the detector kept is linear.

## Evaluation protocol

Every method is evaluated the same way:

- **Corrected labels.** The dataset's attack labels are offset from the physical
  attacks by 16 to 131 seconds. We rebuild the labels from Fung et al.'s 32
  hand-verified row ranges, which also removes a spurious 721-second labelled
  segment and splits two attacks that the original labels merge across 19
  minutes of normal operation. Attacks that had no physical effect are labelled
  normal.
- **Leak-free split.** Shuffling window end points (as in prior code) puts the
  same rows in training and validation windows. We cut the normal data into
  75-minute blocks (just above the measured 70-minute plant cycle), assign whole
  blocks to training or validation, and drop the windows that straddle a seam.
  Scalers are fitted on training blocks only.
- **Label-free thresholds.** Thresholds come from benign validation data only:
  the highest validation score, or a false-alarm budget of 1, 2 or 5 events per
  day on validation. An alarm needs 10 consecutive seconds above the threshold.
  No threshold is ever tuned on test labels.
- **Threshold-free ranking metrics.** VUS-PR (the headline) and ROC-AUC, with
  and without attack 28 (a 9.5-hour attack that holds two thirds of all attack
  rows). Point-adjusted F1, under which random scores reach F1 0.963 on SWaT, is
  never used.
- **Operator metrics.** Attacks caught, false-alarm events per day, and the share
  of normal time under alarm, which exposes rules that only look good on event
  counts.
- **Identical rows.** Every model saves one score per row, and comparisons are
  made on the rows every compared model can score.
- **Confirmation.** The final claims were checked on each half of the test file
  and with a selection check (choose a variant on one half, read it on the
  other).

## Methods

| Family | Detectors |
|---|---|
| Foundation model | Chronos-2 (120M parameters), zero-shot, all sensors jointly or one at a time; context 32, 64, 128 or 4,096 s; horizon 1, 16 or 32 s |
| Forecast Fallback | the literal rule, a bounded variant, and a clamped variant (surrogate inputs clipped to the training range) |
| Controls | repeat-last-value and context-mean forecasters through the same code; a clock score |
| Reconstruction | PCA and windowed PCA (50 s window, 99% of variance), 1D-CNN (8 layers, 200 s history, 3 seeds), two autoencoders (3 seeds each) |
| Density | minimum covariance determinant (MCD) |
| Cross-sensor | each sensor predicted from the others, with input windows W0 to W3, linear or linear + trees |
| Drift and alarm ablations | per-sensor recentring of errors, hysteresis, post-alarm muting, evidence accumulation, per-sensor thresholds |
| Injection | the nonlinear swap, built with trees, with a neural network, and with lag-aware drivers |

## Repository layout

```
src/ics_tsfm/
  data/        SWaT loader, corrected labels, attack types, preprocessing, blocked split, windowing
  models/      pca.py, cnn/, autoencoder.py, mcd.py, cross_sensor.py,
               tsfm/ (forecast-error detector, Chronos-2 adapter, Forecast Fallback)
  detect/      alarm rule and threshold rules (rule.py), per-sensor recentring (recentre.py)
  metrics/     VUS-PR, ROC-AUC, AUC-PR, range-F1 (threshold_free.py); attack and false-alarm counts (alarms.py)
  injection/   the nonlinear swap and its acceptance checks
experiments/
  pca/, cnn/, detection/, metrics/   classical baselines, the alarm rule, threshold-free metrics
  tsfm/        Chronos-2 runs, Forecast Fallback runs, controls, evaluation
  injection/   build, score and evaluate the nonlinear swap
  drift/       per-sensor errors for every model, recentring evaluation
  baselines/   autoencoders and MCD, budget thresholds, cross-sensor windows,
               evidence accumulation, hysteresis, muting, the final confirmation (confirm_w2.py)
  analysis/    data checks: seam leakage, post-attack drift, false-alarm columns
  poster/      the poster figures
codebase/      exploratory analysis of the dataset: cycles, drift, startup
report/        figure script for the final report
tests/         180 tests, including leakage checks for the split and injection acceptance tests
```

## Reproducing the results

### Setup

Python 3.11. Install PyTorch for your platform first, then:

```
pip install -r requirements.txt
pip install --no-deps TSB-AD==1.5      # only its evaluation code is used
pip install -e . --no-deps
pytest                                 # 180 tests
```

### Data

The raw datasets are not included: they are large, and SWaT is distributed by
iTrust (Singapore University of Technology and Design) under a data-use
agreement. After obtaining SWaT A2 (December 2015), place it at
`$$SWAT Dataset A2-Dec 2015/` in the repository root, or point the `SWAT_DIR`
environment variable at it. The loader reads `SWaT_Dataset_Normal_v1.xlsx` and
`SWaT_Dataset_Attack_v0.xlsx`. All outputs go to `results/`, which is not
tracked.

### Order of runs

Each script documents its inputs and outputs at the top. Run from the repository
root:

```
# 1. Classical baselines, the alarm rule and metrics
python experiments/pca/run_swat_pca.py
python experiments/pca/run_swat_pca_sensitivity.py
python experiments/cnn/run_swat_cnn.py
python experiments/detection/run_swat_detection.py
python experiments/metrics/run_swat_metrics.py

# 2. Foundation models (GPU), controls and their evaluation
python experiments/tsfm/run_swat_chronos2.py --settings all
python experiments/tsfm/run_swat_chronos2.py --settings all --modes alone
python experiments/tsfm/run_swat_chronos2_ff.py --settings 32x16 32x32 64x16 64x32 128x16 128x32
python experiments/tsfm/run_swat_controls.py
python experiments/tsfm/evaluate_swat_chronos2.py

# 3. Autoencoders, MCD and label-free budget thresholds
python experiments/baselines/run_swat_ae_mcd.py
python experiments/baselines/compare_baselines.py
python experiments/baselines/budget_thresholds.py

# 4. The nonlinear swap (three versions), scored and evaluated
python experiments/injection/build_nonlinear_swap.py
python experiments/injection/build_nonlinear_swap.py --attacker mlp --targets LIT301 LIT101
python experiments/injection/build_nonlinear_swap.py --lags 0 10 20 30 40 50 --targets LIT301 LIT101
python experiments/injection/score_nonlinear_swap.py
python experiments/injection/score_nonlinear_swap.py --parts chronos2
python experiments/injection/evaluate_nonlinear_swap.py

# 5. Per-sensor errors, drift recentring and alarm-management ablations
python experiments/drift/score_sensor_errors.py
python experiments/drift/score_sensor_errors.py --swap-dir results/injection/nonlinear_swap_lagged
python experiments/drift/evaluate_recentring.py
python experiments/baselines/hysteresis_alarms.py
python experiments/baselines/post_attack_muting.py

# 6. The cross-sensor windows and the final confirmation
python experiments/baselines/cross_sensor_windows.py
python experiments/baselines/accumulate_evidence.py
python experiments/baselines/confirm_w2.py

# 7. Figures
python experiments/poster/make_figures.py
python report/make_report_figures.py
```

Long runs (Chronos-2, Forecast Fallback) are resumable: rerunning the same
command continues from the saved chunks, and tests check that a resumed run
gives the same scores as an uninterrupted one. The final tables are
`results/baselines_compare/confirm_w2.csv` and `confirm_w2_vus.csv`.

## Limitations

All results are on SWaT; WADI and HAI were planned but not run. The synthetic
swap targets two tank levels and is not adaptive to the detector. Some settings
were explored before the final checks, which is why the final claims were
confirmed on both halves of the test file; a fresh dataset is the real test. The
detector's remaining false alarms fall mostly in the two hours after attacks,
while the plant recovers.

## Key references

| Paper | Role in this project |
|---|---|
| Goh, Adepu, Junejo, Mathur (CRITIS 2016) | The SWaT dataset |
| Lowe, Fung, Bauer (ICML 2026 workshop) | Zero-shot TSFMs on ICS data and Forecast Fallback, reproduced here |
| Ansari et al., Chronos-2 (arXiv 2510.15821) | The foundation model tested |
| Fung, Srinarasi, Lucas, Phee, Bauer (ESORICS 2022) | Corrected SWaT labels, CNN baseline and detection rule |
| Kravchik & Shabtai (IEEE TDSC 2022) | Windowed PCA on SWaT |
| Sarfraz et al. (ICML 2024) | Fair evaluation: no deep model clearly beats PCA on SWaT |
| Liu & Paparrizos, TSB-AD (NeurIPS 2024) | VUS-PR implementation and the autoencoder and MCD comparison |
| Pinet, Cumin, Berlemont, Vaufreydaz (MiLeTS 2026) | Real benchmark anomalies are mostly univariate; marginal-preserving injections |
| Liu, Ning, Reiter (CCS 2009) | Stealthy false data injection consistent with a linear model, the template for the swap |

## Use of generative AI

This project made substantive use of generative AI: Anthropic’s Claude, through the Claude Code assistant. It was
used for (1) coding tasks mainly drafting the data loader,
preprocessing, detectors, experiment scripts and tests, which
the author reviewed step by step before each commit and ran; 

Research direction and all the design ranging from prepossessing steps to all
the ablations was decided by the author (2) analysis, proposing diagnostics and summarising result files; (3) literature,
searching for and summarising related work, with key numbers
checked against the papers; and (4) assisting in refining the
poster text, the repository documentation and this report. The
author made the research decisions (scope, pre-processing
steps, relevant research papers to consider, column selection,
startup cutoff, block size, the threshold rules, and which
detector to keep), checked results against the saved output files
and the project’s 180 automated tests, and takes responsibility
for all content. Every reported number is computed by the
project’s scripts from saved results, not produced by the AI
directly.

## License

MIT, see [LICENSE](LICENSE).
