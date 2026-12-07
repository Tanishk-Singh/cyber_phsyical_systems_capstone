"""Figures for the final report (IEEE two-column, 3.5 in wide).

Every number is read from the saved results, the same files the poster
figures use (results/poster/*.csv, results/baselines_compare/*.csv and the
per-row scores), so the report and the poster cannot disagree. Run from the
repo root:

    python report/make_report_figures.py

Writes report/figures/*.pdf.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "experiments" / "baselines"))

from ics_tsfm.data.split import assign_blocks  # noqa: E402
from ics_tsfm.data.swat_corrections import CORRECTED_ATTACK_RANGES  # noqa: E402
from ics_tsfm.data.swat_preprocess import BLOCK_ROWS, VAL_SHARE  # noqa: E402
from ics_tsfm.detect.rule import zero_alarm_threshold  # noqa: E402
from accumulate_evidence import SPLIT_SEED, scores_for  # noqa: E402

RESULTS = REPO_ROOT / "results"
POSTER = RESULTS / "poster"
CONFIRM = RESULTS / "baselines_compare"
OUT = Path(__file__).resolve().parent / "figures"

COL = 3.5                   # IEEE column width, inches
BLUE, TEAL, GREY, ORANGE, INK = "#2a6fdb", "#1baf7a", "#8c8c8c", "#e07b28", "#222222"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"  wrote figures/{name}.pdf")


def fig_forecasters():
    """VUS-PR of Chronos-2 and the no-skill forecasters, plain and with clamped Forecast Fallback."""
    t = pd.read_csv(POSTER / "a1_forecasters.csv")
    rand = t[t.label == "random scores"].iloc[0]["mean"]
    tsfm = pd.read_csv(RESULTS / "tsfm_eval" / "overall.csv")
    h200 = tsfm[tsfm.group == "history 200"].set_index("model")["VUS-PR"]
    rows = t[t.label != "random scores"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(COL, 2.0))
    names = ["Chronos-2", "Repeat last value", "Context average"]
    for i, (_, r) in enumerate(rows.iterrows()):
        group = i // 3                       # 0 = plain forecast error, 1 = with clamped fallback
        y = (2 - names.index(r.label)) + (0 if group else 4)
        color = BLUE if r.label == "Chronos-2" else GREY
        ax.barh(y, r["mean"], color=color, height=0.62)
        ax.plot([r["min"], r["max"]], [y, y], color=INK, lw=0.8)
        ax.text(r["max"] + 0.012, y, f"{r['min']:.3f}–{r['max']:.3f}", va="center", fontsize=6.5)
    ax.set_yticks([6, 5, 4, 2, 1, 0], names * 2)
    ax.text(-0.02, 6.75, "Zero-shot forecast error", transform=ax.get_yaxis_transform(), ha="right",
            fontsize=7, style="italic")
    ax.text(-0.02, 2.75, "+ Forecast Fallback (clamped)", transform=ax.get_yaxis_transform(), ha="right",
            fontsize=7, style="italic")
    pca, wpca = h200["Plain PCA"], h200["Windowed PCA (w=50)"]
    ax.axvline(rand, color=INK, lw=0.7, ls="--")
    ax.text(rand + 0.01, 7.15, f"random {rand:.3f}", ha="left", fontsize=6.5)
    ax.axvspan(pca, wpca, color=ORANGE, alpha=0.35, lw=0)
    ax.text(pca - 0.01, 7.15, f"PCA {pca:.3f} / wPCA {wpca:.3f}", ha="right", fontsize=6.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.7, 7.6)
    ax.set_xlabel("VUS-PR, 32 attacks (bar: mean; line: range over settings)")
    save(fig, "fig_forecasters")


def fig_attack28():
    """Score / typical normal score through attack 28 (pump P-302 off for 9.5 h)."""
    start, end = next((s, e) for s, e, n in CORRECTED_ATTACK_RANGES if n == 28)
    pad = 3600
    rows = np.arange(start - pad, end + pad)
    hours = (rows - start) / 3600
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    # ours: W2-linear rebuilt from its per-sensor errors, exactly as confirm_w2.py scores it
    d = RESULTS / "drift" / "sensor_errors" / "cross_sensor_w2lin"
    combine = json.loads((d / "summary.json").read_text())["combine"]
    raw = {f: np.load(d / f"{f}.npy").astype(np.float64) for f in ("normal", "attack")}
    is_val = assign_blocks(len(raw["normal"]), BLOCK_ROWS, VAL_SHARE, SPLIT_SEED)
    s = scores_for(raw, combine, 1, False, is_val)
    val_ours, test_ours = s["normal"][is_val], s["attack"]
    c = RESULTS / "tsfm" / "chronos2" / "joint_I128_H1_float32"
    val_c, test_c = np.load(c / "val_scores.npy"), np.load(c / "test_scores.npy")
    for label, color, val, test in (("Cross-sensor W2, linear (ours)", TEAL, val_ours, test_ours),
                                    ("Chronos-2, context 128 s", BLUE, val_c, test_c)):
        normal = np.nanmedian(val)
        tau = zero_alarm_threshold(val, w=1) if color == TEAL else np.nanmax(val)
        smooth = pd.Series(test[rows] / normal).rolling(60, center=True, min_periods=30).median()
        ax.plot(hours, smooth, color=color, lw=1.0, label=label)
        ax.axhline(tau / normal, color=color, lw=0.6, ls="--")
        print(f"    {label}: during attack {np.nanmedian(test[start:end] / normal):.3g}x normal, "
              f"{np.nanmean(test[start:end] > tau):.1%} of attack rows above tau")
    ax.axvspan(0, (end - start) / 3600, color="#eeeeee", lw=0, zorder=0)
    ax.set_yscale("log")
    ax.set_ylim(0.005, 3000)
    ax.set_xlim(hours[0], hours[-1])
    ax.set_xlabel("Hours since attack 28 began (1-min rolling median)")
    ax.set_ylabel("Score / normal median")
    ax.legend(loc="center", frameon=False, ncol=1, fontsize=6.5)
    save(fig, "fig_attack28")


def fig_operating_points():
    """Attacks caught vs false alarms per day at the label-free 2/day validation budget."""
    t = pd.read_csv(POSTER / "c1_operating_points.csv")
    fig, ax = plt.subplots(figsize=(COL, 1.95))
    style = {"Cross-sensor, gapped window (ours)": (TEAL, "o"), "Same model, same-second inputs": (TEAL, "s"),
             "Windowed PCA": (ORANGE, "D"), "PCA": (ORANGE, "v"), "1D-CNN": (GREY, "^")}
    seen = set()
    for _, r in t.iterrows():
        color, marker = style[r.label]
        hollow = r.label == "Same model, same-second inputs"
        ax.plot(r.false_alarms_per_day, r.caught, marker, ms=5, mfc="white" if hollow else color, mec=color,
                label=None if r.label in seen else r.label, ls="none")
        seen.add(r.label)
    ax.axvline(2, color=INK, lw=0.6, ls=":")
    ax.text(2.15, 21, "budget asked on\nvalidation: 2/day", fontsize=6.3, va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(0.7, 200)
    ax.set_ylim(12, 32.5)
    ax.set_xlabel("False-alarm events per day on the test file (log scale)")
    ax.set_ylabel("Attacks caught (of 32)")
    ax.legend(loc="lower right", frameon=False, fontsize=6.3, handletextpad=0.3)
    save(fig, "fig_operating_points")


def fig_window_ablation():
    """VUS-PR of the four input views, linear only vs linear + trees, with and without attack 28."""
    lin = json.loads((POSTER / "cache" / "linear_views_vus.json").read_text())
    v = pd.read_csv(CONFIRM / "confirm_w2_vus.csv")
    v = v[(v.variant == "A0 shared") & (v.part == "full")]
    trees = {"w0": "Cross-sensor W0 (same second)", "w1": "Cross-sensor W1", "w3": "Cross-sensor W3",
             "w2": "Cross-sensor W2"}
    views = [("w0", "W0"), ("w1", "W1"), ("w3", "W3"), ("w2", "W2")]
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.9), sharey=False)
    for ax, which, title, rand in ((axes[0], "all", "All 32 attacks", lin["random all"]),
                                   (axes[1], "no28", "Without attack 28", lin["random no28"])):
        x = np.arange(len(views))
        a = [lin[f"cross_sensor_{k}lin {which}"] for k, _ in views]
        b = [v[(v.model == trees[k]) & (v.attacks == which)].vus_pr.iloc[0] for k, _ in views]
        ax.bar(x - 0.19, a, 0.36, color=TEAL, label="linear (kept)")
        ax.bar(x + 0.19, b, 0.36, color=GREY, label="linear + trees")
        for xi, ai in zip(x, a):
            ax.text(xi - 0.19, ai + 0.015, f"{ai:.2f}", ha="center", fontsize=5.6, va="bottom")
        ax.axhline(rand, color=INK, lw=0.6, ls="--")
        ax.set_xticks(x, [lab for _, lab in views], fontsize=7)
        ax.set_title(title, fontsize=7.5, pad=3)
        ax.set_ylim(0, 1.25)
    axes[0].set_ylabel("VUS-PR")
    axes[0].legend(loc="upper left", frameon=False, fontsize=6, ncol=2, handlelength=1, columnspacing=0.8)
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_window_ablation")


def fig_swap():
    """Paired AUC on the stealthy swap: each detector's scores on injected rows vs the same rows unmodified."""
    t = pd.read_csv(POSTER / "b2_blind_spot.csv")
    t = t[t["mean"].notna()].iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(COL, 2.05))
    for i, r in t.iterrows():
        oracle = r.label.startswith("Model that built")
        ours = "ours" in r.label
        color = GREY if oracle else (TEAL if "Cross-sensor" in r.label else BLUE if "Chronos" in r.label
                                     else ORANGE)
        if r.runs > 1:
            ax.plot([r["min"], r["max"]], [i, i], color=color, lw=2.2, alpha=0.5, solid_capstyle="round")
        ax.plot(r["mean"], i, "o", ms=4.5 if ours else 3.5, color=color, mfc="white" if oracle else color)
        ax.text(r["max"] + 0.012, i, f"{r['mean']:.3f}", va="center", fontsize=6.3)
    labels = [lab.replace("†", " (ROC-AUC)").replace("Model that built the swap", "Attacker's own model")
              for lab in t.label]
    ax.set_yticks(range(len(t)), labels, fontsize=6.5)
    ax.axvline(0.5, color=INK, lw=0.6, ls="--")
    ax.set_xlim(0.45, 0.9)
    ax.set_xlabel("Paired AUC on 30 swap segments (0.5 = no reaction)")
    save(fig, "fig_swap")


if __name__ == "__main__":
    fig_forecasters()
    fig_attack28()
    fig_operating_points()
    fig_window_ablation()
    fig_swap()
