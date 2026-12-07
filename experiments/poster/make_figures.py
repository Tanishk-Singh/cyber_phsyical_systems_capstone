"""Figures for the iShowcase poster "Copy, Hide, Predict", drawn from saved results.

Every number a figure shows is read from a results file, never typed in. Each
figure prints the values it plots next to their source and saves them as a
CSV beside the figure; where two results files overlap, the script checks that
they agree. Figures are drawn at their printed size on the 48 x 36 in poster,
so font sizes are true points, and a layout check stops the run if any text
leaves the canvas or overlaps other text.

    a1  COPY     Chronos-2 vs no-skill forecasters, with and without fallback
    a2  COPY     scores through attack 28 (the copy failure)
    b1  HIDE     what a nonlinear swap looks like, and our detector catching it
    b2  HIDE     the blind spot: paired AUC on the swap
    c1  PREDICT  attacks caught vs false alarms, thresholds from normal data only
    c2  PREDICT  the window ablation: one linear model, four views of the data

"Our detector" is the linear cross-sensor detector with a gapped history
window (W2, linear only): each sensor predicted from the other sensors' last
50 s and its own value 30-60 s ago. Its scores are rebuilt from the saved
per-sensor errors exactly as experiments/baselines/confirm_w2.py builds them
(and checked against its thresholds); c1, c2 and the swap counts read that
script's tables, where every model is scored on the same rows.

Colours, one accent per poster column, checked as a set for colour-blind
safety on white with the dataviz palette validator (all pairs pass; worst
colour-blind Delta E 9.2, teal vs orange):
    COPY     foundation models    blue    #2a78d6
    HIDE     the nonlinear swap   orange  #eb6834
    PREDICT  cross-sensor         teal    #1baf7a
Classical baselines are neutral grey. Teal sits below 3:1 contrast on white,
so every teal mark has a text label next to it.

Font: Source Sans 3, the poster's body font (static TTFs from Adobe's
3.052R release, SIL Open Font License), read from POSTER_FONT_DIR (default
E:/cache/fonts/source_sans); Segoe UI if they are missing.

Writes results/poster/<figure>.svg (text as outlines), .pdf (fonts embedded),
.png (preview) and .csv (the plotted values); slow inputs are cached in
results/poster/cache/. Run from the repo root:

    python experiments/poster/make_figures.py          # every figure
    python experiments/poster/make_figures.py c1 c2    # some figures
"""
import argparse
import itertools
import json
import os
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from matplotlib.transforms import blended_transform_factory

from ics_tsfm.data.split import assign_blocks
from ics_tsfm.data.swat import load_swat_attack
from ics_tsfm.data.swat_corrections import CORRECTED_ATTACK_RANGES, N_ATTACK_ROWS
from ics_tsfm.data.swat_preprocess import BLOCK_ROWS, VAL_SHARE, model_columns
from ics_tsfm.detect.rule import DEFAULT_PERSISTENCE, alarms, zero_alarm_threshold
from ics_tsfm.metrics.threshold_free import vus

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "experiments" / "baselines"))
from accumulate_evidence import SPLIT_SEED, scores_for  # noqa: E402  (the scoring confirm_w2.py uses)

RESULTS = REPO_ROOT / "results"
OUT_DIR = RESULTS / "poster"
CACHE = OUT_DIR / "cache"
SWAT_DIR = Path(os.environ.get("SWAT_DIR", REPO_ROOT / "$$SWAT Dataset A2-Dec 2015"))
FONT_DIR = Path(os.environ.get("POSTER_FONT_DIR", "E:/cache/fonts/source_sans"))
SWAP_DIR = RESULTS / "injection" / "nonlinear_swap"
EVAL_GROUP = "history 200"   # B6 row group shared by every model in the real-attack figures
BASELINE_SCORES = ("pca/plain", "pca/windowed_w50", "cnn/seed0", "cnn/seed1", "cnn/seed2")
SWAP_TARGETS = ("LIT301", "LIT101")
CONFIRM = RESULTS / "baselines_compare"
OURS_ERRORS = RESULTS / "drift" / "sensor_errors" / "cross_sensor_w2lin"
OURS = "Cross-sensor W2, linear only"   # our detector's name in confirm_w2.csv
BUDGET = "2/day"                        # the label-free false-alarm budget of the headline

# --------------------------------------------------------------------------
# Poster style: white surface, one accent per poster column, recessive chrome
# --------------------------------------------------------------------------
SURFACE = "#ffffff"   # the organisers ask for a white poster
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
LIGHT = "#f0efec"     # background bands (attack periods)
BLUE = "#2a78d6"      # COPY: foundation models
ORANGE = "#eb6834"    # HIDE: the nonlinear swap
TEAL = "#1baf7a"      # PREDICT: the cross-sensor detector
TEAL_SOFT = "#8fd7bc"  # its earlier same-second version and its tree variants: drawn as hollow teal rings
GREY = "#a8a69e"      # classical baselines and no-skill controls: context, not the story
DASHED = (0, (5, 4))  # no-skill reference lines
DOTTED = (0, (1, 2.5))
LABEL_BOX = {"boxstyle": "square,pad=0.12", "facecolor": SURFACE, "edgecolor": "none"}

# points at print size (figures are drawn at their size on the poster)
FS_LABEL = 21         # category labels and direct value labels
FS_NOTE = 18          # legend, axis titles, annotations
FS_TICK = 18
FS_SMALL = 15         # footnotes


def apply_style():
    fonts = sorted(FONT_DIR.glob("SourceSans3-*.ttf"))
    for f in fonts:
        font_manager.fontManager.addfont(str(f))
    family = "Source Sans 3" if fonts else "Segoe UI"
    plt.rcParams.update({
        "font.family": [family, "DejaVu Sans"],
        "font.size": FS_TICK,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 1.2,
        "axes.labelcolor": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "text.color": INK,
        "legend.frameon": False,
        "svg.fonttype": "path",   # outlines: the SVG looks identical in any design tool
        "pdf.fonttype": 42,       # embedded TrueType
    })
    return family


def new_figure(width, height, left, right, bottom, top):
    """Figure at its printed size with one axes placed by margins in inches."""
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes((0, 0, 1, 1))
    place_axes(fig, ax, left, right, bottom, top)
    return fig, ax


def place_axes(fig, ax, left, right, bottom, top):
    w, h = fig.get_size_inches()
    ax.set_position((left / w, bottom / h, 1 - (left + right) / w, 1 - (bottom + top) / h))


def rounded_bar(ax, at, length, thickness, color, vertical=False, radius_in=0.04):
    """Bar from 0 to `length` (horizontal at y=`at`, or vertical at x=`at`),
    square at the baseline and rounded at the data end; the corners are true
    circles whatever the two axis scales."""
    w, h = ax.figure.get_size_inches()
    pos = ax.get_position()
    per_x = pos.width * w / np.ptp(ax.get_xlim())     # inches per data unit
    per_y = pos.height * h / np.ptp(ax.get_ylim())
    along, across = (per_y, per_x) if vertical else (per_x, per_y)
    r_len = min(radius_in / along, length / 2)          # corner size along the bar
    r_wid = min(radius_in / across, thickness / 2)      # and across it
    k = 1 - 0.5523                                      # cubic Bezier quarter circle
    a, b = at - thickness / 2, at + thickness / 2
    pts = [(0, a), (length - r_len, a),                 # (along, across); swapped for vertical bars
           (length - r_len * k, a), (length, a + r_wid * k), (length, a + r_wid),
           (length, b - r_wid),
           (length, b - r_wid * k), (length - r_len * k, b), (length - r_len, b),
           (0, b), (0, a)]
    if vertical:
        pts = [(q, p) for p, q in pts]
    codes = [MplPath.MOVETO, MplPath.LINETO, *[MplPath.CURVE4] * 3, MplPath.LINETO,
             *[MplPath.CURVE4] * 3, MplPath.LINETO, MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(pts, codes), facecolor=color, edgecolor="none", zorder=2))


def whisker_segments(lo, hi, y, cap):
    return (([lo, hi], [y, y]), ([lo, lo], [y - cap, y + cap]), ([hi, hi], [y - cap, y + cap]))


def range_whisker(ax, y, lo, hi, cap=0.17):
    for xs, ys in whisker_segments(lo, hi, y, cap):
        ax.plot(xs, ys, color=INK2, lw=2, solid_capstyle="butt", zorder=3)


class RangeKey(Line2D):
    """Legend entry for the range whiskers (drawn by WhiskerKey)."""


class WhiskerKey(HandlerBase):
    """Legend key drawn like the range whiskers in the plot."""

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        segments = whisker_segments(-xdescent, width - xdescent, (height - ydescent) / 2, height * 0.42)
        return [Line2D(xs, ys, color=INK2, lw=2, solid_capstyle="butt", transform=trans) for xs, ys in segments]


def add_legend(fig, handles):
    fig.legend(handles=handles, handler_map={RangeKey: WhiskerKey()}, loc="upper left",
               bbox_to_anchor=(0.012, 0.995), ncols=len(handles), fontsize=FS_NOTE, handlelength=1.3,
               handleheight=0.9, handletextpad=0.5, columnspacing=1.3, borderaxespad=0)


def add_refs(ax, refs):
    """Reference lines behind the marks, each labelled just above the plot."""
    for x, text, dashes in refs:
        ax.axvline(x, color=INK2, lw=1.6, ls=dashes, zorder=1.5)
        ax.text(x, 1.015, text, transform=ax.get_xaxis_transform(), ha="left", va="bottom",
                fontsize=FS_NOTE, color=INK2)


def value_text(values, decimals=3):
    """'0.797' for one run; 'lo–hi' for several, at 2 decimals, or 3 below 0.1."""
    if len(values) == 1:
        return f"{values.iloc[0]:.{decimals}f}"
    lo, hi = values.min(), values.max()
    d = 3 if hi < 0.1 or f"{lo:.2f}" == f"{hi:.2f}" else 2     # small values keep 3 so they read alike
    return f"{lo:.{d}f}\u2013{hi:.{d}f}"


def percent(p):
    return f"{p:.1%}" if p >= 0.001 else f"{p:.2%}"


def record(label, values):
    """One plotted row for the CSV: the values and exactly which results rows they came from."""
    return {"label": label, "runs": len(values), "mean": values.mean(), "min": values.min(),
            "max": values.max(), "models": "; ".join(values.index), "source": values.name}


def check_layout(fig):
    """Stop if any text leaves the canvas or two texts overlap."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in fig.findobj(Text)
             if t.get_visible() and t.get_text().strip()]
    canvas = fig.bbox
    for text, b in boxes:
        if b.x0 < canvas.x0 or b.y0 < canvas.y0 or b.x1 > canvas.x1 or b.y1 > canvas.y1:
            raise SystemExit(f"layout: {text!r} leaves the canvas")
    for (ta, a), (tb, b) in itertools.combinations(boxes, 2):
        if a.overlaps(b):
            raise SystemExit(f"layout: {ta!r} overlaps {tb!r}")


def finish(fig, name, records):
    table = pd.DataFrame(records)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(table.drop(columns=[c for c in ("models", "source") if c in table]).to_string(
            index=False, float_format=lambda v: f"{v:.4f}"))
    check_layout(fig)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{name}.svg", metadata={"Date": None})
    # design tools strip <style> from uploaded SVGs: move matplotlib's one rule onto the root as attributes
    svg = (OUT_DIR / f"{name}.svg").read_text(encoding="utf-8")
    rule = '<style type="text/css">*{stroke-linejoin: round; stroke-linecap: butt}</style>'
    if svg.count(rule) != 1:
        raise SystemExit(f"{name}.svg: unexpected <style> content")
    svg = svg.replace(rule, "").replace("<svg ", '<svg stroke-linejoin="round" stroke-linecap="butt" ', 1)
    (OUT_DIR / f"{name}.svg").write_text(svg, encoding="utf-8")
    fig.savefig(OUT_DIR / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT_DIR / f"{name}.png", dpi=150)
    plt.close(fig)
    table.to_csv(OUT_DIR / f"{name}.csv", index=False)
    print(f"  wrote results/poster/{name}.svg, .pdf, .png, .csv")


# --------------------------------------------------------------------------
# Row charts (a1, b2, c1): one row per detector, families apart
# --------------------------------------------------------------------------
def rows_layout(groups, xlabel, xlim=(0, 1), xticks=None, titles=None, sort=True, group_gap=0.45):
    """groups: lists of (label, colour, values), one list per family, separated
    by a gap or, with `titles`, a heading. The axes start right after the
    widest label. Returns fig, ax, rows (top to bottom) and their y positions."""
    if sort:
        for g in groups:
            g.sort(key=lambda row: -row[2].mean())
    rows, ys, heads, y = [], [], [], 0.0
    for i, g in enumerate(groups):
        if titles:
            heads.append((y, titles[i]))
            y += 0.95
        for row in g:
            rows.append(row)
            ys.append(y)
            y += 1
        y += group_gap
    ys = np.array(ys)
    y_top = (heads[0][0] if heads else ys[0]) - 0.6
    width, pitch, top, bottom, right = 10.5, 0.47, 1.05, 0.95, 0.3
    fig = plt.figure(figsize=(width, top + bottom + (ys[-1] + 0.6 - y_top) * pitch))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(*xlim)
    ax.set_ylim(ys[-1] + 0.6, y_top)                   # first row at the top
    ax.set_yticks(ys, [r[0] for r in rows], fontsize=FS_LABEL, color=INK)
    for tick, row in zip(ax.get_yticklabels(), rows):
        if row[1] == TEAL:
            tick.set_fontweight("semibold")
    ax.tick_params(axis="y", pad=14)
    fig.canvas.draw()                                   # measure the widest label, then leave room for it
    widest = max(t.get_window_extent().width for t in ax.get_yticklabels()) / fig.dpi
    place_axes(fig, ax, left=widest + 0.3, right=right, bottom=bottom, top=top)
    if xticks is not None:
        ax.set_xticks(xticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == 0 else f"{v:.1f}"))
    ax.tick_params(axis="x", labelsize=FS_TICK, pad=8)
    ax.xaxis.grid(True, color=GRID, lw=1.0)
    ax.set_axisbelow(True)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlabel(xlabel, fontsize=FS_NOTE, labelpad=12)
    at_left = blended_transform_factory(fig.transFigure, ax.transData)
    for y_head, title in heads:
        ax.text(0.012, y_head, title, transform=at_left, ha="left", va="center", fontsize=FS_NOTE,
                fontweight="semibold", color=INK2, bbox=LABEL_BOX, zorder=4)
    return fig, ax, rows, ys


def draw_bars(ax, rows, ys, below=None):
    """Mean bar, range whisker when there are several runs, value at the tip;
    rows entirely under `below` (the random level) say so."""
    span = np.ptp(ax.get_xlim())
    out = []
    for (label, color, values), y in zip(rows, ys):
        mean, lo, hi = values.mean(), values.min(), values.max()
        rounded_bar(ax, y, mean, 0.5, color)
        if len(values) > 1 and hi - lo >= 0.004 * span:  # narrower ranges only show in the label
            range_whisker(ax, y, lo, hi)
        text = value_text(values) + ("  (below random)" if below is not None and hi < below else "")
        ax.text(max(hi, mean) + 0.016 * span, y, text, va="center", ha="left", fontsize=FS_LABEL, color=INK,
                fontweight="semibold" if color == TEAL else "normal", bbox=LABEL_BOX, zorder=4)
        out.append(record(label, values))
    return out


# --------------------------------------------------------------------------
# Shared inputs
# --------------------------------------------------------------------------
def group_info():
    return json.loads((RESULTS / "tsfm_eval" / "groups.json").read_text())[EVAL_GROUP]


def overall_vus_pr():
    """VUS-PR from the two overall tables (baselines + cross-sensor, and B6's
    Chronos-2 table), after checking that the models they share agree, i.e.
    that both were scored on the same rows."""
    base = pd.read_csv(RESULTS / "baselines_compare" / "overall.csv").set_index("model")["VUS-PR"]
    tsfm = pd.read_csv(RESULTS / "tsfm_eval" / "overall.csv")
    tsfm = tsfm[tsfm["group"] == EVAL_GROUP].set_index("model")["VUS-PR"]
    shared = base.index.intersection(tsfm.index)
    gap = (base[shared] - tsfm[shared]).abs().max()
    if len(shared) < 5 or not gap < 1e-12:
        raise SystemExit(f"the overall tables disagree on {list(shared)} (largest gap {gap})")
    info = group_info()
    print(f"  check: the {len(shared)} models in both overall tables agree to {gap:.0e}, so both "
          f"describe the same {info['rows']:,} rows ({info['attacks']} attacks)")
    base.name, tsfm.name = "baselines_compare/overall.csv", "tsfm_eval/overall.csv"
    return base, tsfm


def random_level(seed=0):
    """VUS-PR of uniform random scores on the EVAL_GROUP rows: the no-skill level.
    Cached, because one VUS on SWaT takes about 2 minutes."""
    cache = CACHE / f"random_scores_vus_seed{seed}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    info = group_info()
    # the group's rows are the rows every member scored; the baselines' test scores carry that mask
    scored = np.logical_and.reduce([~np.isnan(np.load(RESULTS / d / "test_scores.npy")) for d in BASELINE_SCORES])
    is_attack = np.zeros(N_ATTACK_ROWS, bool)
    for start, end, _ in CORRECTED_ATTACK_RANGES:
        is_attack[start:end] = True
    if scored.sum() != info["rows"] or (is_attack & scored).sum() != info["attack_rows"]:
        raise SystemExit("random level: the rebuilt rows do not match tsfm_eval/groups.json")
    print("  computing VUS of random scores (about 2 minutes, cached afterwards)")
    vus_pr, vus_roc = vus(np.random.default_rng(seed).random(int(scored.sum())), is_attack[scored])
    out = {"seed": seed, "rows": int(scored.sum()), "attack_rows": int((is_attack & scored).sum()),
           "attack_share": float((is_attack & scored).sum() / scored.sum()), "vus_pr": vus_pr, "vus_roc": vus_roc}
    CACHE.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, indent=2))
    return out


def random_record(rand):
    print(f"  random level: VUS-PR {rand['vus_pr']:.4f} vs attack share {rand['attack_share']:.4f} "
          f"({rand['attack_rows']:,} of {rand['rows']:,} rows)")
    return {"label": "random scores", "runs": 1, "mean": rand["vus_pr"], "min": rand["vus_pr"],
            "max": rand["vus_pr"], "models": f"uniform random, seed {rand['seed']}",
            "source": f"computed here (cache/random_scores_vus_seed{rand['seed']}.json)"}


def pick(table, pattern, expect):
    found = table[table.index.str.fullmatch(pattern)]
    if len(found) != expect or found.isna().any():
        raise SystemExit(f"expected {expect} values for {pattern!r} in {table.name}, found {found.notna().sum()}")
    return found


def tank_levels():
    """Raw tank levels (mm) of the swap targets in the Attack file, and their
    column in the scaled data. Cached: loading SWaT takes about 1.5 minutes."""
    cache = CACHE / "attack_tank_levels.npz"
    if not cache.exists():
        df = load_swat_attack(SWAT_DIR)
        columns = model_columns(df)
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **{c: df[c].to_numpy(float) for c in SWAP_TARGETS},
                 **{f"{c}_column": columns.index(c) for c in SWAP_TARGETS})
    return dict(np.load(cache))


def confirm_rows(rule, variant="A0 shared", part="full"):
    """confirm_w2.csv for one threshold rule, variant and part, one row per model.
    A0 shared is each model's standard score; every model is scored on the same rows."""
    t = pd.read_csv(CONFIRM / "confirm_w2.csv")
    t = t[(t["rule"] == rule) & (t["variant"] == variant) & (t["part"] == part)].set_index("model")
    if t.empty or t.index.duplicated().any():
        raise SystemExit(f"confirm_w2.csv: expected one row per model for {rule} / {variant} / {part}")
    return t


def our_scores(per_sensor, files=("normal", "attack")):
    """Our detector's score on each file, its validation scores and its
    zero-alarm threshold, rebuilt from the saved per-sensor errors as
    confirm_w2.py does (no drift step). Stops unless the threshold matches the
    one confirm_w2.py recorded."""
    combine = json.loads((OURS_ERRORS / "summary.json").read_text())["combine"]
    raw = {f: np.load(OURS_ERRORS / f"{f}.npy").astype(np.float64) for f in files}
    is_val = assign_blocks(len(raw["normal"]), BLOCK_ROWS, VAL_SHARE, SPLIT_SEED)
    scores = scores_for(raw, combine, 1, per_sensor, is_val)
    tau = zero_alarm_threshold(np.where(is_val, scores["normal"], np.nan), w=1)
    variant = "A0 per-sensor" if per_sensor else "A0 shared"
    expected = confirm_rows("zero (B6)", variant).loc[OURS, "tau"]
    if not np.isclose(tau, expected, rtol=1e-9, atol=0):
        raise SystemExit(f"our {variant} threshold {tau} does not match confirm_w2.csv ({expected})")
    print(f"  check: rebuilt {variant} threshold {tau:.6g} matches confirm_w2.csv")
    return scores, scores["normal"][is_val], tau


# --------------------------------------------------------------------------
# a1 (COPY): forecasting skill adds nothing
# --------------------------------------------------------------------------
def fig_a1_forecasters():
    _, tsfm = overall_vus_pr()
    rand = random_level()
    pca = pick(tsfm, r"Plain PCA", 1).iloc[0]
    groups = [   # the controls run through the same detector code with a forecaster that has no skill
        [("Chronos-2", BLUE, pick(tsfm, r"Chronos-2 joint \d+x\d+", 9)),
         ("Repeat last value", GREY, pick(tsfm, r"Last value joint \d+x\d+", 9)),
         ("Context average", GREY, pick(tsfm, r"Context mean joint \d+x\d+", 9))],
        [("Chronos-2", BLUE, pick(tsfm, r"Chronos-2 FF-clamped joint \d+x\d+", 6)),
         ("Repeat last value", GREY, pick(tsfm, r"Last value FF-clamped joint \d+x\d+", 6)),
         ("Context average", GREY, pick(tsfm, r"Context mean FF-clamped joint \d+x\d+", 6))],
    ]
    fig, ax, rows, ys = rows_layout(groups, f"VUS-PR on {group_info()['attacks']} real attacks (higher is better)",
                                    xticks=np.arange(0, 1.01, 0.2), sort=False,
                                    titles=["Forecast error, zero-shot", "+ Forecast Fallback (our clamped fix)"])
    out = draw_bars(ax, rows, ys)
    add_refs(ax, [(rand["vus_pr"], f"random scores {rand['vus_pr']:.3f}", DASHED), (pca, f"PCA {pca:.3f}", DOTTED)])
    add_legend(fig, [Patch(color=BLUE, label="Chronos-2"), Patch(color=GREY, label="No-skill forecaster"),
                     RangeKey([], [], label="Range over settings")])
    finish(fig, "a1_forecasters", out + [random_record(rand)])


# --------------------------------------------------------------------------
# a2 (COPY): through the 9.5-hour attack, the forecaster copies, cross-sensor does not
# --------------------------------------------------------------------------
def fig_a2_copy_failure():
    start, end = next((s, e) for s, e, n in CORRECTED_ATTACK_RANGES if n == 28)
    pad = 3600
    rows = np.arange(start - pad, end + pad)
    hours = (rows - start) / 3600
    detectors = [("Cross-sensor (ours)", TEAL, None),   # None: our detector, rebuilt from its per-sensor errors
                 ("Chronos-2, zero-shot", BLUE, RESULTS / "tsfm" / "chronos2" / "joint_I128_H1_float32")]
    fig, ax = new_figure(10.5, 5.4, left=1.45, right=0.3, bottom=0.95, top=1.05)
    ax.set_yscale("log")
    ax.set_ylim(0.003, 3000)
    ax.set_xlim(hours[0], hours[-1])
    out, thresholds = [], []
    for label, color, folder in detectors:
        if folder is None:
            scores, val, tau = our_scores(per_sensor=False)   # tau: highest validation score, as below
            test, folder = scores["attack"], OURS_ERRORS
        else:
            val, test = np.load(folder / "val_scores.npy"), np.load(folder / "test_scores.npy")
            tau = np.nanmax(val)                        # alarm threshold (B6 rule: highest validation score)
        normal = np.nanmedian(val)                      # typical score on normal validation rows
        ratio = test / normal
        smooth = pd.Series(ratio[rows]).rolling(60, center=True, min_periods=30).median()
        ax.plot(hours, smooth, color=color, lw=2, solid_joinstyle="round", zorder=3)
        thresholds.append(tau / normal)
        out.append({"label": label, "folder": str(folder.relative_to(REPO_ROOT)), "normal_median": normal,
                    "threshold_x_normal": tau / normal,
                    "hour_before_x_normal": np.nanmedian(ratio[start - pad:start]),
                    "during_attack_x_normal": np.nanmedian(ratio[start:end]),
                    "attack_rows_above_threshold": np.nanmean(test[start:end] > tau)})
    cross, chronos = out
    mid = (end - start) / 3600 / 2
    ax.axvspan(0, (end - start) / 3600, color=LIGHT, lw=0, zorder=0)
    for a, b, number in CORRECTED_ATTACK_RANGES:       # other attacks inside the window (attack 27 ends 19 min before)
        if number != 28 and a < rows[-1] and b > rows[0]:
            lo, hi = (max(a, rows[0]) - start) / 3600, (min(b, rows[-1]) - start) / 3600
            ax.axvspan(lo, hi, color=LIGHT, lw=0, zorder=0)
            ax.text((lo + hi) / 2, 1.015, str(number), transform=ax.get_xaxis_transform(), ha="center",
                    va="bottom", fontsize=FS_NOTE, color=INK2)
    ax.axhspan(min(thresholds), max(thresholds), color=AXIS, lw=0, zorder=1)
    on_band = {**LABEL_BOX, "facecolor": LIGHT}                 # notes sit inside the shaded attack
    ax.text(0, 1.015, f"Attack 28: pump P-302 shut off for {(end - start) / 3600:.1f} h",
            transform=ax.get_xaxis_transform(), ha="left", va="bottom", fontsize=FS_NOTE, color=INK2)
    ax.text(mid, cross["during_attack_x_normal"] * 1.9,
            f"{cross['during_attack_x_normal']:.0f}\u00d7 normal, above its threshold for "
            f"{cross['attack_rows_above_threshold']:.0%} of the attack",
            ha="center", va="bottom", fontsize=FS_NOTE, color=INK, bbox=on_band, zorder=4)
    ax.text(mid + 0.6, 0.3, f"Chronos-2's error falls to {chronos['during_attack_x_normal']:.0%} of normal:\n"
            "the stopped plant is easy to copy\n"
            f"(above its threshold for {chronos['attack_rows_above_threshold']:.1%} of the attack)",
            ha="center", va="center", fontsize=FS_NOTE, color=INK, linespacing=1.3, bbox=on_band, zorder=4)
    ax.yaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10, 100, 1000]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,g}\u00d7"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xticks([-1, 0, 2, 4, 6, 8, 10])
    ax.tick_params(labelsize=FS_TICK, pad=8)
    ax.yaxis.grid(True, color=GRID, lw=1.0)
    ax.set_axisbelow(True)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlabel("Hours since the attack began (1-minute medians)", fontsize=FS_NOTE, labelpad=12)
    ax.set_ylabel("Score \u00f7 its typical normal score", fontsize=FS_NOTE, labelpad=12)
    add_legend(fig, [Line2D([], [], color=TEAL, lw=3, label="Cross-sensor (ours)"),
                     Line2D([], [], color=BLUE, lw=3, label="Chronos-2 (128 s context)"),
                     Patch(color=AXIS, label="Alarm thresholds")])
    finish(fig, "a2_copy_failure", out)


# --------------------------------------------------------------------------
# b1 (HIDE): what a swap looks like
# --------------------------------------------------------------------------
def fig_b1_swap_example(target="LIT301", length_s=1800):
    segments = json.loads((SWAP_DIR / "segments.json").read_text())
    is_injected = np.load(SWAP_DIR / "is_injected.npy")
    levels = tank_levels()
    raw = levels[target]
    scaled = np.load(SWAP_DIR / "test_x.npy", mmap_mode="r")[:, int(levels[f"{target}_column"])]
    # scaling is affine, so recover it exactly from the rows no swap touched
    slope, intercept = np.polyfit(scaled[~is_injected], raw[~is_injected], 1)
    fit_error = np.abs(slope * scaled[~is_injected] + intercept - raw[~is_injected]).max()
    if fit_error > 1e-6:
        raise SystemExit(f"b1: the scaled and raw {target} do not line up (max error {fit_error:.2e} mm)")
    swapped = slope * np.asarray(scaled) + intercept
    candidates = [s for s in segments if s["target"] == target and s["length_s"] == length_s]
    change = [np.abs(swapped[s["start"]:s["end"]] - raw[s["start"]:s["end"]]).mean() for s in candidates]
    seg = candidates[np.argsort(change)[len(change) // 2]]   # the median-sized change: typical, not the most visible
    pad = 45 * 60
    rows = np.arange(seg["start"] - pad, seg["end"] + pad)
    inside = (rows >= seg["start"]) & (rows < seg["end"])
    if not np.allclose(swapped[rows[~inside]], raw[rows[~inside]], atol=1e-6):
        raise SystemExit("b1: the swapped series differs from the real one outside the segment")
    minutes = (rows - seg["start"]) / 60

    # our detector with per-sensor thresholds (the setting that catches 29 of 30 swaps): its score on the
    # swapped file and on the same rows of the untouched file, as the lowest score of the last w seconds,
    # so the line crosses the threshold exactly where the alarm rule fires
    scores, _, tau = our_scores(per_sensor=True, files=("normal", "attack", "swap"))
    lowest = {f: pd.Series(scores[f]).rolling(DEFAULT_PERSISTENCE).min().to_numpy() for f in ("swap", "attack")}
    alarm = {f: alarms(scores[f], tau, DEFAULT_PERSISTENCE) for f in ("swap", "attack")}
    for f in lowest:
        if not np.array_equal(alarm[f][rows], lowest[f][rows] > tau):
            raise SystemExit(f"b1: the plotted {f} score does not cross the threshold where the alarm fires")
    in_seg = slice(seg["start"], seg["end"])
    if not alarm["swap"][in_seg].any() or alarm["attack"][in_seg].any():
        raise SystemExit("b1: this segment is not a real detection (alarm on the swap and none without it)")
    first_alarm_s = int(np.argmax(alarm["swap"][in_seg]))

    fig = plt.figure(figsize=(10.5, 6.2))
    ax = fig.add_axes((0, 0, 1, 1))
    ax2 = fig.add_axes((0, 0, 1, 1), sharex=ax)
    place_axes(fig, ax, left=1.45, right=0.3, bottom=0.95 + 1.5 + 0.7, top=1.05)
    place_axes(fig, ax2, left=1.45, right=0.3, bottom=0.95, top=1.05 + 2.0 + 0.7)
    for a in (ax, ax2):
        a.axvspan(0, length_s / 60, color=ORANGE, alpha=0.08, lw=0, zorder=0)
        a.tick_params(labelsize=FS_TICK, pad=8)
        a.yaxis.grid(True, color=GRID, lw=1.0)
        a.set_axisbelow(True)
        a.spines["bottom"].set_visible(False)
    ax.plot(minutes, raw[rows], color=INK2, lw=2, zorder=2)
    ax.plot(minutes[inside], swapped[rows][inside], color=ORANGE, lw=2.6, zorder=3)
    ax.set_xlim(minutes[0], minutes[-1])
    ax.text(0, 1.015, f"{length_s // 60}-minute swap", transform=ax.get_xaxis_transform(), ha="left", va="bottom",
            fontsize=FS_NOTE, color=INK2)
    ax.set_xticks(np.arange(-40, minutes[-1] + 1, 20))
    ax.set_yticks([800, 900, 1000])
    ax.tick_params(labelbottom=False)
    ax.set_ylabel(f"Tank {target[3:]} level (mm)", fontsize=FS_NOTE, labelpad=12)

    ax2.plot(minutes, lowest["attack"][rows] / tau, color=GREY, lw=2, zorder=2)
    ax2.plot(minutes, lowest["swap"][rows] / tau, color=TEAL, lw=2.2, zorder=3)
    ax2.axhline(1, color=INK2, lw=1.6, ls=DASHED, zorder=1.5)
    ax2.set_ylim(0, 3.2)
    ax2.set_yticks([0, 1, 2, 3])
    ax2.text(0, 1.015, "Our detector (per-sensor thresholds): alarm after 10 s above 1",
             transform=ax2.transAxes, ha="left", va="bottom", fontsize=FS_NOTE, color=INK2)
    t_alarm = first_alarm_s / 60
    ax2.plot(t_alarm, lowest["swap"][seg["start"] + first_alarm_s] / tau, "o", ms=11, mfc=TEAL, mec=SURFACE,
             mew=2, zorder=4)
    ax2.text(-1.5, 1.75, f"Alarm {first_alarm_s} s\ninto the swap", ha="right", va="center", fontsize=FS_NOTE,
             color=INK, linespacing=1.2, bbox=LABEL_BOX, zorder=4)
    ax2.set_xlabel("Minutes from the start of the swap", fontsize=FS_NOTE, labelpad=12)
    ax2.set_ylabel("Score ÷\nthreshold", fontsize=FS_NOTE, labelpad=12, linespacing=1.1)
    add_legend(fig, [Line2D([], [], color=INK2, lw=3, label="Real reading"),
                     Line2D([], [], color=ORANGE, lw=3, label="After the swap"),
                     Line2D([], [], color=TEAL, lw=3, label="Score with the swap"),
                     Line2D([], [], color=GREY, lw=3, label="Without the swap")])
    d = swapped[seg["start"]:seg["end"]] - raw[seg["start"]:seg["end"]]
    print(f"  {len(candidates)} {target} segments of {length_s // 60} min; mean |change| per segment (mm): "
          + ", ".join(f"{c:.1f}" for c in sorted(change)))
    print(f"  our detector: alarm {first_alarm_s} s into the segment; peak score / threshold "
          f"{np.nanmax(lowest['swap'][in_seg]) / tau:.2f} with the swap, {np.nanmax(lowest['attack'][in_seg]) / tau:.2f} without")
    finish(fig, "b1_swap_example", [{**seg, "scale_mm_per_unit": slope, "offset_mm": intercept,
                                     "scale_fit_max_error_mm": fit_error, "mean_abs_change_mm": np.abs(d).mean(),
                                     "max_abs_change_mm": np.abs(d).max(),
                                     "rule": "median mean |change| among this target's segments of this length",
                                     "ours_threshold_per_sensor": tau, "ours_first_alarm_s": first_alarm_s,
                                     "ours_peak_over_threshold_swap": np.nanmax(lowest["swap"][in_seg]) / tau,
                                     "ours_peak_over_threshold_without": np.nanmax(lowest["attack"][in_seg]) / tau,
                                     "ours_source": str(OURS_ERRORS.relative_to(REPO_ROOT))}])


# --------------------------------------------------------------------------
# b2 (HIDE): the blind spot
# --------------------------------------------------------------------------
def fig_b2_blind_spot():
    ev = pd.read_csv(SWAP_DIR / "eval" / "overall.csv").set_index("model")
    paired = ev["paired AUC"].rename("injection/nonlinear_swap/eval/overall.csv")
    base = pd.read_csv(RESULTS / "baselines_compare" / "overall.csv").set_index("model")["swap_paired_auc"]
    base.name = "baselines_compare/overall.csv"
    shared = paired.dropna().index.intersection(base.index)
    gap = (paired[shared] - base[shared]).abs().max()
    if len(shared) < 5 or not gap < 1e-12:
        raise SystemExit(f"b2: the swap tables disagree on {list(shared)} (largest gap {gap})")
    # our detector's paired AUC (standard score) and the per-sensor catch counts come from confirm_w2.csv;
    # its same-second cross-sensor row must equal the swap evaluation's, so the two tables measure alike
    standard = confirm_rows("zero (B6)")["swap_paired_auc"].rename("baselines_compare/confirm_w2.csv")
    per_sensor = confirm_rows("zero (B6)", "A0 per-sensor")
    same_second = abs(standard["Cross-sensor W0 (same second)"] - paired["Cross-sensor (fair oracle)"])
    if not same_second < 1e-6:                                 # float rounding only
        raise SystemExit(f"b2: confirm_w2.csv and the swap evaluation disagree on the same-second detector "
                         f"({same_second})")
    print(f"  check: the {len(shared)} models in both swap tables agree to {gap:.0e}; confirm_w2.csv's "
          f"same-second cross-sensor matches the swap evaluation to {same_second:.0e}")
    oracle = ev.loc["Oracle (attacker's decomposition)", "ROC-AUC"]
    groups = [
        [("Cross-sensor, gapped window (ours)", TEAL, pick(standard, re.escape(OURS), 1)),
         ("Cross-sensor, same second", TEAL_SOFT, pick(paired, r"Cross-sensor \(fair oracle\)", 1))],
        [("Windowed PCA", GREY, pick(paired, r"Windowed PCA \(w=50\)", 1)),
         ("PCA", GREY, pick(paired, r"Plain PCA", 1)),
         ("1D-CNN", GREY, pick(paired, r"CNN seed \d", 3)),
         ("Autoencoders", GREY, pick(base, r"AE-(Fung|TSBAD) seed \d", 6)),
         ("Robust covariance", GREY, pick(base, r"MCD", 1))],
        [("Chronos-2, with or without fallback", BLUE, pick(paired, r"Chronos-2 (joint|alone|FF-clamped joint) \d+x\d+", 6))],
        [("Model that built the swap\u2020", INK2, pd.Series({"Oracle (attacker's decomposition) ROC-AUC": oracle},
                                                       name="injection/nonlinear_swap/eval/overall.csv"))],
    ]
    fig, ax, rows, ys = rows_layout(groups, "Paired AUC, 30 injected segments (0.5 = no change)",
                                    xlim=(0.44, 0.92), xticks=np.arange(0.5, 0.81, 0.1), sort=False,
                                    group_gap=0.3)
    w, h = fig.get_size_inches()
    left = ax.get_position().x0 * w
    fig.set_size_inches(w, h + 0.45)                                    # room for the footnote
    place_axes(fig, ax, left=left, right=0.3, bottom=0.95 + 0.45, top=1.05)
    h += 0.45
    ax.spines["left"].set_visible(False)
    add_refs(ax, [(0.5, "0.5 = no change", DASHED)])
    out = []
    for (label, color, values), y in zip(rows, ys):
        hollow = color in (INK2, TEAL_SOFT)
        edge = TEAL if color == TEAL_SOFT else INK2
        for v in values:
            ax.plot(v, y, "o", ms=13, mfc=SURFACE if hollow else color, mec=edge if hollow else SURFACE,
                    mew=2.5 if hollow else 2, zorder=3)
        ax.text(values.max() + 0.012, y, value_text(values) + ("\u2020" if color == INK2 else ""), va="center",
                ha="left", fontsize=FS_LABEL, color=INK, fontweight="semibold" if color == TEAL else "normal",
                bbox=LABEL_BOX, zorder=4)
        out.append(record(label, values))

    # caught at a threshold (real detections, per-sensor thresholds set on normal data): stated in the poster
    # text beside this figure, so recorded in the CSV and printed here, not drawn
    def caught(model):
        r = per_sensor.loc[model]
        return int(r["swap_real_detections"]), int(r["swap_segments"]), r["false_alarms_per_day"]
    ours, total, ours_fa = caught(OURS)
    wpca, _, wpca_fa = caught("Windowed PCA (w=50)")
    others = ["Plain PCA", "CNN seed 0", "CNN seed 1", "CNN seed 2", "Cross-sensor W0 (same second)"]
    rest = max(caught(m)[0] for m in others)
    print(f"  caught at per-sensor thresholds: ours {ours}/{total} ({ours_fa:.1f} false alarms/day on real data), "
          f"windowed PCA {wpca} ({wpca_fa:.0f}/day), PCA, CNN and same-second cross-sensor at most {rest}")
    fig.text(0.012, 0.14 / h, "\u2020 Reference for how detectable the swap is; plain ROC-AUC, as it has no unswapped run to pair with.",
             ha="left", va="bottom", fontsize=FS_SMALL, color=INK2)
    add_legend(fig, [Line2D([], [], ls="none", marker="o", ms=13, mfc=c, mec=SURFACE, mew=2, label=t)
                     for c, t in ((TEAL, "Ours"), (GREY, "Classical"), (BLUE, "Foundation model"))]
               + [Line2D([], [], ls="none", label="One dot per seed or setting")])
    out.append({"label": "caught at per-sensor thresholds (real detections)", "runs": 1,
                "models": f"ours {ours}/{total} at {ours_fa:.2f} FA/day; windowed PCA {wpca}/{total} at "
                          f"{wpca_fa:.1f} FA/day; {', '.join(others)}: at most {rest}",
                "source": "baselines_compare/confirm_w2.csv (zero (B6), A0 per-sensor, full)"})
    finish(fig, "b2_blind_spot", out)


# --------------------------------------------------------------------------
# c1 (PREDICT): attacks caught against false alarms, thresholds from normal data only
# --------------------------------------------------------------------------
def fig_c1_operating_points():
    t = confirm_rows(BUDGET)
    budget = float(BUDGET.split("/")[0])

    def point(model):
        r = t.loc[model]
        return {"model": model, "false_alarms_per_day": r["false_alarms_per_day"],
                "caught": int(r["real_attacks_caught"]), "attacks": int(r["real_attacks"]),
                "normal_time_alarmed": r["normal_time_alarmed"]}
    ours, same_second = point(OURS), point("Cross-sensor W0, linear only")
    wpca, pca = point("Windowed PCA (w=50)"), point("Plain PCA")
    cnns = [point(f"CNN seed {s}") for s in (0, 1, 2)]
    n = ours["attacks"]
    if any(p["attacks"] != n for p in (same_second, wpca, pca, *cnns)):
        raise SystemExit("c1: the detectors were not scored on the same attacks")

    fig, ax = new_figure(10.5, 6.2, left=1.25, right=0.35, bottom=1.55, top=0.6)
    ax.set_xscale("log")
    ax.set_xlim(0.5, 400)
    ax.set_ylim(0, 39)
    ax.axvspan(budget, 400, color=LIGHT, lw=0, zorder=0)
    ax.axvline(budget, color=INK2, lw=1.6, ls=DASHED, zorder=1.5)
    ax.text(budget, 1.015, f"Budget: {budget:g} false alarms/day on normal data", transform=ax.get_xaxis_transform(),
            ha="left", va="bottom", fontsize=FS_NOTE, color=INK2)
    ax.text(380, 0.8, "over budget", ha="right", va="bottom", fontsize=FS_NOTE, color=INK2)

    def dot(p, color, ms=13, hollow=False):
        ax.plot(p["false_alarms_per_day"], p["caught"], "o", ms=ms, mfc=SURFACE if hollow else color,
                mec=color if hollow else SURFACE, mew=2.5 if hollow else 2, zorder=4)

    # same linear model, only the inputs change: the window's effect
    ax.annotate("", xy=(ours["false_alarms_per_day"] * 1.25, ours["caught"] - 0.5),
                xytext=(same_second["false_alarms_per_day"] / 1.2, same_second["caught"] + 0.5),
                arrowprops={"arrowstyle": "-|>,head_length=0.7,head_width=0.35", "color": TEAL, "lw": 2.2,
                            "shrinkA": 0, "shrinkB": 0}, zorder=3)
    for c in cnns:
        dot(c, GREY, ms=12)
    dot(wpca, GREY, ms=12)
    dot(pca, GREY, ms=12)
    dot(same_second, TEAL, ms=14, hollow=True)
    dot(ours, TEAL, ms=17)

    ax.text(0.56, 35.4, "Cross-sensor, gapped window (ours)", ha="left", va="bottom",
            fontsize=FS_LABEL, fontweight="semibold", color=INK, bbox=LABEL_BOX, zorder=5)
    ax.text(0.56, 35.1, f"{ours['caught']} of {n} attacks at {ours['false_alarms_per_day']:.1f} false alarms/day,\n"
            f"alarm on {percent(ours['normal_time_alarmed'])} of normal time", ha="left", va="top",
            fontsize=FS_NOTE, color=INK, linespacing=1.25, bbox=LABEL_BOX, zorder=5)
    ax.text(wpca["false_alarms_per_day"] * 1.3, wpca["caught"] + 0.25,
            f"Windowed PCA: {wpca['caught']} at {wpca['false_alarms_per_day']:.1f}/day", ha="left", va="bottom",
            fontsize=FS_NOTE, color=INK, bbox=LABEL_BOX, zorder=5)
    ax.text(pca["false_alarms_per_day"] * 1.3, pca["caught"] - 0.25,
            f"PCA: {pca['caught']} at {pca['false_alarms_per_day']:.1f}/day", ha="left", va="top",
            fontsize=FS_NOTE, color=INK, bbox=LABEL_BOX, zorder=5)
    fa = [c["false_alarms_per_day"] for c in cnns]
    got = [c["caught"] for c in cnns]
    shown = [c["normal_time_alarmed"] for c in cnns]
    ax.text(380, min(got) - 1.4, f"1D-CNN, 3 seeds:\n{min(got)} to {max(got)} at {min(fa):.0f} to {max(fa):.0f}/day,\n"
            f"alarm on {100 * min(shown):.0f} to {max(shown):.0%} of normal time", ha="right", va="top",
            fontsize=FS_NOTE, color=INK, linespacing=1.25, bbox={**LABEL_BOX, "facecolor": LIGHT}, zorder=5)
    ax.text(380, same_second["caught"] - 2.0,
            f"Same linear model,\nsame-second inputs:\n{same_second['caught']} at "
            f"{same_second['false_alarms_per_day']:.0f}/day", ha="right", va="top", fontsize=FS_NOTE, color=INK,
            linespacing=1.25, bbox={**LABEL_BOX, "facecolor": LIGHT}, zorder=5)
    ax.text(9, 26.8, "+ gapped window", ha="center", va="center", fontsize=FS_NOTE, fontweight="semibold",
            color=INK, bbox=LABEL_BOX, zorder=5)

    ax.xaxis.set_major_locator(FixedLocator([1, 3, 10, 30, 100, 300]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([0, 8, 16, 24, 32])
    ax.tick_params(labelsize=FS_TICK, pad=8)
    ax.grid(True, color=GRID, lw=1.0)
    ax.set_axisbelow(True)
    ax.set_xlabel("False alarms per day on the test data (log scale)", fontsize=FS_NOTE, labelpad=12)
    ax.set_ylabel(f"Attacks caught (of {n})", fontsize=FS_NOTE, labelpad=12)
    w, h = fig.get_size_inches()
    allowed = BUDGET.replace("/", " false alarms/")
    fig.text(0.012, 0.42 / h, f"The same rule for every detector: threshold set on normal validation data only "
             f"({allowed} allowed there),", ha="left", va="bottom", fontsize=FS_SMALL, color=INK2)
    fig.text(0.012, 0.14 / h, "then applied unchanged to the test data.", ha="left", va="bottom", fontsize=FS_SMALL,
             color=INK2)
    out = [{**p, "label": label, "rule": BUDGET, "variant": "A0 shared", "source": "baselines_compare/confirm_w2.csv"}
           for label, p in (("Cross-sensor, gapped window (ours)", ours), ("Same model, same-second inputs", same_second),
                            ("Windowed PCA", wpca), ("PCA", pca), *(("1D-CNN", c) for c in cnns))]
    finish(fig, "c1_operating_points", out)


# --------------------------------------------------------------------------
# c2 (PREDICT): one model, four views of the data
# --------------------------------------------------------------------------
LINEAR_VIEWS = (   # (slug, label under the bar, colour); what each reads comes from its summary.json
    ("cross_sensor_w0lin", "Other sensors,\nthis second", TEAL_SOFT),
    ("cross_sensor_w1lin", "Other sensors,\nlast 50 s", TEAL_SOFT),
    ("cross_sensor_w3lin", "+ this sensor,\nlast 10 s", TEAL_SOFT),
    ("cross_sensor_w2lin", "+ this sensor,\n30–60 s ago", TEAL),
)


def identical_rows():
    """The rows confirm_w2.py scored every model on: rows every model (as it is, and
    drift-recentred) scores on the Attack file and both swap files. Cached; stops
    unless the count matches the one confirm_w2.py logged."""
    cache = CACHE / "confirm_identical_rows.npy"
    if cache.exists():
        return np.load(cache)
    from confirm_w2 import MODELS as CONFIRM_MODELS, SWAPS as CONFIRM_SWAPS
    from accumulate_evidence import RECENTRE
    from ics_tsfm.detect.recentre import recentre
    ok = None
    for slug in CONFIRM_MODELS:
        for f in ("attack", *CONFIRM_SWAPS):
            score = np.load(RESULTS / "drift" / "sensor_errors" / slug / f"{f}.npy").max(axis=1).astype(np.float64)
            row_ok = np.isfinite(score) & np.isfinite(recentre(score[:, None], *RECENTRE)[:, 0])
            ok = row_ok if ok is None else ok & row_ok
    logged = re.search(r"([\d,]+) identical rows", (CONFIRM / "confirm_w2_log.txt").read_text())
    if logged is None or ok.sum() != int(logged[1].replace(",", "")):
        raise SystemExit(f"rebuilt {ok.sum():,} identical rows, confirm_w2.py logged {logged and logged[1]}")
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(cache, ok)
    return ok


def linear_view_vus():
    """VUS-PR (all attacks / without attack 28) of the four linear views and of random
    scores, on confirm_w2.py's rows. Cached: each VUS takes about 2 minutes. Stops
    unless the two views confirm_w2.py also scored come out the same."""
    cache = CACHE / "linear_views_vus.json"
    if cache.exists():
        return json.loads(cache.read_text())
    rows = identical_rows()
    is_attack, not_28 = np.zeros(len(rows), bool), np.ones(len(rows), bool)
    for a, b, number in CORRECTED_ATTACK_RANGES:
        is_attack[a:b] = True
        not_28[a:b] = not_28[a:b] & (number != 28)
    scores = {slug: np.load(RESULTS / "drift" / "sensor_errors" / slug / "attack.npy").max(axis=1).astype(np.float64)
              for slug, *_ in LINEAR_VIEWS}
    scores["random"] = np.random.default_rng(0).random(len(rows))
    print("  computing VUS-PR of the linear views on confirm_w2.py's rows (about 10 minutes, cached afterwards)")
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = {(k, which): pool.submit(vus, s[keep], is_attack[keep])
                for k, s in scores.items() for which, keep in (("all", rows), ("no28", rows & not_28))}
        out = {f"{k} {which}": job.result()[0] for (k, which), job in jobs.items()}
    known = pd.read_csv(CONFIRM / "confirm_w2_vus.csv")
    known = known[(known["variant"] == "A0 shared") & (known["part"] == "full")]
    for slug, model in (("cross_sensor_w0lin", "Cross-sensor W0, linear only"), (OURS_ERRORS.name, OURS)):
        for which in ("all", "no28"):
            ref = known[(known["model"] == model) & (known["attacks"] == which)]["vus_pr"].iloc[0]
            if abs(out[f"{slug} {which}"] - ref) > 1e-9:
                raise SystemExit(f"{slug} {which}: VUS-PR {out[f'{slug} {which}']} here, {ref} in confirm_w2_vus.csv")
    print("  check: the two views confirm_w2.py scored match confirm_w2_vus.csv")
    out["rows"] = int(rows.sum())
    CACHE.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, indent=2))
    return out


def fig_c2_window_ablation(which="all"):
    v = linear_view_vus()
    width, top, plot, below = 10.5, 0.65, 3.1, 2.4
    height = top + plot + below
    fig, ax = new_figure(width, height, left=1.65, right=0.3, bottom=below, top=top)
    xs = np.arange(len(LINEAR_VIEWS))
    ax.set_xlim(-0.55, len(LINEAR_VIEWS) - 0.45)
    ax.set_ylim(0, 1.0)
    out = []
    for x, (slug, label, color) in zip(xs, LINEAR_VIEWS):
        val = v[f"{slug} {which}"]
        rounded_bar(ax, x, val, 0.58, color, vertical=True)
        ax.text(x, val + 0.02, f"{val:.3f}", ha="center", va="bottom", fontsize=FS_LABEL, color=INK,
                fontweight="semibold" if color == TEAL else "normal")
        out.append({"label": label.replace("\n", " "), "model": slug, "attacks": which, "vus_pr": val,
                    "rows": v["rows"], "source": "computed here on confirm_w2.py's rows (cache/linear_views_vus.json)"})
    # the reading the poster states: other sensors' history helps a little, the sensor's own recent value adds
    # little (under 0.02), its own value behind the 30 s gap lifts the detector most
    ours, recent = out[3]["vus_pr"], out[2]["vus_pr"]
    if not (out[1]["vus_pr"] > out[0]["vus_pr"] and abs(recent - out[1]["vus_pr"]) < 0.02
            and ours > max(r["vus_pr"] for r in out[:3]) + 0.05):
        raise SystemExit(f"c2: the four views no longer tell the story the notes state: {[r['vus_pr'] for r in out]}")
    ax.text(xs[2], recent + 0.12, "little gain", ha="center", va="bottom", fontsize=FS_NOTE, color=INK2,
            fontweight="semibold")
    ax.text(xs[3], ours + 0.12, "ours", ha="center", va="bottom", fontsize=FS_NOTE, color="#0e7a54",
            fontweight="semibold")
    rand = v[f"random {which}"]
    ax.axhline(rand, color=INK2, lw=1.6, ls=DASHED, zorder=1.5)
    ax.set_xticks([])
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda val, _: "0" if val == 0 else f"{val:.1f}"))
    ax.tick_params(labelsize=FS_TICK, pad=8)
    ax.yaxis.grid(True, color=GRID, lw=1.0)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.set_ylabel("Detection score (VUS-PR)", fontsize=FS_NOTE, labelpad=12)

    # under each bar, what the prediction reads: a dot for every delay it is given (other sensors on the top
    # strip, the sensor itself below), read from the model's summary.json; the strips span the last 60 s
    pos = ax.get_position()
    slot = pos.width / len(LINEAR_VIEWS)
    strip_w, strip_h, gap = 0.8 * slot, 0.15 / height, 0.11 / height
    y_top = pos.y0 - 0.42 / height
    for i, (slug, label, color) in enumerate(LINEAR_VIEWS):
        summary = json.loads((RESULTS / "drift" / "sensor_errors" / slug / "summary.json").read_text())
        if summary["nonlinear"] != "none":
            raise SystemExit(f"c2: {slug} is not the linear-only model")
        x0 = pos.x0 + (i + 0.1) * slot
        p = fig.add_axes((x0, y_top - 2 * strip_h - gap, strip_w, 2 * strip_h + gap))
        p.set_xlim(-62, 6)
        p.set_ylim(0, 2 * strip_h + gap)
        p.axis("off")
        for row, lags in ((1, summary["lags"]), (0, summary["own_lags"])):
            y = row * (strip_h + gap)
            p.add_patch(Rectangle((-60, y), 60, strip_h, facecolor=LIGHT, edgecolor="none"))
            p.plot([-lag for lag in lags], [y + strip_h / 2] * len(lags), "o", ms=7.5, mfc=TEAL, mec=SURFACE,
                   mew=1.2, ls="none", zorder=3, clip_on=False)
        p.plot(4.5, strip_h / 2, "o", ms=9, mfc=SURFACE, mec=INK, mew=1.8, zorder=4, clip_on=False)  # judged value
        out[i].update(other_lags=" ".join(map(str, summary["lags"])), own_lags=" ".join(map(str, summary["own_lags"])))
        fig.text(x0 + strip_w / 2, y_top - 2 * strip_h - gap - 0.14 / height, label, ha="center", va="top",
                 fontsize=FS_NOTE, color=INK, linespacing=1.15,
                 fontweight="semibold" if color == TEAL else "normal")
    first = pos.x0 + 0.1 * slot
    for row, text in ((1, "other sensors"), (0, "this sensor")):
        fig.text(first - 0.08 / width, y_top - 2 * strip_h - gap + row * (strip_h + gap) + strip_h / 2, text,
                 ha="right", va="center", fontsize=FS_SMALL, color=INK2)
    for at, text, ha in ((-60, "60 s ago", "left"), (6, "now", "right")):    # the time scale, over the first strips
        fig.text(first + (at + 62) / 68 * strip_w, y_top + 0.05 / height, text, ha=ha, va="bottom",
                 fontsize=FS_SMALL, color=INK2)
    fig.text(0.012, 0.42 / height, "Same linear regression in all four. Each dot is one reading the prediction uses "
             "(one every 10 s; 1, 5 and 10 s ago", ha="left", va="bottom", fontsize=FS_SMALL, color=INK2)
    fig.text(0.012, 0.14 / height, f"in the third); circle = the value it judges. Dashed line: random scores "
             f"({rand:.2f}).", ha="left", va="bottom", fontsize=FS_SMALL, color=INK2)
    finish(fig, "c2_window_ablation", out + [{"label": "random scores", "attacks": which, "vus_pr": rand,
                                              "rows": v["rows"], "source": "uniform random, seed 0"}])


FIGURES = {"a1": fig_a1_forecasters, "a2": fig_a2_copy_failure, "b1": fig_b1_swap_example,
           "b2": fig_b2_blind_spot, "c1": fig_c1_operating_points, "c2": fig_c2_window_ablation}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("figures", nargs="*", metavar="figure", help=f"any of {', '.join(FIGURES)} (default: all)")
    args = parser.parse_args()
    unknown = sorted(set(args.figures) - set(FIGURES))
    if unknown:
        parser.error(f"unknown figure(s) {unknown}; choose from {list(FIGURES)}")
    print(f"font: {apply_style()}")
    for name in args.figures or FIGURES:
        print(f"\n{name}:")
        FIGURES[name]()


if __name__ == "__main__":
    main()
