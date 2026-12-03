"""Tests for the nonlinear swap on small made-up data (no dataset needed).

The central one checks the design on a plant where the answer is known:
y = a + b^2 + noise. A linear model sees a but none of b^2 (b is symmetric,
so b^2 is uncorrelated with b); the swap must keep y's correlation with a and
b and its variance, while the oracle's error grows."""
import numpy as np
import pytest

from ics_tsfm.injection import (blend_weights, eligible_rows, fit_decomposition, pick_donor,
                                place_segments, runs_from, screen_target, smoothed_nonlinear_part,
                                swap_segment)

SECOND = np.timedelta64(1, "s")


def made_up_plant(n=60_000, seed=0):
    """Columns [a, b, y], y = a + b^2 - 1 + small noise; a and b are short
    moving averages of noise: smooth enough to look like signals, rough enough
    that a few segments hold thousands of independent samples (smoother
    drivers made the correlation checks below a coin toss)."""
    rng = np.random.default_rng(seed)
    smooth = lambda v: np.convolve(v, np.ones(5) / np.sqrt(5), mode="same")  # noqa: E731
    a, b = smooth(rng.normal(size=n)), smooth(rng.normal(size=n))
    y = a + b ** 2 - 1 + 0.05 * rng.normal(size=n)
    return np.c_[a, b, y]


# --- placement ----------------------------------------------------------------


def test_runs_from_matches_its_docstring():
    assert runs_from(np.array([True, True, False, True, True, True])).tolist() == [2, 1, 0, 3, 2, 1]


def test_eligible_rows_keep_their_distance_from_attacks_ends_and_gaps():
    n = 100
    ts = np.datetime64("2015-12-28T10:00:00") + np.arange(n) * SECOND
    ts[60:] += 82 * SECOND                       # a recording gap between rows 59 and 60
    attack = np.zeros(n, bool)
    attack[30:35] = True
    ok = eligible_rows(attack, ts, margin=5)
    bad = np.r_[0, 30, 31, 32, 33, 34, 59, 60, n - 1]
    for i in np.flatnonzero(ok):
        assert np.abs(i - bad).min() >= 5
    assert ok[5] and ok[25] and ok[39] and ok[54] and ok[65] and ok[94]
    assert not ok[4] and not ok[26] and not ok[38] and not ok[55] and not ok[64] and not ok[95]


def test_segments_fit_in_eligible_rows_apart_and_reproducibly():
    eligible = np.ones(5000, bool)
    eligible[1000:1500] = False
    lengths = [300, 100, 100, 50]
    placed = place_segments(eligible, lengths, spacing=200, rng=np.random.default_rng(0))
    assert [e - s for s, e in placed] == lengths
    for s, e in placed:
        assert eligible[s:e].all()
    starts = sorted(placed)
    for (_, e1), (s2, _) in zip(starts, starts[1:]):
        assert s2 - e1 >= 200
    assert placed == place_segments(eligible, lengths, spacing=200, rng=np.random.default_rng(0))


def test_donor_is_far_enough_and_fully_eligible():
    eligible = np.ones(10_000, bool)
    eligible[6000:6500] = False
    for seed in range(20):
        d = pick_donor(eligible, (2000, 2600), min_distance=3000, rng=np.random.default_rng(seed))
        assert abs(d - 2000) >= 3000 and eligible[d:d + 600].all()


def test_placement_says_so_when_there_is_no_room():
    with pytest.raises(RuntimeError, match="no room"):
        place_segments(np.ones(100, bool), [60, 60], spacing=10, rng=np.random.default_rng(0))


# --- the swap -----------------------------------------------------------------


def test_blend_rises_holds_and_falls_without_reaching_the_ends():
    w = blend_weights(10, 3)
    assert w.tolist()[3:7] == [1, 1, 1, 1]
    assert np.all(np.diff(w[:4]) > 0) and np.all(np.diff(w[6:]) < 0)
    assert 0 < w[0] < 1 and 0 < w[-1] < 1


def test_swapping_with_itself_changes_nothing_and_values_stay_in_range():
    x = made_up_plant(5000)
    dec = fit_decomposition(x, 2, np.arange(5000))
    nl = smoothed_nonlinear_part(dec, x, 31)
    y = x[:, 2]
    same = swap_segment(y, nl, (1000, 1400), donor=1000, value_range=(y.min(), y.max()), blend=50)
    assert np.allclose(same, y[1000:1400])
    narrow = swap_segment(y, nl, (1000, 1400), donor=3000, value_range=(-0.1, 0.1), blend=0 + 1)
    w = blend_weights(400, 1)
    assert np.all(np.abs(narrow - (1 - w) * y[1000:1400]) <= 0.1 * w + 1e-12)


def test_screen_finds_the_nonlinear_target():
    x = made_up_plant()
    train, held_out = np.arange(0, 40_000), np.arange(40_000, 60_000)
    r = screen_target(x, 2, train, held_out)
    assert r["r2_nonlinear"] > 0.95 and r["gain"] > 0.2 and r["nonlinear_share"] > 3


def test_swap_keeps_linear_relations_but_the_oracle_sees_it():
    x = made_up_plant()
    dec = fit_decomposition(x, 2, np.arange(len(x)))
    nl = smoothed_nonlinear_part(dec, x, 1)
    y = x[:, 2]
    rng = np.random.default_rng(1)
    rows, new = [], []
    for start in range(1000, 28_000, 900):         # 30 segments of 600 rows, donors 30,000 rows on
        seg = (start, start + 600)
        new.append(swap_segment(y, nl, seg, start + 30_000 + rng.integers(0, 500),
                                (-np.inf, np.inf), blend=1))
        rows.append(np.arange(*seg))
    rows, new = np.concatenate(rows), np.concatenate(new)
    for col in (0, 1):
        assert abs(np.corrcoef(new, x[rows, col])[0, 1] - np.corrcoef(y[rows], x[rows, col])[0, 1]) < 0.05
    assert abs(new.std() / y[rows].std() - 1) < 0.15
    lin, nl_raw = dec.parts(x, rows)
    oracle_before = np.abs(y[rows] - lin - nl_raw).mean()
    oracle_after = np.abs(new - lin - nl_raw).mean()
    assert oracle_after > 5 * oracle_before
