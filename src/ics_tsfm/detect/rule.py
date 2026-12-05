"""Detection rule (Phase A, Step 7): turning anomaly scores into alarms.

Every model gives one score per row (NaN where it cannot score). The rule:

  1. A row is "suspicious" when its score is above the threshold tau.
  2. An alarm is raised at row t only when the last w scored rows, t included,
     are all suspicious ("alarm persistence", w = 10 seconds by default).
     A NaN row is never suspicious, so a run never bridges rows a model could
     not score (the gap in the Attack file, the seams between validation
     blocks).
  3. tau is set from benign validation scores only: the highest validation
     score (`zero_alarm_threshold(val, w=1)`, i.e. zero false alarms on
     validation even without persistence). The persistence w is applied
     AFTER that, only to suppress brief blips on test data.

Worked example, w = 3:
    scores      1  5  6  7  2  8  9  4
    tau = 4:    .  S  S  S  .  S  S  .        S = suspicious
    alarm:      .  .  .  A  .  .  .  .        only row 3 ends 3 suspicious rows

Why tau is calibrated with w = 1 ("decoupled rule", adopted 2026-11-17 after
the first run, same rule for every model). Calibrating with the persistence
itself (`zero_alarm_threshold(val, w=10)`) only has to stay above the highest
score that LASTS 10 rows. On validation high scores are brief (the CNN's
longest run above its 99.9th percentile is 3-4 s), so that lowered the CNN's
threshold about 20-fold (7.0 -> 0.3), to the level of normal fluctuation. The
Attack file's drifted sensors keep errors elevated for hours, so that
threshold produced about 100 false-alarm events a day. With tau above every
validation score, persistence trims blips instead of lowering the threshold.
The warning sign is visible on validation alone: tau(w=10) far below tau(w=1).
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

DEFAULT_PERSISTENCE = 10      # seconds (rows at 1 Hz)


def run_lengths(flag: np.ndarray) -> np.ndarray:
    """How many consecutive True values end at each position.

    Example: [F, T, T, F, T] -> [0, 1, 2, 0, 1]
    """
    flag = np.asarray(flag, bool)
    idx = np.arange(len(flag))
    last_false = np.maximum.accumulate(np.where(~flag, idx, -1))
    return np.where(flag, idx - last_false, 0)


def alarms(scores: np.ndarray, tau: float, w: int = DEFAULT_PERSISTENCE) -> np.ndarray:
    """True at every row where the last w scored rows were all above tau."""
    suspicious = np.nan_to_num(np.asarray(scores, float), nan=-np.inf) > tau
    return run_lengths(suspicious) >= w


def alarms_with_hold(scores: np.ndarray, tau: float, w: int = DEFAULT_PERSISTENCE, hold: int = 0) -> np.ndarray:
    """alarms() with hysteresis: an alarm starts as in alarms() (w scored rows
    above tau) and then stays on until `hold` rows in a row are NOT above tau.
    hold = 0 gives alarms().

    Why: after an attack the plant takes a while to settle, and its readings
    bounce above and below normal. alarms() turns every bounce that lasts w
    rows into a new alarm event; here they continue the alarm the attack
    raised, so an operator sees one incident, not a flood (the 'alarm flood
    after a trip' of alarm-management practice, ISA-18.2). A NaN row counts as
    not above tau. Uses no labels: the alarm's own history decides.

    Worked example, w = 2, hold = 3 (S = above tau):
        row          0  1  2  3  4  5  6  7  8  9  10
        above        S  S  .  S  .  .  S  .  .  .  .
        alarms()     .  A  .  .  .  .  .  .  .  .  .
        with hold    .  A  A  A  A  A  A  A  A  .  .
    The alarm starts at row 1; the quiet stretches 2 and 4-5 are shorter than
    3 rows, so it stays on; rows 7-9 are 3 quiet rows, so it ends at row 9.

    Vectorised: the alarm is on at row t exactly when the latest row that
    started or continued an alarm (an alarms() row) is later than the latest
    row that completed `hold` quiet rows.
    """
    base = alarms(scores, tau, w)
    if hold <= 0:
        return base
    quiet = run_lengths(~(np.nan_to_num(np.asarray(scores, float), nan=-np.inf) > tau))
    idx = np.arange(len(base))
    last_alarm = np.maximum.accumulate(np.where(base, idx, -1))
    last_settled = np.maximum.accumulate(np.where(quiet >= hold, idx, -1))
    return last_alarm > last_settled


def mute_after_alarm(alarm: np.ndarray, mute: int) -> np.ndarray:
    """Suppress new alarms for `mute` rows after each reported alarm starts.

    An operator who gets an alarm is already handling an incident; alarms that
    start within the next `mute` rows are not reported (a refractory period).
    The reported alarm's own rows stay on however long it lasts. A run that
    starts inside a muted stretch and outlasts it is reported from the end of
    the stretch, as a new incident. Uses no labels. Unlike alarms_with_hold,
    the muted stretch has a fixed length from the alarm's start, so alarms
    cannot chain into runs of days. mute = 0 changes nothing.

    Worked example, mute = 4:
        row        0  1  2  3  4  5  6  7  8  9  10 11
        alarm      A  .  A  .  .  A  A  .  .  A  .  .
        reported   A  .  .  .  .  A  A  .  .  A  .  .
    Row 0 reports; the alarm at row 2 starts within 4 rows of row 0, muted;
    the run at 5-6 starts after row 0 + 4 = row 4, reported (its own rows stay
    on); the alarm at row 9 starts at 5 + 4 = row 9, the end of that muted
    stretch, so it reports too.
    """
    out = np.asarray(alarm, bool).copy()
    if mute <= 0:
        return out
    muted_until = -1
    for start, end in events(out):
        if start < muted_until:
            if end <= muted_until:
                out[start:end] = False
                continue
            out[start:muted_until] = False
            start = muted_until
        muted_until = start + mute
    return out


def zero_alarm_threshold(val_scores: np.ndarray, w: int = DEFAULT_PERSISTENCE) -> float:
    """The lowest tau that raises no alarm on the validation scores.

    An alarm needs w consecutive rows above tau, i.e. a stretch of w rows whose
    LOWEST score is above tau. So take the lowest score of every stretch of w
    consecutive rows; tau is the highest of those. At exactly that tau the
    worst stretch is not strictly above it, so nothing fires. Stretches that
    contain a NaN (unscored row) cannot alarm and are skipped.
    With w = 1 this is simply the highest validation score.
    """
    s = np.asarray(val_scores, float)
    if len(s) < w:
        raise ValueError("fewer validation rows than the alarm persistence")
    stretch_min = sliding_window_view(s, w).min(axis=1)      # NaN if the stretch has a NaN
    if np.all(np.isnan(stretch_min)):
        raise ValueError(f"no stretch of {w} consecutive scored validation rows")
    return float(np.nanmax(stretch_min))


def events(flag: np.ndarray) -> np.ndarray:
    """(start, end) of every unbroken run of True, end exclusive.

    Example: [F, T, T, F, T] -> [[1, 3], [4, 5]]
    """
    padded = np.r_[False, np.asarray(flag, bool), False].astype(int)
    edges = np.diff(padded)
    return np.column_stack([np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)])
