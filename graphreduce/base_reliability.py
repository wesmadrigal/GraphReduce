"""Optional base features for predictions beyond an observation boundary.

Use measures already reduced at the observation clock. No joins, sampling,
target access, or assumptions about how the forecast requests were produced.
"""

import numpy as np
import pandas as pd


def availability_gap(timestamps, *, boundary, horizon):
    """Time beyond the available snapshot, measured in forecast horizons."""
    clock = pd.to_datetime(timestamps)
    phase, period = pd.Timestamp(boundary), pd.Timedelta(horizon)
    if (
        clock.isna().any()
        or pd.isna(phase)
        or pd.isna(period)
        or period <= pd.Timedelta(0)
        or clock.dt.tz is not None
        or phase.tz is not None
    ):
        raise ValueError(
            "Complete clocks, phase boundary and positive horizon required"
        )
    return np.maximum(0.0, ((clock - phase) / period).to_numpy())


def observation_support(*, count, recent, last, delay, horizon):
    """Assess one timed edge using an existing as-of count, recent count and age.

    Last and horizon use the same units. Delay is the gap in horizons between
    the as-of and forecast clocks. No support and a stale observation are
    distinct. Confidence is a bounded support proxy, not a fitted probability.
    """
    n, r, age, gap = [np.asarray(v, dtype=float) for v in (count, recent, last, delay)]
    if (
        n.ndim != 1
        or not n.shape == r.shape == age.shape == gap.shape
        or not np.isfinite(horizon)
        or horizon <= 0
        or not np.isfinite(gap).all()
        or (gap < 0).any()
    ):
        raise ValueError(
            "Aligned observations, finite nonnegative delays and positive horizon required"
        )
    n = np.where(np.isnan(n), 0.0, n)
    r = np.where(np.isnan(r), 0.0, r)
    seen = n > 0
    if (
        not np.isfinite(n).all()
        or not np.isfinite(r).all()
        or (r < 0).any()
        or (r > n).any()
        or (age[seen] < 0).any()
        or not np.isfinite(age[seen]).all()
    ):
        raise ValueError("Inconsistent observation support")
    elapsed = np.where(seen, gap + age / horizon, np.nan)
    return pd.DataFrame(
        {
            "available": seen,
            "age_at_forecast": elapsed,
            "recent_fraction": np.divide(r, n, out=np.zeros_like(r), where=seen),
            "fresh_support": np.where(seen, (n / (1 + n)) / (1 + elapsed), 0.0),
        },
        dtype="float32",
    )
