"""Continuous time concentration on already aligned, released event rows.

Count distinct instants and retain the number of marks at each instant. A
series of nearly simultaneous events can have the same counts over a set of
fixed windows as a much more regular series. Effective sample size, mean lag
and the change in rates between half-lives separate these cases.
"""

from numbers import Integral
import math


def event_tempo_sql(aligned, *, horizon_ns, octaves=(-4, -2, 0, 2)):
    """Build DuckDB aggregates by request with half-lives relative to a horizon.

    Input is a trusted SELECT returning e_rid, e_clock and q_cut. Enforce
    source and ancestor availability upstream, with one cutoff per request.
    Center weights at the latest event to keep the conditional quantities
    defined even after long gaps. Restore the age penalty for log intensity.
    """
    if (
        isinstance(horizon_ns, bool)
        or not isinstance(horizon_ns, Integral)
        or not 0 < horizon_ns < 2**63
    ):
        raise ValueError("Expected a positive horizon in nanoseconds")
    levels = tuple(octaves)
    if (
        not 1 <= len(levels) <= 6
        or any(
            isinstance(i, bool) or not isinstance(i, Integral) or not -16 <= i <= 16
            for i in levels
        )
        or tuple(sorted(set(levels))) != levels
    ):
        raise ValueError("Use one to six increasing integer half-life exponents")
    terms, aggregates, output = [], [], []
    previous = None
    for i, level in enumerate(levels):
        scale = 2.0 ** int(level)
        rate = math.log(2.0) / scale
        terms.append(f"exp(-{rate} * lag_h) AS w{i}")
        aggregates.extend(
            [
                f"sum(w{i}) AS mass{i}",
                f"sum(w{i} * w{i}) AS sq{i}",
                f"sum(w{i} * lag_h) AS lag{i}",
                f"sum(w{i} * marks) AS marks{i}",
            ]
        )
        lograte = f"(ln(mass{i}) - {rate} * age_h + {math.log(rate)})"
        output.extend(
            [
                f"{lograte} AS log_intensity_{i}",
                f"mass{i} * mass{i} / sq{i} AS effective_instants_{i}",
                f"lag{i} / mass{i} AS mean_lag_{i}",
                f"marks{i} / mass{i} AS mean_multiplicity_{i}",
            ]
        )
        if previous is not None:
            output.append(f"{previous} - {lograte} AS log_rate_change_{i}")
        previous = lograte

    return f"""WITH gr_ticks AS (
        SELECT e_rid, epoch_ns(q_cut) AS boundary_ns, epoch_ns(e_clock) AS tick_ns,
               count(*) AS marks
        FROM ({aligned}) AS src WHERE e_clock < q_cut GROUP BY ALL
    ), gr_latest AS (
        SELECT *, max(tick_ns) OVER (PARTITION BY e_rid) AS last_ns FROM gr_ticks
    ), gr_elapsed AS (
        SELECT e_rid, marks,
               (last_ns::HUGEINT - tick_ns) / {int(horizon_ns)} AS lag_h,
               (boundary_ns::HUGEINT - last_ns) / {int(horizon_ns)} AS age_h
        FROM gr_latest
    ), gr_weights AS (
        SELECT *, {", ".join(terms)} FROM gr_elapsed
    ), gr_moments AS (
        SELECT e_rid, max(age_h) AS age_h, {", ".join(aggregates)}
        FROM gr_weights GROUP BY e_rid
    )
    SELECT e_rid AS rid, {", ".join(output)} FROM gr_moments"""
