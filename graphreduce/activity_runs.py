"""Summarize bursts of distinct activity separated by a forecast horizon."""

from .recurrence import _horizon, _intervals


def activity_runs_sql(aligned, *, horizon_ns):
    """Reduce visible event clocks to runs and previously observed returns.

    Use the same released events, tie handling and request cutoffs as the
    residual waiting-time family. A gap of at least one forecast horizon
    separates two runs. The last run is always the reference. It contributes
    neither to previous-run lengths nor a fabricated future return.
    """
    h = _horizon(horizon_ns)
    return f"""{_intervals(aligned)}, gr_assign AS (
        SELECT e_rid,clock_ns,age_ns,duration_ns,
            count(*) FILTER (WHERE duration_ns>={h}) OVER (
                PARTITION BY e_rid ORDER BY clock_ns ROWS UNBOUNDED PRECEDING
            ) AS run_id
        FROM gr_intervals
    ), gr_runs AS (
        SELECT e_rid,run_id,count(*) AS instants,
            (max(clock_ns)-min(clock_ns))/{h} AS span,
            max(duration_ns) FILTER (WHERE duration_ns>={h})/{h} AS break_length,
            max(age_ns)/{h} AS age
        FROM gr_assign GROUP BY e_rid,run_id
    ), gr_order AS (
        SELECT *,max(run_id) OVER (PARTITION BY e_rid)-run_id AS back
        FROM gr_runs
    )
    SELECT e_rid AS rid,
        max(run_id) AS returns,
        max(instants) FILTER (WHERE back=0) AS latest_instants,
        max(span) FILTER (WHERE back=0) AS latest_span,
        max(break_length) FILTER (WHERE back=0) AS latest_break,
        max(instants) FILTER (WHERE back=1) AS previous_instants,
        avg(instants) FILTER (WHERE back>0) AS mean_previous_instants,
        avg(span) FILTER (WHERE back>0) AS mean_previous_span,
        avg((instants=1)::DOUBLE) FILTER (WHERE back>0) AS previous_singleton_share,
        avg(break_length) AS mean_break,
        avg((instants=1)::DOUBLE) FILTER (WHERE back>0 AND run_id>0) AS single_after_return,
        max(instants) FILTER (WHERE back=0) /
            nullif(avg(instants) FILTER (WHERE back>0),0) AS relative_instants,
        max(age) / nullif(max(break_length),0) AS age_over_longest_break
    FROM gr_order GROUP BY e_rid"""
