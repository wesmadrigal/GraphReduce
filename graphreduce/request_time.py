"""Forecast-relative clock features for aligned DuckDB reductions.

These operations complement the direct first/last-event summaries. The
calling graph must enforce source, ancestor and label availability. All
SQL arguments are trusted expressions from the caller's query builder.
"""

# Aggregate child ages within a parent, then compare parents. Min of minima
# and max of maxima are already the extrema over the flat set of events.
AGE_PAIRS = (
    ("avg", "avg"),
    ("min", "avg"),
    ("max", "avg"),
    ("avg", "min"),
    ("avg", "max"),
    ("min", "max"),
    ("max", "min"),
)


def age_days_sql(cut_ns, event):
    """Age of a visible timestamp in fractional days, using nanosecond cutoffs."""
    return f"(({cut_ns})::HUGEINT - epoch_ns({event})) / 86400000000000.0"


def age_sql(cut_ns, event, reduction):
    """Reduce relative ages before joining to other contexts."""
    if reduction not in {"avg", "min", "max"}:
        raise ValueError("Expected avg, min or max")
    return f"{reduction}({age_days_sql(cut_ns, event)})"


def parent_age_sql(aligned, pairs=AGE_PAIRS):
    """Return one row per request, weighting each observed parent once.

    Aligned observations supply rid, parent_key, cut_ns and event_clock.
    Duplicate observations count within a parent. A parent with no earlier
    events contributes no value. Keep the strict clock check even when a
    caller has already filtered the observations for availability.
    """
    pairs = tuple(pairs)
    if not pairs or len(set(pairs)) != len(pairs) or not set(pairs) <= set(AGE_PAIRS):
        raise ValueError("Expected distinct supported pairs of age reductions")
    inner = ", ".join(
        f"{age_sql('cut_ns', 'event_clock', fn)} AS age_{fn}"
        for fn in sorted({a for a, _ in pairs})
    )
    outer = ", ".join(f"{b}(age_{a}) AS age_{a}_{b}" for a, b in pairs)
    return f"""SELECT rid, {outer} FROM (
        SELECT rid, parent_key, {inner} FROM ({aligned}) gr_clock_rows
        WHERE epoch_ns(event_clock)<cut_ns AND parent_key IS NOT NULL
        GROUP BY rid, parent_key
    ) gr_clock_groups GROUP BY rid"""
