"""Sequence features for the residual time to the next observed event.

The ordinary time-between-records statistic is unconditional. For a prediction
at age a since the last event, a completed interval shorter than a could no
longer describe this wait. Condition the empirical interval distribution on
having reached a, then measure how often the next event arrived in [a, a+h).
The current open interval never contributes a completed duration.
"""

from numbers import Integral


def _horizon(horizon_ns):
    if (
        not isinstance(horizon_ns, Integral)
        or isinstance(horizon_ns, bool)
        or not 0 < horizon_ns < 2**63
    ):
        raise ValueError("A positive nanosecond forecast horizon is required")
    return int(horizon_ns)


def _channel_count(channels):
    if (
        not isinstance(channels, Integral)
        or isinstance(channels, bool)
        or not 2 <= channels <= 16
    ):
        raise ValueError("Expected 2 to 16 distinct event channels")
    return int(channels)


def _intervals(aligned, channels=None):
    """One interval per distinct visible clock, optionally retaining its channel set."""
    marks = history = ""
    if channels is not None:
        marks = f""", bit_or(CASE
            WHEN e_channel BETWEEN 0 AND {channels - 1} AND e_channel = trunc(e_channel)
            THEN 1::UBIGINT << e_channel::INTEGER
            ELSE error('Invalid event channel') END) AS marks"""
        history = """, marks,
            lag(marks) OVER (PARTITION BY e_rid ORDER BY clock_ns) AS prior_marks,
            arg_max(marks,clock_ns) OVER (PARTITION BY e_rid) AS latest_marks"""
    return f"""WITH gr_events AS (
        SELECT e_rid, epoch_ns(q_cut) AS cut_ns, epoch_ns(e_clock) AS clock_ns {marks}
        FROM ({aligned}) visible WHERE e_clock < q_cut
        GROUP BY 1,2,3
    ), gr_intervals AS (
        SELECT e_rid, clock_ns, cut_ns - max(clock_ns) OVER (PARTITION BY e_rid) AS age_ns,
            clock_ns - lag(clock_ns) OVER (PARTITION BY e_rid ORDER BY clock_ns) AS duration_ns
            {history}
        FROM gr_events
    ), gr_wait AS (
        SELECT *, duration_ns-age_ns AS residual_ns
        FROM gr_intervals
    )"""


def residual_wait_sql(aligned, *, horizon_ns):
    """Return DuckDB SQL over released (e_rid, e_clock, q_cut) observations.

    Supply one non-null cutoff per request and enforce any additional effective
    parent/label availability upstream. Equal event clocks are a single renewal.
    The forecast interval is left-closed and right-open. An unobserved risk set
    yields null rates rather than a fabricated probability. Durations are
    normalized by the requested horizon so the features transfer across units.
    """
    h = _horizon(horizon_ns)
    return f"""{_intervals(aligned)}
    SELECT e_rid AS rid,
        count(*) FILTER (WHERE residual_ns >= 0) AS risk_count,
        avg((residual_ns >= 0)::DOUBLE) AS age_survival,
        avg((residual_ns < {h})::DOUBLE) FILTER (WHERE residual_ns >= 0) AS next_probability,
        avg((residual_ns < {h} / 2.0)::DOUBLE) FILTER (WHERE residual_ns >= 0) AS next_half_probability,
        avg((residual_ns / 2.0 < {h})::DOUBLE) FILTER (WHERE residual_ns >= 0) AS next_double_probability,
        median(residual_ns) FILTER (WHERE residual_ns >= 0) / {h} AS residual_median,
        min(residual_ns) FILTER (WHERE residual_ns >= 0) / {h} AS residual_min,
        median(duration_ns) / {h} AS interval_median,
        quantile_cont(duration_ns, 0.90) / {h} AS interval_p90,
        stddev_pop(duration_ns) / nullif(avg(duration_ns),0) AS interval_cv,
        max(age_ns) / nullif(median(duration_ns),0) AS age_to_median,
        arg_max(duration_ns,clock_ns) / nullif(median(duration_ns),0) AS last_to_median,
        (max(age_ns) - max(duration_ns)) / {h} AS beyond_longest
    FROM gr_wait GROUP BY e_rid"""


def channel_wait_sql(aligned, *, horizon_ns, channels):
    """Estimate the next event type given the latest activity and elapsed wait.

    Same contract as residual_wait_sql with an additional zero-based integer
    e_channel. Only released rows may enter the query. Simultaneous events
    form a set. Every historical interval counts at most once, even when
    several of its origin marks match the current set. Each destination rate
    estimates membership, so simultaneous outcomes can sum to more than one.

    Marginals (pool_*) ignore the origin. Ordered features (step_*) condition
    on a shared origin mark. Both use the same risk set and horizon. An empty
    risk set has zero support and unknown rates. Size is linear in channels.
    """
    h = _horizon(horizon_ns)
    channels = _channel_count(channels)
    fields = [
        f"max(age_ns)/{h} AS pool_age",
        "count(*) AS pool_instants",
        "bit_count(bit_or(marks)) AS pool_types",
        "avg((prior_marks & marks = 0)::DOUBLE) AS step_switch_fraction",
        "arg_max((prior_marks & marks = 0)::DOUBLE, clock_ns) AS step_last_switch",
    ]
    for prefix, condition in (
        ("pool", "duration_ns IS NOT NULL"),
        ("step", "prior_marks & latest_marks <> 0"),
    ):
        risk = f"({condition}) AND residual_ns >= 0"
        fields.extend(
            [
                f"count(*) FILTER (WHERE {condition}) AS {prefix}_completed",
                f"count(*) FILTER (WHERE {risk}) AS {prefix}_risk",
                f"avg((residual_ns < {h})::DOUBLE) FILTER (WHERE {risk}) AS {prefix}_return",
            ]
        )
        for i in range(channels):
            member = f"(marks & {1 << i} <> 0)"
            if prefix == "pool":
                fields.append(f"arg_max({member}::DOUBLE,clock_ns) AS pool_last_{i}")
            fields.extend(
                [
                    f"avg({member}::DOUBLE) FILTER (WHERE {condition}) AS {prefix}_dest_{i}",
                    f"avg(({member} AND residual_ns < {h})::DOUBLE) "
                    f"FILTER (WHERE {risk}) AS {prefix}_next_{i}",
                ]
            )
    return f"""{_intervals(aligned, int(channels))}
        SELECT e_rid AS rid, {",".join(fields)}
        FROM gr_wait GROUP BY e_rid"""


def transition_ledger_sql(requests, events, *, horizon_ns, channels, boundary_ns):
    """State at a cutoff and first arrival over a *completed* subsequent window.

    Supply trusted SELECTs. Requests contain rid, entity and cut. Events contain
    entity, stamp, channel and ready. All clocks except stamp are integer
    nanoseconds. Ready includes all required ancestor releases. The result is
    an intermediate peer ledger, never a matrix to give to the estimator.
    Origin rows use strict availability. Destination observations in [cut, end)
    must be visible before end. A completed window with no event contributes
    a zero. Incomplete windows never contribute a peer observation.
    """
    h = _horizon(horizon_ns)
    n = _channel_count(channels)
    if not isinstance(boundary_ns, Integral) or isinstance(boundary_ns, bool):
        raise ValueError("Expected an integer snapshot boundary")
    boundary = int(boundary_ns)

    def summary(clock, condition, projection):
        aligned = f"""SELECT q.rid AS e_rid, make_timestamp_ns({clock}) AS q_cut,
            a.stamp AS e_clock, a.channel AS e_channel
            FROM ({events}) a JOIN gr_origins q ON a.entity=q.entity
            AND a.ready < {clock} AND {condition}"""
        return f"""{_intervals(aligned, n)}
            SELECT e_rid AS rid, {projection} FROM gr_events GROUP BY e_rid"""

    origins = summary(
        "observed",
        "TRUE",
        "arg_max(marks,clock_ns) AS origin, count(*) AS instants, "
        "max(cut_ns)-max(clock_ns) AS age_ns",
    )
    arrivals = summary(
        "window_end",
        f"window_end <= {boundary} AND epoch_ns(a.stamp) >= q.cut",
        "arg_min(marks,clock_ns) AS destination",
    )
    return f"""WITH gr_origins AS MATERIALIZED (
        SELECT rid, entity, cut, least(cut,{boundary}) AS observed,
            cut + {h} AS window_end FROM ({requests})
    ), gr_states AS ({origins}), gr_arrivals AS ({arrivals})
    SELECT q.rid,q.entity,q.cut AS cutoff,
        coalesce(s.origin,0)::INTEGER AS origin,coalesce(s.instants,0) AS instants,
        s.age_ns + (q.cut-q.observed) AS age_ns,
        CASE WHEN q.window_end <= {boundary} THEN q.window_end END AS ready,
        CASE WHEN q.window_end <= {boundary} THEN coalesce(a.destination,0)::INTEGER END AS destination
    FROM gr_origins q LEFT JOIN gr_states s USING(rid) LEFT JOIN gr_arrivals a USING(rid)"""


def _transition_state(h):
    """The activity match is identical with and without a neighborhood."""
    return f"""struct_pack(marks := l.origin,
        age_bin := floor(log2(1 + 8.0 * l.age_ns / {h}))::INTEGER,
        count_bin := floor(log2(greatest(1, l.instants)))::INTEGER)"""


def transition_peer_sql(
    ledger, *, horizon_ns, channels, cutoff_ns, slots=None, neighbors=None
):
    """Pool the next channel of peers from the most recent complete cohort.

    Ledger is a trusted SELECT from transition_ledger_sql. Each entity occurs
    once per cutoff. Define peers by exact latest mark set and logarithmic
    bins for age in horizons and number of active instants. Empty histories
    share a separate origin. Slot zero estimates any arrival and slot i+1
    estimates arrival of channel i. Split slots across calls for bounded RAM.
    Optional neighbors is a trusted SELECT of rid and obj, with memberships
    already released at each rid's cutoff. Match activity AND object, then
    average over supported objects. Support counts peer-object memberships.
    """
    from .base_rates import peer_rate_sql

    h = _horizon(horizon_ns)
    n = _channel_count(channels)
    if not isinstance(cutoff_ns, Integral) or isinstance(cutoff_ns, bool):
        raise ValueError("Expected an integer request cutoff")
    t = int(cutoff_ns)
    slots = list(range(n + 1) if slots is None else slots)
    if (
        not slots
        or len(set(slots)) != len(slots)
        or any(
            not isinstance(i, Integral) or isinstance(i, bool) or not 0 <= i <= n
            for i in slots
        )
    ):
        raise ValueError("Invalid transition slots")
    # Lift each outcome to its own namespace. Membership, maturity,
    # per-entity admission and self-removal stay in the peer reducer.
    reduction = peer_rate_sql(
        "tp_obs", "tp_links", as_of_links=True, include_support=True, pooled_only=True
    )
    values = ",".join(
        f"({int(i)}, {0 if i == 0 else 1 << (int(i) - 1)})" for i in slots
    )
    fields = [
        f"max(pooled) FILTER (WHERE (rid % {n + 1}) = {i}) AS "
        + ("peer_return" if i == 0 else f"peer_next_{int(i) - 1}")
        for i in slots
    ]
    if 0 in slots:
        fields.append("coalesce(max(peer_support),0) AS peer_support")
    links = "SELECT rid,obj FROM tp_cohorts"
    if neighbors is not None:
        links = f"""SELECT c.rid, struct_pack(activity := c.obj, neighbor := a.obj) AS obj
            FROM tp_cohorts c JOIN ({neighbors}) a ON a.rid = c.rid // {n + 1}
            WHERE a.obj IS NOT NULL"""
    return f"""WITH tp_source AS (
        SELECT * FROM ({ledger}) WHERE cutoff <= {t}
    ), tp_date AS (
        SELECT max(cutoff) AS origin_time FROM tp_source
        WHERE ready <= {t} AND ready > cutoff AND destination IS NOT NULL
    ), tp_cohorts AS MATERIALIZED (
        SELECT l.rid * {n + 1} + s.slot AS rid, l.cutoff, l.ready,
               struct_pack(actor := l.entity, measure := s.slot) AS entity,
               struct_pack(state := {_transition_state(h)}, measure := s.slot) AS obj,
               CASE WHEN l.cutoff = {t} THEN NULL
                    WHEN s.slot=0 THEN (l.destination<>0)::INTEGER
                    ELSE (l.destination::INTEGER & s.mask <> 0)::INTEGER END AS outcome
        FROM tp_source l CROSS JOIN (VALUES {values}) s(slot, mask)
        WHERE l.cutoff={t} OR l.cutoff=(SELECT origin_time FROM tp_date)
    ), tp_obs AS (
        SELECT rid, entity, cutoff, ready, outcome, 1::DOUBLE AS exposure FROM tp_cohorts
    ), tp_links AS ({links}),
    tp_rates AS ({reduction})
    SELECT rid // {n + 1} AS rid, {",".join(fields)}
    FROM tp_rates WHERE rid IN (SELECT rid FROM tp_cohorts WHERE cutoff={t})
    GROUP BY 1"""


def transition_peer_batches(
    connection, ledger, *, horizon_ns, channels, slot_limit=2, neighbors=None
):
    """Yield one reduced cohort at a time, before any supervised sampling.

    Supply a local table from transition_ledger_sql. Optional neighbors is a
    local table of (rid, cutoff, obj) released at each request's own cutoff.
    Split outcomes across pages, keeping every eligible peer on each page.
    """
    from uuid import uuid4
    import pandas as pd

    if type(slot_limit) is not int or not 1 <= slot_limit <= 17:
        raise ValueError("Expected 1 to 17 outcome slots")
    count = _channel_count(channels)
    horizon_ns = _horizon(horizon_ns)
    table = '"' + ledger.replace('"', '""') + '"'
    dates = connection.execute(
        f"SELECT cutoff,count(*),max(ready) FROM {table} GROUP BY cutoff ORDER BY cutoff"
    ).fetchall()
    columns = ["peer_return", *(f"peer_next_{i}" for i in range(count)), "peer_support"]
    for cutoff, n, _ in dates:
        prior = max(
            (c for c, _, r in dates if r is not None and r <= cutoff and c < r),
            default=cutoff,
        )
        where = f"cutoff IN ({int(prior)},{int(cutoff)})"
        source = f"SELECT * FROM {table} WHERE {where}"
        shared = None
        index = None
        try:
            if neighbors is not None:
                relation = '"' + neighbors.replace('"', '""') + '"'
                index = (
                    connection.execute(
                        f"SELECT rid FROM {table} WHERE cutoff={int(cutoff)} ORDER BY rid"
                    )
                    .fetchdf()
                    .set_index("rid")
                    .index
                )
                # Prune impossible matches before expanding the outcomes. A
                # dense id is private to this cohort, with no hash collisions.
                shared = "gr_overlap_" + uuid4().hex
                connection.execute(f"""CREATE TEMP TABLE {shared} AS
                    WITH groups AS (
                        SELECT list(l.rid) AS members
                        FROM ({source}) l JOIN (SELECT * FROM {relation} WHERE {where}) a
                        USING (rid,cutoff)
                        WHERE a.obj IS NOT NULL
                        GROUP BY {_transition_state(horizon_ns)}, a.obj
                        HAVING min(l.cutoff) < max(l.cutoff) AND min(l.entity) <> max(l.entity)
                    )
                    SELECT unnest(members) AS rid, obj FROM
                    (SELECT members,row_number() OVER () AS obj FROM groups)""")
                source += f" AND rid IN (SELECT rid FROM {shared})"
            blocks = []
            for start in range(0, count + 1, slot_limit):
                query = transition_peer_sql(
                    source,
                    horizon_ns=horizon_ns,
                    channels=count,
                    cutoff_ns=cutoff,
                    slots=range(start, min(start + slot_limit, count + 1)),
                    neighbors=f"SELECT * FROM {shared}" if shared else None,
                )
                block = (
                    connection.execute(query).fetchdf().set_index("rid").sort_index()
                )
                if not block.index.is_unique or (
                    blocks and not block.index.equals(blocks[0].index)
                ):
                    raise ValueError("Peer alignment changed")
                blocks.append(block)
            # Changing page size must not change downstream column order.
            frame = pd.concat(blocks, axis=1).loc[:, columns]
            if index is not None:
                if not index.is_unique or not frame.index.isin(index).all():
                    raise ValueError("Peer alignment changed")
                frame = frame.reindex(index)
                frame["peer_support"] = frame.peer_support.fillna(0).astype("int64")
            if len(frame) != n:
                raise ValueError("Peer alignment changed")
        finally:
            if shared:
                connection.execute(f"DROP TABLE IF EXISTS {shared}")
        yield frame
