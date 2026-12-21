"""Describe a counterpart as it was known when a relationship was observed."""

from .recurrence import _horizon


def interaction_history_sql(events, *, horizon_ns, include_peers=True):
    """Project one row per actor, counterpart and distinct release instant.

    Supply a trusted SELECT with entity, obj and ready. The clock is the
    effective release in integer nanoseconds, including any ancestor clocks.
    No label or downstream request enters these windows. Simultaneously
    visible actors share the same past and cannot count one another.

    The resulting numeric payload can feed ordinary request reductions using
    strict ready < cutoff joins. The identifiers are keys only. Age describes
    time since the first observation of this object, in forecast horizons.
    Set include_peers=False to omit both object-wide windows when only
    first contacts are needed. The grouping and release semantics are identical.
    """
    h = _horizon(horizon_ns)
    first = f"""WITH gr_touch AS (
        SELECT entity, obj, ready
        FROM ({events}) e
        WHERE entity IS NOT NULL AND obj IS NOT NULL AND ready IS NOT NULL
        GROUP BY entity, obj, ready
    ), gr_first AS (
        SELECT *, min(ready) OVER (PARTITION BY obj,entity) AS introduced
        FROM gr_touch
    )"""
    contact = "entity, obj, ready, (ready=introduced)::DOUBLE AS new_pair"
    if not include_peers:
        return f"{first} SELECT {contact} FROM gr_first"
    return f"""{first}, gr_prior AS (
        SELECT *,
            count(*) FILTER (WHERE ready=introduced) OVER (
                PARTITION BY obj ORDER BY ready
                RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ) AS prior_actors,
            min(ready) OVER (PARTITION BY obj) AS birth
        FROM gr_first
    )
    SELECT {contact},
        (prior_actors - (ready>introduced)::BIGINT)::DOUBLE AS prior_others,
        (ready::HUGEINT-birth)/{h} AS observed_age
    FROM gr_prior"""
