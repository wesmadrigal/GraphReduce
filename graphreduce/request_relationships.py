"""Bind the optional GraphReduce relationship state to masked graph paths."""

import pyarrow as pa

from graphreduce import relationship_state as state
from .request_graph import col, limit_payload


# The reducers themselves stream events. Bound the projected discovery frame
# separately, and never infer an order from a cropped set of participants.
MAX_EVENTS = 150_000


class UnsupportedRelationship(ValueError):
    """A frozen relationship plan cannot be evaluated within its bounds."""


def _observations(graph, table, fields):
    graph.build(table)
    columns = ", ".join(map(col, dict.fromkeys(fields)))
    result = graph.sql(f"""
        SELECT {columns},make_timestamp_ns(__kr_ready) AS __kr_available
        FROM {table.node} WHERE __kr_ready < {graph.boundary.value}
        LIMIT {MAX_EVENTS + 1}
    """).fetchdf()
    if len(result) > MAX_EVENTS:
        raise UnsupportedRelationship("Complete ordered event stream exceeds budget")
    return result


def discover(graph):
    """Identify a shared, persistent grouping and dense ordering before validation."""
    if graph.phase != "inner":
        raise ValueError("Relationship discovery is inner-only")
    best = None
    for table in graph.db.values():
        actors = [key for key, dest in table.parents.items() if dest == graph.root.name]
        contexts, groups = [], []
        for key, dest in table.parents.items():
            if key not in actors and dest in graph.db and dest != table.name:
                (contexts if graph.db[dest].clock else groups).append(key)
        if len(actors) != 1 or not table.clock or not contexts or not groups:
            continue
        excluded = {table.pk, table.clock, *table.parents, "index", "__index_level_0__"}
        metrics = sorted(
            f.name
            for f in table.schema
            if f.name not in excluded
            and (pa.types.is_integer(f.type) or pa.types.is_floating(f.type))
        )
        metrics = limit_payload(table, metrics, 16)
        if not metrics:
            continue
        try:
            frame = _observations(graph, table, [*table.parents, table.clock, *metrics])
        except UnsupportedRelationship:
            continue
        actor = actors[0]
        for context in contexts:
            choices = state.discover_order(
                frame,
                actor=actor,
                context=context,
                clock=table.clock,
                groups=groups,
                metrics=metrics,
            )
            for density, count, metric, group in choices:
                key = (density, count, table.name, context, metric, group)
                if best is None or key < best[0]:
                    best = (
                        key,
                        dict(
                            table=table.name,
                            context=context,
                            actor=actor,
                            metric=metric,
                            group=group,
                        ),
                    )
    return best[1] if best else None


def transform(graph, plan):
    """Materialize the frozen source through the graph's ancestor availability checks."""
    table = graph.db[plan["table"]]
    fields = {key: plan[key] for key in ("actor", "context", "metric", "group")}
    events = _observations(graph, table, fields.values())
    try:
        block = state.ordinal_state(
            events,
            graph.clocks,
            **fields,
            available="__kr_available",
            horizon=graph.task.timedelta,
            boundary=graph.boundary,
            entity="entity",
            cutoff="observed",
            forecast="forecast",
        )
    except state.AmbiguousContext as exc:
        raise UnsupportedRelationship(str(exc)) from exc
    # The observation gap is already available even when there is no association.
    return block.drop(columns="oes_forecast_distance")
