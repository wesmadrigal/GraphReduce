"""Route masked request rows through GraphReduce's existing timed SQL families.

This module only binds existing graph paths, field projections and availability
rules. Aggregations, windowing and feature vocabularies belong to GraphReduce.
"""

from dataclasses import asdict
from itertools import islice

import numpy as np
import pandas as pd
import pyarrow as pa

from graphreduce import (
    request_propagation as fast_propagation,
    request_events as recovery_events,
)
from .request_graph import col, limit_payload


def _payload(table, alias, task, limit):
    from graphreduce.node import _column_name_looks_like_identifier

    output = []
    for field in fast_propagation.payload(table, len(table.schema)):
        name = field[0]
        if name in {
            task.target_col,
            task.time_col,
            task.entity_col,
        } or _column_name_looks_like_identifier(name):
            continue
        expr = fast_propagation.value(field, alias)
        if pa.types.is_boolean(table.schema.field(name).type):
            expr = f"{alias}.{col(name)}"
        output.append((name, field[1], expr))
    by_name = {field[0]: field for field in output}
    selected = limit_payload(table, list(by_name), limit)
    return [by_name[name] for name in selected]


def observations(g, mode):
    if mode == "history":
        yield dict(
            edge="mature",
            source="historical_labels a JOIN requests_input b ON a.rid=b.rid",
            entity="a.entity",
            available="a.ready",
            clock="make_timestamp_ns(b.cut)",
            measures=[("mature_value", "value", "a.y")],
            inclusive=True,
        )
        return
    if mode not in ("direct", "linked"):
        raise ValueError("Unknown source scope")
    for table, key in recovery_events.direct_paths(g):
        if not table.clock:
            continue
        g.build(table)
        base = dict(
            edge=f"{table.name}.{key}",
            source=f"{table.node} a",
            entity=f"a.{col(key)}",
            available="a.__kr_ready",
            clock=f"a.{col(table.clock)}",
            inclusive=False,
        )
        if mode == "direct":
            measures = _payload(table, "a", g.task, 4)
            yield dict(base, measures=measures)
            continue
        for fk, parent in sorted(table.parents.items()):
            if fk == key or parent in (g.root.name, table.name):
                continue
            other = g.db[parent]
            if not other.pk:
                continue
            measures = _payload(other, "m", g.task, 4)
            if not measures:
                continue
            g.build(other)
            # g.build has already computed effective availability, including ancestors.
            yield dict(
                base,
                edge=base["edge"] + "->" + fk,
                measures=measures,
                source=f"{table.node} a JOIN {other.node} m ON a.{col(fk)}=m.{col(other.pk)}",
                available="greatest(a.__kr_ready,m.__kr_ready)",
            )


def _select(obs, rid, cut):
    exprs = [
        rid + " AS e_rid",
        obs["clock"] + " AS e_clock",
        f"make_timestamp_ns({cut}) AS q_cut",
    ]
    exprs.extend(f"{expr} AS e_v{i}" for i, (_, _, expr) in enumerate(obs["measures"]))
    return ",".join(exprs)


def _fit(g, obs):
    from graphreduce.request_reduction import fit_request_reduction

    # Earliest training origin with any released observation. No evaluation
    # requests or later values enter vocabulary or type inference.
    bound = "<=" if obs["inclusive"] else "<"
    ready = obs["available"]
    src = obs["source"]
    earliest = g.sql(f"""select min({ready}) from {src}
        where {obs["entity"]} is not null""").fetchone()[0]
    if earliest is None:
        return None
    onset = g.sql(f"""select min(cut) from requests_input where rid<(select count(*) from historical_labels)
        and {int(earliest)} {bound} cut""").fetchone()[0]
    if onset is None:
        return None
    sample = g.sql(f"""select {_select(obs, obs["entity"], str(int(onset)))}
        from {src} where {ready} {bound} {int(onset)}
        and {obs["entity"]} is not null and epoch_ns({obs["clock"]}) < {int(onset)}
        order by e_clock, e_rid, hash({",".join("e_v" + str(i) for i in range(len(obs["measures"]))) or "e_clock"}) limit 4096""").fetchdf()
    if sample.empty:
        return None
    horizon = max(1, int(np.ceil(g.days)))
    periods = sorted(
        {max(1, horizon // 12), max(1, horizon // 3), horizon, 4 * horizon}
    )
    plan = fit_request_reduction(
        g.con, sample, periods=periods, history_days=max(365, 8 * horizon)
    )
    return dict(onset=int(onset), rows=len(sample), plan=asdict(plan))


def _aligned(obs):
    bound = "<=" if obs["inclusive"] else "<"
    return f"""SELECT {_select(obs, "q.rid", "q.cut")} FROM {obs["source"]}
            JOIN q ON q.entity={obs["entity"]} AND {obs["available"]}{bound}q.cut"""


def _block(frame, mode, j):
    frame = frame.astype("float32").replace([np.inf, -np.inf], np.nan)
    frame.columns = [f"gr_{mode}_{j}_{c}" for c in frame]
    return frame


def request_frames(g, mode, *, frozen=None, max_paths=4):
    """Yield aligned numeric blocks, with plans learned on the inner phase only."""
    from graphreduce.request_reduction import RequestReduction

    if g.phase != "inner" and frozen is None:
        raise ValueError("Replaying a frozen request plan is required")
    if not 1 <= max_paths <= 8:
        raise ValueError("Invalid path limit")
    scope = "direct" if mode in ("wait", "tempo") else mode
    specs = list(islice(observations(g, scope), max_paths))
    if frozen is not None and len(frozen) != len(specs):
        raise ValueError("Path count changed")
    for j, obs in enumerate(specs):
        if mode in ("wait", "tempo"):
            if mode == "wait":
                from graphreduce.recurrence import residual_wait_sql as summarize
            else:
                from graphreduce.event_tempo import event_tempo_sql as summarize

            horizon = pd.Timedelta(g.task.timedelta).value
            meta = dict(schema=dict(edge=obs["edge"], horizon_ns=horizon))
            if frozen is not None and frozen[j] != meta:
                raise ValueError("Timing path or horizon changed")
            query = _aligned(dict(obs, measures=[]))
            frame = g.frame(summarize(query, horizon_ns=horizon))
            yield meta, _block(frame, mode, j)
            continue
        schema = dict(
            edge=obs["edge"], payload=[[k, kind] for k, kind, _ in obs["measures"]]
        )
        profile = _fit(g, obs) if frozen is None else frozen[j]["profile"]
        if frozen is not None and frozen[j]["schema"] != schema:
            raise ValueError("Path schema changed")
        meta = dict(schema=schema, profile=profile)
        if profile is None:
            yield meta, pd.DataFrame(index=range(g.n))
            continue
        plan = RequestReduction(**profile["plan"])
        frame = g.frame(plan.sql(_aligned(obs)))
        if list(frame) != list(plan.columns):
            raise ValueError("Frozen GR output schema changed")
        yield meta, _block(frame, mode, j)
