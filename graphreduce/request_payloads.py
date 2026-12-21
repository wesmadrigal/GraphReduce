"""Preserve typed, as-of neighbor payloads using the optimized route and history plan.

The existing GraphReduce pooling API receives aligned numeric columns. Object keys
are kept only for indexing and shared-neighbor uncertainty checks.
"""

import pandas as pd

from . import request_propagation as fast_propagation
from .request_graph import DAY as NANO_DAY, col


def prepare(
    g, route, encoder=None, *, fit_encoder=None, max_neighbors=64, max_links=3_000_000
):
    """Expose one record per (cutoff, neighbor) and an index of visible links.

    The encoder is a fitted feature-only source annotator. Fit it on the
    historical inner snapshot only. Static sources must already be linked to
    a request at the first training origin to participate in fitting.
    """
    if (
        type(max_neighbors) is not int
        or max_neighbors < 1
        or type(max_links) is not int
        or max_links < 1
    ):
        raise ValueError("Positive integer limits required")
    if encoder is not None and fit_encoder is not None:
        raise ValueError("Provide a fitted encoder or a training callback")
    if g.phase != "inner" and fit_encoder is not None:
        raise ValueError("Fit source annotations on the inner snapshot only")
    g.build(g.root)
    created = []
    try:
        return _prepare(
            g, route, encoder, fit_encoder, max_neighbors, max_links, created
        )
    finally:
        for name in reversed(created):
            g.sql(f"DROP TABLE IF EXISTS {name}")


def _prepare(g, route, encoder, fit_encoder, max_neighbors, max_links, created):
    table = g.db[route["terminal"]]
    g.build(table)
    stmt, _ = fast_propagation.membership(g, route)
    g.sql(f"""CREATE TEMP TABLE frozen_links AS
        SELECT DISTINCT rid,cut,obj FROM ({stmt})""")
    created.append("frozen_links")
    # Stable entity and time dependent selection uses only visible source keys.
    g.sql(f"""CREATE TEMP TABLE kr_bounded AS
        SELECT l.* FROM frozen_links l JOIN q USING(rid,cut)
        QUALIFY row_number() OVER (PARTITION BY rid ORDER BY hash(q.entity,l.cut,obj),obj)<={max_neighbors}""")
    created.append("kr_bounded")
    g.sql("""CREATE TEMP TABLE kr_keys AS SELECT DISTINCT cut,obj FROM kr_bounded""")
    created.append("kr_keys")
    n_links = g.sql("SELECT count(*) FROM kr_bounded").fetchone()[0]
    if n_links == 0 or n_links > max_links:
        raise ValueError("No supported bounded path")
    links = g.sql("SELECT * FROM kr_bounded ORDER BY rid,obj").fetchdf()
    p = fast_propagation.Propagation()
    joins = []
    fields = []
    for i, (name, key) in enumerate(route["histories"]):
        alias, info, _ = p._history(g, g.db[name], key, i)
        created.append(alias)
        joins.append(f"LEFT JOIN {alias} ON {alias}.cut=m.cut AND {alias}.obj=m.obj")
        fields.append(f"coalesce({alias}.n,0) AS h{i}_count")
        fields.extend(f"{alias}.v{j} AS h{i}_m{j}" for j in range(len(info) - 1))
    if table.clock:
        fields.append(f"(m.cut-epoch_ns(d.{col(table.clock)}))/{NANO_DAY} AS elapsed")
    fields.append("1 AS present")
    source = f"FROM kr_keys m JOIN {table.node} d ON m.obj=d.{col(table.pk)} AND d.__kr_ready<m.cut"
    info = g.sql(
        f"""SELECT m.cut,m.obj,{",".join(fields)} {source} {" ".join(joins)} ORDER BY m.cut,m.obj"""
    ).fetchdf()
    info.set_index(["cut", "obj"], inplace=True)
    info = info.astype("float32")
    if (
        not info.index.is_unique
        or len(info) != g.sql("SELECT count(*) FROM kr_keys").fetchone()[0]
    ):
        raise ValueError("Expected one visible record per object and cutoff")
    banned = {
        table.pk,
        table.clock,
        *table.parents,
        *g.excluded_fields,
        "index",
        "__index_level_0__",
    }
    payload = sorted(c for c in table.schema.names if c not in banned)
    if payload:
        if encoder is None:
            if fit_encoder is None:
                raise ValueError("A fitted encoder is required for this route")
            visible = (
                ""
                if table.clock
                else f"AND {col(table.pk)} IN (SELECT obj FROM kr_keys WHERE cut=(SELECT min(cut) FROM requests_input))"
            )
            sample = g.sql(f"""SELECT {",".join(map(col, payload))} FROM {table.node}
                WHERE __kr_ready < (SELECT min(cut) FROM requests_input) {visible}
                ORDER BY hash({col(table.pk)}),{col(table.pk)} LIMIT 12000""").fetchdf()
            encoder = fit_encoder(sample)
        use = sorted({c for cols in encoder.plan.values() for c in cols})
        if not set(use).issubset(payload):
            raise ValueError("Encoder references unavailable or structural columns")
        if use:
            g.sql("""CREATE TEMP TABLE kr_object_batch AS SELECT obj, (row_number() OVER (ORDER BY obj)-1)//4096 AS block
                FROM (SELECT DISTINCT obj FROM kr_keys)""")
            created.append("kr_object_batch")
            blocks = []
            for i in range(
                g.sql("SELECT max(block) FROM kr_object_batch").fetchone()[0] + 1
            ):
                raw = (
                    g.sql(f"""SELECT d.{col(table.pk)} AS __kr_object,{",".join("d." + col(c) for c in use)}
                 FROM {table.node} d JOIN kr_object_batch b ON d.{col(table.pk)}=b.obj
                 WHERE b.block={i} ORDER BY b.obj""")
                    .fetchdf()
                    .set_index("__kr_object")
                )
                block = encoder.transform(raw)
                if not block.index.equals(raw.index) or set(block).intersection(banned):
                    raise ValueError("Invalid source annotation")
                blocks.append(block)
            meta = pd.concat(blocks)
            if not meta.index.is_unique:
                raise ValueError("Duplicate annotated keys")
            info = info.join(meta, on="obj", validate="m:1")
    links["key"] = info.index.get_indexer(
        pd.MultiIndex.from_frame(links[["cut", "obj"]])
    )
    if (links.key < 0).any():
        raise ValueError("Unresolved object ID")
    return links, info, encoder


def pool(links, values, n):
    """Use GraphReduce for all reductions and batch expansion."""
    from graphreduce.learned_messages import pool_indexed_messages

    rows = links[["rid", "key"]].rename(
        columns={"rid": "__example_id", "key": "__message_id"}
    )
    return pool_indexed_messages(
        rows, values.reset_index(drop=True), pd.RangeIndex(n)
    ).astype("float32")
