"""Adapt a masked graph to GraphReduce base rates without exposing test labels."""

from dataclasses import asdict
import numpy as np
import pandas as pd
import pyarrow as pa

from graphreduce import request_propagation as fast_propagation
from .request_graph import col, limit_payload

MAX_UNPARTITIONED_ROWS = 500_000


def _dated_rates(graph, route, library):
    """Issue the same peer query one date at a time on the original rid space."""
    graph.sql(f"CREATE TEMP TABLE kr_spans AS {fast_propagation.label_spans(graph)}")
    statement, _ = fast_propagation.membership(graph, route, historical=True)
    pieces = []
    dates = graph.sql("SELECT DISTINCT cut FROM q ORDER BY cut").fetchall()
    queries = (
        "SELECT p.old_id AS rid FROM q JOIN projected_requests p ON p.new_id=q.rid"
        if graph.projected
        else "SELECT rid FROM q"
    )
    try:
        for index, (cut,) in enumerate(dates, 1):
            # Only emitted rows may be projected. All released peers contribute,
            # with links measured at their original forecast clock.
            graph.sql(f"""CREATE TEMP TABLE kr_active AS
                SELECT rid FROM kr_spans WHERE ready<={cut} AND
                    (until_time IS NULL OR {cut}<until_time)
                UNION ALL {queries} WHERE cut={cut}""")
            try:
                graph.sql("""CREATE TEMP TABLE kr_batch AS SELECT o.*
                    FROM kr_rate_observations o SEMI JOIN kr_active USING(rid)""")
                graph.sql(
                    f"CREATE TEMP TABLE kr_rate_links AS SELECT rid,obj FROM ({statement})"
                )
                query = library.peer_rate_sql(
                    "kr_batch", "kr_rate_links", as_of_links=True, at_cutoff=cut
                )
                pieces.append(graph.sql(query).fetchdf())
                print(
                    graph.phase, "peer rate date", index, "of", len(dates), flush=True
                )
            finally:
                graph.sql("DROP TABLE IF EXISTS kr_rate_links")
                graph.sql("DROP TABLE IF EXISTS kr_batch")
                graph.sql("DROP TABLE kr_active")
    finally:
        graph.sql("DROP TABLE kr_spans")
    result = pd.concat(pieces, ignore_index=True).set_index("rid")
    if not result.index.is_unique:
        raise ValueError("Repeated batched rate request")
    if graph.projected:
        keys = graph.sql(
            "SELECT old_id FROM projected_requests ORDER BY new_id"
        ).fetchnumpy()["old_id"]
    else:
        keys = np.arange(graph.n)
    if len(result) != graph.n or not result.index.isin(keys).all():
        raise ValueError("Batched rate query changed the request set")
    return result.loc[keys].reset_index(drop=True)


def library():
    try:
        from graphreduce import base_rates
    except ImportError as e:
        raise ImportError(
            "--base-rate-features requires GraphReduce with graphreduce.base_rates"
        ) from e
    return base_rates


def discover(graph):
    """Fit a scale on a bounded, strictly historical sample of root payloads."""
    if graph.phase != "inner":
        raise ValueError("Scale discovery is training-only")
    if graph.task.definition.kind != "regression":
        return None
    lib = library()
    root = graph.root
    omit = {
        root.pk,
        root.clock,
        *root.parents,
        graph.task.target_col,
        graph.task.time_col,
        "index",
        "__index_level_0__",
    }
    fields = sorted(
        f.name
        for f in root.schema
        if f.name not in omit
        and (pa.types.is_integer(f.type) or pa.types.is_floating(f.type))
    )
    fields = limit_payload(root, fields, lib.MAX_RATE_COLUMNS)
    if not fields:
        return None
    if graph.sql("SELECT min(y) FROM historical_labels").fetchone()[0] < 0:
        return None
    sample = graph.sql(f"""SELECT {",".join(map(col, fields))} FROM {root.node}
        WHERE __kr_ready < (SELECT min(cut) FROM requests_input)
        ORDER BY hash({col(root.pk)}),{col(root.pk)} LIMIT {lib.MAX_FIT_ROWS}""").fetchdf()
    candidates = lib.discover_rate_scales(sample)
    if not candidates:
        return None
    return asdict(candidates[0])


def augment(graph, x, propagation, scale):
    """Evaluate all historical memberships at their original forecast grain."""
    lib = library()
    graph.rate_scale = lib.RateScale(**scale)
    root = graph.root
    graph.sql(f"""CREATE TEMP TABLE kr_rate_observations AS
        SELECT r.rid,r.entity,r.cut AS cutoff,a.{col(graph.rate_scale.column)} AS exposure,
               l.y AS outcome,l.ready
        FROM requests_input r
        LEFT JOIN {root.node} a ON a.{col(root.pk)}=r.entity AND a.__kr_ready<r.cut
        LEFT JOIN historical_labels l ON l.rid=r.rid""")

    def aligned(query):
        if graph.projected:
            query = f"""SELECT p.new_id AS rid,r.* EXCLUDE(rid) FROM ({query}) r
                      JOIN projected_requests p ON r.rid=p.old_id"""
        frame = graph.frame(query)
        if not frame.index.equals(x.index) or len(frame) != len(x):
            raise ValueError("Rate and feature rows are misaligned")
        return frame

    graph.exposure = aligned("SELECT rid,exposure FROM kr_rate_observations")[
        "exposure"
    ].to_numpy(dtype=float, na_value=np.nan)
    frames = [x]
    large = (
        graph.sql("SELECT count(*) FROM kr_rate_observations").fetchone()[0]
        > MAX_UNPARTITIONED_ROWS
    )
    for route in propagation.describe()["routes"]:
        if large:
            print(graph.phase, "date-batched peer rates", route["id"], flush=True)
            rates = (
                _dated_rates(graph, route, lib)
                .astype("float32")
                .replace([np.inf, -np.inf], np.nan)
            )
            frames.append(graph.compact(rates.add_prefix(f"labels_rate{route['id']}_")))
            continue
        # membership() applies the ancestor clocks and strict original cutoff.
        statement, _ = fast_propagation.membership(graph, route, all_requests=True)
        graph.sql(
            f"CREATE TEMP VIEW kr_rate_links AS SELECT rid,obj FROM ({statement})"
        )
        try:
            query = lib.peer_rate_sql(
                "kr_rate_observations", "kr_rate_links", as_of_links=True
            )
            rates = aligned(query).astype("float32").replace([np.inf, -np.inf], np.nan)
            frames.append(graph.compact(rates.add_prefix(f"labels_rate{route['id']}_")))
        finally:
            graph.sql("DROP VIEW kr_rate_links")
    graph.sql("DROP TABLE kr_rate_observations")
    return pd.DataFrame({k: frame[k] for frame in frames for k in frame}, copy=False)
