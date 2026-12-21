"""Bind GraphReduce's existing SQL families to a batch of prediction requests.

The caller provides trusted DuckDB SELECTs. A request ID groups rows for one
entity and time. Its cutoff is repeated on every aligned source row. Upstream
as-of joins must enforce effective record, ancestor and label availability.
The node independently enforces the event clock and history window.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import uuid

import pandas as pd

from .enum import ComputeLayerEnum
from .node import DuckdbNode


@dataclass(frozen=True)
class RequestReduction:
    """A frozen SQL projection. Reuse the fitted expressions on later snapshots."""

    query: str
    fields: tuple[str, ...]
    columns: tuple[str, ...]

    def sql(self, aligned):
        """Render the compiled plan with caller-supplied, aligned observations."""
        return f"WITH gr_input AS ({aligned}) {self.query}"


def fit_request_reduction(
    connection,
    sample,
    *,
    periods,
    history_days,
    families=("conditional", "state", "sequence", "temporal"),
    max_fields=6,
    max_features_per_column=24,
):
    """Compile a numeric projection on a caller-authorized historical sample.

    Sample and aligned rows share e_rid, e_clock, q_cut, and optionally
    e_v0 ... e_vN payloads. Use sequential aliases so source identifiers
    cannot enter feature names. Exclude all IDs from the payload. Sample
    values must be available strictly before their own forecast clocks.
    """
    required = {"e_rid", "e_clock", "q_cut"}
    if (
        sample.empty
        or not sample.columns.is_unique
        or not required.issubset(sample)
        or sample[list(required)].isna().any().any()
    ):
        raise ValueError("Nonempty and complete request sample required")
    if (sample.e_clock >= sample.q_cut).any() or (
        sample.groupby("e_rid").q_cut.nunique() > 1
    ).any():
        raise ValueError("Use one cutoff per request with earlier events only")
    fields = tuple(k for k in sample if k not in required)
    if len(fields) > max_fields or fields != tuple(
        f"e_v{i}" for i in range(len(fields))
    ):
        raise ValueError("Expected bounded, sequentially aliased payloads")
    if (
        not periods
        or list(periods) != sorted(set(periods))
        or any(not isinstance(p, int) or p <= 0 or p > history_days for p in periods)
    ):
        raise ValueError("Use increasing positive windows within the history")
    source = sample.drop(columns="q_cut")
    node = DuckdbNode(
        fpath="gr_input",
        prefix="e",
        date_key="clock",
        client=connection,
        compute_layer=ComputeLayerEnum.duckdb,
        columns=list(source),
        ts_periods=list(periods),
        compute_period_val=history_days,
        feature_families=families,
        feature_family_max_columns=max_fields,
        feature_family_max_features_per_column=max_features_per_column,
        auto_base_predicate_max=0,
        base_distribution_features=False,
        state_lags=(1, 2, 3),
        state_windows=(5,),
        categorical_top_k=3,
    )
    node.date_node = SimpleNamespace(prefix="q", date_key="cut")
    node._cur_data_ref = "gr_input"
    ops = node.sql_auto_features(source, "rid", type_func_map={}, time_series=True)
    query = node.build_query(ops, data_ref="gr_input")
    # Bind without running the reduction. Non-numeric state outputs remain
    # internal, including categorical literals and raw dates.
    temp = "gr_profile_" + uuid.uuid4().hex
    connection.register(
        temp,
        sample.astype(
            {c: object for c in fields if pd.api.types.is_string_dtype(sample[c].dtype)}
        ),
    )
    try:
        schema = connection.sql(
            f"WITH gr_input AS (SELECT * FROM {temp}) {query} LIMIT 0"
        )
        numeric = {
            "FLOAT",
            "DOUBLE",
            "BIGINT",
            "INTEGER",
            "HUGEINT",
            "SMALLINT",
            "TINYINT",
            "UBIGINT",
            "BOOLEAN",
        }
        columns = tuple(
            k
            for k, typ in zip(schema.columns, schema.types)
            if k != "e_rid" and (str(typ) in numeric or str(typ).startswith("DECIMAL("))
        )
    finally:
        connection.unregister(temp)
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("Expected a nonempty, unique numeric feature projection")
    select = ", ".join(node.render_identifier(k) for k in columns)
    final = f"SELECT e_rid AS rid, {select} FROM ({query}) AS gr_reduced"
    return RequestReduction(final, fields, columns)
