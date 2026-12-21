"""Bounded rate discovery, frozen SQL and temporal leave-one-entity-out pooling."""

import datetime as dt
import pickle
import sqlite3

import duckdb
import numpy as np
import pandas as pd
import pytest

from graphreduce.base_rates import (
    RateScale,
    base_rate_pairs,
    discover_rate_scales,
    peer_rate_sql,
)
from graphreduce.enum import ComputeLayerEnum, PeriodUnit
from graphreduce.graph_reduce import GraphReduce
from graphreduce.node import DuckdbNode, SQLNode


def test_scale_is_frozen_order_invariant_and_reversible():
    frame = pd.DataFrame(
        dict(
            token=[11, 333, 6, 22, 24, 403, 5, 641],
            number=np.arange(8),
            unit=[1, 3, 7, 13, 2, 5, 1, 4],
            other=[0, 1] * 4,
            text=list("12345678"),
            when=pd.date_range("2000", periods=8),
            flag=[True, False] * 4,
            random_id=[9, 4, 94, 44, 17, 9, 2, 32],
            x_label=[9, 4, 94, 44, 17, 9, 2, 32],
        )
    )
    scales = discover_rate_scales(frame, exclude=["token"], limit=4)
    assert scales == [RateScale("unit", 3.5)]
    assert scales == discover_rate_scales(frame.iloc[::-1, ::-1], exclude="token")
    scale = pickle.loads(pickle.dumps(scales[0]))
    y = np.array([3, 8, 11, 500, 0, 17], float)
    x = np.array([2, np.nan, 0, np.inf, -1, 5])
    np.testing.assert_allclose(scale.inverse(scale.transform(y, x), x), y, atol=1e-12)
    assert discover_rate_scales(frame[["other", "text"]]) == []
    with pytest.raises(ValueError):
        scale.transform([-1], [3])
    with pytest.raises(ValueError):
        scale.transform([0, 1], [3])
    with pytest.raises(ValueError):
        scale.inverse([np.inf], [3])
    with pytest.raises(ValueError):
        discover_rate_scales(frame, limit=-1)
    assert not base_rate_pairs(frame, limit=0)


def aggregates(frame, db, **kwargs):
    sqlite = isinstance(db, sqlite3.Connection)
    if sqlite:
        frame.to_sql("events", db, index=False, if_exists="replace")
    else:
        db.register("events", frame)
    node = (SQLNode if sqlite else DuckdbNode)(
        fpath="events",
        prefix="evt",
        pk="record",
        client=db,
        compute_layer=ComputeLayerEnum.sqlite if sqlite else ComputeLayerEnum.duckdb,
        columns=list(frame),
        ts_periods=(),
        auto_base_predicate_max=0,
        base_distribution_features=False,
        **kwargs,
    )
    node._cur_data_ref = "events"
    ops = node.auto_features(
        "bucket",
        type_func_map={"numerical": ["mean", "sum"]},
        compute_layer=node.compute_layer,
    )
    return node.execute_query(node.build_query(ops)).set_index("evt_bucket")


@pytest.mark.parametrize("sqlite", [True, False])
def test_complete_case_rates_do_not_displace_existing_aggregates(sqlite):
    df = pd.DataFrame(
        dict(
            evt_record=range(9),
            evt_bucket=[1] * 3 + [2] * 6,
            evt_x=[10, 100, 1000, 0, -1, np.inf, None, 5, 10],
            evt_y=[1, 20, 0, 1, 20, 10, 0, np.inf, None],
        )
    )
    conn = sqlite3.connect(":memory:") if sqlite else duckdb.connect()
    try:
        base = aggregates(df, conn)
        actual = aggregates(df, conn, base_rate_features=True)
        assert not any("__rate_" in c for c in base)
        pd.testing.assert_frame_equal(
            base.sort_index(), actual[base.columns].sort_index()
        )
        prefix = "evt_y__rate_evt_x_"
        assert actual.loc[1, prefix + "support_count"] == 3
        assert actual.loc[1, prefix + "pooled_avg"] == pytest.approx(21 / 1110)
        assert actual.loc[1, prefix + "mean_avg"] == pytest.approx(0.1)
        assert actual.loc[1, prefix + "positive_share"] == pytest.approx(2 / 3)
        assert actual.loc[2, prefix + "support_count"] == 0
        assert pd.isna(actual.loc[2, prefix + "pooled_avg"])
        if not sqlite:
            assert actual.loc[1, prefix + "median_avg"] == pytest.approx(0.1)
            assert actual.loc[1, prefix + "log_avg"] == pytest.approx(
                np.log([2 / 10, 21 / 100, 1 / 1000]).mean()
            )
    finally:
        conn.close()


def test_structural_and_recursive_columns_and_family_limits():
    f = pd.DataFrame(
        dict(
            evt_record=range(12),
            evt_bucket=[1] * 12,
            evt_hub=[1, 100, 10000] * 4,
            evt_secret=[2, 1000, 10000] * 4,
            evt_prev__rate_z_pooled_avg=[1, 100, 5000] * 4,
            evt_x=[1, 10, 100] * 4,
            evt_y=[0, 1, 2] * 4,
        )
    )
    with duckdb.connect() as con:
        opts = dict(
            base_rate_features=True, label_field="secret", context_keys=("hub",)
        )
        out = aggregates(f, con, **opts)
        assert len([c for c in out if c.startswith("evt_y__rate_evt_x_")]) == 6
        assert not any(
            c.startswith(("evt_hub__rate_", "evt_secret__rate_"))
            or c.count("__rate_") > 1
            for c in out
        )
        for budget in (0, 1):
            small = aggregates(f, con, feature_family_max_columns=budget, **opts)
            assert not any(c.startswith("evt_y__rate") for c in small)
        small = aggregates(f, con, feature_family_max_features_per_column=2, **opts)
        assert not any(c.startswith("evt_y__rate") for c in small)
        assert all(len(pair) == 2 for pair in base_rate_pairs(f))
        assert (
            len(
                base_rate_pairs(
                    pd.DataFrame({str(i): np.arange(20) % 7 for i in range(50)})
                )
            )
            <= 4
        )


def test_graph_cutoff_freeze_and_replay(monkeypatch):
    def build(db, year, enable):
        parent = DuckdbNode(fpath="roots", prefix="r", pk="k", columns=["k"])
        child = DuckdbNode(
            fpath="events",
            prefix="e",
            pk="record",
            date_key="clock",
            columns=["record", "bucket", "clock", "x", "y", "token"],
        )
        other = DuckdbNode(fpath="other", prefix="s", pk="k", columns=["k"])
        graph = GraphReduce(
            parent_node=parent,
            sql_client=db,
            compute_layer=ComputeLayerEnum.duckdb,
            cut_date=dt.datetime(year, 1, 1),
            compute_period_val=3650,
            compute_period_unit=PeriodUnit.day,
            auto_features=True,
            auto_base_predicate_max=0,
            train=False,
            ts_periods=(),
            base_rate_features=enable,
            base_distribution_features=False,
        )
        graph.add_nodes_from([parent, child, other])
        graph.add_entity_edge(
            parent, child, parent_key="k", relation_key="bucket", reduce=True
        )
        graph.add_entity_edge(
            child, other, parent_key="token", relation_key="k", reduce=False
        )
        return graph

    with duckdb.connect() as db:
        db.register("roots", pd.DataFrame({"k": [1, 2]}))
        db.register("other", pd.DataFrame({"k": [1, 999, 99999]}))
        db.register(
            "events",
            pd.DataFrame(
                dict(
                    record=range(6),
                    bucket=[1] * 6,
                    clock=pd.to_datetime(["2023-01-01"] * 3 + ["2024-01-01"] * 3),
                    x=[1, 10, 100, 1, 1, 1],
                    y=[0, 1, 2, 100, 2000, 50000],
                    token=[1, 999, 99999] * 2,
                )
            ),
        )
        graph = build(db, 2024, True)
        graph.do_transformations_sql()
        plan = pickle.loads(pickle.dumps(graph.freeze_execution_plan()))
        col = "e_y__rate_e_x_pooled_avg"

        def result(g):
            return (
                db.sql(f"SELECT * FROM {g.parent_node.get_current_ref()}")
                .df()
                .set_index("r_k")
            )

        first = result(graph)
        assert first.loc[1, col] == pytest.approx(3 / 111)
        assert pd.isna(first.loc[2, col])
        assert not any("token" in name and "__rate_" in name for name in first)

        def forbid(*args, **kwargs):
            raise AssertionError("Frozen plans must bypass discovery")

        monkeypatch.setattr(SQLNode, "get_base_distribution_sample", forbid)
        later = build(db, 2025, True)
        later.hydrate_graph_attrs()
        later.apply_execution_plan(plan)
        later.do_transformations_sql()
        assert result(later).loc[1, col] == pytest.approx(52103 / 114)


def test_temporal_peers_latest_mature_exclude_self_deduplicate_and_censor():
    with duckdb.connect() as db:
        db.execute("""create table observations(rid int, entity int, cutoff int, exposure double, outcome double, ready int);
            insert into observations values
            (0,1,1,10,500,2),(1,1,2,10,1,4),(2,2,1,100,20,4),(3,3,1,1000,0,4),
            (4,4,1,200,999,6),(5,5,1,100,555,2),(6,6,1,0,10,2),
            (7,7,4,20,NULL,NULL),(8,2,4,20,NULL,NULL),(9,9,4,20,NULL,NULL),
            (10,10,4,20,9999,4),(11,11,4,0,NULL,NULL);
            create table links as select rid,8 as obj,0 as known_at from observations where rid not in (5,9);
            insert into links values (2,8,0),(5,8,1),(9,8,4)""")
        out = db.sql(peer_rate_sql("observations", "links")).df().set_index("rid")
        assert len(out) == 12 and out.index.is_unique
        assert out.loc[[0, 9, 11]].isna().all().all()
        assert out.loc[7, "pooled"] == pytest.approx(21 / 1110)
        assert out.loc[7, "expected"] == pytest.approx(20 * 21 / 1110)
        assert out.loc[7, "typical"] == pytest.approx(0.1)
        assert out.loc[8, "typical"] == pytest.approx(0.05)
        assert out.loc[8, "nonzero"] == 0.5
        assert out.loc[8, "pooled"] == pytest.approx(1 / 1010)
        assert out.loc[7, "adjusted"] == pytest.approx(
            20 * np.exp(np.mean(np.log([0.2, 0.21, 0.001]))) - 1
        )
        assert not {"entity", "outcome", "ready", "cutoff", "obj", "exposure"} & set(
            out
        )
