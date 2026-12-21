"""Field-cap decisions are stable under column renaming and reordering."""

import pandas as pd
import pyarrow as pa
from graphreduce.request_graph import Relation, RequestGraph, profile_payload
from graphreduce.request_propagation import payload


def project(frame):
    schema = pa.Schema.from_pandas(frame, preserve_index=False)
    table = Relation("source", "table", schema, "id", {}, None)
    table.field_scores = profile_payload(table, frame)
    return [
        [frame[k].tolist() for k in cols]
        for cols in (
            [f.name for f in RequestGraph.direct_payload(table, "owner")],
            [name for name, _ in payload(table, 8)],
        )
    ]


def test_same_values_survive_both_caps_after_relabeling():
    x = pd.DataFrame({chr(97 + i): [i, i * i, i * 7 + 1] for i in range(9)})
    result = project(x)
    assert len(result[0]) == len(result[1]) == 8
    assert result == project(x.iloc[:, ::-1]) == project(x.rename(columns={"i": "aa"}))


def test_unobserved_fields_do_not_displace_observed_fields():
    x = pd.DataFrame({str(i): [i, 1 + i] for i in range(8)})
    x["absent"] = float("nan")
    assert all(len(view) == 8 for view in project(x))


def test_linked_selection_excludes_keys_and_is_invariant_to_renaming():
    from types import SimpleNamespace
    from graphreduce.request_families import _payload

    def linked(frame):
        table = Relation(
            "s",
            "events",
            pa.Schema.from_pandas(frame, preserve_index=False),
            "id",
            {},
            None,
        )
        table.field_scores = profile_payload(table, frame)
        task = SimpleNamespace(target_col="secret", entity_col="owner", time_col="at")
        output = _payload(table, "e", task, 4)
        assert len(output) == 4 and not {k for k, _, _ in output} & {
            "id",
            "secret",
            "at",
            "owner",
        }
        return [frame[k].tolist() for k, _, _ in output]

    data = pd.DataFrame({chr(97 + i): [i, i * i, i * 7 + 1] for i in range(7)})
    data = data.assign(id=[11, 12, 13], secret=[1, 1, 0], owner=[4, 5, 6])
    assert linked(data) == linked(data.rename(columns={"a": "z"}).iloc[:, ::-1])


def test_boundary_tie_abstains_and_missing_profile_is_explicit():
    import pytest
    from graphreduce.request_graph import limit_payload

    x = pd.DataFrame({"a": [1, 2], "b": [1, 2]})
    t = Relation(
        "s", "events", pa.Schema.from_pandas(x, preserve_index=False), "id", {}, None
    )
    with pytest.raises(ValueError, match="profile"):
        limit_payload(t, list(x), 1)
    t.field_scores = profile_payload(t, x)
    assert limit_payload(t, list(x), 1) == []


def test_complementary_payload_survives_many_dense_integer_fields():
    from graphreduce.request_graph import limit_payload

    data = pd.DataFrame({f"n{i}": [i, i + 1, i + 2, i + 3] for i in range(20)})
    data = data.assign(
        scale=[0.25, None, 0.5, None],
        summary=["a", "bc", None, "d"],
        category=[1, 2, 1, 2],
        outcome=[True, False, True, True],
    )

    def select(x, parent):
        t = Relation(
            "t",
            "observations",
            pa.Schema.from_pandas(x, preserve_index=False),
            "pk",
            {parent: "objects"},
            None,
        )
        t.field_scores = profile_payload(t, x)
        return limit_payload(t, list(x), 6)

    chosen = select(data, "category")
    assert len(chosen) == 6
    assert {"scale", "summary", "category", "outcome"} <= set(chosen)
    names = {n: f"field{i}" for i, n in enumerate(reversed(data.columns))}
    changed = data.rename(columns=names).iloc[:, ::-1]
    assert select(changed, names["category"]) == [names[c] for c in chosen]


def test_do_not_redistribute_when_all_roles_are_already_represented():
    from graphreduce.request_graph import limit_payload

    data = pd.DataFrame(
        {
            "a": [1, 2, 3, 4],
            "b": [2, 1, 2, 1],
            "c": [4, 3, 2, 1],
            "d": [0.25, 0.5, 0.75, 0.25],
            "e": [None, 0.1, None, 0.2],
            "constant": ["x"] * 4,
        }
    )
    t = Relation(
        "s",
        "observations",
        pa.Schema.from_pandas(data, preserve_index=False),
        "pk",
        {},
        None,
    )
    t.field_scores = profile_payload(t, data)
    assert limit_payload(t, list(data), 4) == sorted(data, key=t.field_scores.get)[:4]


def test_missing_roles_share_the_budget_and_skip_constants():
    from graphreduce.request_graph import limit_payload

    x = pd.DataFrame({f"v{i}": [i, i + 1, i + 2, i + 3] for i in range(9)})
    for i in range(4):
        x[f"s{i}"] = [str(i), None, "b", "d"]
    x["flag"] = [True, False, None, True]
    x["constant"] = [0.1] * len(x)
    t = Relation(
        "t", "data", pa.Schema.from_pandas(x, preserve_index=False), "pk", {}, None
    )
    t.field_scores = profile_payload(t, x)
    selected = limit_payload(t, list(x), 8)
    assert len(selected) == 8
    assert "flag" in selected and "constant" not in selected
    assert any(c.startswith("s") for c in selected)
    assert limit_payload(t, list(reversed(x.columns)), 8) == selected
    assert len(limit_payload(t, list(x), 2)) == 2
    assert limit_payload(t, list(x), 0) == []


def test_direct_text_coverage_preserves_actual_reduction_width():
    import duckdb

    x = pd.DataFrame({f"v{i}": [i, i + 1, i + 2, i + 3] for i in range(9)})
    x = x.assign(
        owner=1, at=pd.date_range("2020-01-01", periods=4), name=["a", None, "b", "a"]
    )
    t = Relation(
        "activity",
        "activity",
        pa.Schema.from_pandas(x, preserve_index=False),
        None,
        {"owner": "people"},
        "at",
    )
    t.field_scores = profile_payload(t, x)
    graph = RequestGraph()
    graph.n, graph.days = 1, 7
    graph.dense = {"activity": None}
    with duckdb.connect() as con:
        graph.con = con
        con.register("activity", pa.Table.from_pandas(x.assign(__kr_ready=0)))
        con.execute(
            "create table q as select 0 rid, 1 entity, epoch_ns(timestamp '2020-01-06') cut"
        )
        mixed = graph.reduce(t, "owner", None)
        del t.field_scores["name"]
        numeric = graph.reduce(t, "owner", None)
    assert mixed.shape == numeric.shape
    assert any(k.endswith("_uniq") for k in mixed)
    assert not any(k.endswith("_uniq") for k in numeric)


def test_population_deviation_preserves_null_and_tiny_variation():
    import duckdb
    import numpy as np
    from graphreduce.request_graph import _population_sd

    with duckdb.connect() as con:
        con.execute("set threads=4")
        rows = con.execute(
            f"""
            SELECT {_population_sd("v")} FROM (
                SELECT i % 3 AS k,
                       CASE WHEN i % 3 = 0 THEN NULL
                            WHEN i % 3 = 1 THEN 0.0000037::DOUBLE
                            ELSE (i % 2) * 1e-20 END AS v
                FROM range(900000) t(i)
            ) GROUP BY k ORDER BY k
            """
        ).fetchall()
    assert rows[0][0] is None
    assert rows[1][0] == 0.0
    np.testing.assert_allclose(rows[2][0], 5e-21, atol=0, rtol=1e-9)


def _interaction_graph(con, names=("weak", "strong"), *, duplicate=False):
    from graphreduce.request_graph import DAY

    g = RequestGraph()
    g.con, g.phase, g.days, g.n = con, "inner", 1, 2
    g.db, g.timings, g.dense = {}, {}, {}

    def add(name, frame, parents, clock):
        node = f"r{len(g.db)}"
        con.register(node + "_raw", frame)
        g.db[name] = Relation(
            node,
            name,
            pa.Schema.from_pandas(frame, preserve_index=False),
            "id" if not parents else None,
            parents,
            clock,
        )

    add("entities", pd.DataFrame({"id": [1, 2, 3]}), {}, None)
    add("items", pd.DataFrame({"id": [11, 12, 13]}), {}, None)
    g.root = g.db["entities"]
    # At day 5, external activity on item 11 went from 1 to 2, item 12
    # from 1 to 0. Item 13 is new. Self links include repeated events.
    events = pd.DataFrame(
        {
            "owner": [1, 1, 1, 1, 1, 2, 2, 3, 3, 2, 2],
            "item": [11, 11, 11, 12, 13, 11, 11, 11, 12, 13, 12],
            "day": pd.to_datetime([2, 4, 4, 2, 3, 3, 4, 4, 3, 4, 5], unit="D"),
        }
    )
    for i, name in enumerate(names):
        add(
            name,
            events if i or duplicate else events.tail(1),
            {"owner": "entities", "item": "items"},
            "day",
        )
    requests = pd.DataFrame(dict(rid=[0, 1], entity=[1, 3], cut=[5 * DAY, 2 * DAY]))
    con.register("q", requests)
    g.route_sample = lambda limit: requests.iloc[:limit]
    return g


def test_profile_uses_visible_links_and_does_not_break_ties_by_name():
    import duckdb
    from graphreduce.request_propagation import Budget, routes

    for names in [("a", "b"), ("b", "a")]:
        with duckdb.connect() as con:
            g = _interaction_graph(con, names)
            plan, count = routes(g, Budget(profile_routes=True, max_paths=1))
            assert count == 2 and len(plan) == 1
            assert plan[0]["path"][0][1] == names[1]
    with duckdb.connect() as con:
        g = _interaction_graph(con, duplicate=True)
        assert routes(g, Budget(profile_routes=True, max_paths=1)) == ([], 2)


def test_external_activity_is_leave_one_out_and_frozen():
    import duckdb
    import numpy as np
    from graphreduce.request_propagation import Propagation

    plan = Propagation(neighbor_change=True, peer_labels=False)
    with duckdb.connect() as con:
        g = _interaction_graph(con)
        x = pd.concat(list(plan.frames(g)), axis=1)
        number = next(
            r["id"] for r in plan.describe()["routes"] if r["path"][0][1] == "strong"
        )
        prefix = f"prop{number}_change_"
        assert x[f"prop{number}_unique"].tolist() == [3, 0]
        assert x[prefix + "support"].tolist() == [2, 0]
        delta = np.log([3 / 2, 1 / 2])
        np.testing.assert_allclose(x[prefix + "mean"].iat[0], delta.mean())
        np.testing.assert_allclose(x[prefix + "sd"].iat[0], delta.std())
        assert pd.isna(x[prefix + "mean"].iat[1])
    field = prefix + "mean"
    selected = plan.restrict([field])
    assert (
        len(selected.describe()["routes"]) == 1 and len(plan.describe()["routes"]) == 2
    )
    with duckdb.connect() as con:
        g = _interaction_graph(con)
        g.phase = "outer"
        g.route_sample = None
        pd.testing.assert_frame_equal(list(selected.frames(g))[0], x[[field]])
