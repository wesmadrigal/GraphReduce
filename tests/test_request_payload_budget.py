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
