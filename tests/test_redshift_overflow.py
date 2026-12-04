"""Run checkpoint/join SQL against DuckDB with Redshift's SUPER primitives mapped to JSON."""

import json

import pytest
from sqlglot import exp, parse_one

from graphreduce.enum import ComputeLayerEnum
from graphreduce.graph_reduce import GraphReduce
from graphreduce.node import RedshiftNode

duckdb = pytest.importorskip("duckdb")


def local_sql(sql):
    def translate(expr):
        if isinstance(expr, exp.Anonymous):
            if expr.name == "OBJECT":
                expr.set("this", "JSON_OBJECT")
            if expr.name == "JSON_SERIALIZE_TO_VARBYTE":
                value = expr.expressions[0].this
                return exp.Anonymous(
                    this="ENCODE",
                    expressions=[exp.cast(exp.func("TO_JSON", value), "VARCHAR")],
                )
        if isinstance(expr, exp.ParseJSON):
            # Translate children separately since transform does not revisit a replacement.
            return exp.Anonymous(
                this="JSON",
                expressions=[
                    exp.Anonymous(
                        this="DECODE", expressions=[expr.this.transform(translate)]
                    )
                ],
            )
        return expr

    return parse_one(sql, read="redshift").transform(translate).sql("duckdb")


class Warehouse:
    def __init__(self):
        self.db = duckdb.connect()
        self.statements = []

    def cursor(self):
        warehouse = self

        class Cursor:
            def execute(self, sql):
                warehouse.statements.append(sql)
                translated = local_sql(sql)
                result = warehouse.db.execute(translated)
                if not sql.startswith("SELECT"):
                    return
                oids = {
                    "INTEGER": 23,
                    "BOOLEAN": 16,
                    "VARCHAR": 1043,
                    "DATE": 1082,
                    "BIGINT": 20,
                    "JSON": 4000,
                    "HUGEINT": 1700,
                }
                self.description = [
                    (f[0], oids[f[1]], None, None, 38, 0)
                    for f in result.execute("DESCRIBE " + translated).fetchall()
                ]

            def close(self):
                pass

        return Cursor()

    def commit(self):
        pass


@pytest.fixture
def warehouse():
    conn = Warehouse()
    yield conn
    conn.db.close()


def node(conn, table, **kwargs):
    return RedshiftNode(
        fpath=table,
        prefix=table,
        pk="id",
        client=conn,
        compute_layer=ComputeLayerEnum.redshift,
        **kwargs,
    )


def test_opt_in_and_limit(warehouse):
    base = node(warehouse, "p")
    assert base.support_overflow is False
    with pytest.raises(TypeError, match="boolean"):
        node(warehouse, "p", support_overflow="false")

    for n in (1599, 1600, 1601):
        redshift = node(warehouse, "p", support_overflow=True)
        query = "SELECT " + ", ".join(f"{i} AS f{i}" for i in range(n))
        ref = redshift.create_ref(query, "test")
        result = warehouse.db.execute(f"SELECT * FROM {ref}")
        assert len(result.description) == min(1600, n)
        if n > 1600:
            assert result.description[-1][0] == "feature_overflow"
            assert json.loads(result.fetchone()[-1]) == {"f1599": 1599, "f1600": 1600}
        else:
            assert result.description[-1][0] == f"f{n - 1}"


def test_two_packed_branches_keep_values_and_join_keys(warehouse):
    p = node(warehouse, "p", support_overflow=True)
    c = node(warehouse, "c", support_overflow=True)
    graph = GraphReduce(
        parent_node=p, compute_layer=ComputeLayerEnum.redshift, sql_client=warehouse
    )
    graph.add_entity_edge(p, c, parent_key="id", relation_key="id", reduce=False)
    for item in (p, c):
        # Same input columns on both sides exercise normal duplicate handling.
        common = [f"{i} AS f{i}" for i in range(1598)]
        tail = [
            "CAST(NULL AS INTEGER) AS missing",
            "TRUE AS flag",
            "DATE '2026-01-01' AS event_day",
            f"sum(v)::BIGINT AS {item.prefix}_total",
            f"k AS {item.prefix}_id",
        ]
        source = (
            "(SELECT 1 AS k, 7 AS v UNION ALL SELECT 2, 9)"
            if item is p
            else "(SELECT 1 AS k, 11 AS v)"
        )
        item.create_ref(
            f"SELECT {', '.join(common + tail)} FROM {source} src GROUP BY k", "reduce"
        )
    graph.join_sql(p, c)
    rows = warehouse.db.execute(
        f"SELECT p_id, feature_overflow FROM {p.get_current_ref()} ORDER BY p_id"
    ).fetchall()
    first, second = [json.loads(row[1]) for row in rows]
    assert (
        first["p_total"],
        first["c_total"],
        second["p_total"],
        second["c_total"],
    ) == (7, 11, 9, None)
    assert (
        first["flag"] is True
        and first["missing"] is None
        and first["event_day"] == "2026-01-01"
    )
    p.create_ref(f"SELECT * FROM {p.get_current_ref()} WHERE p_total > 8", "keep")
    p.create_ref(
        f"SELECT p_id, p_total + 2 AS revised FROM {p.get_current_ref()}", "select"
    )
    assert warehouse.db.execute(f"SELECT * FROM {p.get_current_ref()}").fetchall() == [
        (2, 11)
    ]


def test_large_object_round_trip(warehouse):
    redshift = node(warehouse, "p", support_overflow=True)
    regular = [f"{i} AS f{i}" for i in range(1599)]
    # Enough serialized data to exceed a Redshift VARCHAR.
    spill = [f"REPEAT('abc', 1000) AS extra_{i}" for i in range(80)]
    ref = redshift.create_ref("SELECT " + ", ".join(regular + spill), "wide")
    payload = warehouse.db.execute(f"SELECT feature_overflow FROM {ref}").fetchone()[0]
    assert len(payload) > 65535
    assert json.loads(payload) == {f"extra_{i}": "abc" * 1000 for i in range(80)}
