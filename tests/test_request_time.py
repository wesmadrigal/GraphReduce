import duckdb
import pytest

from graphreduce.request_time import age_sql, parent_age_sql


def test_parent_age_preserves_group_weight_and_strict_boundary():
    sql = """SELECT rid, parent_key,
        epoch_ns(TIMESTAMP '2020-01-08') AS cut_ns,
        TIMESTAMP '2020-01-08' - h * INTERVAL '1 hour' AS event_clock
        FROM (VALUES (1,1,12), (1,1,36), (1,2,96), (1,3,0),
                     (1,4,-1), (1,NULL,500), (2,1,12)) t(rid,parent_key,h)"""
    with duckdb.connect() as con:
        rows = con.execute(parent_age_sql(sql) + " ORDER BY rid").fetchall()
    assert rows[0] == pytest.approx((1, 2.5, 2.25, 2.75, 1, 4, 4, 1.5))
    assert rows[1] == pytest.approx((2, *([0.5] * 7)))


def test_reject_invalid_clock_reducers():
    with pytest.raises(ValueError):
        age_sql("c", "d", "sum")
    with pytest.raises(ValueError):
        parent_age_sql("SELECT 1", [("min", "min")])
