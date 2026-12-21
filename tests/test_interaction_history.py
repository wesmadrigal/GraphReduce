import duckdb
import pytest
from graphreduce.interaction_history import interaction_history_sql


def history(values):
    rows = f"SELECT * FROM (VALUES {values}) t(entity,obj,ready)"
    query = interaction_history_sql(rows, horizon_ns=5)
    with duckdb.connect() as con:
        return con.execute(
            f"SELECT * FROM ({query}) ORDER BY entity,obj,ready"
        ).fetchall()


def test_repeated_links_ties_and_self_exclusion():
    rows = "(1,9,10),(1,9,10),(2,9,10),(2,9,15),(3,9,15),(2,9,20),(1,8,20)"
    assert history(rows) == [
        (1, 8, 20, 1.0, 0.0, 0.0),
        (1, 9, 10, 1.0, 0.0, 0.0),
        (2, 9, 10, 1.0, 0.0, 0.0),
        (2, 9, 15, 0.0, 1.0, 1.0),
        (2, 9, 20, 0.0, 2.0, 2.0),
        (3, 9, 15, 1.0, 2.0, 1.0),
    ]


def test_no_future_effect_or_null_participants():
    rows = "(1,1,-10),(2,1,0),(3,2,1)"
    later = history(
        rows + ",(4,1,5),(4,2,10),(1,2,10),(1,NULL,0),(NULL,1,1),(5,1,NULL)"
    )
    assert [x for x in later if x[2] < 5] == history(rows)
    assert history(rows)[1][-2:] == (1.0, 2.0)


def test_horizon_must_be_positive():
    with pytest.raises(ValueError):
        interaction_history_sql("SELECT 1", horizon_ns=0)


def test_first_contact_projection_matches_complete_history():
    values = "(1,2,0),(1,2,0),(2,2,0),(1,2,6),(1,3,7),(1,NULL,0),(1,3,NULL)"
    events = f"SELECT * FROM (VALUES {values}) t(entity,obj,ready)"
    sql = interaction_history_sql(events, horizon_ns=5, include_peers=False)
    assert "prior_actors" not in sql
    with duckdb.connect() as con:
        rows = con.execute(f"SELECT * FROM ({sql}) ORDER BY 1,2,3").fetchall()
    assert rows == [row[:4] for row in history(values)]
