import duckdb
import pytest
from graphreduce.activity_runs import activity_runs_sql


def reduce(ticks, *, scale=1):
    events = ",".join(f"({v * scale})" for v in ticks)
    query = f"SELECT 0 AS e_rid, make_timestamp_ns(t) AS e_clock, make_timestamp_ns({100 * scale}) AS q_cut FROM (VALUES {events}) v(t)"
    sql = activity_runs_sql(query, horizon_ns=10 * scale)
    with duckdb.connect() as con:
        rows = con.execute(sql)
        return dict(zip([d[0] for d in rows.description], rows.fetchone()))


def test_runs_ignore_multiplicity_and_censored_events():
    base = [1, 4, 14, 35, 39, 44]
    row = reduce(base)
    assert row == reduce([100, 200, 4, 14, 39, *base[::-1]])
    assert row == reduce(base, scale=1000)
    assert row["returns"] == 2
    assert row["latest_instants"] == 3
    assert row["previous_instants"] == 1
    assert row["latest_span"] == 0.9
    assert row["mean_previous_instants"] == 1.5
    assert row["previous_singleton_share"] == 0.5
    assert row["single_after_return"] == 1
    assert row["relative_instants"] == 2
    assert row["latest_break"] == 2.1
    assert row["age_over_longest_break"] == pytest.approx(56 / 21)


def test_no_invented_return():
    row = reduce([1])
    assert row["returns"] == 0 and row["latest_instants"] == 1
    assert all(
        row[key] is None
        for key in [
            "mean_break",
            "relative_instants",
            "single_after_return",
            "previous_instants",
        ]
    )
    assert reduce([1, 11])["single_after_return"] is None
    with pytest.raises(ValueError):
        activity_runs_sql("SELECT 1", horizon_ns=-1)
