"""Release, leave-self-out and support checks on channel-aware peer estimates."""

import duckdb
import pandas as pd
import pytest
from graphreduce.base_rates import peer_rate_sql
from graphreduce.recurrence import (
    transition_ledger_sql,
    transition_peer_batches,
    transition_peer_sql,
)


def test_shared_object_activity_match_and_batched_parity():
    with duckdb.connect() as c:
        c.sql("""CREATE TABLE ledger AS SELECT * FROM (VALUES
            (0,1,0,1,4,2,10,1), (1,2,0,1,4,2,10,3), (2,3,0,1,5,2,10,0),
            (3,4,0,1,4,2,10,2), (4,5,0,2,4,2,10,1), (5,6,0,1,4,2,10,1),
            (6,7,0,1,4,120,10,1), (7,1,10,1,4,2,20,1), (8,6,10,1,4,2,20,0),
            (9,7,10,1,4,2,20,2), (10,8,10,1,4,2,20,0), (11,2,20,1,4,2,30,1)
        ) t(rid,entity,cutoff,origin,instants,age_ns,ready,destination)""")
        c.sql("""CREATE TABLE links AS SELECT rid,cutoff,obj FROM ledger JOIN (VALUES
            (0,'a'),(0,'b'),(1,'a'),(2,'a'),(2,'a'),(3,'b'),(4,'a'),
            (5,'c'),(6,'a'),(7,'a'),(7,'a'),(7,'b'),(8,'c'),(9,'d'),
            (10,NULL),(11,'a')) l(rid,obj) USING(rid)""")

        def direct(t):
            sql = transition_peer_sql(
                "SELECT * FROM ledger",
                horizon_ns=10,
                channels=2,
                cutoff_ns=t,
                neighbors="SELECT rid,obj FROM links",
            )
            return c.sql(sql).df().set_index("rid").sort_index()

        expected = pd.concat([direct(t) for t in (0, 10, 20)])
        # Object a has two peers after self-removal, object b has one.
        # The final rate is the average of those two object rates.
        assert expected.loc[7, "peer_support"] == 3
        assert expected.loc[7, "peer_return"] == 0.75
        assert expected.loc[7, "peer_next_0"] == 0.25
        assert expected.loc[7, "peer_next_1"] == 0.75
        assert expected.loc[[8, 9, 10], "peer_return"].isna().all()
        assert expected.loc[11, "peer_support"] == 1
        for limit in (1, 2, 3):
            actual = pd.concat(
                transition_peer_batches(
                    c,
                    "ledger",
                    horizon_ns=10,
                    channels=2,
                    slot_limit=limit,
                    neighbors="links",
                )
            )
            # Concatenating consecutive pages can yield a pandas RangeIndex.
            pd.testing.assert_frame_equal(actual, expected, check_index_type=False)
        c.sql("DELETE FROM links WHERE cutoff > 10")
        c.sql("UPDATE ledger SET destination=2 WHERE ready > 10 OR entity=1")
        pd.testing.assert_frame_equal(direct(10), expected.loc[7:10])
        assert not c.sql(
            "select table_name from duckdb_tables() where starts_with(table_name,'gr_overlap_')"
        ).fetchall()


def test_completed_interval_only_and_tied_next_events():
    with duckdb.connect() as c:
        rows = """SELECT * FROM (VALUES
            (0,1,10),(1,2,10),(2,1,20),(3,2,20),(4,3,20)
        ) v(rid,entity,cut)"""
        events = """SELECT actor AS entity,make_timestamp_ns(ts) AS stamp,channel,ready
            FROM (VALUES (1,3,0,3),(1,3,0,3),(1,10,1,10),(1,10,0,10),
            (1,14,0,14),(2,5,0,5),(2,11,1,20),(2,20,0,20),
            (3,18,1,18),(3,25,0,25)) t(actor,ts,channel,ready)"""
        sql = transition_ledger_sql(
            rows, events, horizon_ns=10, channels=2, boundary_ns=20
        )
        x = c.sql(sql).df().set_index("rid")
        assert x.loc[0, "origin"] == 1 and x.loc[0, "instants"] == 1
        assert x.loc[0, "destination"] == 3 and x.loc[0, "ready"] == 20
        assert x.loc[1, "destination"] == 0  # Late release and right endpoint excluded
        assert x.loc[3, "origin"] == 1
        assert x.loc[4, "origin"] == 2
        assert x.loc[[2, 3, 4], ["ready", "destination"]].isna().all().all()


def test_latest_complete_cohort_self_exclusion_and_negative_examples():
    with duckdb.connect() as c:
        c.sql("""CREATE TABLE ledger AS SELECT * FROM (VALUES
            (0,1,0,1,4,2,10,1), (1,4,0,1,4,2,10,1),
            (2,1,10,1,4,2,20,1), (3,2,10,1,5,2,20,0),
            (4,3,10,1,4,2,20,3), (5,4,10,2,4,2,20,2),
            (6,5,10,1,4,120,20,1), (7,6,10,1,32,2,20,1),
            (8,1,20,1,4,2,30,0), (9,4,20,2,4,2,30,2),
            (10,7,20,1,4,2,30,1),(11,9,15,1,4,2,25,2),
            (12,7,30,1,4,2,40,0)
        ) t(rid,entity,cutoff,origin,instants,age_ns,ready,destination)""")

        def rates(slots=None):
            sql = transition_peer_sql(
                "SELECT * FROM ledger",
                horizon_ns=10,
                channels=2,
                cutoff_ns=20,
                slots=slots,
            )
            return c.sql(sql).df().set_index("rid").sort_index()

        expected = rates()
        for limit in [1, 2, 3]:
            chunks = list(
                transition_peer_batches(
                    c, "ledger", horizon_ns=10, channels=2, slot_limit=limit
                )
            )
            assert sum(map(len, chunks)) == 13
            pd.testing.assert_frame_equal(chunks[3], expected)
        assert expected.index.tolist() == [8, 9, 10]
        assert expected.loc[8, "peer_return"] == 0.5
        assert expected.loc[8, "peer_support"] == 2
        assert expected.loc[8, "peer_next_0"] == 0.5
        assert expected.loc[8, "peer_next_1"] == 0.5
        assert expected.loc[9, "peer_support"] == 0 and pd.isna(
            expected.loc[9, "peer_return"]
        )
        assert expected.loc[10, "peer_return"] == pytest.approx(2 / 3)
        assert expected.loc[10, "peer_next_1"] == pytest.approx(1 / 3)
        c.sql("UPDATE ledger SET destination=3 WHERE ready>20")
        pd.testing.assert_frame_equal(rates(), expected)
        pd.testing.assert_frame_equal(
            pd.concat([rates([0]), rates([1, 2])], axis=1)[expected.columns], expected
        )
        c.sql("UPDATE ledger SET destination=0 WHERE entity=1")
        pd.testing.assert_series_equal(rates().loc[8], expected.loc[8])


def test_projected_statistics_are_identical_to_complete_reduction():
    with duckdb.connect() as c:
        c.sql("""CREATE TABLE requests AS SELECT i AS rid, i%13 AS entity, i//13 AS cutoff,
            i//13+1 AS ready, (i%5)+1 AS exposure, i%3 AS outcome FROM range(130) r(i)""")
        c.sql("""CREATE TABLE links AS SELECT rid, (entity+j)%4 AS obj
            FROM requests CROSS JOIN range(3) s(j)""")

        def run(compact):
            sql = peer_rate_sql(
                "requests",
                "links",
                as_of_links=True,
                include_support=True,
                pooled_only=compact,
            )
            if compact:
                assert "list(" not in sql.lower()
            return c.sql(sql).df().set_index("rid").sort_index()

        full, short = run(False), run(True)
        pd.testing.assert_frame_equal(full[short.columns], short)


@pytest.mark.parametrize("slots", [[], [0, 0], [-1], [3], [False]])
def test_invalid_outcome_slots(slots):
    with pytest.raises(ValueError, match="slots"):
        transition_peer_sql(
            "SELECT 1", horizon_ns=1, channels=2, cutoff_ns=3, slots=slots
        )
