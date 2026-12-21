"""Tests for released activity streams, including simultaneous and repeated rows."""

import duckdb
import pandas as pd
import pytest

from graphreduce.recurrence import channel_wait_sql, residual_wait_sql


def evaluate(rows, horizon=1):
    df = pd.DataFrame(rows, columns=["e_rid", "e_clock", "e_channel", "q_cut"])
    for col in ("e_clock", "q_cut"):
        df[col] = pd.Timestamp("2024-01-01") + pd.to_timedelta(df[col], unit="D")
    with duckdb.connect() as db:
        db.register("events", df)
        h = pd.Timedelta(days=horizon).value
        events = "SELECT * FROM events"
        sql = channel_wait_sql(events, channels=2, horizon_ns=h)
        actual = db.sql(sql).df().set_index("rid").sort_index()
        ref = (
            db.sql(residual_wait_sql(events, horizon_ns=h))
            .df()
            .set_index("rid")
            .sort_index()
        )
        for new, old in [
            ("pool_risk", "risk_count"),
            ("pool_return", "next_probability"),
        ]:
            pd.testing.assert_series_equal(actual[new], ref[old], check_names=False)
        return actual


def test_same_marginals_different_transitions():
    rows = [
        (rid, day, mark, 5)
        for rid, marks in [(1, [0, 1, 1, 0, 0]), (2, [0, 1, 0, 1, 0])]
        for day, mark in enumerate(marks)
    ]
    x = evaluate(rows)
    marginal = x.filter(like="pool_")
    pd.testing.assert_series_equal(marginal.loc[1], marginal.loc[2], check_names=False)
    assert x.loc[1, "step_next_1"] == 0.5
    assert x.loc[2, "step_next_1"] == 1.0
    assert x.loc[1, "step_last_switch"] == 0
    assert x.loc[2, "step_last_switch"] == 1


def test_ties_are_sets_and_cutoff_is_strict():
    rows = [(1, day, mark, 10) for day in (0, 2, 5, 8) for mark in (0, 1)]
    expected = evaluate(rows)
    other = evaluate(list(reversed(rows)) + rows[:3] + [(1, 10, 0, 10), (1, 11, 1, 10)])
    pd.testing.assert_frame_equal(expected, other)
    # Age 2. The two 3-day intervals hit the excluded upper boundary.
    assert expected.loc[1, "step_risk"] == 3
    assert expected.loc[1, "step_return"] == pytest.approx(1 / 3)
    assert (
        expected.loc[1, "step_next_0"]
        == expected.loc[1, "step_next_1"]
        == pytest.approx(1 / 3)
    )
    assert expected.loc[1, "step_switch_fraction"] == 0


def test_no_previous_origin_and_no_surviving_duration():
    x = evaluate([(1, 1, 0, 2), (2, 1, 0, 3), (2, 2, 1, 3), (3, 1, 0, 6), (3, 2, 0, 6)])
    assert x.step_risk.eq(0).all() and x.step_return.isna().all()
    assert pd.isna(x.loc[1, "step_last_switch"])
    assert x.loc[2, "pool_risk"] == 1
    assert x.loc[3, "step_completed"] == 1
    assert x.loc[3, "step_dest_0"] == 1


@pytest.mark.parametrize("bad", [1, 17, -1, 2.5, True])
def test_bounded_schema(bad):
    with pytest.raises(ValueError, match="channels"):
        channel_wait_sql("select 1", horizon_ns=1, channels=bad)


@pytest.mark.parametrize("bad", [-1, 2, None, 0.5])
def test_unknown_channel_raises(bad):
    with pytest.raises(duckdb.Error, match="Invalid event channel"):
        evaluate([(1, 1, 0, 4), (1, 2, bad, 4)])
