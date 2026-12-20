"""Empirical residual waiting times depend on the open interval's current age."""

import duckdb
import pandas as pd
import pytest
from graphreduce.recurrence import residual_wait_sql


def test_wait_conditional_distribution_deduplicates_clocks_and_excludes_future():
    h = pd.Timedelta("2 days").value
    # Distinct completed intervals of 1, 2, 4, 6 days. A 2-day wait
    # admits 2,4,6 and the next [0,2) only contains the residual zero.
    days = [0, 1, 3, 3, 7, 13, 15, 17]
    obs = pd.DataFrame(
        {
            "e_rid": [1] * 8 + [2] * 6 + [3],
            "e_clock": pd.Timestamp("2024-01-01")
            + pd.to_timedelta(days + days[:6] + [0], unit="D"),
            "q_cut": pd.Timestamp("2024-01-01")
            + pd.to_timedelta([15] * 8 + [20] * 6 + [1], unit="D"),
        }
    )
    with duckdb.connect() as db:

        def run(frame, horizon):
            db.register("events", frame)
            q = residual_wait_sql("select * from events", horizon_ns=horizon)
            return db.sql(q).df().set_index("rid").sort_index()

        a = run(obs, h)
        b = run(obs[obs.e_clock < obs.q_cut].sample(frac=1, random_state=0), h)
        pd.testing.assert_frame_equal(a, b)
        assert a.loc[1, "risk_count"] == 3
        assert a.loc[1, "age_survival"] == 0.75
        assert a.loc[1, "next_probability"] == pytest.approx(1 / 3)
        assert a.loc[1, "next_double_probability"] == pytest.approx(2 / 3)
        assert a.loc[1, "residual_median"] == 1.0
        assert a.loc[1, "age_to_median"] == pytest.approx(2 / 3)
        assert a.loc[1, "last_to_median"] == 2
        assert a.loc[2, "risk_count"] == 0 and pd.isna(a.loc[2, "next_probability"])
        assert a.loc[2, "beyond_longest"] == 0.5
        assert a.loc[3, "risk_count"] == 0 and a.loc[3].drop("risk_count").isna().all()
        shifted = obs.copy()
        shifted.e_clock += pd.Timedelta("9 hours")
        shifted.q_cut += pd.Timedelta("9 hours")
        pd.testing.assert_frame_equal(a, run(shifted, h))


@pytest.mark.parametrize("h", [False, 0, -1, 2**63, None, "3", 2.5])
def test_positive_time_only(h):
    with pytest.raises(ValueError):
        residual_wait_sql("select 1", horizon_ns=h)
