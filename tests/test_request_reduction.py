"""Run the real SQL families on an explicitly timed, multi-origin profile."""

from dataclasses import asdict
import json

import duckdb
import pandas as pd
import pytest

from graphreduce.request_reduction import RequestReduction, fit_request_reduction


def sample():
    return pd.DataFrame(
        dict(
            e_rid=range(20),
            e_clock=pd.date_range("2024-01-01", periods=20),
            e_v0=[float(i) for i in range(20)],
            q_cut=pd.Timestamp("2024-01-28"),
        )
    )


def test_singleton_requests_freeze_and_replay_without_late_rows():
    with duckdb.connect() as db:
        data = sample()
        plan = fit_request_reduction(db, data, periods=[3, 14], history_days=30)
        assert not any("rid" in k for k in plan.columns)
        plan = RequestReduction(**json.loads(json.dumps(asdict(plan))))
        block = pd.DataFrame(
            dict(
                e_rid=[8] * 6 + [9] * 6,
                q_cut=pd.to_datetime(["2024-04-10"] * 6 + ["2024-04-11"] * 6),
                e_clock=list(
                    pd.to_datetime(
                        [
                            "2024-01-01",
                            "2024-04-01",
                            "2024-04-09",
                            "2024-04-09",
                            "2024-04-10",
                            "2024-04-11",
                        ]
                    )
                )
                * 2,
                e_v0=[800.0, 1.0, 2.0, 4.0, 10.0, 900.0] * 2,
            )
        )

        def replay(frame):
            db.register("aligned", frame)
            return (
                db.sql(plan.sql("SELECT * FROM aligned"))
                .df()
                .set_index("rid")
                .sort_index()
            )

        output = replay(block)
        pd.testing.assert_frame_equal(output, replay(block.iloc[::-1].copy()))
        pd.testing.assert_frame_equal(
            output, replay(block[block.e_clock < block.q_cut])
        )
        assert output.e_v0_state_latest.tolist() == [4.0, 10.0]
        assert output.e_num_events_3d.tolist() == [2, 3]
        assert output.e_v0_sum_14d.tolist() == [7, 17]
        assert output.e_activity_share_3d.tolist() == pytest.approx([2 / 3, 3 / 4])
        assert list(output) == plan.columns


def test_time_only_and_missing_payloads():
    with duckdb.connect() as db:
        data = sample()
        for frame in (data.drop(columns="e_v0"), data.assign(e_v0=float("nan"))):
            plan = fit_request_reduction(db, frame, periods=[7, 30], history_days=30)
            db.register("observations", frame)
            out = db.sql(plan.sql("SELECT * FROM observations")).df()
            assert len(out) == 20 and out.e_num_events_30d.eq(1).all()


@pytest.mark.parametrize(
    "mode", ["no_clock", "future", "mixed", "id", "empty", "window", "unbounded"]
)
def test_profile_rejects_invalid_input(mode):
    frame = sample()
    if mode == "no_clock":
        frame = frame.drop(columns="e_clock")
    if mode == "future":
        frame.loc[0, "e_clock"] = frame.loc[0, "q_cut"]
    if mode == "mixed":
        frame.loc[0, "e_rid"] = 1
        frame.loc[0, "q_cut"] = pd.Timestamp("2024-01-30")
    if mode == "id":
        frame["e_id"] = 5
    if mode == "empty":
        frame = frame.iloc[:0]
    with duckdb.connect() as db, pytest.raises(ValueError):
        fit_request_reduction(
            db,
            frame,
            periods=[7, 14] if mode != "window" else [14, 7],
            history_days=10 if mode == "unbounded" else 30,
        )
