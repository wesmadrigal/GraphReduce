import numpy as np
import pandas as pd
import pytest
from graphreduce.base_reliability import availability_gap, observation_support
from graphreduce.relationship_state import (
    AmbiguousContext,
    discover_order,
    ordinal_state,
)


def test_base_support_distinguishes_absence_and_staleness():
    delay = availability_gap(
        pd.Series(pd.to_datetime(["2021-01-01", "2021-01-04", "2021-01-04"])),
        boundary="2021-01-01",
        horizon="1D",
    )
    values = observation_support(
        count=[3, 3, np.nan],
        recent=[2, 2, np.nan],
        last=[1, 1, np.nan],
        delay=delay,
        horizon=1,
    )
    assert values.available.tolist() == [1, 1, 0]
    assert values.age_at_forecast.iloc[:2].tolist() == [1, 4]
    assert np.isnan(values.age_at_forecast.iloc[2])
    assert (
        values.fresh_support[0] > values.fresh_support[1] > values.fresh_support[2] == 0
    )
    with pytest.raises(ValueError):
        observation_support(count=[1], recent=[2], last=[1], delay=[0], horizon=1)


def events():
    return pd.DataFrame(
        [
            dict(
                person=i,
                event=j,
                released=pd.Timestamp("2021-01-01") + pd.Timedelta(days=j),
                order=i + 1,
                affiliation=(1 if i == 0 and j >= 3 else i // 2),
            )
            for i in range(6)
            for j in range(7)
        ]
    )


def project(frame, requests):
    return ordinal_state(
        frame,
        requests,
        actor="person",
        context="event",
        metric="order",
        group="affiliation",
        available="released",
        boundary="2021-01-06",
        horizon="1D",
        cutoff="asof",
        forecast="date",
        entity="person",
    )


def test_causal_membership_is_order_invariant_and_ages_past_observation():
    data = events()
    req = pd.DataFrame(
        dict(
            person=[1, 1, 0, 999],
            asof=pd.Timestamp("2021-01-06"),
            date=pd.to_datetime(
                ["2021-01-10", "2021-01-06", "2021-01-10", "2021-01-06"]
            ),
        ),
        index=[10, 11, 19, 20],
    )
    a = project(data, req)
    assert a.oes_retention[2] < a.oes_retention[0] < a.oes_retention[1]
    assert a.oes_team_rating[0] == a.oes_team_rating[1] != 0
    assert abs(a.oes_retained_strength[0]) < abs(a.oes_retained_strength[1])
    assert a.oes_retention[3] == a.oes_support[3] == 0
    data.loc[data.event >= 5, ["order", "affiliation"]] = 999
    pd.testing.assert_frame_equal(a, project(data.sample(frac=1, random_state=7), req))
    assert not set(req) & set(a)
    with pytest.raises(ValueError):
        project(data, req.assign(date=pd.Timestamp("2021-01-05")))


def test_simultaneous_contexts_fail_closed_and_discovery_checks_structure():
    data = events()
    kwargs = dict(
        actor="person",
        context="event",
        clock="released",
        groups=["affiliation"],
        metrics=["order"],
    )
    assert discover_order(data, **kwargs) == [(-1.0, -42, "order", "affiliation")]
    assert not discover_order(data.assign(order=4), **kwargs)
    req = pd.DataFrame(
        dict(
            person=[0], asof=pd.Timestamp("2021-01-05"), date=pd.Timestamp("2021-01-06")
        )
    )
    data.loc[data.event.eq(1), "released"] = pd.Timestamp("2021-01-01")
    with pytest.raises(AmbiguousContext):
        project(data, req)
