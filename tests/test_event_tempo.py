import math
import duckdb
import numpy as np
import pytest
from graphreduce.event_tempo import event_tempo_sql


def test_uneven_multiplicity_cutoffs_and_long_gaps():
    rows = """SELECT i AS e_rid, make_timestamp_ns(t) AS e_clock,
        make_timestamp_ns(c) AS q_cut FROM (VALUES (0,0,20),(0,10,20),
        (0,10,20),(0,20,20),(0,30,20),(1,0,20000000),(2,1,1)) a(i,t,c)"""
    with duckdb.connect() as con:
        data = con.execute(
            event_tempo_sql(rows, horizon_ns=10, octaves=(0, 1)) + " ORDER BY rid"
        ).df()
    assert data.rid.tolist() == [0, 1]
    assert np.isfinite(data.to_numpy()).all()
    assert data.effective_instants_0.to_list() == pytest.approx([1.8, 1])
    assert data.mean_lag_0.to_list() == pytest.approx([1 / 3, 0])
    assert data.mean_multiplicity_0.to_list() == pytest.approx([5 / 3, 1])
    assert data.log_intensity_0[0] == pytest.approx(math.log(0.75 * math.log(2)))
    np.testing.assert_allclose(
        data.log_rate_change_1, data.log_intensity_0 - data.log_intensity_1
    )


@pytest.mark.parametrize(
    "h,lev", [(0, (1,)), (1, (2, 1)), (True, (0,)), (1, ()), (10, (2, 2)), (2, (18,))]
)
def test_invalid_clock_params(h, lev):
    with pytest.raises(ValueError):
        event_tempo_sql("SELECT NULL", horizon_ns=h, octaves=lev)
