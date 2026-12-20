"""Indexed pooling must agree with the fully expanded row implementation."""

import numpy as np
import pandas as pd
import pytest

from graphreduce.learned_messages import pool_indexed_messages, pool_messages


@pytest.mark.parametrize("batch", [1, 2, 5, 32])
def test_indexed_matches_expansion_for_shared_temporal_payloads(batch):
    roots = pd.Index([99, 2, 13, 4, 1, 20], name="request")
    values = pd.DataFrame(
        {"score": [0.2, 4.2, np.nan], "cost": [1, 8, 3]},
        index=["old", "recent", "missing"],
    )
    links = pd.DataFrame(
        {
            "__example_id": [13, 2, 2, 1, 2, 20],
            "__message_id": ["recent", "old", "old", "missing", "recent", "old"],
        }
    )
    expected = pool_messages(links, values.loc[links["__message_id"]], roots)
    result = pool_indexed_messages(links, values, roots, batch_size=batch)
    pd.testing.assert_frame_equal(result, expected)
    assert result.at[99, "available"] == 0
    assert result.at[2, "neighbor_count"] == 3
    assert result.at[20, "score__mean"] == pytest.approx(0.2)
    assert result.at[13, "score__mean"] == pytest.approx(4.2)


def test_indexed_empty_and_invalid_routes():
    roots = pd.Index([3, 8])
    values = pd.DataFrame({"measure": [1.0, 3.0]}, index=[7, 9])
    links = pd.DataFrame({"__example_id": [3], "__message_id": [9]})
    empty = links.iloc[:0]
    pd.testing.assert_frame_equal(
        pool_indexed_messages(empty, values, roots),
        pool_messages(empty, values.iloc[:0], roots),
    )
    for bad in [
        links.assign(__message_id=10),
        links.assign(__example_id=22),
        links.assign(__message_id=pd.NA),
        links.drop(columns="__message_id"),
    ]:
        with pytest.raises(ValueError):
            pool_indexed_messages(bad, values, roots)
    with pytest.raises(ValueError):
        pool_indexed_messages(links, pd.concat([values, values]), roots)
    with pytest.raises(ValueError):
        pool_indexed_messages(links, values, roots.repeat(2))
    with pytest.raises(ValueError):
        pool_indexed_messages(links, values, roots, batch_size=0)
    with pytest.raises(ValueError):
        pool_indexed_messages(links, values.assign(__message_id=2), roots)
