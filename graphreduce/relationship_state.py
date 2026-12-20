"""Relational state on shared, ordered events with persistent affiliations.

The caller supplies aligned, released rows with the latest required ancestor
clock. Comparisons are synchronous. Identifiers serve only as grouping keys.
"""

import numpy as np
import pandas as pd


class AmbiguousContext(ValueError):
    """No safe order exists for simultaneous events or a group is too large."""


def stable_grouping(frame, actor, group):
    observed = frame[[actor, group]].dropna()
    if (
        len(observed) < 20
        or not 2 <= observed[group].nunique() <= observed[actor].nunique()
    ):
        return False
    counts = observed.groupby([actor, group], sort=True).size()
    concentration = counts.groupby(level=0).max() / counts.groupby(level=0).sum()
    sharing = observed.groupby(group)[actor].nunique()
    return bool(concentration.mean() >= 0.5 and sharing.ge(2).mean() >= 0.5)


def dense_order_fraction(frame, context, clock, metric):
    grouped = frame.groupby([context, clock])[metric].agg(
        ["min", "max", "nunique", "count"]
    )
    if len(grouped) < 3:
        return 0.0
    return float(
        (
            grouped["min"].eq(1)
            & grouped["max"].eq(grouped["count"])
            & grouped["nunique"].eq(grouped["count"])
        ).mean()
    )


def event_update(ratings, values, *, step=0.2):
    ratings, values = np.asarray(ratings, float), np.asarray(values, float)
    if ratings.shape != values.shape or ratings.ndim != 1 or len(ratings) < 2:
        raise ValueError("Aligned multi-root event required")
    if not np.isfinite(ratings).all() or not np.isfinite(values).all():
        raise ValueError("Finite event state required")
    # Larger ordinary values yield a larger rating. No assumption about the
    # task's preferred direction is made; the downstream learner learns it.
    actual = (values[:, None] > values[None, :]).astype(float) + 0.5 * (
        values[:, None] == values[None, :]
    )
    expected = 1 / (
        1 + np.exp(np.clip(4 * (ratings[None, :] - ratings[:, None]), -30, 30))
    )
    update = step * (actual - expected).sum(axis=1) / (len(values) - 1)
    return ratings + update


def discover_order(frame, *, actor, context, clock, groups, metrics):
    """Rank stable candidate projections from training-visible events only."""
    shared = [key for key in sorted(groups) if stable_grouping(frame, actor, key)]
    if not shared:
        return []
    peers = frame.groupby([context, clock])[actor].transform("nunique")
    candidates = []
    for metric in metrics:
        valid = pd.to_numeric(frame[metric], errors="coerce").notna() & peers.ge(3)
        if valid.sum() < 20:
            continue
        dense = dense_order_fraction(frame.loc[valid], context, clock, metric)
        if dense >= 0.8:
            candidates.append((-dense, -int(valid.sum()), metric, shared[0]))
    return candidates


def _step(store, summary, clock, half_life):
    if len(summary) < 2:
        return
    if len(summary) > 512:
        raise AmbiguousContext("Pairwise event exceeds the participant budget")
    prior = [_value(store, key, clock, half_life)[0] for key in summary.index]
    after = event_update(prior, summary.to_numpy())
    for key, rating in zip(summary.index, after):
        count = store.get(key, (0, 0, None))[1] + 1
        store[key] = float(rating), count, clock


def _value(store, key, clock, half_life):
    value, count, last = store.get(key, (0.0, 0, None))
    if last is None:
        return 0.0, 0, np.nan
    age = float((clock - last) / half_life)
    return value * 2 ** (-age), count, age


class _Membership:
    """Estimate switches per horizon from previously observed transitions.

    Pool each entity toward the population rate with one horizon of exposure.
    Equal-time ties form a set, and partial overlap is a fractional switch.
    """

    def __init__(self, horizon):
        self.horizon = horizon
        self.latest = {}
        self.changes = self.exposure = 0.0

    def update(self, key, members, clock):
        old, previous, changes, exposure = self.latest.get(key, ((), None, 0.0, 0.0))
        if old and members:
            duration = float((clock - previous) / self.horizon)
            switch = 1 - len(set(old).intersection(members)) / len(
                set(old).union(members)
            )
            self.changes += switch
            self.exposure += duration
            changes += switch
            exposure += duration
        self.latest[key] = members, clock, changes, exposure

    def at(self, key, forecast):
        members, last, changes, exposure = self.latest.get(key, ((), None, 0.0, 0.0))
        if not members:
            return (), 0.0
        population = self.changes / self.exposure if self.exposure else 0.0
        rate = (changes + population) / (exposure + 1.0)
        return members, float(np.exp(-rate * ((forecast - last) / self.horizon)))


def ordinal_state(
    events,
    requests,
    *,
    actor,
    context,
    metric,
    available,
    horizon,
    boundary,
    group=None,
    entity="__event_entity",
    cutoff="__event_cutoff",
    forecast=None,
    persistence=True,
):
    """Reduce ordered events strictly before min(request cutoff, boundary).

    With persistence, discount the last known affiliation all the way to the
    forecast clock, including any delay beyond the observation boundary.
    Legacy projections omit the extra persistence columns.
    """
    horizon, boundary = pd.Timedelta(horizon), pd.Timestamp(boundary)
    times = pd.to_datetime(requests[cutoff]).reset_index(drop=True)
    forecasts = (
        pd.to_datetime(requests[forecast]).reset_index(drop=True) if forecast else times
    )
    if (
        pd.isna(horizon)
        or horizon <= pd.Timedelta(0)
        or pd.isna(boundary)
        or boundary.tz is not None
        or requests.empty
        or times.isna().any()
        or forecasts.isna().any()
        or times.dt.tz is not None
        or forecasts.dt.tz is not None
        or (forecasts < times).any()
        or requests[entity].isna().any()
    ):
        raise ValueError("Complete clocks, entity keys and positive horizon required")
    half_life = 8 * horizon
    ceilings = times.clip(upper=boundary)
    events = events.loc[events[available] < ceilings.max()].dropna(
        subset=[actor, context, metric]
    )
    for key in [actor] + ([group] if group else []):
        if events.groupby([available, key])[context].nunique().gt(1).any():
            raise AmbiguousContext("Ambiguous simultaneous comparison contexts")
    state, shared, links = {}, {}, _Membership(horizon)
    stream = iter(events.groupby([available, context], sort=True, observed=True))
    item = next(stream, None)
    rows = [None] * len(requests)
    actors = requests[entity].to_numpy()
    for ceiling, positions in ceilings.groupby(ceilings, sort=True).groups.items():
        while item is not None and item[0][0] < ceiling:
            (clock, _), event = item
            _step(
                state,
                event.groupby(actor, observed=True)[metric].mean(),
                clock,
                half_life,
            )
            if group:
                _step(
                    shared,
                    event.groupby(group, observed=True)[metric].mean(),
                    clock,
                    half_life,
                )
                for key, values in event.groupby(actor, observed=True)[group]:
                    links.update(key, tuple(sorted(values.dropna().unique())), clock)
            item = next(stream, None)
        for i in positions:
            key, when = actors[i], forecasts.iat[i]
            rating, count, age = _value(state, key, ceiling, half_life)
            members, weight = links.at(key, when)
            peers = [_value(shared, v, ceiling, half_life) for v in members]
            strength = float(np.mean([v[0] for v in peers])) if peers else 0.0
            row = dict(
                oes_rating=rating,
                oes_log_events=np.log1p(count),
                oes_age=age,
                oes_team_rating=strength,
                oes_team_log_events=np.log1p(sum(v[1] for v in peers)),
                oes_relative_to_team=rating - strength,
                oes_team_available=float(bool(peers)),
                oes_forecast_distance=float((when - ceiling) / horizon),
                oes_support=float(count > 0),
            )
            if persistence:
                row.update(
                    oes_retention=weight,
                    oes_retained_strength=strength * weight,
                    oes_relative_to_retained=rating - strength * weight,
                )
            rows[i] = row
    return pd.DataFrame(rows, dtype="float32")
