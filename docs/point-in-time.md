# Point-in-time relational features

Install the DuckDB and Arrow dependencies with `python -m pip install ".[point-in-time]"`.
A request identifies an entity at a particular forecast time. Different requests
for the same entity can see different observations. GraphReduce computes the
features. The caller chooses training examples, validation periods and learners.

## Compile a frozen projection

`fit_request_reduction` compiles the existing conditional, state, sequence and
temporal SQL families against a historical sample. Each aligned row carries an
integer request ID, event timestamp, forecast cutoff and zero or more measures.
Use only data already available at the fitting cutoff to choose the projection.

```python
import duckdb
import pandas as pd
from graphreduce.request_reduction import fit_request_reduction

past = pd.DataFrame({
    "e_rid": range(20),
    "e_clock": pd.date_range("2025-01-01", periods=20),
    "q_cut": pd.Timestamp("2025-01-28"),
    "e_v0": [float(i) for i in range(20)],
})
with duckdb.connect() as db:
    plan = fit_request_reduction(db, past, periods=[3, 14], history_days=30)
    later = past.assign(e_rid=42, q_cut=pd.Timestamp("2025-02-01"))
    db.register("available_events", later)
    result = db.sql(plan.sql("SELECT * FROM available_events")).df()
    assert list(result.columns) == ["rid", *plan.columns]
```

The SQL argument must come from trusted code. The caller enforces link,
ancestor and publication times before passing rows to this function. The
reduction applies its own event clock and history window. Reuse the plan
when transforming later requests. Left join on the original request list
to preserve requests with no visible observations.

## Graph and feature APIs

- `request_graph.Relation` describes a table, its key, parents and clock.
  A `RequestGraph` adapter binds a DuckDB connection, relation map, raw
  views and aligned request IDs. It computes ancestor availability, direct
  and two-hop reductions, and batches large requests. Cycles across tables
  are unsupported. A keyed self-link is supported.
- `profile_payload` and `limit_payload` bound wide payloads using visible
  values. An unresolved tie at the boundary drops the tied fields.
  If the ranked fields omit an entire varying role, GraphReduce shares
  available slots across keys, booleans, integers, continuous values and
  text. Selected foreign keys keep their slots. A newly admitted text field
  trades positive length count and rate for distinct count and rate in the
  direct reduction. The same field limits apply across training and refit.
  `request_propagation` carries values over bounded paths and supports
  as-of memberships. `request_events`, `request_features`,
  `request_payloads` and `request_families` bind reusable event projections.
- `request_time`, `recurrence`, `event_tempo`, `activity_runs` and
  `interaction_history` describe timing and activity. `source_annotation`
  supplies text projections. `request_relationships` discovers and freezes
  ordered contexts using `relationship_state`.
- `base_rates` and `base_reliability` estimate exposure and support.
  `request_rates` aligns peer rates with the original request IDs. The
  graph caller supplies released labels and their availability times.
  Sampling output requests must preserve this complete history.

## Optional path profiling and neighbor activity

The default propagation plan retains the existing depth and width limits.
With `Propagation(profile_routes=True)`, the graph adapter supplies
`route_sample(limit)`, returning up to 512 distinct training requests with
`rid`, `entity` and a nanosecond `cut`. Use only mature origins on the inner
snapshot. Shorter paths retain priority. When paths at the limiting depth
compete for slots, the planner measures request and date coverage, bounded
neighbor diversity and link volume. A minimum hash per request discounts
overlapping neighborhoods. If an indistinguishable group straddles the
remaining limit, the plan leaves those slots empty. A renamed table can
still change the order of the selected paths or their numeric IDs.

With `neighbor_change=True`, a dated event linking a source entity to a
neighbor can reuse the existing membership and history counts. For each
distinct neighbor, remove all events belonging to the focal entity. Count
the remaining events in the two adjacent forecast-length windows ending
at the cutoff. Include a neighbor only when at least one external event
predates the recent window. Aggregate the mean and population standard
deviation of `log(1 + recent) - log(1 + previous)` and report the number
of supported neighbors. Zero support leaves both statistics missing.

After feature selection, `plan.restrict(used, feature_plan)` projects the
original plan onto the needed paths. Pass the restricted adaptive feature
plan when using additional projections. An empty projection returns `None`.
Refits keep the original route IDs and skip unused label and event paths.

See `tests/test_request_reduction.py`, `tests/test_request_payload_budget.py`
and `tests/test_request_time.py` for cutoff, schema and field-budget checks.
