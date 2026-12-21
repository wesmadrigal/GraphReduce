"""Generic, optional relational feature blocks for the bounded graph.

No task registry, dataset choices, feature-name allowlist or label-based tuning.
The only input is a materialized SharedGraph whose connection is still open.
"""

from dataclasses import dataclass
import numpy as np
import pandas as pd
import pyarrow as pa

DAY = 86400000000000


def quote(name):
    return '"' + name.replace('"', '""') + '"'


@dataclass(frozen=True)
class Limits:
    numeric: int = 12
    categorical: int = 5
    categories: int = 5
    profile_rows: int = 10000
    max_cardinality: int = 32
    max_profile_columns: int = 128


def direct_paths(g):
    found = [
        (table, fk)
        for table in g.db.values()
        for fk, other in table.parents.items()
        if other == g.root.name
    ]
    return sorted(found, key=lambda pair: (pair[0].name, pair[1]))


def profile(g, r, limits):
    """Freeze quantiles and vocabularies from data before the first training request.

    Use type, coverage and empirical variation. Source file order never
    determines inclusion. Names break exact ties deterministically.
    """
    if g.phase != "inner":
        raise ValueError("Profiles must be learned on the inner snapshot")
    excluded = {r.pk, r.clock, *r.parents, "index", "__index_level_0__"}
    fields = sorted(
        (
            f
            for f in r.schema
            if f.name not in excluded
            and (
                pa.types.is_integer(f.type)
                or pa.types.is_floating(f.type)
                or pa.types.is_boolean(f.type)
                or pa.types.is_string(f.type)
                or pa.types.is_large_string(f.type)
            )
        ),
        key=lambda f: f.name,
    )
    if not fields or len(fields) > limits.max_profile_columns:
        return {
            "numeric": [],
            "categories": [],
            "profile_rows": 0,
            "skipped": len(fields),
        }
    names = ", ".join(quote(f.name) for f in fields)
    onset = int(g.sql("select min(cut) from requests_input").fetchone()[0])
    if r.pk:
        order = f"hash({quote(r.pk)}),{quote(r.pk)}"
    else:
        key = ", ".join(quote(n) for n in sorted(r.parents))
        order = f"hash({key},__kr_ready),hash({names})"
    sample = g.sql(f"""SELECT {names} FROM {r.node} WHERE __kr_ready < {onset}
        ORDER BY {order} LIMIT {limits.profile_rows}""").fetchdf()
    numeric = []
    cats = []
    for f in fields:
        values = sample[f.name].dropna()
        num = (
            pa.types.is_integer(f.type)
            or pa.types.is_floating(f.type)
            or pa.types.is_boolean(f.type)
        )
        if num:
            vals = values.to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            q = (
                []
                if len(np.unique(vals)) < 3
                else sorted(set(float(x) for x in np.quantile(vals, [0.25, 0.5, 0.75])))
            )
            numeric.append(
                (-int(len(vals) > 0 and np.ptp(vals) > 0), -len(vals), f.name, q)
            )
        if not len(values):
            continue
        counts = values.astype(str).value_counts()
        if (
            len(counts) < 2
            or len(counts) > limits.max_cardinality
            or max(map(len, counts.index)) > 64
        ):
            continue
        freq = counts.to_numpy(dtype=float) / len(values)
        # Prefer balanced, well-supported conditionals, never a specific field.
        quality = float(np.sum(-freq * np.log(freq)) / np.log(len(counts))) * len(
            values
        )
        choices = sorted(counts.index, key=lambda x: (-int(counts[x]), x))[
            : limits.categories
        ]
        if num:
            choices = [
                float(value)
                if value not in ("True", "False")
                else float(value == "True")
                for value in choices
            ]
        cats.append((-quality, f.name, choices, num))
    return dict(
        profile_rows=len(sample),
        onset=onset,
        numeric=[(c, q) for _, _, c, q in sorted(numeric)[: limits.numeric]],
        categories=[
            (name, v, num) for _, name, v, num in sorted(cats)[: limits.categorical]
        ],
    )


def make_plan(g, limits=Limits()):
    tables = {}
    for r, fk in direct_paths(g):
        if not r.clock:
            continue
        g.build(r)
        if r.name not in tables:
            tables[r.name] = profile(g, r, limits)
    return dict(tables=tables, limits=vars(limits))


def features(g, plan, *, columns=None):
    """Summarize ordered dates, distributions, category identity and event support."""
    output = []
    for idx, (r, fk) in enumerate(direct_paths(g)):
        prefix = f"event{idx}_"
        if not r.clock or (
            columns is not None and not any(c.startswith(prefix) for c in columns)
        ):
            continue
        g.build(r)
        p = plan["tables"][r.name]
        values = ["q.rid", f"(q.cut-epoch_ns(a.{quote(r.clock)}))/{DAY} AS age"]
        agg = []
        if r.pk:
            values.append(f"a.{quote(r.pk)} AS event_id")
            agg.extend(
                [
                    "count(distinct event_id) AS distinct_events",
                    f"count(distinct event_id) FILTER(WHERE age<={g.days}) AS recent_events",
                ]
            )
        params = []
        for j, (name, thresholds) in enumerate(p["numeric"]):
            k = f"x{j}"
            values.append(f"cast(a.{quote(name)} as double) AS {k}")
            # Use event time for order and ancestor readiness only for eligibility.
            # Aggregate ties so there is no dependence on row delivery order.
            agg.extend(
                [
                    f"avg({k}) FILTER (WHERE recency=1) AS {k}_last",
                    f"avg({k}) FILTER (WHERE recency=2) AS {k}_previous",
                    f"avg({k}) FILTER (WHERE recency=1) - avg({k}) FILTER (WHERE recency=2) AS {k}_change",
                    f"avg({k}) FILTER (WHERE recency<=5) AS {k}_trailing",
                    f"stddev_pop({k}) FILTER (WHERE recency<=5) AS {k}_dispersion",
                ]
            )
            for n, threshold in enumerate(thresholds):
                agg.append(f"avg(({k}<=?)::int) AS {k}_cdf{n}")
                params.append(float(threshold))
        for j, (name, vocab, num) in enumerate(p["categories"]):
            key = f"c{j}"
            values.append(
                f"cast(a.{quote(name)} as {'double' if num else 'varchar'}) AS {key}"
            )
            for i, v in enumerate(vocab):
                k = f"{key}_{i}"
                agg.extend(
                    [
                        f"avg(({key}=?)::int) AS {k}_share",
                        f"min(age) FILTER(WHERE {key}=?) AS {k}_age",
                        f"count(*) FILTER(WHERE {key}=? AND age<={g.days}) AS {k}_recent",
                        f"avg(({key}=?)::int) FILTER (WHERE recency=1) AS {k}_latest",
                    ]
                )
                params.extend([v] * 4)
        if not agg:
            continue
        query = f"""WITH valid AS (
                 SELECT {", ".join(values)} FROM {r.node} a JOIN q ON a.{quote(fk)}=q.entity
                 AND a.__kr_ready<q.cut
              ), ranked AS (SELECT *,dense_rank() OVER (PARTITION BY rid ORDER BY age) AS recency FROM valid)
              SELECT rid,{", ".join(agg)} FROM ranked GROUP BY rid"""
        parts = []
        for start in range(0, g.n, g.request_batch_size):
            stop = start + g.request_batch_size
            limited = query.replace(
                "JOIN q ON",
                f"JOIN (SELECT * FROM q WHERE rid>={start} AND rid<{stop}) q ON",
            )
            parts.append(g.con.execute(limited, params).fetchdf())
        frame = pd.concat(parts).set_index("rid").reindex(range(g.n))
        if columns is not None:
            frame = frame[[c for c in frame if prefix + c in columns]]
        output.append(frame.add_prefix(prefix))
    return combine(g, output)


def combine(g, frames):
    if not frames:
        return pd.DataFrame(index=range(g.n))
    result = (
        pd.concat(frames, axis=1).astype("float32").replace([np.inf, -np.inf], np.nan)
    )
    assert len(result) == g.n and not result.columns.has_duplicates
    return result
