"""Bounded, point-in-time feature reductions on DuckDB request rows.

The caller supplies a relation map, a keyed root, the forecast horizon in
days and unique request IDs with entity keys and cutoffs. Populating the
request relation and choosing training/evaluation rows belong to the caller.
There is no learner or benchmark dependency.
"""

from collections import defaultdict
from dataclasses import dataclass
from itertools import zip_longest
import numpy as np
import pandas as pd
import pyarrow as pa

DAY = 86_400_000_000_000
EARLIEST = -9223372036854775807


def col(name):
    return '"' + name.replace('"', '""') + '"'


def _population_sd(value):
    """Parallel variance merges can perturb constants. Preserve NULL and real spreads."""
    return (
        f"CASE WHEN min({value})=max({value}) THEN 0.0 "
        f"ELSE stddev_pop({value}) END"
    )


@dataclass
class Relation:
    node: str
    name: str
    schema: pa.Schema
    pk: str | None
    parents: dict
    clock: str | None
    field_scores: dict | None = None


def profile_payload(table, sample):
    """Rank over-budget scalar fields on a bounded, already visible training sample.

    Coverage and diversity come first. Use values, never spelling or physical
    position, to break ties. A field with no finite observations has no signal.
    """
    scores = {}
    excluded = {table.pk, table.clock, "index", "__index_level_0__"}
    for field in table.schema:
        name = field.name
        if name in excluded or name not in sample:
            continue
        series = sample[name]
        if not (
            pa.types.is_integer(field.type)
            or pa.types.is_boolean(field.type)
            or pa.types.is_floating(field.type)
            or pa.types.is_decimal(field.type)
            or pa.types.is_string(field.type)
            or pa.types.is_large_string(field.type)
        ):
            continue
        if pa.types.is_floating(field.type):
            series = series.where(np.isfinite(series))
        present = series.count()
        if not present:
            continue
        # A commutative signature of row/value pairs preserves row relationships.
        hashed = pd.util.hash_pandas_object(series.reset_index(drop=True), index=True)
        scores[name] = (
            -int(series.nunique() > 1),
            -int(present),
            -int(series.nunique()),
            str(field.type),
            int(hashed.sum()),
        )
    return scores


def balanced(items, limit, *, group):
    """Share a fixed width across groups, retaining the order within each group."""
    queues = defaultdict(list)
    for item in items:
        queues[group(item)].append(item)
    left = limit
    for batch in zip_longest(*queues.values()):
        for spec in batch:
            if not left:
                return
            if spec is not None:
                yield spec
                left -= 1


def _role(table, name):
    if name in table.parents:
        return "key"
    dtype = table.schema.field(name).type
    if pa.types.is_boolean(dtype):
        return "boolean"
    if pa.types.is_integer(dtype):
        return "integer"
    if pa.types.is_floating(dtype) or pa.types.is_decimal(dtype):
        return "continuous"
    return "text"


def limit_payload(table, candidates, limit, *, cover_roles=True):
    """Bound a field set without choosing a winner by column name.

    The caller can provide a training profile. Exclude an unresolved tie at
    the budget boundary rather than silently favoring the first field.
    """
    if len(candidates) <= limit:
        return candidates
    scores = getattr(table, "field_scores", None)
    if scores is None:
        raise ValueError("Over-budget relation requires a visible field profile")
    roles = {c: _role(table, c) for c in candidates if c in scores}
    fields = sorted(roles, key=lambda c: (scores[c], roles[c]))
    # A tie at the original cutoff cannot create new slots for other roles.
    if 0 < limit < len(fields) and scores[fields[limit - 1]] == scores[fields[limit]]:
        limit = sum(scores[c] < scores[fields[limit]] for c in fields[:limit])
    varying = [c for c in fields if scores[c][0] < 0]
    chosen = set(fields[:limit])
    if cover_roles and set(map(roles.get, varying)) - set(map(roles.get, chosen)):
        # Preserve cheap key summaries. Replacing one with a scalar could
        # increase output width even if the number of source fields stays fixed.
        keys = {c for c in chosen if roles[c] == "key"}
        pool = [c for c in varying if c not in keys]
        chosen = keys.union(balanced(pool, limit - len(keys), group=roles.get))
    # Exclude partial ties without relying on column order or spelling.
    omitted = {(scores[c], roles[c]) for c in fields if c not in chosen}
    return [c for c in fields if c in chosen and (scores[c], roles[c]) not in omitted]


class RequestGraph:
    """DuckDB operations shared by adapters that supply aligned request rows."""

    feature_plan = None
    # Relationship reductions are independent for each request. Limit the
    # working set of exact distinct and window operations, retaining all rows.
    request_batch_size = 40_000

    def sql(self, query):
        return self.con.execute(query)

    def build(self, r, stack=()):
        # Propagate the latest required ancestor clock. Null references are legal.
        # This also removes dangling keys, even through multiple levels.
        if r.name in self.dense:
            return
        if r.name in stack:
            raise ValueError("Cyclic schemas are not supported in this prototype")
        clocks = [f"epoch_ns(x.{col(r.clock)})" if r.clock else str(EARLIEST)]
        conditions = [f"x.{col(r.clock)} IS NOT NULL"] if r.clock else []
        joins = []
        self_parent = None
        for i, (fk, parent) in enumerate(r.parents.items()):
            if parent == r.name:
                if self_parent is not None or not r.pk:
                    raise ValueError("Expected one keyed self relationship")
                self_parent = fk
                continue
            p = self.db[parent]
            if not p.pk:
                raise ValueError("Parent key missing")
            self.build(p, (*stack, r.name))
            key = f"x.{col(fk)}"
            if self.dense[p.name] is not None:
                lo, hi = self.dense[p.name]
                conditions.append(f"({key} IS NULL OR {key} BETWEEN {lo} AND {hi})")
            else:
                joins.append(f"LEFT JOIN {p.node}_keys p{i} ON {key}=p{i}.k")
                conditions.append(f"({key} IS NULL OR p{i}.k IS NOT NULL)")
                clocks.append(f"coalesce(p{i}.ready, {EARLIEST})")
        time_expr = (
            "greatest(" + ", ".join(clocks) + ")" if len(clocks) > 1 else clocks[0]
        )
        where = " AND ".join(conditions) or "TRUE"
        stmt = f"SELECT x.*, {time_expr} AS __kr_ready FROM {r.node}_raw x {' '.join(joins)} WHERE {where}"
        if self_parent:
            # Every ancestor in the self relationship must exist at the cutoff.
            pk = col(r.pk)
            fk = col(self_parent)
            self.sql(f"CREATE VIEW {r.node}_unlinked AS {stmt}")
            self.sql(f"""CREATE TEMP TABLE {r.node}_linked AS
                WITH RECURSIVE parents(k,ready) AS (
                    SELECT {pk},__kr_ready FROM {r.node}_unlinked WHERE {fk} IS NULL
                    UNION ALL SELECT c.{pk}, greatest(c.__kr_ready,p.ready)
                    FROM {r.node}_unlinked c JOIN parents p ON c.{fk}=p.k
                ) SELECT * FROM parents""")
            self.sql(f"""CREATE VIEW {r.node} AS SELECT c.* EXCLUDE (__kr_ready), p.ready AS __kr_ready
                    FROM {r.node}_unlinked c JOIN {r.node}_linked p ON c.{pk}=p.k""")
        else:
            self.sql(f"CREATE VIEW {r.node} AS {stmt}")
        self.dense[r.name] = None
        if r.pk:
            primary = col(r.pk)
            self.sql(
                f"CREATE TEMP TABLE {r.node}_keys AS SELECT {primary} AS k, __kr_ready AS ready FROM {r.node}"
            )
            n, distinct, lo, hi, latest = self.sql(
                f"SELECT count(*), count(distinct k), min(k), max(k), max(ready) FROM {r.node}_keys"
            ).fetchone()
            if n != distinct:
                raise ValueError("Non-unique primary key")
            if n and hi - lo + 1 == n and latest == EARLIEST:
                self.dense[r.name] = lo, hi

    def compact(self, frame):
        if self.n <= 180000:
            return frame
        # One column-major on-disk block per relationship, no global
        # concatenation of all numeric arrays and no estimator subsampling.
        self.backed += 1
        columns = [c for c in frame if c not in self.categorical]
        if not columns:
            return frame
        matrix = np.memmap(
            f"{self.backing.name}/part-{self.backed}",
            mode="w+",
            dtype="float32",
            shape=(len(frame), len(columns)),
            order="F",
        )
        for i, k in enumerate(columns):
            matrix[:, i] = frame[k].to_numpy(dtype="float32", na_value=np.nan)
            matrix[~np.isfinite(matrix[:, i]), i] = np.nan
        matrix.flush()
        values = {key: matrix[:, i] for i, key in enumerate(columns)}
        for k in self.categorical:
            if k in frame:
                values[k] = frame[k]
        return pd.DataFrame(values, copy=False)

    def frame(self, query):
        # Only the edge aggregates partitioned by rid can be chunked. Root and
        # historical-label queries retain the full original request table.
        marker = "JOIN q ON q.entity="
        if self.n > 180000 and marker in query:
            # Each request belongs to one entity-sorted chunk. Process the
            # narrow materialized payload and restore input ordering by rid.
            values = None
            seen = np.zeros(self.n, dtype=bool)
            for start in range(0, self.n, self.request_batch_size):
                stop = start + self.request_batch_size
                limited = f"JOIN (SELECT * FROM ordered_q WHERE seq>={start} AND seq<{stop}) q ON q.entity="
                part = (
                    self.sql(query.replace(marker, limited)).fetchdf().set_index("rid")
                )
                ids = part.index.to_numpy()
                if not part.index.is_unique or seen[ids].any():
                    raise ValueError("Duplicate features")
                seen[ids] = True
                if values is None:
                    values = {k: np.full(self.n, np.nan, dtype="float64") for k in part}
                for k in part:
                    values[k][ids] = part[k].to_numpy(dtype="float64", na_value=np.nan)
            return pd.DataFrame(values, copy=False)
        if marker in query and self.n > self.request_batch_size:
            chunks = []
            for start in range(0, self.n, self.request_batch_size):
                stop = start + self.request_batch_size
                limited = f"JOIN (SELECT * FROM q WHERE rid>={start} AND rid<{stop}) q ON q.entity="
                chunks.append(self.sql(query.replace(marker, limited)).fetchdf())
            frame = pd.concat(chunks, ignore_index=True).set_index("rid")
        else:
            frame = self.sql(query).fetchdf().set_index("rid")
        if not frame.index.is_unique:
            raise ValueError("Duplicate features")
        return frame.reindex(range(self.n))

    def roots(self):
        r = self.root
        values = []
        for field in r.schema:
            name = field.name
            if name in (r.pk, "index", "__index_level_0__"):
                continue
            value = "a." + col(name)
            if name == r.clock:
                values.append(f"(q.cut-epoch_ns({value}))/{DAY} AS tenure")
            elif (
                name in r.parents
                or pa.types.is_integer(field.type)
                or pa.types.is_floating(field.type)
            ):
                values.append(f"cast({value} as double) AS root_{len(values)}")
            elif pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
                values.append(f"length({value}) AS root_len_{len(values)}")
                values.append(
                    f"length(trim({value}))-length(replace(trim({value}),' ','')) AS root_words_{len(values)}"
                )
                key = f"root_cat_{len(values)}"
                self.categorical.append(key)
                values.append(
                    f"coalesce(CASE WHEN length({value})<=24 THEN {value} END, '_') AS {key}"
                )
        values.append("count(*) OVER (PARTITION BY q.rid) AS __check")
        result = self.frame(
            f"SELECT q.rid, {', '.join(values)} FROM q LEFT JOIN {r.node} a "
            f"ON a.{col(r.pk)}=q.entity AND a.__kr_ready < q.cut"
        )
        if not result.pop("__check").eq(1).all():
            raise ValueError("Invalid root coverage")
        return result

    def paths(self):
        for node in self.db.values():
            for fk, parent in node.parents.items():
                if parent != self.root.name:
                    continue
                yield node, fk, None
                if not node.pk or not node.clock:
                    continue
                for child in self.db.values():
                    if not child.clock:
                        continue
                    for cfk, cp in child.parents.items():
                        if cp == node.name:
                            yield child, cfk, (node, fk)

    @staticmethod
    def direct_payload(child, fk, *, cover_roles=True):
        names = [
            f.name
            for f in child.schema
            if f.name not in (child.pk, fk, child.clock, "index", "__index_level_0__")
        ]
        selected = limit_payload(child, names, 8, cover_roles=cover_roles)
        return [child.schema.field(name) for name in selected]

    def reduce(self, child, fk, via):
        self.build(child)
        entity = f"a.{col(fk)}"
        rel = child.node + " a"
        if via is not None:
            middle, parent_fk = via
            rel += f" JOIN {middle.node} m ON {entity}=m.{col(middle.pk)}"
            entity = f"m.{col(parent_fk)}"
        source = ["q.rid AS rid"]
        aggs = {"n": "count(*)"}
        if child.clock:
            source.append(f"(q.cut-epoch_ns(a.{col(child.clock)}))/{DAY} AS age")
            aggs.update(
                last="min(age)",
                first="max(age)",
                span="max(age)-min(age)",
                age_avg="avg(age)",
                age_sd=_population_sd("age"),
                days="count(distinct floor(age))",
                hours="count(distinct floor(age*24))",
                times="count(distinct age)",
                decay=f"sum(exp(-age/{self.days}))",
                active="count(distinct floor(age*4))",
                night="avg((age-floor(age)<0.25)::int)",
            )
            for j, window in enumerate(
                sorted(
                    {1 / 24, 6 / 24, 0.5, 1, 2, self.days, 2 * self.days, 4 * self.days}
                )
            ):
                aggs[f"w{j}"] = f"count(*) FILTER (WHERE age<={window})"
            aggs["prev"] = (
                f"count(*) FILTER (WHERE age>{self.days} AND age<={2 * self.days})"
            )
            aggs["recent"] = f"count(*) FILTER (WHERE age<={self.days})"
        if child.clock:
            original = {
                f.name for f in self.direct_payload(child, fk, cover_roles=False)
            }
            for n, f in enumerate(self.direct_payload(child, fk)):
                name = f.name
                val, key = "a." + col(name), f"v{n}"
                if name in child.parents:
                    source.append(f"{val} AS {key}")
                    aggs[key + "_uniq"] = f"count(distinct {key})"
                    aggs[key + "_active"] = (
                        f"count(distinct {key}) FILTER (WHERE age<={self.days})"
                    )
                    continue
                text = pa.types.is_string(f.type) or pa.types.is_large_string(f.type)
                if text:
                    source.append(f"length({val}) AS {key}")
                    source.append(f"hash({val}) AS h{n}")
                    aggs[key + "_uniq"] = f"count(distinct h{n})"
                elif (
                    pa.types.is_integer(f.type)
                    or pa.types.is_floating(f.type)
                    or pa.types.is_boolean(f.type)
                ):
                    source.append(f"cast({val} as double) AS {key}")
                else:
                    continue
                for func in ("avg", "max", "min", "stddev_pop", "sum", "count"):
                    aggs[f"{key}_{func}"] = (
                        _population_sd(key) if func == "stddev_pop" else f"{func}({key})"
                    )
                # Newly admitted text uses distinct count and rate in place
                # of positive length count and rate. Keep the numeric width.
                if not text or name in original:
                    aggs[key + "_pos"] = f"count(*) FILTER (WHERE {key}>0)"
                aggs[key + "_age"] = f"min(age) FILTER (WHERE {key}>0)"
                aggs[key + "_latest"] = f"avg({key}) FILTER (WHERE age<=1)"
                aggs[key + "_mean"] = f"avg({key}) FILTER (WHERE age<={self.days})"
                aggs[key + "_sum_recent"] = (
                    f"sum({key}) FILTER (WHERE age<={self.days})"
                )
                aggs[key + "_wmean"] = (
                    f"sum({key}*exp(-age/{self.days}))/nullif(sum(exp(-age/{self.days})) FILTER (WHERE {key} IS NOT NULL),0)"
                )
        if self.feature_plan:
            self.feature_plan.direct_sql(len(self.edges), source, aggs)
        pieces = [f"{v} AS {col(k)}" for k, v in aggs.items()]
        if self.n > 180000 and child.clock:
            # Read and compress text to lengths and hashes once for all cutoffs.
            extra = "".join(", " + s for s in source[2:])
            self.sql(f"""CREATE TEMP TABLE edge AS SELECT {entity} AS __identity,
                     a.__kr_ready, epoch_ns(a.{col(child.clock)}) AS __event {extra}
                     FROM {rel} WHERE {entity} IS NOT NULL ORDER BY __identity""")
            try:
                df = self.frame(f"""SELECT q.rid,{", ".join(pieces)} FROM
                    (SELECT q.rid,(q.cut-a.__event)/{DAY} AS age, a.* FROM edge a
                    JOIN q ON q.entity=a.__identity AND a.__kr_ready<q.cut) q GROUP BY q.rid""")
            finally:
                self.sql("DROP TABLE edge")
        else:
            df = self.frame(f"""SELECT rid, {", ".join(pieces)} FROM (
              SELECT {", ".join(source)} FROM {rel}
              JOIN q ON q.entity={entity} AND a.__kr_ready<q.cut
              ) matched GROUP BY rid""")
        df["n"] = df.n.fillna(0)
        if child.clock:
            ratios = {}
            for k in list(df):
                if k.endswith(("_uniq", "_active", "_pos", "_count")) or k in (
                    "recent",
                    "prev",
                    "days",
                    "hours",
                    "times",
                    "active",
                ):
                    ratios[k + "_rate"] = df[k] / df.n.clip(lower=1)
            for k in ("days", "hours", "times", "active", "span"):
                ratios["per_" + k] = df.n / df[k].clip(lower=1)
            ratios["growth"] = (df["recent"] + 1) / (df.prev + 1)
            ratios["last_vs_gap"] = df["last"] * df.times / (df.span + 0.01)
            df = pd.concat([df, pd.DataFrame(ratios)], axis=1)
        if via and self.feature_plan:
            ages = self.feature_plan.parent_ages(
                self, len(self.edges), rel, entity, fk, child
            )
            if ages is not None:
                df = pd.concat([df, ages], axis=1)
        return df
