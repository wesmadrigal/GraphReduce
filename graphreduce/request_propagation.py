"""Bounded signal propagation for the single-matrix DuckDB runner.

A route first follows referencing rows,
then looks up dimensions. Every dimension is reduced at (forecast time, key)
before propagation back to the request. Distinct source links keep their
multiplicity, and means are reduced at each intermediate parent separately.
"""

from collections import defaultdict
from copy import copy
from dataclasses import asdict, dataclass
from time import perf_counter

import pyarrow as pa

from .request_graph import DAY, _population_sd, col, limit_payload


@dataclass(frozen=True)
class Budget:
    max_depth: int = 4
    max_paths: int = 8
    max_occurrences: int = 2
    max_fields: int = 8
    max_histories: int = 12
    peer_labels: bool = True
    all_reductions: bool = False
    profile_routes: bool = False
    neighbor_change: bool = False

    @property
    def functions(self):
        return ("avg", "sum", "min", "max") if self.all_reductions else ("avg",)


def payload(table, limit):
    """Limit source fields independently of physical column order and key names."""
    excluded = {table.pk, table.clock, *table.parents, "index", "__index_level_0__"}
    candidates = []
    for f in table.schema:
        if f.name in excluded:
            continue
        if pa.types.is_boolean(f.type):
            rank = 0
        elif (
            pa.types.is_integer(f.type)
            or pa.types.is_floating(f.type)
            or pa.types.is_decimal(f.type)
        ):
            rank = 1
        elif pa.types.is_string(f.type) or pa.types.is_large_string(f.type):
            rank = 2
        else:
            continue
        candidates.append((rank, f.name))
    if len(candidates) <= limit:
        return [
            (name, "length" if rank == 2 else "value")
            for rank, name in sorted(candidates)
        ]
    types = {name: rank for rank, name in candidates}
    selected = limit_payload(table, list(types), limit)
    return [(name, "length" if types[name] == 2 else "value") for name in selected]


def value(field, alias):
    name, kind = field
    x = f"{alias}.{col(name)}"
    if kind == "length":
        return f"length({x})"
    return f"CASE WHEN isfinite({x}::DOUBLE) THEN {x}::DOUBLE END"


def schema(g):
    # The original bounded fields are positional. Check their order too.
    return [
        (
            r.name,
            r.pk,
            r.clock,
            list(r.parents.items()),
            [(f.name, str(f.type)) for f in r.schema],
        )
        for r in g.db.values()
    ]


def shared_paths(metadata, root, *, maximum_depth, maximum_table_occurrences):
    """Enumerate aggregation hops followed by lookups, excluding instant reversals."""
    adjacency = {name: [] for name in metadata}
    for child, meta in metadata.items():
        for foreign, parent in meta["foreign"].items():
            if parent not in metadata or not isinstance(metadata[parent]["pkey"], str):
                continue
            key = metadata[parent]["pkey"]
            token = (child, foreign, parent, key)
            adjacency[parent].append((parent, child, key, foreign, True, token))
            adjacency[child].append((child, parent, foreign, key, False, token))
    result = []

    def visit(node, path, counts, lookup):
        if len(path) == maximum_depth:
            return
        for edge in sorted(adjacency[node], key=str):
            if lookup and edge[4]:
                continue
            if path and edge[5] == path[-1][5] and edge[4] != path[-1][4]:
                continue
            target = edge[1]
            if counts.get(target, 0) >= maximum_table_occurrences:
                continue
            new = (*path, edge)
            if not edge[4] and isinstance(metadata[target]["pkey"], str):
                result.append(new)
            visit(
                target,
                new,
                {**counts, target: counts.get(target, 0) + 1},
                lookup or not edge[4],
            )

    visit(root, (), {root: 1}, False)
    return tuple(result)


def _covered_paths(g, paths, budget):
    """Resolve the contested depth on a bounded sample of mature origins.

    A min-hash of neighbors per request discounts paths reaching the same
    objects through different links. All joins use the normal as-of guards.
    Never break a tie at the width boundary with a schema identifier.
    """
    depth = len(paths[budget.max_paths - 1])
    chosen = [path for path in paths if len(path) < depth]
    candidates = [path for path in paths if len(path) == depth]
    if len(chosen) + len(candidates) == budget.max_paths:
        return chosen + candidates

    sample = g.route_sample(512)
    if not len(sample):
        return chosen
    g.build(g.root)
    g.con.register("kr_route_sample", sample)
    profiles = {}
    try:
        for path in candidates:
            query, _ = membership(
                g, {"path": path, "terminal": path[-1][1]}, screen=True
            )
            rows = g.sql(f"""SELECT rid,cut,count(distinct obj),sum(mass),
                             min(hash(obj)) FROM ({query}) GROUP BY rid,cut
                             ORDER BY rid""").fetchall()
            if rows:
                profiles[path] = rows
    finally:
        g.con.unregister("kr_route_sample")
    seen = set()
    while profiles and len(chosen) < budget.max_paths:

        def rank(path):
            data = profiles[path]
            terminal = path[-1][1]
            fresh = sum((terminal, r, h) not in seen for r, _, _, _, h in data)
            coverage = len(data) * len({cut for _, cut, _, _, _ in data})
            diversity = sum(min(n, 16) for _, _, n, _, _ in data)
            work = sum(mass for _, _, _, mass, _ in data)
            # Diminishing return from fan-out, discounted for join volume.
            score = coverage * (fresh + 1) * diversity / (len(data) + work)
            return score, data

        ranks = {p: rank(p) for p in profiles}
        best = max(ranks.values())
        group = [p for p in profiles if ranks[p] == best]
        if len(chosen) + len(group) > budget.max_paths:
            break
        for p in group:
            chosen.append(p)
            seen.update((p[-1][1], r, h) for r, _, _, _, h in profiles.pop(p))
    return chosen


def routes(g, budget):
    metadata = {r.name: dict(pkey=r.pk, foreign=r.parents) for r in g.db.values()}
    eligible = shared_paths(
        metadata,
        g.root.name,
        maximum_depth=budget.max_depth,
        maximum_table_occurrences=budget.max_occurrences,
    )
    paths = sorted(eligible, key=lambda path: (len(path), path))
    count = len(paths)
    if budget.profile_routes and count > budget.max_paths:
        paths = _covered_paths(g, paths, budget)
    result = []
    for i, path in enumerate(paths[: budget.max_paths]):
        terminal = path[-1][1]
        names = [g.root.name, *[e[1] for e in path]]
        histories = []
        if len(path) < budget.max_depth:
            for source in sorted(
                g.db.values(), key=lambda r: (r.clock is None, r.name)
            ):
                if names.count(source.name) >= budget.max_occurrences:
                    continue
                for key, destination in sorted(source.parents.items()):
                    if destination == terminal:
                        histories.append((source.name, key))
        result.append(
            dict(
                id=i,
                path=path,
                terminal=terminal,
                histories=histories[: budget.max_histories],
            )
        )
    return result, count


def label_spans(g):
    """Validity interval of each released observation, before any request projection."""
    origins = "requests_input" if getattr(g, "projected", False) else "q"
    return f"""
                   SELECT l.rid,l.entity,l.y,l.ready,
                       lead(l.ready) OVER (PARTITION BY l.entity ORDER BY l.ready,q.cut) AS until_time
                   FROM historical_labels l JOIN {origins} q USING(rid)
                 """


def _change_pair(g, route):
    """A shared interaction row must identify *both* endpoints and a date."""
    path = route["path"]
    if len(path) == 2 and path[0][4]:
        pair = path[0][1], path[1][2]
        if pair in route["histories"] and g.db[pair[0]].clock:
            return pair
    return None


def _windows(g, pair, alias, cut):
    event = f"epoch_ns({alias}.{col(g.db[pair[0]].clock)})"
    span = int(g.days * DAY)
    return [
        f"count(*) FILTER (WHERE {event}>={cut}-{span}) AS recent_n",
        f"count(*) FILTER (WHERE {event}>={cut}-{2 * span} AND {event}<{cut}-{span}) AS prior_n",
    ]


def membership(
    g, route, *, historical=False, all_requests=False, screen=False, change=None
):
    """One row per request, intermediate parent and neighbor, with exact weight."""
    path = route["path"]
    joins = []
    scopes = []
    n_owned = sum(int(e[4]) for e in path)
    # Reuse the core graph's propagated ancestor eligibility for both ends of
    # the final FK. The parent key and its clock have already been checked.
    if not path[0][4]:
        root = g.root
        joins.append(
            f"JOIN {root.node} a0 ON a0.{col(root.pk)}=q.entity AND a0.__kr_ready<q.cut"
        )
    for i, (_, name, left, right, aggregate, _) in enumerate(path[:-1], 1):
        table = g.db[name]
        g.build(table)
        key = "q.entity" if i == 1 and aggregate else f"a{i - 1}.{col(left)}"
        joins.append(
            f"JOIN {table.node} a{i} ON a{i}.{col(right)}={key} AND a{i}.__kr_ready<q.cut"
        )
        if i < n_owned:
            scopes.append(f"a{i}.{col(table.pk)} AS scope{i}")
    obj = f"a{len(path) - 1}.{col(path[-1][2])}"
    predicate = f"{obj} IS NOT NULL"
    if route["terminal"] == g.root.name:
        predicate += f" AND {obj}<>q.entity"
    keys = ["q.rid", "q.cut", f"{obj} AS obj", *scopes]
    if change:
        keys.extend(_windows(g, change, "a1", "q.cut"))
    requests = "requests_input q" if all_requests else "q"
    if screen:
        requests = "kr_route_sample q"
    if historical:
        # Historical memberships refer to the original training rid. A paired
        # forecast need not be emitted for the entity providing the label.
        requests = "(SELECT * FROM requests_input SEMI JOIN kr_active USING (rid)) q"
    return (
        f"SELECT {','.join(keys)},count(*) AS mass FROM {requests} {' '.join(joins)} "
        f"WHERE {predicate} GROUP BY ALL"
    ), [f"scope{i}" for i in range(1, n_owned)]


def reduce_sql(source, functions, scopes):
    """Reduce each statistic with its corresponding function at each grain."""
    keys = ["rid", *scopes]
    for level in range(len(scopes) + 1):
        stats = []
        for c, fn in functions.items():
            if level == 0 and fn == "avg":
                expr = (
                    f"sum({c}*mass)/nullif(sum(mass) FILTER (WHERE {c} IS NOT NULL),0)"
                )
            elif level == 0 and fn == "sum":
                expr = f"sum({c}*mass)"
            else:
                expr = f"{fn}({c})"
            stats.append(f"{expr} AS {c}")
        grouping = ",".join(keys)
        source = f"SELECT {grouping},{','.join(stats)} FROM ({source}) AS src GROUP BY {grouping}"
        keys.pop()
    return source


class Propagation:
    """Fit a bounded schema plan once, then replay the same paths at later dates."""

    def __init__(self, **kwargs):
        self.budget = Budget(**kwargs)
        if any(v < 1 for k, v in asdict(self.budget).items() if k.startswith("max_")):
            raise ValueError("Positive propagation budgets required")
        self._schema = None
        self._lineage = {}
        self._paths = []
        self._candidate_count = 0
        self._needed = None

    def change_columns(self, fields):
        return [
            c
            for c in fields
            if self._lineage.get(c, {}).get("reduction", "").startswith("change_")
        ]

    def restrict(self, used, feature_plan=None, *, lineage=None):
        """Keep original route ids and origins. Never re-rank during refit."""
        if self._schema is None:
            raise ValueError("Fit the propagation plan before projecting it")
        used = frozenset(used)
        columns = self._lineage if lineage is None else lineage
        ids = {s["route"] for k, s in columns.items() if k in used}
        if feature_plan:
            ids.update(feature_plan.routes)
        if not ids:
            return None
        result = copy(self)
        result._paths = [r for r in self._paths if r["id"] in ids]
        result._lineage = columns.copy()
        result._needed = used
        return result

    def _needs(self, prefix):
        return self._needed is None or any(c.startswith(prefix) for c in self._needed)

    def describe(self):
        return dict(
            budget=asdict(self.budget),
            candidates=self._candidate_count,
            routes=self._paths,
            columns=self._lineage,
            schema=self._schema,
        )

    def _plan(self, g):
        current = schema(g)
        if self._schema is None:
            if g.phase != "inner":
                raise ValueError("Learn the propagation plan on the inner phase first")
            self._schema = current
            self._paths, self._candidate_count = routes(g, self.budget)
        elif current != self._schema:
            raise ValueError("Snapshot schema changed after propagation planning")

    def _history(self, g, table, key, slot, *, change=False):
        """Group the complete visible history, including entities outside q."""
        g.build(table)
        fields = payload(table, self.budget.max_fields)
        expressions = ["count(*) AS n"]
        if change:
            expressions.extend(_windows(g, (table.name, key), "a", "k.cut"))
        info = [(table.name, key, None, "count")]
        functions = ["avg"]
        for field in fields:
            for fn in self.budget.functions if field[1] == "value" else ("avg",):
                expressions.append(f"{fn}({value(field, 'a')}) AS v{len(info) - 1}")
                info.append((table.name, key, field[0], field[1] + "_" + fn))
                functions.append(fn)
        if g.feature_plan:
            expressions.extend(g.feature_plan.source_sql(table, key))
        alias = f"kr_h{slot}"
        g.sql(f"""CREATE TEMP TABLE {alias} AS
                 SELECT k.cut,k.obj,{",".join(expressions)}
                 FROM kr_keys k JOIN {table.node} a ON k.obj=a.{col(key)}
                  AND a.__kr_ready<k.cut GROUP BY k.cut,k.obj""")
        return alias, info, functions

    def _changes(self, i, pair, alias, support):
        # One row per distinct neighbor on this two-hop path. Subtract *all*
        # focal links. No earlier external history means unknown, not flat.
        names = [f"prop{i}_change_{key}" for key in ("support", "mean", "sd")]
        for name in names:
            self._lineage[name] = dict(
                route=i, origin=pair, reduction=name.split("_", 1)[1]
            )
        return f"""SELECT rid,count(*) AS {support},count(delta) AS {names[0]},
                     avg(delta) AS {names[1]}, {_population_sd("delta")} AS {names[2]}
                   FROM (
                     SELECT m.rid, CASE WHEN h.n-m.mass>h.recent_n-m.recent_n THEN
                       ln(1+h.recent_n-m.recent_n)-ln(1+h.prior_n-m.prior_n)
                     END AS delta
                     FROM kr_m{i} m JOIN {alias} h USING(cut,obj)
                   ) t GROUP BY rid"""

    def _context(self, g, route, scopes, cache, change=None):
        number = route["id"]
        table = g.db[route["terminal"]]
        expressions = []
        desc = []
        reductions = []
        joins = []
        for field in payload(table, self.budget.max_fields):
            choices = (
                self.budget.functions
                if field[1] == "value" and route["path"][0][4]
                else ("avg",)
            )
            for fn in choices:
                expressions.append(value(field, "d"))
                desc.append((table.name, None, field[0], field[1]))
                reductions.append(fn)
        if expressions or (g.feature_plan and g.feature_plan.terminal_needed(number)):
            joins.append(
                f"JOIN {table.node} d ON m.obj=d.{col(table.pk)} AND d.__kr_ready<m.cut"
            )
        for key in route["histories"]:
            alias, info, functions = cache[key]
            joins.append(
                f"LEFT JOIN {alias} ON {alias}.cut=m.cut AND {alias}.obj=m.obj"
            )
            expressions.append(f"coalesce({alias}.n,0)")
            expressions.extend(f"{alias}.v{i}" for i in range(len(info) - 1))
            desc.extend(info)
            reductions.extend(functions)
        names = [f"prop{number}_v{i}" for i in range(len(desc))]
        for name, origin, fn in zip(names, desc, reductions, strict=True):
            self._lineage[name] = dict(
                route=number, origin=origin, reduction=fn + "_by_parent"
            )
        if g.feature_plan:
            for name, expr, fn in g.feature_plan.context_sql(number, cache):
                names.append(name)
                expressions.append(expr)
                reductions.append(fn)
        members = f"kr_m{number}"
        support = f"prop{number}_unique"
        self._lineage[support] = dict(route=number, reduction="distinct_neighbors")
        counts = (
            f"SELECT rid,count(distinct obj) AS {support} FROM {members} GROUP BY rid"
        )
        if change:
            counts = self._changes(number, change, cache[change][0], support)
        if self._needed is not None:
            selected = [
                (n, e, r)
                for n, e, r in zip(names, expressions, reductions, strict=True)
                if n in self._needed
            ]
            names, expressions, reductions = (
                zip(*selected) if selected else ([], [], [])
            )
        if expressions:
            select = [f"{expr} AS {name}" for expr, name in zip(expressions, names)]
            raw = f"SELECT m.*,{','.join(select)} FROM {members} m {' '.join(joins)}"
            pooled = reduce_sql(raw, dict(zip(names, reductions, strict=True)), scopes)
            counts = f"SELECT * FROM ({counts}) c JOIN ({pooled}) p USING(rid)"
        frame = g.frame(counts)
        frame[support] = frame[support].fillna(0)
        if change:
            key = f"prop{number}_change_support"
            frame[key] = frame[key].fillna(0)
        return self._project(frame)

    def _project(self, frame):
        if self._needed is None:
            return frame
        return frame[[c for c in frame if c in self._needed]]

    def _peers(self, g, route):
        # The label's link is frozen at its original forecast time. A label
        # contributes once per neighbor, even if that association was repeated.
        i = route["id"]
        name = f"kr_m{i}"
        historical_members = "members"
        if getattr(g, "projected", False):
            statement, _ = membership(g, route, historical=True)
            # Keep the full history for the requested neighbors. Membership
            # is still evaluated at the peer's original forecast timestamp.
            historical_members = f"(SELECT DISTINCT rid,obj FROM ({statement}) h SEMI JOIN (SELECT DISTINCT obj FROM members) needed USING(obj))"
        query = f"""WITH members AS MATERIALIZED (SELECT DISTINCT rid,obj FROM {name}),
          active AS MATERIALIZED (
            SELECT a.cut,a.entity,a.y,m.obj FROM kr_active a JOIN {historical_members} m USING(rid)
          ), stats AS (
            SELECT cut,obj,count(*) AS n,sum(y) AS sy FROM active GROUP BY cut,obj
          ), adjusted AS (
            SELECT m.rid,coalesce(s.n,0)-(own.y IS NOT NULL)::INT AS n,
                   coalesce(s.sy,0)-coalesce(own.y,0) AS sy
            FROM members m JOIN q USING(rid)
            LEFT JOIN stats s ON s.cut=q.cut AND s.obj=m.obj
            LEFT JOIN active own ON own.cut=q.cut AND own.obj=m.obj AND own.entity=q.entity
          )
          SELECT rid,count(*) FILTER(WHERE n>0) AS supported,
                 sum(n) AS observations,avg(sy/nullif(n,0)) AS peer_mean,
                 sum(sy)/nullif(sum(n),0) AS weighted_mean
          FROM adjusted GROUP BY rid"""
        frame = g.frame(query).add_prefix(f"labels_peer{i}_")
        for k in frame:
            self._lineage[k] = dict(route=i, reduction="mature_labels_excluding_self")
        return self._project(frame)

    def frames(self, g):
        self._plan(g)
        by_terminal = defaultdict(list)
        for route in self._paths:
            by_terminal[route["terminal"]].append(route)
        if not by_terminal:
            return
        peers = self.budget.peer_labels and self._needs("labels_peer")
        if peers:
            # Choose the latest *available* label per entity. A tie on release
            # time uses the newer original request. Do this once for all routes.
            g.sql(f"""CREATE TEMP TABLE kr_active AS
                 WITH spans AS ({label_spans(g)}) SELECT d.cut,s.rid,s.entity,s.y FROM spans s JOIN (SELECT DISTINCT cut FROM q) d
                    ON s.ready<=d.cut AND (s.until_time IS NULL OR d.cut<s.until_time)""")
        try:
            for terminal, group in by_terminal.items():
                start = perf_counter()
                created = []
                try:
                    g.build(g.db[terminal])
                    scopes = {}
                    changes = {}
                    contexts = set()
                    for route in group:
                        i = route["id"]
                        if self._needs(f"prop{i}_") or (
                            g.feature_plan and i in g.feature_plan.routes
                        ):
                            contexts.add(i)
                        if self.budget.neighbor_change and self._needs(
                            f"prop{i}_change_"
                        ):
                            changes[i] = _change_pair(g, route)
                        statement, scopes[i] = membership(
                            g, route, change=changes.get(i)
                        )
                        g.sql(f"CREATE TEMP TABLE kr_m{i} AS {statement}")
                        created.append(f"kr_m{i}")
                    keys = " UNION ALL ".join(
                        f"SELECT cut,obj FROM {m}" for m in created
                    )
                    g.sql(
                        f"CREATE TEMP TABLE kr_keys AS SELECT DISTINCT cut,obj FROM ({keys}) t"
                    )
                    created.append("kr_keys")
                    cache = {}
                    for route in group:
                        if route["id"] not in contexts:
                            continue
                        for pair in route["histories"]:
                            if pair not in cache:
                                cache[pair] = self._history(
                                    g,
                                    g.db[pair[0]],
                                    pair[1],
                                    len(cache),
                                    change=pair in changes.values(),
                                )
                                created.append(cache[pair][0])
                    for route in group:
                        i = route["id"]
                        if i in contexts:
                            yield g.compact(
                                self._context(
                                    g, route, scopes[i], cache, changes.get(i)
                                )
                            )
                        if peers and self._needs(f"labels_peer{i}_"):
                            yield g.compact(self._peers(g, route))
                finally:
                    for name in reversed(created):
                        g.sql(f"DROP TABLE {name}")
                elapsed = perf_counter() - start
                g.timings["propagation/" + terminal] = elapsed
                print(
                    g.phase,
                    "propagation",
                    terminal,
                    len(group),
                    len(cache),
                    round(elapsed, 2),
                    flush=True,
                )
        finally:
            if peers:
                g.sql("DROP TABLE kr_active")
