"""Optional bounded additions to the existing point-in-time graph.

No new route walks. Each statistic is a projection of an existing edge,
source history or terminal dimension. The inner plan freezes names and
origins. Only the selected projections are replayed on the outer graph.
"""

from collections import defaultdict
from dataclasses import asdict, dataclass
from itertools import zip_longest

from . import request_propagation as fp
from .request_graph import DAY, col


def library():
    try:
        from graphreduce import request_time
    except ImportError as exc:
        raise ImportError(
            "--adaptive-features requires GraphReduce with graphreduce.request_time"
        ) from exc
    return request_time


@dataclass(frozen=True)
class Limits:
    clocks: int = 64
    reductions: int = 192
    payload: int = 48
    extra_fields: int = 2

    def __post_init__(self):
        if any(type(n) is not int or n < 0 for n in asdict(self).values()):
            raise ValueError("Nonnegative integer feature limits required")


@dataclass(frozen=True)
class Projection:
    family: str
    table: str
    key: str | None
    field: str
    inner: str | None
    outer: str
    route: int | None = None
    edge: int | None = None


def _balanced(items, limit):
    """Share a fixed width across paths before adding more per path."""
    queues = defaultdict(list)
    for item in items:
        queues[(item.edge, item.route, item.table, item.key)].append(item)
    left = limit
    for batch in zip_longest(*queues.values()):
        for spec in batch:
            if not left:
                return
            if spec is not None:
                yield spec
                left -= 1


def _numeric(table, skip, limit):
    return [
        name
        for name, kind in fp.payload(table, len(table.schema))
        if kind == "value" and name not in skip
    ][:limit]


def _projections(g, propagation, limits):
    time = library()
    budget = propagation.budget
    # Direct summaries already include extrema and mean age. Keep the
    # intermediate parent grain only where the existing join flattens it.
    for i, (table, key, via) in enumerate(g.paths()):
        if not table.clock:
            continue
        if via:
            for first, last in time.AGE_PAIRS:
                yield Projection(
                    "clocks", table.name, key, table.clock, first, last, edge=i
                )
        base = {field.name for field in g.direct_payload(table, key)}
        for field in _numeric(table, base, limits.extra_fields):
            for fn in ("avg", "min", "max"):
                yield Projection("payload", table.name, key, field, None, fn, edge=i)

    functions = fp.Budget(all_reductions=True).functions
    for route in propagation.describe()["routes"]:
        i = route["id"]
        aggregate = route["path"][0][4]
        for name, key in [(route["terminal"], None), *route["histories"]]:
            table = g.db[name]
            if (
                table.clock
                and len(route["path"]) + int(key is not None) < budget.max_depth
            ):
                if key is None:
                    pairs = [
                        (None, fn)
                        for fn in (("avg", "min", "max") if aggregate else ("avg",))
                    ]
                elif aggregate:
                    pairs = time.AGE_PAIRS
                else:
                    pairs = [(fn, "avg") for fn in ("avg", "min", "max")]
                for first, last in pairs:
                    yield Projection(
                        "clocks", name, key, table.clock, first, last, route=i
                    )
            fields = fp.payload(table, budget.max_fields)
            if not budget.all_reductions and (aggregate or key is not None):
                for field, kind in fields:
                    if kind == "value":
                        for fn in functions:
                            if fn != "avg":
                                yield Projection(
                                    "reductions",
                                    name,
                                    key,
                                    field,
                                    fn if key else None,
                                    fn,
                                    route=i,
                                )
            for field in _numeric(table, {f for f, _ in fields}, limits.extra_fields):
                yield Projection(
                    "payload", name, key, field, "avg" if key else None, "avg", route=i
                )


class FeaturePlan:
    def __init__(self, specs, schema, limits):
        self.specs = specs
        self.schema = schema
        self.limits = limits
        self.routes = defaultdict(dict)
        self.edges = defaultdict(dict)
        self.history = defaultdict(dict)
        self.time = library()
        for name, s in specs.items():
            if s.route is not None:
                self.routes[s.route][name] = s
                if s.key is not None:
                    group = self.history[s.table, s.key]
                    group.setdefault((s.field, s.inner), f"more{len(group)}")
            elif s.edge is not None:
                self.edges[s.edge][name] = s

    @classmethod
    def fit(cls, g, propagation, limits=Limits()):
        if g.phase != "inner":
            raise ValueError("Plan on the inner graph only")
        propagation._plan(g)
        offers = list(_projections(g, propagation, limits))
        specs = {}
        for family in ("clocks", "payload", "reductions"):
            items = (s for s in offers if s.family == family)
            for i, s in enumerate(_balanced(items, getattr(limits, family))):
                prefix = f"p{s.edge}_" if s.edge is not None else ""
                alias = (
                    f"age_{s.inner}_{s.outer}"
                    if s.edge is not None and family == "clocks"
                    else f"extra_{family}_{i}"
                )
                specs[prefix + alias] = s
        for fn in ("avg", "max"):
            specs["labels_clock_" + fn] = Projection(
                "history", "historical_labels", None, "origin", None, fn
            )
        return cls(specs, fp.schema(g), limits)

    def describe(self):
        return dict(
            limits=asdict(self.limits),
            columns={k: asdict(v) for k, v in self.specs.items()},
        )

    def restrict(self, used):
        frozen = {name: s for name, s in self.specs.items() if name in used}
        return FeaturePlan(frozen, self.schema, self.limits) if frozen else None

    def label_sql(self):
        # Origin and release are different clocks. Availability is still
        # checked in the ordinary label join before these summaries run.
        return "".join(
            f", {s.outer}((q.cut-l.origin)/{DAY}) AS {k}"
            for k, s in self.specs.items()
            if s.family == "history"
        )

    def direct_sql(self, index, source, aggs):
        for name, s in self.edges.get(index, {}).items():
            if s.family != "payload":
                continue
            alias = name.removeprefix(f"p{index}_")
            source.append(f"{fp.value((s.field, 'value'), 'a')} AS {alias}")
            aggs[alias] = f"{s.outer}({alias})"

    def parent_ages(self, g, index, rel, entity, key, table):
        pairs = [
            (s.inner, s.outer)
            for s in self.edges.get(index, {}).values()
            if s.family == "clocks"
        ]
        if not pairs:
            return None
        aligned = f"""SELECT q.rid, a.{col(key)} AS parent_key, q.cut AS cut_ns,
                    a.{col(table.clock)} AS event_clock FROM {rel}
                    JOIN q ON q.entity={entity} AND a.__kr_ready<q.cut"""
        return g.frame(self.time.parent_age_sql(aligned, pairs))

    def source_sql(self, table, key):
        for (field, fn), alias in self.history.get((table.name, key), {}).items():
            if field == table.clock:
                expr = self.time.age_sql("k.cut", "a." + col(field), fn)
            else:
                expr = f"{fn}({fp.value((field, 'value'), 'a')})"
            yield f"{expr} AS {alias}"

    def terminal_needed(self, number):
        return any(s.key is None for s in self.routes.get(number, {}).values())

    def context_sql(self, number, cache):
        for name, s in self.routes.get(number, {}).items():
            if s.key is not None:
                alias = cache[s.table, s.key][0]
                expr = alias + "." + self.history[s.table, s.key][s.field, s.inner]
            elif s.family == "clocks":
                expr = self.time.age_days_sql("m.cut", "d." + col(s.field))
            else:
                expr = fp.value((s.field, "value"), "d")
            yield name, expr, s.outer
