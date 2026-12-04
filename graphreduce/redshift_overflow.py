"""Physical projection of wide Redshift checkpoints (opt-in on RedshiftNode)."""

import json
from contextlib import closing

from sqlglot import exp, parse_one

LIMIT = 1600
COLUMN = "feature_overflow"
# DB-API type OIDs returned by Redshift's PostgreSQL protocol.
_TYPES = {
    16: "BOOLEAN",
    20: "BIGINT",
    21: "SMALLINT",
    23: "INTEGER",
    700: "REAL",
    701: "DOUBLE PRECISION",
    25: "VARCHAR(65535)",
    1042: "VARCHAR(65535)",
    1043: "VARCHAR(65535)",
    1082: "DATE",
    1083: "TIME",
    1114: "TIMESTAMP",
    1184: "TIMESTAMPTZ",
    1266: "TIMETZ",
    4000: "SUPER",
}
_DATETIMES = {"DATE", "TIME", "TIMETZ", "TIMESTAMP", "TIMESTAMPTZ"}


def describe(node, query):
    with closing(node.get_client().cursor()) as cursor:
        cursor.execute(f"SELECT * FROM ({query}) AS gr_schema LIMIT 0")
        return list(cursor.description)


def field_type(field):
    oid = field[1]
    if oid == 1700 and field[4] and field[5] is not None:
        return f"DECIMAL({int(field[4])},{int(field[5])})"
    if oid not in _TYPES:
        raise ValueError(f"Unsupported Redshift overflow type {oid} for {field[0]!r}")
    return _TYPES[oid]


def attribute(table, name, dtype):
    path = exp.column(name, table=COLUMN, db=table, quoted=True)
    return path if dtype == "SUPER" else exp.cast(path, dtype, dialect="redshift")


def object_sql(fields):
    values = []
    for name, value, dtype in fields:
        if dtype in _DATETIMES:
            value = f"CAST({value} AS VARCHAR(64))"
        values.append((name, value))

    if len(values) <= 32:
        args = [
            f"{exp.Literal.string(name).sql('redshift')}, {v}" for name, v in values
        ]
        return "OBJECT(" + ", ".join(args) + ")"

    # Avoid variadic function argument and VARCHAR size limits. Only the
    # constant keys are encoded in Python. Redshift serializes each typed value
    # once, including escaped text, nested objects and JSON nulls.
    parts = []
    for i, (name, value) in enumerate(values):
        prefix = ("{" if i == 0 else ",") + json.dumps(name, ensure_ascii=False) + ":"
        key = prefix.encode("utf-8").hex()
        parts.append(
            f"FROM_HEX('{key}') || COALESCE(JSON_SERIALIZE_TO_VARBYTE("
            f"CAST({value} AS SUPER)), FROM_HEX('6e756c6c'))"
        )
    parts.append("FROM_HEX('7d')")
    while len(parts) > 1:
        parts = [
            f"({parts[i]} || {parts[i + 1]})" if i + 1 < len(parts) else parts[i]
            for i in range(0, len(parts), 2)
        ]
    return f"JSON_PARSE({parts[0]})"


def _table_key(table):
    return tuple(part.name.lower() for part in table.parts)


def _select_sql(select, fields):
    return select.select(*fields, append=False).sql(dialect="redshift")


def prepare(node, sql, inherited=None):
    """Return the CTAS query and packed name -> type map; publish only after CTAS."""
    query = parse_one(sql, read="redshift")
    if not isinstance(query, exp.Select):
        return sql, {}
    # Sources in the outer SELECT. Derived sources (e.g. windowed reductions)
    # need a schema probe only if a wildcard references them.
    from_clause = query.args.get("from") or query.args.get("from_")
    sources = [from_clause.this] if from_clause else []
    sources.extend(join.this for join in query.args.get("joins", []))
    refs = dict(node._overflow_refs) if inherited is None else dict(inherited)
    # GraphReduce builds derived tables for ordered/windowed reductions.
    # A wildcard plus a row-number column can itself cross the limit.
    changed_source = False
    ctes = query.args.get("with") or query.args.get("with_")
    if ctes:
        for cte in ctes.expressions:
            before = cte.this.sql("redshift")
            inner, inner_fields = prepare(node, before, refs)
            if inner != before:
                cte.set("this", parse_one(inner, read="redshift"))
                changed_source = True
            refs[(cte.alias_or_name.lower(),)] = inner_fields
    source_map = {s.alias_or_name.lower(): s for s in sources}
    packed = {}
    for alias, source in source_map.items():
        if isinstance(source, exp.Table):
            fields = refs.get(_table_key(source), {})
        elif isinstance(source, exp.Subquery):
            before = source.this.sql("redshift")
            inner, fields = prepare(node, before, refs)
            if inner != before:
                source.set("this", parse_one(inner, read="redshift"))
                changed_source = True
        else:
            fields = {}
        if fields:
            packed[alias] = fields
    if changed_source:
        sql = query.sql("redshift")

    fields = []
    has_star = any(expr.is_star for expr in query.expressions)
    if not has_star and not packed and len(query.expressions) <= LIMIT:
        return sql, {}
    if len(query.expressions) == 1 and has_star and len(sources) == 1:
        # SELECT * preserves the physical layout and may filter on packed keys.
        carry = next(iter(packed.values()), {})
        if not carry:
            return sql, {}
    else:
        carry = None

    for expr in query.expressions:
        if not expr.is_star or carry is not None:
            fields.append(expr)
            continue
        selected = (
            [source_map[expr.table.lower()]]
            if isinstance(expr, exp.Column)
            else sources
        )
        for source in selected:
            alias = source.alias_or_name
            probe = exp.select("*").from_(source)
            if ctes:
                probe.set(ctes.arg_key, ctes.copy())
            schema = describe(node, probe.sql("redshift"))
            for field in schema:
                name = field[0]
                if name == COLUMN and alias.lower() in packed:
                    for key, dtype in packed[alias.lower()].items():
                        fields.append(
                            exp.alias_(attribute(alias, key, dtype), key, quoted=True)
                        )
                else:
                    fields.append(exp.column(name, table=alias, quoted=True))

    query.set("expressions", fields)
    if packed:
        # Bind column references before rendering WHERE, GROUP BY, aggregates
        # and join predicates. Never bind a column in a nested SELECT's scope.
        for col in list(query.find_all(exp.Column)):
            if col.find_ancestor(exp.Select) is not query or col.db or col.is_star:
                continue
            candidates = [
                a
                for a, cols in packed.items()
                if col.name in cols and (not col.table or col.table.lower() == a)
            ]
            if not candidates:
                continue
            if len(candidates) > 1:
                raise ValueError(f"Ambiguous packed Redshift feature {col.name!r}")
            alias = candidates[0]
            replacement = attribute(alias, col.name, packed[alias][col.name])
            if col.parent is query and col.arg_key == "expressions":
                replacement = exp.alias_(replacement, col.name, quoted=True)
            col.replace(replacement)
    if carry is not None:
        return query.sql("redshift"), carry
    fields = query.expressions
    if len(fields) <= LIMIT:
        return query.sql("redshift") if packed else sql, {}

    if query.args.get("distinct") or any(
        item.is_int
        for clause in ("group", "order")
        if query.args.get(clause)
        for term in query.args[clause].expressions
        for item in (term.this if isinstance(term, exp.Ordered) else term,)
    ):
        raise ValueError(
            "Wide Redshift checkpoints require named grouping and ordering and no SELECT DISTINCT"
        )
    names = [f.output_name for f in fields]
    if not all(names) or len(set(n.lower() for n in names)) != len(names):
        raise ValueError(
            "Wide Redshift projections require unique, named output features"
        )
    if COLUMN in (n.lower() for n in names):
        raise ValueError(
            f"Wide Redshift projections reserve the column name {COLUMN!r}"
        )
    required = {
        n
        for n in names
        if n.lower() in node._overflow_keys or n.lower().endswith("_label")
    }
    if len(required) >= LIMIT:
        raise ValueError(
            "Too many required Redshift columns to reserve feature_overflow"
        )
    free_slots = LIMIT - 1 - len(required)
    ordinary, overflow = [], []
    for name, expr in zip(names, fields):
        if name in required:
            ordinary.append(expr)
        elif free_slots:
            ordinary.append(expr)
            free_slots -= 1
        else:
            overflow.append(expr)

    # Describe bounded batches even if the original SELECT itself is too
    # wide to compile. Resolve datetime and numeric types before packing.
    values = []
    for start in range(0, len(overflow), 200):
        batch = overflow[start : start + 200]
        schema = describe(node, _select_sql(query, batch))
        for expr, field in zip(batch, schema):
            value = expr.unalias().sql("redshift")
            values.append((field[0], value, field_type(field)))
    obj = parse_one(object_sql(values), read="redshift")
    out = _select_sql(query, ordinary + [exp.alias_(obj, COLUMN)])
    return out, {name: dtype for name, _, dtype in values}


def ref_key(name):
    return _table_key(exp.to_table(name, dialect="redshift"))


def join_projection(parent, relation, parent_columns, relation_columns):
    """Merge logical feature names before SQL's ordinary duplicate removal."""
    seen = set()
    projection = []
    for node, alias, columns in (
        (parent, "parent", parent_columns),
        (relation, "relation", relation_columns),
    ):
        key = ref_key(node.get_current_ref())
        packed = getattr(node, "_overflow_refs", {}).get(key, {})
        if packed:
            parent._overflow_refs[key] = packed
        for column in columns:
            names = packed if packed and column == COLUMN else (column,)
            for name in names:
                if name.lower() not in seen:
                    projection.append(
                        exp.column(name, table=alias, quoted=True).sql("redshift")
                    )
                    seen.add(name.lower())
    return ", ".join(projection)


def unpack_frame(frame, fields):
    """Expose sampled features to GraphReduce's subsequent feature inference."""
    if not fields or COLUMN not in frame:
        return frame
    import pandas as pd

    def values(obj):
        if isinstance(obj, (str, bytes)):
            return json.loads(obj)
        return obj if isinstance(obj, dict) else {}

    overflow = pd.DataFrame(
        [values(obj) for obj in frame[COLUMN]], columns=list(fields), index=frame.index
    )
    return pd.concat([frame.drop(columns=[COLUMN]), overflow], axis=1)
