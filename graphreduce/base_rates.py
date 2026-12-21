"""Bounded exposure-normalized statistics for the base family.

Fit on eligible training payloads only. Schema keys and availability must be
declared by the caller. A scale is a candidate for validation, not a unit inferred
from a column name. SQL expressions accept trusted, already rendered operands.
"""

from dataclasses import dataclass
import re

import numpy as np
import pandas as pd


MAX_RATE_COLUMNS = 16
MAX_RATE_PAIRS = 4
MAX_FIT_ROWS = 20_000
_RESERVED = re.compile(
    r"(?:^|_)(?:id|uuid|guid|key|identifier|label|target|index|zip|code)(?:_|$)|__(?:rate|cdf|gr)_",
    re.I,
)
_MAX_FLOAT = "1.7976931348623157e308"


@dataclass(frozen=True)
class RateScale:
    """A frozen denominator and training-only fallback for the optional log target."""

    column: str
    fallback: float

    def __post_init__(self):
        if not self.column or not (np.isfinite(self.fallback) and self.fallback > 0):
            raise ValueError("A column and a finite positive fallback are required")

    def _log_scale(self, values, exposure):
        x = np.asarray(exposure, dtype=float)
        if values.ndim != 1 or x.shape != values.shape or not np.isfinite(values).all():
            raise ValueError(
                "Expected aligned vectors and finite targets or predictions"
            )
        return np.log(np.where(np.isfinite(x) & (x > 0), x, self.fallback))

    def transform(self, target, exposure):
        y = np.asarray(target, dtype=float)
        if (y < 0).any():
            raise ValueError("Relative log targets require nonnegative outcomes")
        return np.log1p(y) - self._log_scale(y, exposure)

    def inverse(self, predictions, exposure):
        z = np.asarray(predictions, dtype=float)
        with np.errstate(over="raise"):
            return np.maximum(0.0, np.expm1(z + self._log_scale(z, exposure)))


def _numeric_payload(frame, exclude):
    if not frame.columns.is_unique:
        raise ValueError("Duplicate payload columns")
    excluded = {exclude} if isinstance(exclude, str) else set(exclude)
    names = sorted(
        c
        for c in frame
        if isinstance(c, str)
        and c not in excluded
        and not _RESERVED.search(c)
        and pd.api.types.is_numeric_dtype(frame[c])
        and not pd.api.types.is_bool_dtype(frame[c])
        and not pd.api.types.is_complex_dtype(frame[c])
    )
    sample = frame[names[:MAX_RATE_COLUMNS]]
    if len(sample) > MAX_FIT_ROWS:
        hashes = pd.util.hash_pandas_object(sample, index=False).to_numpy()
        sample = sample.iloc[np.argsort(hashes, kind="stable")[:MAX_FIT_ROWS]]
    payload = {}
    for name in sample:
        x = sample[name].to_numpy(dtype=float, na_value=np.nan)
        vals = x[np.isfinite(x)]
        if not len(vals) or vals.min() == vals.max():
            continue
        # Also decline undeclared dense integer row ordinals, even when shuffled.
        if (
            len(vals) >= 8
            and np.equal(vals, np.floor(vals)).all()
            and np.unique(vals).size == len(vals)
            and vals.max() - vals.min() == len(vals) - 1
        ):
            continue
        payload[name] = x
    return payload


def _scales(payload):
    ranked = []
    for name, x in payload.items():
        valid = np.isfinite(x) & (x > 0)
        values = x[valid]
        if valid.mean() < 0.5 or np.unique(values).size < 3:
            continue
        low, high = np.quantile(np.log(values), [0.1, 0.9])
        if high <= low:
            continue
        rank = valid.mean() * (high - low)
        ranked.append((-rank, name, RateScale(name, float(np.median(values)))))
    return [item[2] for item in sorted(ranked)]


def discover_rate_scales(frame, *, exclude=(), limit=1):
    """Rank eligible numeric payloads by positive coverage and robust log spread.

    Pass only as-of training columns and exclude all keys, times, targets and
    unavailable fields. No outcome values or validation rows are required.
    """
    if limit < 0:
        raise ValueError("Negative rate scale budget")
    return _scales(_numeric_payload(frame, exclude))[: min(limit, MAX_RATE_PAIRS)]


def base_rate_pairs(frame, *, limit=MAX_RATE_PAIRS):
    """At most one scale per measure, with bounded pairwise-complete support."""
    if limit < 0:
        raise ValueError("Negative rate pair budget")
    if not limit:
        return []
    payload = _numeric_payload(frame, ())
    scales = _scales(payload)
    pairs = []
    used = set()
    for scale in scales:
        den = scale.column
        x = payload[den]
        for name, y in payload.items():
            if name == den or name in used or (den, name) in pairs:
                continue
            mask = np.isfinite(x) & (x > 0) & np.isfinite(y) & (y >= 0)
            if mask.sum() < 3 or np.unique(y[mask]).size < 2:
                continue
            pairs.append((name, den))
            used.add(name)
            if len(pairs) >= min(limit, MAX_RATE_PAIRS):
                return pairs[:limit]
    return pairs


def _finite(expr):
    return f"({expr} BETWEEN -{_MAX_FLOAT} AND {_MAX_FLOAT})"


def _operands(value, exposure):
    # Use floating-point division even when both source columns are integers.
    y = f"(1.0 * {value})"
    x = f"(1.0 * {exposure})"
    ratio = f"({y} / NULLIF({x}, 0))"
    valid = (
        f"({_finite(y)} AND {y} >= 0 AND {_finite(x)} AND {x} > 0 AND {_finite(ratio)})"
    )
    return y, x, ratio, valid


def base_rate_expressions(value, exposure, *, duckdb=False):
    """Aggregate one complete-case population. Missing support yields NULL rates."""
    y, x, ratio, valid = _operands(value, exposure)
    sy = f"SUM(CASE WHEN {valid} THEN {y} END)"
    sx = f"SUM(CASE WHEN {valid} THEN {x} END)"
    result = [
        ("pooled_avg", f"{sy} / NULLIF({sx}, 0)"),
        ("mean_avg", f"AVG(CASE WHEN {valid} THEN {ratio} END)"),
        ("support_count", f"COUNT(CASE WHEN {valid} THEN 1 END)"),
        (
            "positive_share",
            f"AVG(CASE WHEN {valid} THEN CASE WHEN {y}>0 THEN 1.0 ELSE 0.0 END END)",
        ),
    ]
    if duckdb:
        result.extend(
            [
                ("median_avg", f"MEDIAN(CASE WHEN {valid} THEN {ratio} END)"),
                ("log_avg", f"AVG(CASE WHEN {valid} THEN LN(1.0+{y})-LN({x}) END)"),
            ]
        )
    return result


def peer_rate_sql(
    observations,
    links,
    *,
    as_of_links=False,
    include_support=False,
    pooled_only=False,
    at_cutoff=None,
):
    """Compile a DuckDB reduction of mature peer outcomes into one row per rid.

    Observations have unique rid, entity, cutoff, exposure, outcome, ready.
    Query targets and their ready times may be NULL. Links have rid, obj and
    known_at < the original observation's cutoff. Set as_of_links only when
    the upstream traversal already enforced that boundary for every link.
    Both arguments are local relation names. No raw key is used as a measure.
    Optional peer_support counts contributing peer memberships after excluding
    self. It is a distinct entity count only when each request has one link.
    The pooled-only projection skips sorted lists and non-additive statistics.
    An integer at_cutoff restricts output dates, never prior observations.
    This permits bounded processing of large histories without re-dating links.
    """

    def quote(name):
        return '"' + name.replace('"', '""') + '"'

    if at_cutoff is not None and type(at_cutoff) is not int:
        raise TypeError("Expected an integer cutoff")
    scope = "" if at_cutoff is None else f" WHERE cutoff={at_cutoff}"
    output = "" if at_cutoff is None else f" WHERE r.cutoff={at_cutoff}"
    condition = "" if as_of_links else "AND l.known_at < r.cutoff"
    support_column = ", sum(support)::BIGINT AS peer_support" if include_support else ""
    _, _, _, valid = _operands("outcome", "exposure")

    # The two middle order statistics after deleting one entity are available
    # by shifting each index by one iff the removed value is at/below it.
    def middle(index):
        return f"rates[{index} + IF(own_rate <= rates[{index}], 1, 0)]"

    totals = extra = neighbor = request = ""
    if not pooled_only:
        totals = """, sum(rate) AS sr,sum(relative_log) AS sl,count_if(outcome>0) AS nz,
               list(rate ORDER BY rate) AS rates"""
        extra = """, t.rates, a.rate AS own_rate,
               t.sr - coalesce(a.rate,0) AS sr, t.sl - coalesce(a.relative_log,0) AS sl,
               t.nz - coalesce((a.outcome>0)::INT,0) AS nz"""
        neighbor = f""", nz/support AS positive,sl/support AS log_rate,
               sr/support AS mean_rate,
               0.5*{middle("((support+1)//2)")} + 0.5*{middle("((support+2)//2)")} AS typical"""
        request = """avg(positive) AS nonzero, avg(log_rate) AS log_mean,
               max(log_rate) AS log_max, avg(typical) AS typical, avg(mean_rate) AS avg_rate,
               max(pooled) AS highest, """
    detail = (
        ""
        if pooled_only
        else """,
               sum(pooled*support)/sum(support) AS weighted,
               avg(pooled*exposure) AS expected, avg(typical*exposure) AS mid,
               avg(exp(log_rate)*exposure-1) AS adjusted"""
    )

    return f"""
    WITH rate_rows AS (
        SELECT rid, entity, cutoff, exposure::DOUBLE AS exposure,
               outcome::DOUBLE AS outcome, ready FROM {quote(observations)}
    ), membership AS (
        SELECT DISTINCT r.rid, l.obj FROM rate_rows r JOIN {quote(links)} l USING (rid)
        WHERE l.obj IS NOT NULL AND r.entity IS NOT NULL {condition}
    ), dates AS (
        SELECT DISTINCT cutoff FROM rate_rows{scope}
    ), mature AS (
        SELECT d.cutoff, r.rid, entity, exposure, outcome
        FROM dates d JOIN rate_rows r ON r.ready <= d.cutoff AND r.ready > r.cutoff
        WHERE outcome IS NOT NULL
        QUALIFY row_number() OVER (
            PARTITION BY d.cutoff,entity ORDER BY r.ready DESC,r.cutoff DESC,r.rid DESC
        )=1
    ), active AS MATERIALIZED (
        SELECT cutoff,entity,obj,outcome,exposure,outcome/exposure AS rate,
               ln(1.0+outcome)-ln(exposure) AS relative_log
        FROM mature JOIN membership USING(rid) WHERE {valid}
    ), totals AS (
        SELECT cutoff,obj,count(*) AS n,sum(outcome) AS sy,sum(exposure) AS sx{totals}
        FROM active GROUP BY cutoff,obj
    ), adjusted AS (
        SELECT r.rid,r.exposure,
               t.n - (a.rate IS NOT NULL)::INT AS support,
               t.sy - coalesce(a.outcome,0) AS sy, t.sx - coalesce(a.exposure,0) AS sx{extra}
        FROM rate_rows r JOIN membership m USING(rid)
        JOIN totals t ON t.cutoff=r.cutoff AND t.obj=m.obj
        LEFT JOIN active a ON a.cutoff=r.cutoff AND a.obj=m.obj AND a.entity=r.entity
        WHERE isfinite(r.exposure) AND r.exposure>0
    ), per_neighbor AS (
        SELECT rid,exposure,support,sy/sx AS pooled{neighbor}
        FROM adjusted WHERE support>0 AND sx>0
    ), per_request AS (
        SELECT rid,{request}avg(pooled) AS pooled{detail}{support_column}
        FROM per_neighbor GROUP BY rid
    )
    SELECT r.rid, p.* EXCLUDE (rid) FROM rate_rows r LEFT JOIN per_request p USING (rid){output}
    """
