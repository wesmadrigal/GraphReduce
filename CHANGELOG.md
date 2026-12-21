# Changelog

Notable changes to GraphReduce are documented here. The package build appends
this file to the README shown on PyPI, and the same notes should be copied into
the corresponding GitHub Release.

## [1.10.25] - Unreleased

- Add point-in-time request reductions, propagation, event timing, rates and
  relationship summaries for masked graph queries. Install the
  `point-in-time` extra for the DuckDB implementation.
- Rank fields with a bounded training profile. If the field limit would
  exclude a whole informative role, share the available slots across roles
  while retaining selected keys. Newly selected text fields use distinct
  counts and rates in place of positive length counts and rates.
- Return an exact zero standard deviation for constant payload groups.
  Parallel reductions preserve null groups and small nonzero differences.

## [1.10.21] - 2026-12-14

### Fixed

- Preserve `_label` columns as they roll up through multiple graph levels,
  independently of historical feature lookbacks. Counts and sums add, boolean
  labels use OR, and minimum, maximum, and mean keep their configured operations.
- Cover depth-two notification interaction labels in pandas and DuckDB, including
  frozen SQL plan replay and scoring without labels.

## [1.10.20] - 2026-12-04

- Redshift checkpoints can now store features beyond the 1,600-column limit in
  a single `SUPER` column named `feature_overflow`. Enable this with
  `RedshiftNode(..., support_overflow=True)`. Keys stay in ordinary columns,
  and subsequent joins and sampling can access packed features.

## [1.10.19] - 2026-11-05

### Added

- Added `GraphReduce.run()` and `run_until(node, operation)` for inclusive
  execution stops at node operations. `ExecutionResult` exposes the dataframe
  or SQL reference, including reduced output before it joins into its parent.
- Added `GraphReduce.load_data()` and optional `sample_size` configuration for
  relational sampling: limit root rows and recursively retain all matching
  descendants using scalar or composite relationship keys. Shared descendants
  retain rows matching any sampled parent path without multiplying source rows.
- Relational sampling supports SQL, pandas, and Dask on acyclic graphs whose
  ordinary nodes are reachable from the root. SQL applies filters in the query;
  pandas filters after loading. Independent executions require fresh graphs.
- Documented [partial execution and relational sampling](docs/tutorial_execution_sampling.md).
- Added an opt-in Olist pytest benchmark comparing full-data `run_until` with
  `sample_size=100`, reporting repeated execution timings and validating that
  sampled aggregates match the corresponding full-data results.

## [1.10.18] - 2026-10-27

### Added

- Bounded base CDF sketches with training-fitted cutpoints and frozen replay.
- Relational distribution sketches, learned-message pooling, and neighbor-context
  helpers used by downstream relational representation search.
- Explicit strict/inclusive event cutoffs and finer-grained source visibility.

### Changed

- SQL feature inference supports bounded state/context and configurable
  categorical/text handling without forcing every representation into one graph.
- DuckDB joins inspect schema metadata after semantic types have been initialized,
  avoiding repeated sample materialization. Cold inference and custom node sample
  overrides retain their original behavior.

### Fixed

- Scope wide eager DuckDB reductions with many distinct aggregates to one SQL
  worker, then restore the caller's thread setting on success or failure. This
  avoids multiplying aggregation state without changing expressions or rows.
- Keep cold semantic inference, user sampling overrides and ordinary queries
  on their existing paths; schema inspection does not replace value discovery.

This release is prepared in the review branch. The downstream KurveRSC campaign
completed all 21 tasks without failures. The qualified release checks pass
157 tests (2 skipped); full classification/regression smokes through the current
RelArena adapter preserve the frozen payload's keyed predictions exactly. Release metadata is separate from
PyPI publication.

## [1.10.14] - 2026-09-01

### Changed

- Removed the unused `abstract.jwrotator` runtime dependency. GraphReduce has
  no imports from that package; removing it also keeps downstream optional
  integrations free of an unnecessary GPL dependency.

## [1.10.13] - 2026-09-01

### Fixed

- Normalize Boolean temporal values to numeric `0.0`/`1.0` expressions before
  generating windowed averages, variances, sums, and trends. This prevents
  DuckDB from receiving invalid operations such as `AVG(BOOLEAN)` while
  retaining Boolean activity signal.

## [1.10.12] - 2026-08-31

### Added

- Added the optional graph- and node-level
  `feature_propagation_max_functions_per_column` budget. It prevents an
  already-derived feature from branching into every compatible aggregate at
  each additional graph hop.
- Propagation budgets prioritize the aggregation that preserves the feature's
  semantics: max-to-max, min-to-min, sum-to-sum, count-to-sum, and
  average/share-to-average.

## [1.10.11] - 2026-08-31

### Added

- Added the optional graph- and node-level
  `feature_family_max_features_per_column` budget for SQL automatic features.
  It independently caps each selected source column's derived expansion while
  leaving source-column selection under `feature_family_max_columns`.
- Conditional-family source budgets now count distinct source columns rather
  than individual category predicates. Bounded conditional and temporal
  expansions are ordered to retain category and lookback breadth under a cap.

## [1.10.10] - 2026-08-31

### Added

- Added bounded lifetime relationship diversity and repeat-ratio features to
  the SQL `base` family, excluding primary keys and effectively unique sample
  identifiers that merely restate row counts.
- Added observed-history age, lifetime event intensity, and boolean positive
  shares to the SQL `base` family.
- Added windowed relationship diversity, repeat ratios, per-day activity,
  observation counts, variance, and recent-versus-prior trends to the SQL
  `temporal` family.
- Added SQLite and DuckDB coverage for fixed and per-entity dynamic cutoffs,
  including historical outcomes whose availability timestamp is used as the
  leakage-safe node date key.

## [1.10.9] - 2026-08-31

### Fixed

- Prevented SQL automatic feature inference from emitting numeric value
  aggregates for columns whose inference samples contain no observed values.
  This avoids persisting invalid operations such as `AVG(VARCHAR)` when an
  all-null SQL string sample is represented by pandas with a numeric
  placeholder dtype.

## [1.10.3] - 2026-08-27

### Added

- Added optional graph-wide SQL auto-feature configuration for feature
  families, family budgets, time-series periods, categorical cardinality and
  top-value limits, text features, and inferred annotation limits.

### Changed

- Graph-level feature settings now propagate to every node during graph
  hydration when explicitly supplied, while omitted settings preserve each
  node's existing configuration.

## [1.10.2] - 2026-08-17

### Added

- Added an automatic point-in-time age feature for graph parent nodes that
  define a date key.

### Changed

- Extended node time-series periods with the graph compute horizon, expressed
  in whole days, whenever that horizon exceeds one year.

## [1.10.1] - 2026-08-15

### Added

- Added training-sample schema profiling with typed, model-agnostic feature
  manifests for structural, numerical, boolean, categorical, timestamp, and
  text columns.
- Added explicit cutoff-safety declarations for unavailable or future-derived
  source columns.
- Added `GraphReduceNode.infer_feature_manifest()` to profile a node and
  optionally apply its safe source-column plan.

### Changed

- Exposed feature manifests and schema profiling through the top-level
  `graphreduce` package API.
- Documented how typed manifests compose with the existing automatic
  categorical indicators and category-gated numeric reductions.

## [1.10.0] - 2026-08-13

### Added

- Added ordered composite primary keys and relationship keys while preserving
  the existing scalar-key API.
- Added native multi-column joins and reductions for pandas, Dask, Spark,
  Daft, and SQL compute layers.
- Added composite-key support for automatic features, labels, time-series
  grouping, frozen execution plans, and dynamic date-node propagation.
- Added early validation for invalid key definitions, mismatched relationship
  key arity, and missing join columns.

### Changed

- Added `colabbrs()` and `key_sql()` helpers for custom node implementations
  that operate on scalar or composite keys.
- Composite primary-key episode features retain row-count metrics but skip
  dialect-dependent distinct-primary-key metrics with an explicit warning.

### Fixed

- Fixed reverse-edge joins so their parent and relation key mappings are
  correctly inverted.
- Prevented automatic feature generation from aggregating composite reduction
  key components as value columns.

## [1.9.17] - 2026-07-28

### Added

- Added opt-in SQL auto-feature families for conditional, temporal, episode,
  semantic, sequence, and peer-context features.
- Added automatic categorical, text, and gated-numeric SQL annotations with
  configurable cardinality and feature limits.
- Added a `relbench` optional dependency group for RelBench, CatBoost,
  PyArrow, and scikit-learn integrations.
- Added RelBench task selection and parallel training-frame generation
  utilities to the end-to-end examples.

### Changed

- Isolated temporary SQL tables with a per-execution namespace so concurrent
  GraphReduce runs do not collide.
- Improved generated SQL feature schemas across cut dates and bounded wide
  training frames to keep feature generation predictable.

### Fixed

- Fixed SQL inference sampling for wide or sparsely populated relations.
- Fixed date-node key propagation through undated intermediate SQL nodes.
- Fixed SQL auto-feature type handling for string-backed numeric semantic
  types, identifier-like columns, and collection-valued columns.
- Propagated Athena, Redshift, and DuckDB query failures instead of allowing
  invalid feature plans to continue.
- Handled constant regression targets in the RelBench training workflow.

For older versions, see the
[PyPI release history](https://pypi.org/project/graphreduce/#history).
