# SQL lineage analysis

LeakLens can inspect SQL files for features built from the target and for
windows that read rows the model would not have at prediction time. The
analysis is **optional**, **offline** and never executes SQL or connects to a
database. It needs the `sql` extra:

```sh
pip install "leaklens-ml[sql]"
```

Offline dbt project auditing also needs the `yaml` extra for `dbt_project.yml`
and source declarations:

```sh
pip install "leaklens-ml[sql,yaml]"
```

SQLGlot (MIT, evaluated at 30.17.0; the extra requires `>=25`) parses the query
and resolves column lineage through CTEs, derived tables, joins, unions and
aggregate aliases. Every branch of a `UNION`, `UNION ALL`, `INTERSECT` or
`EXCEPT` is analysed, including parenthesised and nested combinations.

Quoted identifiers are read from SQLGlot's parsed leaves rather than by
stripping characters from the SQL text. ANSI/PostgreSQL/Snowflake double
quotes, BigQuery backticks, doubled-quote escapes, table-qualified names and
quoted table names are supported; single quotes remain string literals and are
never treated as identifiers.

## Feasibility gate

The gate was evaluated on the sanitized corpus in
[`SQL_BENCHMARK.md`](SQL_BENCHMARK.md) before implementation:

- every expected parse outcome matched, including malformed SQL and a
  non-SELECT `MERGE` statement;
- target detection was TP=5, FP=0, FN=0 on the labeled cases;
- ambiguous join columns surfaced as unresolved (`?`) rather than invented
  lineage;
- the scanner stayed offline, deterministic and importable with or without
  SQLGlot.

**Gate result: passed with the limits below.** Broad dialect coverage with
uncertain lineage was rejected; the scanner only reports confirmed lineage.

## Supported dialects

| `--sql-dialect` | Notes |
|---|---|
| `ansi` (default) | SQLGlot's default parser; use it when the query is standard. |
| `postgres` | PostgreSQL syntax. |
| `bigquery` | BigQuery syntax, including backticked `project.dataset.table`. |
| `snowflake` | Snowflake syntax, including `QUALIFY`. |

There is **no silent dialect fallback**. Parse with the dialect the query is
written for; an unsupported `--sql-dialect` is rejected at the CLI/config
boundary. A query that fails to parse under the declared dialect produces a
single low `parse_error` finding and no lineage claims.

## Rules

| Kind | Severity | Condition |
|---|---|---|
| `sql_target_as_feature` | high | A non-bare projection whose expression references the target by name **and** whose SQLGlot lineage confirms the target column. |
| `sql_future_window` | medium | A window frame ends with `FOLLOWING`, so it can read later rows. |
| `sql_split_predicate_missing` | low | A configured `split_column` exists on a referenced table (declared schema) and no split predicate filters the query. |
| `sql_unresolved_column` | low, diagnostic | Lineage was ambiguous or unavailable (`SELECT *` without a schema, an unqualified column over several tables, an unsupported statement). |
| `parse_error` | low | The declared dialect cannot parse the input. Reuses the existing scanner kind. |

Deliberately **not** reported:

- a bare target projection such as `SELECT label` or a rename
  `SELECT label AS outcome`;
- a target used only as a filter (`WHERE label = 1`);
- a column whose *name* merely resembles the target - lineage has to confirm
  it;
- anything after unresolved lineage. The scanner emits the low diagnostic and
  stops instead of guessing.

## Usage

An explicit `.sql` file is always analyzed; folders need `--sql` (or
`[sql].enabled`):

```sh
leaklens --scan query.sql --target label --sql-dialect postgres
leaklens --scan warehouse/sql --sql --target label --sql-dialect bigquery
```

A schema map resolves `SELECT *` and ambiguous joins:

```toml
[sql]
enabled = true
dialect = "postgres"
split_column = "split"

[sql.schema.orders]
id = "INT"
customer_id = "INT"
amount = "DOUBLE"
label = "INT"
split = "TEXT"
created_at = "TIMESTAMP"
```

API: `POST /scan` with `"name": "query.sql"` and optional `dialect`, `target`,
`split_column` and `schema_map`. A missing SQLGlot install returns HTTP 422
with the install command; nothing else about `/scan` changes.

## Offline dbt projects

`leaklens dbt PROJECT` imports a local dbt project without installing dbt,
connecting to a database or executing project code. It reads `dbt_project.yml`,
the configured model directories, `.sql` models and YAML `sources:`
declarations; it never runs dbt, Jinja or SQL, never imports a project module
and never writes to the project.

Design note - what is **resolved**, what is **refused**, and why:

| Situation | Result | Why |
|---|---|---|
| `ref('model')` naming one model in this project | Model-to-model edge; `ref(current_project, 'model')` resolves the same way | Literal declarations can be checked against the local model index without running Jinja |
| `ref('other_package', 'model')` | Unresolved (`external_package`), no edge | Installed packages and their model graphs are outside the project directory and are not read |
| Missing model name, duplicate model name, missing or duplicate `source()` | Unresolved (`missing_model`, `ambiguous_model`, `missing_source`, `ambiguous_source`), no edge | Guessing a parent would fabricate lineage |
| Non-literal arguments, filters, keyword arguments or unknown functions | Unresolved; the model's SQL scan is skipped (`sql_analyzed: false`) | Evaluating arbitrary Jinja or user macros is not safe offline |
| `{{ config(...) }}` metadata and `{# ... #}` comments | Stripped with line numbers preserved; `{{ this }}` rewrites to the current model | These do not change which local relation is referenced |
| `{% ... %}` blocks or unclosed delimiters | Unresolved; the model's SQL scan is skipped | Control flow changes the emitted SQL and is not interpreted |
| Model dependency cycle | `dbt_dependency_cycle` diagnostic listing the cycle | Cycles are a graph integrity issue and are not silently broken |

Resolved model SQL is rendered with deterministic placeholder relation names
and passed to the existing single-query scanner, keeping `path:line`
locations and reusing `sql_target_as_feature`, `sql_future_window`,
`sql_split_predicate_missing` and `sql_unresolved_column`. Model findings keep
their existing severities (the target feature remains `high` and scored);
`dbt_unresolved_reference` (low) and `dbt_dependency_cycle` (medium) are
additive diagnostics that never change `leakage.score()` or another command's
exit code. The existing `--scan --sql` behaviour is unchanged and does not
require PyYAML.

```sh
leaklens dbt path/to/dbt_project --target label --sql-dialect postgres --json
```

The command exits `0` after an audit, even when findings are reported, unless
`--fail-on-findings` is passed; then any finding exits `1`. Invalid project
structure, an unsupported dialect or missing optional extras exit `2` with an
install hint. JSON reports keep the common report-1 fields and add a `dbt`
section with project name, dialect, model/source nodes, resolved edges,
unresolved references, cycles and isolated models. Paths are project-relative
POSIX strings; absolute project paths are never emitted.

The committed fixture `examples/dbt_project/` has three models and one declared
source, resolves offline, and is exercised by `tests/test_dbt.py` and the SQL
benchmark. A model missing its parent and an unsupported macro are covered as
negative cases that report unresolved rather than guessing.

## Limitations

- SQLGlot resolves lineage inside one statement. It does not know view
  definitions, UDF bodies, temporary tables or catalog metadata beyond the
  schema map you supply. dbt support is limited to the static local
  `ref()`/`source()` subset above: external packages, dynamic references,
  macros, Jinja control flow, ephemeral/incremental state and warehouse
  catalogs are reported as unresolved, never resolved or guessed.
- `SELECT *` cannot be expanded without a schema; it becomes an unresolved
  diagnostic.
- An unqualified column over multiple source tables is treated as unresolved
  rather than assigned to a guessed table.
- Renames introduced by an upstream CTE are resolved by lineage, but a
  target referenced only through a computed alias that no longer contains the
  target name is not flagged. That is a deliberate false-negative.
- Non-SELECT statements (`MERGE`, `INSERT`, DDL) are parsed and skipped with a
  low diagnostic. Only `SELECT` and set operations are analyzed.
- Repeated statements and repeated set-operation branches are de-duplicated by
  finding fingerprint, so one structural issue is reported once.
- The scanner analyzes at most 20 statements and 200 projections per
  statement; larger queries are reported as unresolved. Nested set operations
  count every SELECT branch toward that projection cap.
- `sql_future_window` looks at the frame direction only. It does not model
  watermarking, event time or the exact availability lag of a warehouse.
- Nested subqueries are analysed at the top-level projection list. A target
  aggregate computed in an inner subquery but not selected outside is not
  reported.

## Privacy and identity

The scanner reads SQL text only. Evidence contains table/column names, rule
names and counts; it never includes string literals, credentials, customer
data or rows. Findings use `path:line` for SARIF/HTML and a structural
`stable_key` (`target:<alias>`, `split:<table>`, `window:<alias>`) for
fingerprints, so moving a query by a line keeps its baseline identity.

## Performance

On the evaluation machine, parsing a 100-projection / 20-join query took about
9 ms and one lineage query about 15 ms. Lineage runs only for projections that
syntactically reference the target and only up to the projection cap, so
ordinary queries stay in the millisecond range.
