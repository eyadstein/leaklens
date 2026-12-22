# SQL lineage benchmark

Sanitized, deterministic synthetic SQL and an offline dbt fixture for the optional lineage scanner. Times are wall-clock on the machine that generated this file.

## Metrics

| Metric | Value |
|---|---:|
| Cases | 21 |
| Leaky / clean | 6 / 15 |
| Precision | 1.00 |
| Recall | 1.00 |
| F1 | 1.00 |
| False-positive rate | 0.00 |
| True positives | 6 |
| False positives | 0 |
| True negatives | 15 |
| False negatives | 0 |
| Total runtime | 116 ms |
| Median case | 1 ms |
| Slowest case | 52 ms |

## Cases

| Case | Category | Dialect | Leaky | Detected | Findings | ms |
|---|---|---|:---:|:---:|---|---:|
| target expression in projection | target | postgres | yes | yes | sql_target_as_feature | 15.4 |
| target through a CTE | target | postgres | yes | yes | sql_target_as_feature | 3.7 |
| target aggregate alias | target | ansi | yes | yes | sql_target_as_feature | 2.2 |
| bare target projection is clean | clean | ansi | no | no | - | 0.5 |
| target rename is clean | clean | postgres | no | no | - | 0.5 |
| target filter is clean | clean | ansi | no | no | - | 0.6 |
| join with schema is clean | clean | postgres | no | no | - | 0.9 |
| ambiguous join is a diagnostic | diagnostic | postgres | no | no | sql_unresolved_column | 0.8 |
| select star without schema is a diagnostic | diagnostic | ansi | no | no | sql_unresolved_column | 0.5 |
| union is clean | clean | ansi | no | no | - | 0.6 |
| nested derived feature is clean | clean | postgres | no | no | - | 0.9 |
| window reads following rows | temporal | postgres | yes | yes | sql_future_window | 2.1 |
| split predicate missing | split | postgres | yes | yes | sql_split_predicate_missing | 0.5 |
| split predicate present | clean | postgres | no | no | - | 0.5 |
| bigquery dialect parses | dialect | bigquery | no | no | - | 9.9 |
| snowflake dialect parses | dialect | snowflake | no | no | - | 14.7 |
| ansi dialect parses | dialect | ansi | no | no | - | 0.6 |
| malformed SQL fails cleanly | invalid | ansi | no | no | parse_error | 0.2 |
| non-SELECT statement is skipped | diagnostic | postgres | no | no | sql_unresolved_column | 0.6 |
| dbt fixture resolves lineage and reports target feature | dbt | ansi | yes | yes | sql_target_as_feature | 51.8 |
| dbt fixture resolved graph is clean for an unrelated target | dbt | ansi | no | no | - | 8.4 |

## Misclassified cases

- none

## Caveats

These are hand-written synthetic queries with clear labels; they do not estimate real-warehouse precision or recall. Lineage depends on declared dialects and optional schema maps, and unresolved lineage is reported as a low diagnostic instead of a guessed target relationship. The dbt cases resolve the committed three-model, one-source fixture offline; missing models, unsupported macros and cycles are reported unresolved/refused rather than guessed.
