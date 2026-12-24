# Missingness audit

Missing values are not automatically a leak, so the audit only reports patterns where *why* a
value is missing can carry information that is unavailable at prediction time.

| Kind | Severity | Signal |
|---|---|---|
| `missingness_target_signal` | medium | missingness is associated with the target (a point-biserial correlation for numeric targets, or a missing-rate difference between target classes with `z >= 3`) |
| `missingness_split_shift` | medium | missingness differs substantially between the training and test splits, including a feature populated in one split and absent from the other |
| `missingness_group_signal` | low | missingness differs across `--group` entities |

Every check needs a minimum number of rows, missing values and present values, plus a minimum
effect size. Insufficient samples, constant columns, entirely missing columns and missing split
metadata are reported as skips rather than findings. Evidence contains only aggregate rates and
counts, never raw rows or group identifiers.

Statistics are deterministic, use pandas/numpy only (no SciPy), and are linear-time per column.
Findings are a reason to investigate, not proof of leakage: severity never exceeds `medium`, the
data and splits are never modified, and the default exit behavior is unchanged (no missingness
finding can trigger the high-severity gate).

## Declaring missing-value sentinels

Pandas does not treat `-`, `?` or custom text such as `N/A` as missing by default, so a column
using those sentinels is audited as text and the missingness detectors see nothing. Declare the
sentinels for CSV/TSV input (including gzip/ZIP leaves):

```sh
leaklens train.csv --target label --na-values=-,?
leaklens train.csv --target label --na-values=- --na-values='?'
```

```toml
na_values = ["-", "?"]
keep_default_na = true
```

- `--na-values` / `na_values` accepts a comma-separated string or an array, trimmed and
  deduplicated, up to 100 entries of at most 100 characters each. Empty entries and control
  characters are rejected.
- By default the declared values are added to pandas' built-in NA tokens (`NA`, `NULL`, `NaN`,
  empty fields and the rest). Pass `--no-default-na` or set `keep_default_na = false` to treat
  only the declared values as missing and keep the built-in tokens as text (an empty field then
  stays an empty string).
- CLI flags override `.leaklens.toml`, which overrides the defaults. Without a declaration the
  parse is unchanged.
- Declarations apply only to CSV and TSV input; passing them for another format fails closed
  with exit 2 instead of silently ignoring them.
- The in-memory and bounded-memory streaming engines receive the same declaration, so findings
  and rates match across `--stream` modes.
- Declaring a sentinel changes parsing only; no data is imputed and no split is modified.

The labeled regression benchmark and its limits are in
[MISSINGNESS_BENCHMARK.md](MISSINGNESS_BENCHMARK.md).
