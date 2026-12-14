# First run

A short path from install to a result you can interpret. Every command here was
run against the published `leaklens-ml==0.15.2`.

## 1. Install

```sh
python -m pip install --upgrade leaklens-ml
```

Python 3.10 or newer. No optional extras are needed for CSV, TSV, JSON, JSONL or
the Python/notebook scanner. Parquet, Feather, Excel, SQL, images and the apps
are opt-in extras. A dataset suffix outside the supported list, or no suffix, is
refused with an error naming the supported formats instead of being read as CSV.

## 2. Check the install

```sh
leaklens doctor
```

```text
Python      : 3.14.3 (required >=3.10) OK
LeakLens    : 0.15.2 at ...\site-packages\leaklens\cli.py
CLI         : leaklens:run OK
Core deps   : OK
Extras      : none (of arena, parquet, feather, excel, images, app, yaml)
Config      : none (ok)
Result      : DOCTOR OK (no secrets, no network calls)
```

If this fails, the error names the missing piece. It never makes a network call.

## 3. First audit

If you cloned the repository, use the example that ships with it:

```sh
leaklens examples/data/leaky_transactions.csv --target is_fraud
```

If you only installed the package, create the same kind of file:

```sh
python -c "import numpy as np, pandas as pd; n=600; r=np.random.default_rng(0); d=pd.DataFrame({'txn_id':[f'T{i:05d}' for i in range(n)], 'amount':r.normal(60,15,n).round(2)}); d['refunded']=(r.random(n)<0.2).astype(int); d['chargeback_flag']=d['refunded']; d.to_csv('leak.csv', index=False)"
leaklens leak.csv --target refunded
```

```text
LeakLens trust score: 50/100
[HIGH] target_leakage :: chargeback_flag :: alone predicts target (roc_auc=1.000)
[MEDIUM] id_like :: txn_id :: 100.0% unique values; one value per row
1 high, 1 medium
```

On your own data: `leaklens your.csv --target your_label`.

## 4. Read the result

- **Severity** is `high`, `medium` or `low`.
- **Kind** names the check (`target_leakage`, `id_like`, `split_overlap`, …).
- **Column** is where the evidence was found.
- **Detail** is the observation, not a verdict.

The trust score is `100` minus the weighted findings. It is a summary, not a
certificate. A high finding exits `1`, a clean run exits `0`, and invalid input
exits `2`, so the same command works in CI.

Five outcomes are possible, and only the first two are an audit result:

| Output | Exit | What it means |
|---|---|---|
| `LeakLens trust score: 100/100` and `No leakage found.` | `0` | A completed audit with no finding. It is not proof the dataset is leak-free. |
| One or more findings | `1` | A completed audit with findings. Read them; the score is a summary. |
| `No source files were scanned, so this is not a clean-audit result.` | `0` | A `--scan` run that read no source file. Add `--fail-on-empty-scan` to make it `1`. |
| `leaklens: … is not a … source file`, `unsupported dataset format …`, or a missing path | `2` | Invalid or unsupported input. Nothing was audited; fix the path or the suffix. |
| `leaklens: cannot read dataset …`, a resource limit, a missing extra, or a traceback | `2` | The audit failed to run. This is an error, not a clean result and not a finding. |

If you are unsure which one you got, check the exit code first: `0` and `1` are
results, `2` is always "fix the command or the input and run it again".

## 5. Investigate a suspicious column

Ask what the column will contain at prediction time. If it only exists after the
outcome is known, it is leakage. To see the suggested fix:

```sh
leaklens leak.csv --target refunded --explain
```

Then remove the column and re-run. A clean second run is what makes the first
finding meaningful:

```sh
python -c "import pandas as pd; pd.read_csv('leak.csv').drop(columns=['chargeback_flag','txn_id']).to_csv('clean.csv', index=False)"
leaklens clean.csv --target refunded
```

If you have a held-out file, compare them:

```sh
leaklens train.csv --target label --test test.csv
```

If rows repeat by entity or time, say so:

```sh
leaklens orders.csv --target fraud --group customer_id
leaklens sales.csv --target churned --time signed_up_at
```

## 6. Common mistakes

- Auditing the label's copy and treating the high score as a good model.
- Using accuracy on imbalanced data; a constant prediction can score well.
- A random split when one customer, patient or device has many rows.
- A random split on time-ordered data.
- Fitting a scaler, imputer or encoder on the full dataset before the split.
- Dropping every medium finding without reading it; `id_like` is a warning, not
  proof of leakage.

## 7. What LeakLens cannot tell you

- It cannot prove a dataset is leak-free. It reports what it can observe from the
  inputs it can read.
- A flagged feature is not automatically leakage; the decision is yours.
- It does not know your domain. A column whose meaning encodes the label may not
  be caught unless it statistically behaves like the label.
- It does not replace a held-out evaluation, a production shadow run or a review
  of how the data was collected.

### The composition gap

A target that is arithmetic over its features is reported by
`target_composition` when one `+`, `-`, `*` or `/` of two numeric columns
reproduces it (`cnt = casual + registered`). What it does **not** cover:

- three or more columns (`total = a + b + c`),
- weighted sums (`revenue = 3 * price + tax`), expressions that reuse one
  column twice (`double = 2 * amount`, `squared = x * x`), learned expressions
  and non-linear formulas,
- counts reconstructed from categorical columns, or from a column that is
  itself derived from the target,
- a composition outside the first 32 numeric columns of a wide frame, or one
  whose residual exceeds the tolerance (more than 2% of the target's
  interquartile range, and not simple rounding on a 1/0.1/0.01/0.001 grid).

Those stay statistical guesses, 100/100 on such a dataset means "nothing this
tool knows how to check fired", and that is the main reason a full score is not
a clean bill of health.

### Report a finding without leaking data

Name the finding kind and the columns (`target_composition: casual + registered`),
not the rows behind it. When you file an issue, reproduce with a handful of
synthetic rows that keep the column names and the relationship, as in §8.

## 8. Report a defect

Include the LeakLens version (`leaklens --version`), the Python version, the
`leaklens doctor` result, the command shape, and the finding. Do not attach
private data; a few synthetic rows with the same column names are enough.

- Issues: <https://github.com/eyadstein/leaklens/issues>
- Security: `SECURITY.md` in the repository

## 9. Put it in CI

The exit code is the CI contract: `0` passes, `1` fails on a high finding or a
score below `--fail-under`, and `2` means the command itself is broken. An
explicit `--scan` file that is not Python, notebook or SQL source is such a
broken command (`2`), and a folder with no source files scans nothing: the text
output says no source files were scanned instead of printing a clean audit.

That last case still exits `0` by default, because an existing pipeline may scan
a folder that is legitimately empty on some commits. If you would rather have CI
fail when nothing was scanned — the usual choice for a path you believe always
contains code — add the opt-in flag:

```bash
leaklens --scan src --fail-on-empty-scan
```

It prints `leaklens: no source files were scanned (--fail-on-empty-scan)` on
stderr and exits `1`. `--fail-under` cannot catch this on its own: an empty scan
scores 100, so a threshold above 100 is the only way it would fail, and that is
not a valid setting. The GitHub Action exposes the same behaviour as the
`fail-on-empty-scan: true` input.

Step-by-step walkthrough that starts from a failing pipeline and ends at a
passing one, with the workflow file and every command reproduced against
`0.15.2`, is in [CI_LEAKAGE_TUTORIAL.md](CI_LEAKAGE_TUTORIAL.md).
