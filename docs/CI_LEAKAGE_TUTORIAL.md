# Catch leakage in CI: a red run, a fix, a green run

This tutorial starts from a small project that has a leak, shows the exact CI
failure LeakLens produces, explains the finding, fixes the data at its source,
and ends with a green run. Every command below was executed against the
published `leaklens-ml==0.15.2` in a clean virtual environment; the outputs shown
are the ones that command printed.

The workflow file is the same one you would commit to GitHub. This tutorial does
not claim that a live external CI run happened: it verifies the identical
commands locally, which is what the workflow runs.

## What you will build

```text
leak-demo/
├── data/
│   └── transactions.csv
├── make_data.py
├── make_clean.py
└── .github/
    └── workflows/
        └── leakage-audit.yml
```

## 1. Create the project and install LeakLens

```sh
mkdir leak-demo && cd leak-demo
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

python -m pip install --upgrade leaklens-ml==0.15.2
leaklens doctor
```

`leaklens doctor` should end with:

```text
Result      : DOCTOR OK (no secrets, no network calls)
```

## 2. Create a dataset with a realistic leak

Save this as `make_data.py`:

```python
import numpy as np
import pandas as pd

n = 600
rng = np.random.default_rng(0)
df = pd.DataFrame({
    "amount": rng.normal(60, 15, n).round(2),
    "refunded": (rng.random(n) < 0.2).astype(int),
})
# Leak: recorded after the refund decision, so it is the outcome in disguise.
df["chargeback_flag"] = df["refunded"]
df.to_csv("data/transactions.csv", index=False)
```

```sh
mkdir data
python make_data.py
```

The frame has three columns: `amount`, `refunded` (the target) and
`chargeback_flag`. The last column is a copy of the target. In a real pipeline
it would be written by a job that runs *after* the refund, so it is not
available when a prediction has to be made.

## 3. Add the CI job

Save this as `.github/workflows/leakage-audit.yml`:

```yaml
name: leakage-audit

on:
  push:
  pull_request:

jobs:
  audit:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: python -m pip install leaklens-ml==0.15.2
      - run: leaklens data/transactions.csv --target refunded
```

The last step is the whole gate. LeakLens exits `1` when it finds a high-severity
finding, so the job fails without any extra assertion.

## 4. The red run

Run the same command locally:

```sh
leaklens data/transactions.csv --target refunded
```

Output:

```text
LeakLens trust score: 65/100
[HIGH] target_leakage :: chargeback_flag :: alone predicts target (roc_auc=1.000)
1 high
```

Exit code: `1`. In the workflow this is a failed `audit` job.

Ask for the suggested fix:

```sh
leaklens data/transactions.csv --target refunded --explain
```

```text
LeakLens trust score: 65/100
[HIGH] target_leakage :: chargeback_flag :: alone predicts target (roc_auc=1.000)
    fix: Drop the column or confirm it is known at prediction time; on its own it predicts the target.
1 high
```

## 5. Understand the finding

The finding is not "the model is bad". It is "this column alone predicts the
target with ROC AUC 1.000". That is what a copy of the label looks like.

The question to ask is not "is this column useful?" but "will this column exist
for the row I have to score?". `chargeback_flag` is only known after the refund
decision, so at prediction time it is either missing or a future fact. Training
on it teaches the model to read the answer.

## 6. Fix the source, not the report

The fix belongs in the code that produces the dataset, not in a suppression.
For this demo, the ETL step drops the post-outcome column. Save as
`make_clean.py`:

```python
import pandas as pd

df = pd.read_csv("data/transactions.csv")
# The ETL must not ship a column that is only known after the outcome.
df = df.drop(columns=["chargeback_flag"])
df.to_csv("data/transactions_clean.csv", index=False)
```

```sh
python make_clean.py
```

In the workflow, point the gate at the corrected file:

```yaml
      - run: python make_clean.py
      - run: leaklens data/transactions_clean.csv --target refunded
```

## 7. The green run

```sh
leaklens data/transactions_clean.csv --target refunded
```

```text
LeakLens trust score: 100/100
No leakage found.
```

Exit code: `0`. The job passes.

A clean run is meaningful because the red run happened first. `100/100` means
"nothing the supported detectors know how to check fired", not "this dataset is
provably leak-free".

## 8. Reproduce the gate locally

If you would rather not wait for a runner, the same contract works in a script.
On PowerShell:

```powershell
$ErrorActionPreference = "Stop"
leaklens data/transactions_clean.csv --target refunded
if ($LASTEXITCODE -ne 0) { throw "leakage gate failed with exit $LASTEXITCODE" }
Write-Host "leakage gate passed"
```

On macOS or Linux:

```sh
leaklens data/transactions_clean.csv --target refunded
```

Both forms fail on a non-zero exit, because `set -e`-style shells propagate the
same `1`. Verified: the clean file exits `0`, and the leaking file exits `1`.

## 9. What the exit code means

| Exit | Meaning | In CI |
|---:|---|---|
| `0` | No high finding and the score is at or above `--fail-under` | pass |
| `1` | A high finding, or a score below `--fail-under` | fail |
| `2` | Invalid arguments, a missing path, or a broken command | fail, and it is not a finding |
| `130` | Interrupted | cancelled |

The distinction matters: a broken command exits `2`, so a misconfigured job does
not masquerade as a clean audit.

## 10. Where to go next

- Record the findings you have reviewed as a baseline, then fail only on new
  ones: see [BASELINES.md](BASELINES.md) and the `baseline`/`fail-on-new`
  inputs of the GitHub Action in the [README](../README.md).
- If a finding is a legitimate business total, read the finding first and use a
  documented suppression with a reason rather than deleting the check.
- The dataset here uses only released `0.15.2` behaviour. Features introduced
  after `0.15.2` are listed under `Unreleased` in the
  [changelog](../CHANGELOG.md) and are not used above.
