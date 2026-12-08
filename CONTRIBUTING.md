# Contributing to LeakLens

1. Fork and clone, then `python -m venv .venv` and activate it.
2. `pip install -e ".[dev,app,yaml]"` (`yaml` is needed by `bench_pipeline`).
3. Make your change and add a test in `tests/`.
4. `pytest -q`, `ruff check leaklens tests scripts`, `ruff format --check leaklens tests scripts`,
   `leaklens --scan leaklens`, and the benchmarks CI runs (`bench`, `bench_data`, `bench_missing`,
   `bench_drift`, `bench_pipeline`, `bench_text`, `bench_dl`, `bench_vision`, `bench_ai`,
   `bench_investigation`, `bench_realworld --no-profile`) must pass. `bench_sql` runs in CI's
   separate `sql` job and needs `pip install -e ".[sql]"`. `.github/workflows/ci.yml` is
   authoritative.
5. Open a PR with a short description of the leak it detects or the bug it fixes.

### Running tests with coverage

To run the tests and display a coverage report locally:

`python -m pytest --cov=leaklens --cov-report=term-missing -q`

This shows the overall code coverage percentage and the lines not covered by tests.

New detectors belong in `leaklens/leakage.py` (data) or `leaklens/scanner.py` (code). Each one returns `Finding` objects with a severity of `high`, `medium` or `low`.

### Where to start

Pick one, comment to claim it, then open a PR. The filters below are live:

- [Good first issues](https://github.com/eyadstein/leaklens/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) — 125 open today
- [Documentation, easy](https://github.com/eyadstein/leaklens/issues?q=is%3Aissue+is%3Aopen+label%3Adocumentation+label%3A%22difficulty%3A+easy%22) — 35 open, no detector knowledge needed
- [Easy bugs](https://github.com/eyadstein/leaklens/issues?q=is%3Aissue+is%3Aopen+label%3Abug+label%3A%22difficulty%3A+easy%22) — 3 open

A documentation fix is the fastest first PR: edit the file, run `pytest -q` and
`leaklens --scan leaklens`, and open it. A new detector needs two tests - one that
plants the leak and one that shows the clean case staying quiet.

Not a code contribution? [docs/FEEDBACK.md](docs/FEEDBACK.md) covers reporting a
finding you believe is wrong, a leak that was missed, or a slow scan - and how
those reports are prioritised. A reproducible report is worth more than a patch
if the patch fixes the wrong thing.
## Claiming an issue
Comment on the issue to claim it. The first person to ask gets it assigned; others please pick another issue (or review the open PR). First-time contributors: one issue at a time. If an assigned issue has no activity for 7 days, a maintainer may offer it to someone else. Questions are welcome in the issue thread.