# Large-Dataset Scale Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A complete, exact 1 GiB dataset audit on an 8 GB laptop with bounded memory, via a chunked ingest pass and disk-backed exact statistics.

**Architecture:** One streaming ingest pass hashes each column, each full row, the feature vector, the near-duplicate-normalised row and the target/group into fixed-width `uint64` files in a private temp dir, while collecting null counts, small cross-tabs and a deterministic 20k-row reservoir sample. Detectors then consume those files with vectorised sorts/merges, so peak RSS is independent of file size. Findings use the same builders as the in-memory detectors; `leakage.score()` and `assemble` remain the only scoring/policy path.

**Tech Stack:** Python 3.10+, pandas, numpy, stdlib `tempfile`/`threading`. No new dependency. Optional PyArrow only for Parquet, as today.

**Spec:** Phase 21A request (1 GB readiness), distilled into `%TEMP%\leaklens-phase21a\ARCHITECTURE.md`.

## Global Constraints

- Work on `main`; normal commits; fast-forward pushes only; never reset/rebase/stash/clean.
- `.phase5-bench.json` and `graphify-out/` are never staged, read-modified or regenerated.
- No version bump, tag, release, announcement, issue or PR action.
- No detection-semantics or benchmark-ground-truth change.
- No new runtime dependency; stdlib + pandas + numpy only.
- Existing CLI/API/job payloads stay backward compatible; new keys are additive.
- Small datasets keep the in-memory path and its performance.
- Every new branch of detection logic gets a differential test against the in-memory path.

## Review Focus

1. **A duplicate pair split across a chunk boundary** — must be found exactly, not missed.
2. **A column that is int64 in one chunk and float64 in another** — the whole-file dtype (float) must win, or hashes and findings diverge.
3. **A budget/time/cancel stop mid-file** — must not emit a "complete" report, must delete temp files, must name the resource in the error.
4. **A 1 GiB file on a machine with less free temp disk than the job needs** — must refuse before ingesting, not die halfway.
5. **An upload path that yields 0 bytes / a truncated final line** — must raise a clean parse error, never a silent partial audit.

---

### Task 1: Budget, temp workspace, cancellation

**Files:** Create `leaklens/scale/__init__.py`, `leaklens/scale/budget.py`; Test `tests/test_scale_budget.py`.

**Interfaces:**
- Produces: `ResourceBudget(max_bytes:int, max_rows:int, max_columns:int, chunk_rows:int, memory_bytes:int, temp_bytes:int, timeout_seconds:float, temp_dir:Path|None)` with `from_env()`, `from_config(section)`, `public_dict()`; `ScaleError(kind, message)` with `.kind in {"input","memory","disk","time","cancelled","parse","format"}`; `TempWorkspace(budget)` context manager with `.path` and `.track()`, deletes on exit; `CancelToken` with `.cancel()` / `.check()`; `preflight(budget, directory)` free-space check.

- [ ] Test: env parsing clamps and rejects nonsense (`LEAKLENS_SCALE_MAX_BYTES=abc` → default, negatives → `ScaleError`).
- [ ] Test: workspace path is inside the OS temp dir, never the CWD/repo; files deleted after `with`, including on exception.
- [ ] Test: `CancelToken.check()` raises `ScaleError(kind="cancelled")`.
- [ ] Test: `preflight` refuses when free space < required and the message names disk and the number of bytes.
- [ ] Implement; run `pytest tests/test_scale_budget.py -q`; commit.

### Task 2: Chunked input with whole-file dtype resolution

**Files:** Create `leaklens/scale/inputs.py`; Test `tests/test_scale_inputs.py`.

**Interfaces:**
- Produces: `streamable(path) -> bool` (csv/tsv/txt/jsonl/ndjson/parquet/feather); `probe(path, budget, token) -> Schema(columns, dtypes, delimiter)` (one bounded inference pass); `iter_chunks(path, schema, budget, token) -> Iterator[pd.DataFrame]` yielding chunks cast to `schema.dtypes`, updating `budget` counters and calling `progress(rows)`.
- Produces: `read_schema(path)` raising `ScaleError(kind="format")` for JSON/XLSX with the message "streaming needs CSV, TSV, JSON Lines, Parquet or Feather".

- [ ] Test: a CSV whose column is `int64` in chunk 1, has an empty cell in chunk 3 and is `float64` at the end resolves to `float64` for every chunk (union rule: int→float on null/float; any text → object; datetime → text only if all parse).
- [ ] Test: chunk rows are exactly `chunk_rows` except the last; total rows equals `len(read_dataset(path))`; column order and names identical.
- [ ] Test: cancellation between chunks raises `ScaleError("cancelled")` and no chunk is retained.
- [ ] Test: a malformed record raises `ScaleError("parse")` naming the row number, never a partial frame.
- [ ] Test: `.json` / `.xlsx` are refused with the format message, not attempted.
- [ ] Implement; run tests; commit.

### Task 3: Digest files, distinct counts, intersections

**Files:** Create `leaklens/scale/digests.py`; Test `tests/test_scale_digests.py`.

**Interfaces:**
- Produces: `DigestFile(path, width=8)` with `.append(array)`, `.values()` (block-wise merge, bounded), `.distinct_count()`, `.close()`; `intersection_count(a, b)`, `pair_counts(values, labels)` (exact), `row_label_conflicts(feat_a, label_a, feat_b, label_b)` returning `(shared_rows, conflict_rows)`.
- Memory contract: any call holds at most `2 * BLOCK * 8` bytes (`BLOCK = 2_000_000`, 32 MB).

- [ ] Test: 5M random uint64 written in three interleaved blocks: `distinct_count()` equals `len(np.unique(all))`.
- [ ] Test: intersection of two files with duplicates on both sides equals `len(set(a) & set(b))`; an empty file returns 0.
- [ ] Test: a pair file split across a chunk boundary (same key on both sides) is counted once, not twice.
- [ ] Test: label conflicts count only rows whose label is absent from the other side's set for that key.
- [ ] Implement; run tests; commit.

### Task 4: Shared finding builders in `leakage.py`

**Files:** Modify `leaklens/leakage.py`; Test `tests/test_leakage_builders.py`.

**Interfaces:**
- Produces: `id_like_finding(column, ratio)`, `categorical_target_finding(column, gain, n_unique, rows)`, `split_overlap_finding(shared, test_rows)`, `feature_overlap_finding(kind_counts)`, `near_duplicate_finding(counts)`, `group_risk_finding(group, share)`, `group_overlap_finding(group, shared, affected, test_rows)`, `temporal_finding(time_col, train_max, test_min)` and `audit_summary(...)`.
- Consumes: nothing new. Every existing detector calls the builder it used to inline, so text/severity/evidence stay byte-identical.

- [ ] Test: each builder's `to_dict()` equals the corresponding finding produced by the existing detector on a fixture (parametrised).
- [ ] Run full `pytest -q` (no behaviour change); commit.

### Task 5: Missingness statistics split

**Files:** Modify `leaklens/missingness.py`; Test `tests/test_missingness_profile.py`.

**Interfaces:**
- Produces: `MissingnessStats.from_frame(df, target, test, group, settings)` and `MissingnessStats(...)` carrying per-column counts; `report_from_stats(stats, settings) -> MissingnessReport`.
- `audit_missingness()` becomes `report_from_stats(MissingnessStats.from_frame(...))`.

- [ ] Test: for 20 generated frames (nulls, constants, numeric/string targets, groups, splits) `report_from_stats(from_frame(...)).to_dict()` and findings equal today's output, recorded before the refactor.
- [ ] Test: `MissingnessStats` fields are counts/sums only (no raw values) so a streaming builder can fill them.
- [ ] Implement; full pytest; commit.

### Task 6: The scale audit engine

**Files:** Create `leaklens/scale/audit.py`; Test `tests/test_scale_audit.py`, `tests/test_scale_parity.py`.

**Interfaces:**
- Produces: `audit_large(train_path, target, budget, *, test_path=None, time_col=None, group_col=None, threshold=0.95, token=None, progress=None, settings=None) -> ScaleAudit` where `ScaleAudit.findings`, `.audit`, `.missingness`, `.summary`, `.skipped`, `.engine == "leaklens.scale"`.
- Produces: `describe_large(path, budget) -> dict` mirroring `describe_dataset` metadata (rows, columns with null_rate/unique, preview from the first 5 parsed rows, target candidates).
- Uses Task 3 files + Task 4 builders + Task 5 stats.

- [ ] Parity test (exact, generated datasets ≤20k rows so the in-memory path never samples): findings as a sorted multiset of `(severity, kind, column, detail, evidence)` equal for: baseline CSV; duplicates at first and last row; duplicate pair across the chunk boundary with `chunk_rows=64`; null-heavy; int/float/text mixed; constant target; two files (split/feature/near-dup/group/time); grouped high-cardinality; `categorical_target_leaks` fixture; id-like string column.
- [ ] Test: 200k rows of duplicate-heavy data → `audit["duplicate_rows"]`, cardinality and null_rate equal the in-memory values.
- [ ] Test: peak temp files are deleted on success and on `ScaleError`.
- [ ] Test: budget `max_rows`/`max_bytes`/`timeout` each raise with the right `kind` and the message names rows/bytes/seconds.
- [ ] Test: cancellation during ingest leaves no finding list and no temp dir.
- [ ] Test: JSONL and Parquet (skip if no pyarrow) produce the same findings as the CSV equivalent.
- [ ] Test: a target with nulls keeps the in-memory categorical semantics (null is its own class) and `target_distribution` excludes nulls.
- [ ] Implement; run tests; commit.

### Task 7: CLI + config integration

**Files:** Modify `leaklens/cli.py`, `leaklens/config.py`; Test `tests/test_scale_cli.py`, `tests/test_config_scale.py`.

**Interfaces:**
- New flags: `--stream {auto,always,never}` (default auto), `--chunk-rows INT`, `--max-bytes INT`, `--max-rows INT`, `--max-columns INT`, `--memory-mb INT`, `--temp-dir PATH`, `--temp-mb INT`, `--timeout FLOAT`, `--progress`.
- Config `[scale]` keys mirror the flags; precedence defaults < config < CLI.
- Auto selects scale when the file is a streamable format and `size > memory_bytes/8` (documented), or when `--stream always`.
- Report gains `"engine"`, `"scale": {"chunk_rows", "rows", "files", "temp_bytes", "duration_ms", "sampled": [...]}` and `"skipped": {detector: reason}`.
- In scale mode, `--arena`, `--drift`, `--ai`, and graph impact refuse with exit 2 and a message naming the option and the in-memory alternative; `--scan` code scanning stays unchanged.

- [ ] Test: 5 MiB file with `--stream always` produces the same findings/score/exit code as the in-memory run.
- [ ] Test: `--stream never` keeps the old path; `auto` stays in-memory under the threshold.
- [ ] Test: `--timeout 0.001` exits 2, writes no report file, and prints "time budget".
- [ ] Test: `--arena` in scale mode exits 2 with the refusal message.
- [ ] Test: config `[scale]` values are honoured and invalid values exit 2.
- [ ] Implement; full pytest; commit.

### Task 8: Workspace and API capability honesty

**Files:** Modify `leaklens/workspace.py`, `leaklens/public_api.py`, `leaklens/workspace_ui.py` (limits text only); Test `tests/test_workspace_dataset_scale.py`, extend `tests/test_public_api.py`.

**Interfaces:**
- Workspace: dataset audits stream from the resolved path (no `read_bytes`), budget from `LEAKLENS_WORKSPACE_MAX_BYTES` (default 1 GiB) / `_MAX_ROWS` / `_CHUNK_ROWS` / `_TIMEOUT_SECONDS`; `DatasetSession.rows` progress updated from the ingest callback; cancel is honoured between chunks (`cancel_dataset` while auditing sets the token instead of raising).
- Public API: `PublicSettings.public_limits()` adds `"engine"`, `"streaming": {"formats": [...], "max_bytes": ...}`; the 4 MiB default is unchanged and still enforced server-side.

- [ ] Test: a 6 MiB CSV in the workspace streams, completes, reports rows, and leaves no temp files; a 1.1 GiB file is rejected naming the limit.
- [ ] Test: cancelling a queued dataset audit cancels; cancelling a running one stops at the next chunk and marks `cancelled` without a complete-looking result.
- [ ] Test: metadata-only inspect streams (no full frame) and lists columns/candidates.
- [ ] Test: `/capabilities` (public) reports the conservative defaults and the streaming block.
- [ ] Implement; full pytest; commit.

### Task 9: Frontend and documentation

**Files:** Modify `docs/live.js`, `docs/live.html`, `docs/docs.html`, `docs/DATASETS.md` (or `docs/LIVE_SCANNING.md` + `docs/CONFIGURATION.md`), `README.md`; Test `node scripts/check_site_layout.mjs`, `python scripts/build_site.py --check`, `python -m leaklens.manifest --check`.

- [ ] Make the limits line render from `capabilities` (already returned), with the static default matching the public default exactly, plus a line stating the workspace streams larger files locally.
- [ ] Document the engine, guarantees, budgets, formats, and the detectors that are exact vs sampled, in the repo docs the site is built from.
- [ ] Run the three checks; commit.

### Task 10: Benchmarks, acceptance, reports

**Files:** Create `scripts/bench_large.py`; output `%TEMP%\leaklens-phase21a\`.

- Generates synthetic tiers (5/50/100/500/1024 MiB) × shapes (narrow, wide, duplicate-heavy, grouped, missing) with a fixed seed, clearly labelled synthetic.
- Runs the audit in a subprocess inside a Windows Job Object with `--memory-limit-mb 8192`; records wall time, peak RSS (ctypes), temp peak, rows/s, findings, exit code.
- Runs the 5 MiB tier twice (in-memory vs scale) and asserts identical findings, writing `parity-*.json`.
- Writes `BENCHMARKS.md` with measured values only; any tier that cannot run is reported as unverified.

- [ ] Run tiers 5/50/100; then 500/1024; verify peak RSS < 1.5 GB at 1 GiB and 8 GB limit not hit.
- [ ] Write REPORT/ARCHITECTURE/DETECTOR_MATRIX/MEMORY_BUDGET/SECURITY_REVIEW.
- [ ] Commit, push, verify CI + Pages.
