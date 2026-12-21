# LeakLens roadmap

Goal: the most trusted open-source tool for finding data leakage in ML datasets
and code. This is the **single canonical roadmap**. Phase notes under
[docs/AI_ROADMAP.md](docs/AI_ROADMAP.md) and
[docs/AI_ML_EXPANSION_ROADMAP.md](docs/AI_ML_EXPANSION_ROADMAP.md) describe one
proposed architecture sequence; they are subordinate to this file and are not
commitments.

Every item below is labelled with what the repository can actually demonstrate.
Implemented work is listed under [Completed](#1-completed); anything not backed
by a commit, a test or a published release stays out of that list.

Current published release: **0.15.2** (tag `v0.15.2`, commit `ee2e899`,
2026-12-07). Work merged after that tag is documented under `Unreleased` in
[CHANGELOG.md](CHANGELOG.md) and is available only from `main`.

## Strategy: three stages, four programs

The roadmap is a sequence, not a feature list. It widens what LeakLens can prove
without weakening how it proves it. The product identity and its refusals are in
[FUTURE_VISION.md](docs/FUTURE_VISION.md); this section is the public commitment.

### Three stages

| Stage | What LeakLens is | Exit criterion | Status |
|---|---|---|---|
| **1. Specialized leakage detector** | An offline, deterministic audit of evaluation integrity for tabular data and Python/notebook source, plus optional engines for SQL, images, text, deep learning and pipeline metadata. | A reviewer can run one command in CI, get evidence-backed findings with stable fingerprints, and read a published real-world precision estimate together with a documented false-negative list. | **Current stage.** |
| **2. ML data and pipeline auditing platform** | The same evidence standard across ingestion, preprocessing, splitting, training, evaluation and inference, for teams rather than a single reviewer. | Every new engine reuses the finding vocabulary, scoring path and evidence contract; one audit can cover more than one artifact without a second result shape. | Direction only. A capability enters only with Stage 1 evidence. |
| **3. Trusted ecosystem for ML auditing** | Published methods, a curated human-reviewed corpus, adapters to the tools teams already run, and detector packs contributed by others. | Outside contributors ship detectors that pass the same benchmark and review gates as the core, and the published corpus is reused outside the project. | Ambition, not a commitment. |

A stage is entered when its exit criterion is met, not when it is announced.

### Four permanent programs

| Program | Owns | Never |
|---|---|---|
| **Product intelligence** | Which leakage manifestations are real, which detectors are missing, and which gap is worth closing. | Guess demand, or copy a competitor's feature list. |
| **Engineering excellence** | Contracts, portability, supply chain, release discipline. | Ship an engine that breaks determinism or the default offline path. |
| **Ecosystem and adoption** | First-run experience, documentation, integrations, contribution paths, measurable reach. | Fabricate users or adoption numbers, or spam communities. |
| **Research and evaluation** | Corpora, labels, benchmarks and published limits. | Promote a prediction or a hypothesis to ground truth. |

### Measurable success criteria

Targets, not current results. Each is falsifiable from committed artifacts.

| Program | Criterion |
|---|---|
| Product intelligence | Every new detector cites a documented real-world manifestation and ships with at least one labeled case; the known-misses list is published and updated when a miss is found. |
| Engineering excellence | CI green on Python 3.10–3.14, self-scan clean, release gate validated against an **annotated** tag, and no optional dependency in the default path. |
| Research and evaluation | Every scored label has a rationale, a code reference and a named reviewer; no score is reported as real-world precision until a reviewer other than the label's author has checked the sample. |
| Ecosystem and adoption | `pip install` → first finding is documented in a five-minute quick start and re-run in CI; download and traffic trends are reported as trend signals, never as user counts. |

## 1. Completed

Work that is merged, tested, and (unless marked unreleased) present in `0.15.2`.

**Release and integrity**

- `0.15.2` published on 2026-12-07 from `ee2e899` by the release workflow
  (run `47846006001`); `v0.15.2` is immutable and its release notes are
  historical.
- A repeated publish is a no-op rather than a failure: the workflow classifies
  the index first, compares package members, and checks the published SHA-256
  digest (`0.15.2`).
- The wheel/sdist check folds CRLF to LF for text members and keeps binaries
  byte-exact, so a Windows checkout is not rejected (`0.15.2`).
- Self-scan is clean at trust score `100/100`.
- `python -m leaklens.manifest --check` passes: the generated detector contract
  matches the emitters.

**Detection**

- Dataset, split and code detectors, missingness, group leakage, and the
  stable fingerprint shared by baselines and suppressions.
- `target_composition` — a target reconstructed from one arithmetic operation
  between two numeric columns (`+`, `-`, `*`, `/`), exact match `high`,
  within-rounding match `medium`. **Unreleased**; see [Deferred](#4-deferred)
  for what it deliberately does not do.
- An unreadable nbformat 3 worksheet is a `parse_error` instead of a silent
  clean scan. **Unreleased.**
- Numeric edge cases: tolerance handling, infinity and NaN handling, rounded
  arithmetic, and duplicate column-name handling with an explicit
  `--allow-duplicate-headers` escape.
- Deterministic, bounded candidate search (32 candidate columns, 20,000 sampled
  rows, six expressions per pair, 50 complete rows minimum).
- Opt-in engines: SQL lineage, images and declared splits, text contamination,
  deep learning and artifacts, drift, pipeline metadata, and the experimental
  AI layer. All diagnostic engines are marked `diagnostic=True` and never change
  `leakage.score()` or the default exit gate.

**Interfaces**

- CLI: `leaklens FILE --target`, `--scan`, `splits`, `images`, `text`, `dl`,
  `workspace`, `verify`, `init`, `doctor`, `schema`.
- FastAPI app and hardened public live-scan API; local interactive workspace.
- Reports: JSON (`$schema`), SARIF 2.1.0, HTML, badge, audit manifest.
- Baselines (`new`/`unchanged`/`changed`/`resolved`), exact-fingerprint
  suppressions with a required reason, and one policy path used by CLI, API and
  workspace.
- GitHub Action with `path`, `fail-under`, `baseline`, `fail-on-new`, `sarif`.

**Documentation and ecosystem**

- README with a verified quick start, clean-run contrast, CLI/API reference,
  limitations and a security section.
- Arabic (`docs/README.ar.md`) and Japanese (`docs/README.ja.md`) translations
  kept in step with the English README.
- First-run guide (`docs/FIRST_RUN.md`), detector contract (`docs/DETECTORS.md`,
  generated), architecture decisions, ADRs and per-engine docs.
- Documentation site built from `docs/` (`6 pages, 14 required assets`), with an
  explicit release boundary between the site and the published package.
- Articles: the dev.to guide is the canonical original, with a Medium
  syndication; LinkedIn has a post and an article. Presence is observed, not
  measured reach.
- Contributor graph cleanup: AI co-author attribution is absent from the
  default-branch contributor graph. PR #659 retains its original co-author
  record because GitHub owns `refs/pull/*`; that is documented, not hidden.
- PR #659 merged.

## 2. In progress

- **Documentation synchronization (Phase 44).** One canonical roadmap, detector
  count clarified against the generated contract, and the adoption measurement
  prepared. No code behaviour changes.
- **Security strategy is project-owned again (Phase 45).**
  [docs/ARTIFACT_SECURITY_STRATEGY.md](docs/ARTIFACT_SECURITY_STRATEGY.md) was
  rewritten to describe LeakLens's own artifacts, threat model, trust boundaries
  and hardening milestones, and to separate implemented, documented, planned and
  unimplemented controls. It no longer depends on an external hardening tool.
  CodeQL is at 0 open alerts (read 2026-12-09).
- **AI artifact compatibility is decided, not widened (Phase 45).** The
  `scikit-learn<1.10` cap stays because the checked-in artifact is pinned to the
  minor that fitted it and 1.10 removed the constructor the benchmark uses.
  Regeneration was verified byte-identical on the matching minor, and the exact
  future recipe (`l1_ratio=1.0`) was verified to produce identical coefficients.
  Provenance is documented in
  [docs/AI_INTELLIGENCE.md](docs/AI_INTELLIGENCE.md#artifact-provenance-and-compatibility).
- **Branch protection is configured (Phase 45).** `main` requires a pull request,
  one approving review, approval of the latest reviewable push, dismissal of
  stale approvals and conversation resolution. The twelve required checks are
  `api`, `docker`, `lint`, `package`, `security`, `site`, `spelling`, `sql`, and
  `test` on 3.10, 3.11, 3.12 and 3.14; they need not be up to date with `main`
  before merging (`strict=false`). Branch deletion is blocked. Administrator
  enforcement is off (`enforce_admins=false`) and force pushes are currently
  allowed (`allow_force_pushes=true`); turning force pushes off is an owner
  decision, and this note records the live settings rather than claiming they
  are stricter than they are. Evidence and any remaining owner step are recorded
  with the phase.
- **Adoption measurement (2026-12-15 checkpoint, PENDING).** The 0.15.2 release
  and the article publications fall inside the window. Procedure, record format
  and comparison rules are in [docs/ADOPTION.md](docs/ADOPTION.md); no result is
  recorded before the run. Phase 50 re-validated every step of the procedure and
  captured a dated pre-checkpoint probe; the checkpoint itself remains pending
  and no number was projected.
- **Empty-scan strictness (Phase 50).** The opt-in `--fail-on-empty-scan` (PR
  #666, stacked on #663) makes a `--scan` run that read no source files exit `1`
  instead of passing CI; without the flag the exit code, score and output are
  unchanged. Blocked on review of #663, which supplies the scan accounting.
- **Review queue (Phase 50).** Open pull requests are reviewed at their actual
  heads, and each merge needs green required checks and one independent approval.
  A branch based on an older `main` is refreshed before review rather than judged
  from its stale base. The Phase 50 review found reproduced archive-input defects
  in #658; remaining open PRs are tracked in their own review threads.
- **PR #658 review** (`feat(data): support gzip and zip compressed CSV input`).
  Head `f3e77f3`, `CHANGES_REQUESTED`, unchanged since 2026-12-09 (re-read
  2026-12-14) and predates the bounded archive reader added in #671. The branch
  needs a merge with current `main` before it can be approved. Phase 50
  reproduced four defects: a valid CSV that starts with `PK` is rejected as a
  ZIP, every gzip read allocates about 272 MiB, the changelog entry sits under
  the released `0.15.2`, and a ZIP that holds only a README is read as a table.
  Recorded as an unpublished review recommendation. Not merged.

## 3. Planned workstreams

Each workstream states its acceptance criterion so "done" is not a judgement
call.

### R1 — Target-composition stability

- Broader validation on clean real-world datasets, plus legitimate business
  totals as negative controls (a total that is a real pre-outcome feature must
  stay quiet or be explainable).
- Calibrate the `high`/`medium` boundary and the rounding grid against those
  controls.
- Numeric edge cases: signed zeros, very large magnitudes, mixed dtypes.
- Performance and memory bounds re-measured, not assumed.
- Independent review of the rule and its limits.
- **Validated on 2026-12-14 (internal review).** Seven audits of six public
  dataset files from four sources with their own licences and provenance: Bike
  Sharing (`cnt = casual + registered`) was detected on both `day.csv` and
  `hour.csv`; Wine Quality (red and white), Palmer Penguins and Adult stayed
  clean on the default single-dataset audit. Four constructed controls were kept
  separate: a copied target and a shared train/test sample were detected; a
  next-day target column was not, because the detector's cross-validated tree
  score on it was `-0.139` (its linear `r2` is 0.72, but the detector does not
  use linear regression), so the miss is structural rather than a threshold
  setting. An Adult `--test` run reported a high `feature_overlap`; the overlap
  is real but the conflicting-label evidence comes from the published test
  file's trailing-dot labels (`>50K.` versus `>50K`), so manual review read the
  severity as a false positive; the label-normalization fix merged in #668 now
  treats those variants as the same class. Results are recorded with the phase;
  nothing here is an accuracy claim for other datasets.
- **Done when:** the negative controls are clean, the documented limits match
  observed behaviour, and a reviewer other than the author signs off. The
  independent sign-off is still missing.

### R2 — PR #658

- Re-review only when the author pushes new commits.
- Reproduce the `PK`-header regression: a valid CSV whose header starts `PK`
  must not be treated as a ZIP.
- Verify bounded gzip processing, ZIP archive safety, member selection and
  decompression limits.
- Verify changelog placement under `Unreleased`, not under released `0.15.2`.
- **Phase 50 status (2026-12-14):** all four concerns reproduced at `f3e77f3`;
  the author has not pushed since 2026-12-09. The branch's own tests do cover the
  narrow cases that pass (multiple CSVs, empty ZIP, corrupt gzip, path
  traversal).
- **Done when:** every blocker is fixed, relevant tests pass, and CI is green.
  Merge only with authorization.

### R3 — First-user experience

- Fix onboarding problems that are actually observed, not imagined.
- Improve error explanations and runnable examples.
- Make the documentation discoverable from the repository and the site.
- **Satisfied for the CI path (2026-12-09):** [docs/CI_LEAKAGE_TUTORIAL.md](docs/CI_LEAKAGE_TUTORIAL.md)
  starts from a failing `target_leakage` run and ends at a passing one, using
  only released `0.15.2` behaviour. Every command was reproduced in a clean
  virtual environment; the page is linked from the README, the first-run guide,
  the generated site and both translations.
- **Done when:** a tutorial starts from a failing CI run and ends at a passing
  one, and a new user completes it without maintainer help. (The tutorial half is
  done; whether a new user completes it unaided still needs a human trial.)
- **Phase 50 proposals (open PRs):** #666 proposes separating the five possible
  outcomes of a run — completed clean audit, completed audit with findings, no
  source files scanned, invalid or unsupported input, and a failed audit — and
  documenting the opt-in `--fail-on-empty-scan` CI example. #664 proposes naming
  the dataset-audit panel when a dataset is passed to a source scan. These remain
  proposals until their PRs merge.

### R4 — Adoption and community

- Complete the 2026-12-15 measurement against the Phase 41 baseline.
- Compare equivalent windows; never compare a 14-day window to a 30-day one.
- Measure article referrals separately from repository traffic.
- Keep downloads, visitors and users distinct.
- Improve feedback and contribution paths.
- No telemetry beyond what GitHub and PyPI already publish.
- **Adoption checkpoint (2026-12-15, PENDING).** Every source was re-read and the
  procedure validated before the checkpoint, but no result is recorded here yet.
  No confirmed independent install or audit exists; article analytics are
  UNAVAILABLE.
- **Done when:** the measurement is recorded with its window, its source and its
  limits, and no number is presented as a user count.

### R5 — Architecture and ecosystem

- Keep one canonical `leakage.score()` path.
- Keep deterministic, offline and CPU-first defaults.
- Keep SQL optional and lazily imported.
- Keep public APIs stable; JSON schema is the contract, not Python signatures.
- Document extension points instead of adding abstractions.
- **Done when:** every new engine reuses `Finding`, the scoring path and the
  evidence contract, with a contract test.

### Release readiness is not a workstream

No release is planned, no version is targeted, and `0.15.2` stays the published
version. "Release readiness" is not a milestone that can be scheduled or a reason
to delay an ordinary fix. The bar it used to describe still applies to every
change: a reproduction, a test, a reason, green CI, complete artifact
verification, an accurate changelog and synchronized documentation. A release
only happens on explicit owner authorization.

## 4. Deferred

Deliberately out of scope now, with the reason. These are not bugs.

| Deferred | Why |
|---|---|
| Three-term arithmetic composition (`a + b + c`) | Cannot be separated from a strong regression fit by a deterministic rule; combinatorial cost grows faster than the evidence. |
| Weighted arithmetic formulas (`2*a + b`) | Same reason; a coefficient search is a model, not a detector. |
| Learned formula detection | Requires fitting, which breaks determinism and the "no training" contract. |
| Unbounded expression search | Violates bounded processing and makes runtime unpredictable. |
| Parallel scanning | A Phase 47 measurement on 8,000 synthetic Python files found about **2x** wall-clock with 8 worker processes and an identical finding multiset, but **2.9x slower** on a 115-file repository because of spawn overhead, and no user has reported scan time. If it is ever added it must be opt-in and order-stable. |
| New dependencies without demonstrated value | The base install must stay pure-Python and offline. |

## 5. Out of scope

LeakLens will not become any of these. Each refusal has a reason in
[FUTURE_VISION.md section 7](docs/FUTURE_VISION.md#7-product-boundaries-what-leaklens-will-not-become).

- An experiment tracker, training framework or model server.
- A general SAST or secrets scanner.
- A distributed profiler.
- A compliance certifier.
- A leaderboard.
- A hosted service you must run.
- An LLM wrapper.

## 6. Phase record

The phase numbers below are an execution history, kept because each had an exit
criterion. They are not the strategy and they are not a promise of order. Items
that have shipped are marked so they stop reading as future work.

| Phase | Theme | Status |
|---|---|---|
| 0 | Foundation: detectors, scanner, arena, API, UI, Docker, CI, PyPI, pre-commit | Done |
| 1 | Trust and accuracy: labeled benchmark, precision, suppression, config, SARIF | Done — benchmark at 117 cases (63 leaky / 54 clean), 0 FP / 0 FN |
| 2 | Detector depth: near-duplicates, temporal, CV misuse, target/group encodings | Done |
| 3 | Code analysis depth: derived variables, pandas patterns, notebook order | Partly done — static ordering and common patterns; full interprocedural dataflow remains open |
| 4 | Integrations: Action, SARIF upload, editor/extension work | Partly done — Action and SARIF shipped; Jupyter/VS Code extensions remain open |
| 5 | Optional AI layer: `--llm` explanations, triage, proposed patches | Partly done — explanations and experimental hypotheses ship opt-in; triage and auto-fix PRs remain deferred |
| 6 | Performance: profiling, caching, cheap wins | Partly done — source cache and bounded engine shipped; no Rust core, and none justified yet |
| 7 | Credibility and research: study, labeled corpus, write-up | Partly done — study and corpus method published; independent double review still missing |
| 8 | Community and growth: docs site, good-first-issues, launch posts | Partly done — site, templates and articles exist; regular outside contribution not yet observed |
| 9 | Sustainability: governance, security, signed releases, SBOM, maintainer rotation | Partly done — governance, security policy, trusted publishing and SBOM shipped; rotation not applicable yet |
