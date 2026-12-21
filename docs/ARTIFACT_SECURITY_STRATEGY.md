# Artifact security strategy

**Status:** current, project-owned. This document describes how LeakLens treats
its own release artifacts, the untrusted artifacts it ingests, and the AI model
artifact it ships. It separates what the code enforces today from what is a
documented operational requirement and what is still only planned.

**Scope:** LeakLens's release pipeline, the bytes it creates (reports, manifests,
SBOM, the AI model), the bytes it consumes (datasets, notebooks, source, SQL
text, images, archives, model files), and the dependency and supply chain behind
both.

**Non-goals:** obfuscating LeakLens source, claiming any artifact is impossible
to reverse engineer, DRM, licence enforcement, or hiding the algorithms.
LeakLens is MIT-licensed: its readability is a feature, not a defect. This
strategy therefore does not adopt source-obfuscation or packer tooling, and no
third-party hardening product is a build or runtime dependency.

---

## 1. Artifacts LeakLens creates, reads and consumes

The first question for every artifact is not "is it safe?" but "who produced it
and who can change it?". The answers differ per direction.

### 1.1 Artifacts LeakLens creates

| Artifact | Format | Where | Integrity control |
|---|---|---|---|
| Audit result | JSON (schema-versioned) | `--json`, API, workspace | Deterministic ordering; `$schema`; fingerprints survive line moves |
| Audit report | HTML | `--html` | Values HTML-escaped; no script or remote asset required |
| SARIF | SARIF 2.1.0 | `--sarif` | Static rule catalogue; stable locations |
| Audit manifest | JSON | `--manifest`, `leaklens verify` | SHA-256 digests of inputs, options, detector catalogue, findings, policy and gate; verified offline with the standard library |
| AI model | JSON (`leaklens-ai-artifact-1`) | `leaklens/ai/model.json` (development artifact) | `artifact_digest` over the canonical payload plus corpus, feature-catalogue and library-version checks (see §9) |
| SBOM | CycloneDX JSON | `scripts/generate_sbom.py` → `sbom/sbom.json` | Declared plus installed-metadata dependency graph, marked `complete` or `declared-only` |
| Release distributions | wheel, sdist | release workflow | `scripts/validate_release.py` allowlist; built and validated in the `package` CI job |
| Baseline / suppression | JSON | `--baseline`, `.leaklens.toml` | Fingerprint-keyed; a suppression needs a reason and never changes severity, evidence or score |

None of these artifacts is a certificate. The manifest proves *what LeakLens
saw and concluded*, not that the model is good; it is unsigned by design (§5).

### 1.2 Artifacts LeakLens reads or consumes

| Input | Accepted forms | Intake control |
|---|---|---|
| Tabular datasets | CSV, TSV, JSON, JSON Lines, Parquet, Feather, Excel | Suffix dispatch with no CSV fallback (unknown or missing suffixes are refused); compressed inputs use the bounded archive reader; optional formats name their missing extra; large files use the bounded-memory engine |
| Notebooks and Python source | `.ipynb`, `.py` | Parsed with `ast`/nbformat, never imported or executed |
| SQL text | `.sql`, inline strings | Parsed only when the `[sql]` extra and `--sql` are used; SQL is never executed and no database is opened |
| Images and declared splits | image files, COCO/YOLO/VOC manifests | Compressed-byte, side, pixel and frame budgets before decode; path containment; YAML via `safe_load` |
| Deep-learning artifacts | safetensors, ONNX, JSON, pickle, archives | Metadata-first parsing under byte/depth caps; pickle is refused before any loader; archives are typed skips, never extracted |
| Operator model (API only) | `.joblib` | Fixed at startup from `LEAKLENS_MODEL_PATH`; a request cannot select a model path (see §2, T4) |
| Uploaded archives (workspace) | `.xlsx` and similar containers | `upload_guard` + `archive.zip_summary`: rejects absolute/`..`/drive/UNC entries, symlinks, special files, encrypted entries, duplicate names, >1,500 members and >24 MiB expanded; 4 MiB upload cap |

### 1.3 What LeakLens never does

- It never imports or executes the code it scans.
- It never unpickles, extracts, or runs a scanned model or archive.
- It never opens a database or evaluates a SQL expression.
- It never sends dataset rows or full source text to an LLM; the AI and LLM
  layers receive finding metadata, schema metadata and sanitized excerpts only.
- It never writes outside the configured output root; every request-derived path
  goes through `paths.resolve_within`.

---

## 2. Threat model

Assets: (a) the integrity of LeakLens's own releases; (b) the confidentiality of
the user's data and source; (c) the integrity of the audit result a user relies
on; (d) the user's machine.

| # | Threat | Surface | Present control | Remaining gap |
|---|---|---|---|---|
| T1 | Zip-slip / decompression bomb in an uploaded workbook or archive | `upload_guard`, `archive`, readers, API, workspace, artifact intake | Shared `leaklens.archive` boundary rejects absolute/`..`/drive/UNC paths, symlinks, special files, encrypted entries, duplicate names, >4,096 members (1,500 in the upload guard), >24 MiB expanded for uploads (256 MiB local reads), 1,000:1 ratio above 8 MiB and nesting beyond 3 layers; 4 MiB/8 MiB upload caps and body middleware; archives are typed skips in the DL audit; streaming rejects compressed input | Only the container types wired to the boundary are walked; a new decoder must reuse `leaklens.archive`; limits are constants, not per-request options (6, M-S1) |
| T2 | Path traversal in upload names | `upload_guard.sanitize_filename` | Strips path components and NULs, caps length | — |
| T3 | Formula/CSV injection in exported reports | `report`, `sarif`, workspace export | Values are HTML-escaped; a test covers a malicious finding detail | A future spreadsheet export must neutralise cells beginning `= + - @` and quote per RFC 4180 before it ships |
| T4 | Malicious serialized model (pickle/RCE) | `/predict`; artifact intake | Scan path loads no pickle. `/predict` loads only the operator-configured path at startup and returns 422 for any request-selected model; the scan of a model file never deserializes it | The operator must trust the file named by `LEAKLENS_MODEL_PATH`; it is deliberately operator input, not a request input |
| T5 | Malicious image decoder payload | `images` extra (Pillow) | LeakLens preflight rejects oversized bytes, dimensions, pixels, frames and unsupported formats before decode; Pillow bomb warnings/errors are refusals | Video and multi-frame content beyond the frame cap are out of scope; limits are constants, not per-call options |
| T6 | Malicious `.pyc`/native payload in a scanned project | code scanner | Source is parsed, never imported or executed | Keep it that way: the artifact engine parses only |
| T7 | Prompt injection via scanned source or dataset text | `--llm`, `--ai-llm` | Only sanitized finding and group metadata is sent; never raw rows or full source; schema-validated reply; deterministic fallback; a versioned adversarial corpus proves containment | The guard is a finite denylist; novel paraphrases and homoglyphs can still bypass it (§6, M-S6) |
| T8 | Workspace exposure beyond localhost | `workspace` | Binds `127.0.0.1` by default and documents that any reachable client can read the workspace root | No authentication by design; `--host` remains an explicit, documented risk |
| T9 | Audit-result tampering / non-reproducibility | reports, manifests | Fingerprints, provenance records, artifact digests, deterministic scoring; opt-in audit manifest and stdlib-only offline `leaklens verify` | No signature or creator authentication; a deliberate rewrite can recompute the digest |
| T10 | Supply chain: dependency or action compromise | `pyproject.toml`, workflows | Dependabot, CodeQL, bandit, pip-audit, pip-licenses, SBOM generation, SHA-pinned GitHub Actions with version comments | A compromised dependency can still reach the environment before an advisory exists; no in-process sandbox |
| T11 | Accidental release of test corpora, benchmarks or fixtures | sdist/wheel | `bench_realworld` digest guard, `validate_release.py` allowlist, a `package` CI job that builds and validates both distributions on every pull request | — |
| T12 | Bad dependency pulled in by an optional extra | extras | Extras are small and pinned by major (`sqlglot>=25`, `pillow>=9.1`, …); the core range is capped where the AI layer was verified | No written dependency-admission checklist in the PR template (§6, M-S7) |

### 2.2 CodeQL triage history and current state

The 2026-11-09 scan reported **20 alerts** (1 `py/unsafe-deserialization`,
16 `py/path-injection`, 3 `py/stack-trace-exposure`). They were *reported
alerts*, not confirmed exploitable vulnerabilities. Dispositions came from
reading the source-to-sink path at each location, not from the alert text. They
grouped into five root causes:

| Group | Finding | Disposition and fix |
|---|---|---|
| G1 | `joblib.load` on a request-derived path (`api.py`) | Confirmed hazard class. `/predict` now loads a model fixed at startup from `LEAKLENS_MODEL_PATH`; a request-selected path gets 422 before any filesystem work. `tests/test_api_predict.py` proves it |
| G2 | Path injection through `WorkspaceManager.resolve` (10 alerts) | Traversal was already blocked; UNC/device paths could be resolved before rejection. `leaklens/paths.py:resolve_within` now refuses a foreign drive/anchor *before* `resolve()`, and `WorkspaceManager` delegates to it. `tests/test_paths.py` covers `..`, both separators, absolute paths, UNC/device paths, another drive and symlinks |
| G3 | Sinks fed by operator-supplied CLI/config paths | False positive (informational): the caller is the principal who can already read the file. Output-path containment is still enforced where config requires it |
| G4 | `ConfigError` text echoed to an HTTP client | Confirmed minor information disclosure. `/api/config` returns a fixed string and logs the detail server-side |
| G5 | Compare responses carrying exception provenance | Fixed in the Phase 14 audit: a fixed reason is returned and the detail is logged |

Rules that remain in force: no alert is dismissed without a written
source-to-sink analysis and a test that proves the containment or the refusal;
CodeQL stays configured without query exclusions or path filters; remediation
lands before new attack surface.

**Current state (read from the code-scanning API on 2026-12-09): 0 open alerts.**
The earlier alerts are `fixed`, not dismissed or suppressed. The disposition
record above is kept so the reasoning survives the person who did it.

Regression coverage required and present: containment tests for `..`, Windows
separators, absolute drive paths, UNC paths and symlinks; a refusal test for
pickle/joblib artifacts; an API test that error bodies never contain traceback
text; a scanner test that `scan_targets` cannot escape its root.

---

## 3. Trust boundaries in the architecture

Five boundaries, each with an owner and a rule.

1. **Untrusted bytes → parsed structure.** One intake module owns every decoder.
   Rules: extension *and* magic-byte validation, size/entry/pixel/depth budgets,
   format allowlist, no archive member written to disk, no macro or formula
   evaluation. Parsers are pure functions with typed errors. Every limit is
   recorded in the result so a report can state what was refused.
2. **Parsed structure → engine.** Engines never open user files directly; they
   receive validated references. This is what makes a vision or DL engine safe
   to add.
3. **Engine → score.** Findings only. No engine may write a score, a fingerprint
   or a baseline entry; `leakage.score()` remains the single scoring path.
4. **Result → AI.** Evidence ids and aggregate metadata only, never raw rows,
   never full source. The AI layer may not create findings or evidence, and a
   malformed reply is discarded.
5. **Result → user.** Every output states the detector set, versions, what was
   skipped and why. A result without that context is not shippable.

---

## 4. Serialized-artifact policy

LeakLens's artifact engine (Phase 16) inspects model files. The policy is
enforced in code, not merely described:

| Format | Allowed | Rule |
|---|---|---|
| JSON (sklearn coefficients, configs) | Yes | Parse with `json`; enforce depth/size caps; digest |
| `safetensors` | Yes | Parse the header and tensor index only; never map weights for execution |
| `GGUF`, ONNX (protobuf), `numpy .npy/.npz` | Yes, where implemented | Metadata-first; `allow_pickle=False` for numpy |
| Pickle (`pickle`, `joblib`, `torch.save` legacy) | **Metadata only, never executed** | Magic bytes are refused before any loader; the result is a finding/skip with a reason |
| `.pt`/`.pth`/`.bin` | Metadata only | `torch.load` is refused; the audit runs without PyTorch installed (AST-gated by `tests/_meta/test_no_torch_load.py`) |
| Encrypted or password-protected archives | Refuse | Recorded as a skip, never retried silently |

Rationale: an auditor that executes a user's serialized model becomes the
attack. LeakLens must be safe to point at a hostile artifact, and reporting
"this file is a pickle and I will not load it" is a legitimate audit result.

The AI model is not an exception to this rule. It is plain JSON, it is read
under a 64 KiB cap, and it is rebuilt by assigning recorded numbers to a fresh
estimator — never by unpickling (§9).

---

## 5. Reproducible releases and supply chain

Implemented today:

- Version in two places (`pyproject.toml`, `leaklens/__init__.py`) kept in sync by
  a test.
- `scripts/generate_sbom.py` writes a CycloneDX SBOM outside `dist/`, marked
  `complete` or `declared-only`.
- `scripts/validate_release.py` compares every wheel and sdist member against an
  explicit allowlist derived from `leaklens/**` and package data, failing on
  fixtures, corpora, caches, `graphify-out/` or `.phase5-bench.json`.
- A `package` CI job builds and validates both distributions on every pull
  request.
- GitHub Actions are referenced by full commit SHA with a version comment; the
  Dependabot workflow keeps them current.
- CI runs `bandit`, `pip-audit`, `pip-licenses` and CodeQL.
- Detectors and benchmarks are deterministic; benchmark corpora carry digest
  guards.

Documented, but an operational requirement rather than an enforced gate:

- The release checklist (version sync, green CI, artifact validation, SBOM,
  accurate changelog) is a human procedure. The automated parts above check
  pieces of it; the decision to tag and publish remains an explicit owner action.

Planned / not implemented:

- A signed or attested release and an authenticity-signed audit manifest. The
  current manifest proves content integrity and offline reproducibility, not
  authorship. It is unsigned by design until a signing key and a verification
  story exist.
- The dependency-admission checklist for new optional extras (§6, M-S7).

---

## 6. Hardening milestones

| Id | Milestone | Phase | Status |
|---|---|---|---|
| M-S0 | Security gate: triage and remediate the CodeQL alerts (G1–G5); one containment helper | 13 | **Complete.** 0 open alerts on 2026-12-09; `paths.py` owns containment; regression tests present; no alert dismissed or suppressed |
| M-S1 | Generalise intake into a decoder contract (magic bytes, budgets, refusal reasons) | 16 (artifacts), 17 (images) | **Complete for the existing intake.** The artifact half and the image half both ship; a new decoder must reuse the contract rather than add a parallel one |
| M-S2 | Serialized-artifact policy enforced in code | 16 | **Complete.** Pickle/`.pt` produce a refusal; safetensors/ONNX/JSON parse under caps; an AST check resolves direct and aliased `torch.load` imports |
| M-S3 | Audit manifest emitted by `assemble.py` + offline verifier (`leaklens verify`) | 18 | **Complete, unsigned by design.** Digest stable across identical runs; the verifier names a changed section or a missing/modified input |
| M-S4 | Release allowlist + SHA-pinned actions | 13 | **Complete and strengthened.** Wheel and sdist are validated; actions are SHA-pinned (ADR-026) |
| M-S5 | Image decode budgets | 17 | **Complete.** Per-file compressed bytes, side, pixel and frame limits before decode; one pixel budget shared by both splits; a refused image has a stable reason |
| M-S6 | Prompt-injection corpus | 18 | **Complete for the existing LLM layer, accepted with findings.** A 47-case corpus (32 attacks, 15 benign hard negatives) exercises both prompts with deterministic fake providers; the guard remains a finite denylist (see `PROMPT_INJECTION.md`) |
| M-S7 | Dependency admission rule | every phase | **Not implemented.** The PR template still has no dependency-admission checklist (licence, maintenance, install size, optional-extra placement, labelled test/benchmark). No phase has been blocked by it, but the gap is real |

Acceptance detail that still applies to a future decoder: every refusal path is a
typed skip with a reason; a hostile corpus produces no crash and no write; the
limit values are recorded in the result rather than silently applied.

---

## 7. What this strategy refuses

- Obfuscating, packing or bytecode-compiling LeakLens's own Python to "protect"
  it, and adding an obfuscation or packer tool as a dependency.
- Claiming any reverse-engineering resistance for a source-distributed MIT
  package.
- Running user code, models or datasets to "see what happens".
- Any network access in a default audit path. The only network paths are an
  explicitly configured remote `--llm` provider, an install command, or an
  MLflow run the operator starts.
- Presenting an audit manifest as a compliance certificate or a security
  guarantee.
- Adding a "security score" alongside the trust score. One score, one meaning,
  one path.

---

## 8. Honest residual risk

LeakLens cannot make an untrusted archive safe for every downstream consumer,
cannot detect a backdoored dependency by inspection, cannot guarantee that a
parsed file is benign, and cannot prevent a user from running `--host 0.0.0.0`
on an untrusted network. It can refuse, cap, record and report — and the
refused/capped cases must remain visible in the result rather than vanishing into
a log line.

The AI model adds one more honest limit: it is a small model over authored data,
its calibration does not transfer to the real-world holdout, and its artifact is
pinned to the scikit-learn minor that produced it. A different minor makes the
loader refuse the artifact and refit in memory; it does not make the loaded
numbers silently different (§9).

---

## 9. Model artifact provenance and regeneration

The shipped AI model is a development artifact, not a release artifact, and the
deterministic scanner remains authoritative. It still needs provenance because a
stale or tampered model would change what an opt-in user sees.

### 9.1 Provenance recorded in the artifact

`leaklens/ai/model.json` is plain JSON under a 64 KiB cap. It records:

| Field | Meaning |
|---|---|
| `schema_version` | `leaklens-ai-artifact-1` |
| `artifact_digest` | SHA-256 over the canonical payload (sorted keys, no NaN) |
| `model.version` | `MODEL_VERSION` (`leaklens-ai-p7-2026.11`) |
| `model.corpus_digest` | SHA-256 of the ordered train+validation corpus |
| `model.feature_catalogue_digest` | SHA-256 of the ordered model feature names |
| `model.library_version` | The scikit-learn version that fitted it |
| `model.scaler_mean`, `scaler_scale`, `coefficients`, `intercept`, `calibrator` | Fitted numbers, rebuilt into a fresh estimator |

On load the artifact is rejected unless the schema, digest, model version,
corpus digest, feature catalogue and scikit-learn **minor** all match the running
build. A mismatch is an `ArtifactError` with a reason; the runtime then fits the
frozen candidate in memory instead. Nothing from the file is executed.

### 9.2 Regeneration

Exact command, from the repository root, in an environment whose scikit-learn
minor matches the artifact:

```sh
python -m leaklens.ai.artifact
# wrote .../leaklens/ai/model.json (20422 bytes, sha256:41ba54a6...)
```

Inputs and settings: the authored development corpus in `leaklens/ai/corpus.py`
and its phase submodules; `_RANDOM_STATE = 0`; the frozen candidate
`logistic_regression_balanced`; grouped 5-fold cross-validation;
validation-only threshold; the locked test is imported only by the benchmark.
The artifact is deterministic: regenerating it on scikit-learn 1.9.1 reproduced
the committed file byte for byte (20,422 bytes, 0 differing bytes, identical
SHA-256).

Do not hand-edit coefficient numbers. A changed model is a regeneration, a
recorded digest, a re-run of `python -m leaklens.bench_ai`, and an updated
`docs/AI_BENCHMARK.md`. If an artifact is wrong, stale or tampered, the safe
action is to delete or regenerate it; the loader already refuses it and falls
back.

### 9.3 Dependency compatibility

`pyproject.toml` declares `scikit-learn>=1.3,<1.10`. The cap is a compatibility
safeguard, not decoration:

- scikit-learn 1.10 removed `LogisticRegression(penalty=...)`, which the
  benchmark's L1 candidate passes. On 1.10 the comparison path raises
  `TypeError`.
- The artifact records the minor that fitted it (1.9.1), so a 1.10 environment
  refuses it by design.
- The CLI wraps the whole `--ai` path in a boundary that prints
  "AI analysis unavailable; deterministic results are unchanged" and leaves
  findings, severity and exit code untouched. The canonical scoring path never
  depends on the AI layer.

A future widening is therefore a coordinated change, not a range edit: replace
the L1 constructor with the equivalent `l1_ratio=1.0` form (verified to produce
identical coefficients on 1.9 and 1.10), raise the floor to the release that
honours it, regenerate the artifact on the new target minor, and re-run the full
AI suite and `bench_ai` across the whole Python matrix. That work is not done
here; the cap stands until it is.

### 9.4 Incident response

1. A corrupt, stale or unexpected artifact is refused by the loader and does not
   reach a user. The reported reason is recorded; the deterministic result is
   unchanged.
2. If the committed artifact is wrong, regenerate it from the recorded corpus and
   seed, then confirm the new digest and `bench_ai` numbers.
3. If the corpus or feature catalogue changed, update their digests and the model
   version in the same change; a silent corpus change would invalidate the
   provenance record.
4. If a real exposure is suspected, follow `SECURITY.md`; do not patch numbers in
   place to make a check pass.

---

## 10. Data privacy and sensitive data

- Audit processing is local and offline by default. No telemetry is sent.
- Dataset audits and the AI layer use **metadata only** — column names, dtypes,
  target/group/time roles, aggregates — never row values.
- Reports and findings carry bounded evidence (paths, columns, counts, digests,
  detector names), not the rows behind them; the prompt-injection corpus asserts
  that instruction-like text is reported as evidence and never followed.
- An LLM provider is opt-in. When one is configured, only sanitized finding and
  group metadata is sent, and a malformed or unsafe reply is discarded in favour
  of the deterministic plan.
- The workspace has no client authentication and binds loopback by default. Put
  it behind an authenticating proxy before exposing it.
- Bug reports should reproduce with synthetic rows that keep the column names and
  the relationship; never attach private data.

---

## 11. Implemented vs documented vs planned vs not implemented

| Control | Status |
|---|---|
| One containment helper (`paths.resolve_within`) for request-derived paths | Implemented |
| Upload/archive budgets and typed refusals | Implemented |
| Pickle/`torch.load` refusal and AST gate | Implemented |
| Image decode budgets | Implemented |
| Audit manifest + offline `leaklens verify` | Implemented (unsigned) |
| Artifact digest, corpus/feature/library checks, safe fallback | Implemented |
| SHA-pinned actions, SBOM, wheel/sdist allowlist, `package` CI job | Implemented |
| CodeQL/bandit/pip-audit/pip-licenses | Implemented |
| Operator must trust the `LEAKLENS_MODEL_PATH` file | Documented operational requirement |
| Workspace must stay on loopback or behind an authenticating proxy | Documented operational requirement |
| Release checklist and explicit release authorization | Documented operational requirement |
| Signed releases / signed manifests / creator authentication | Planned, not implemented |
| Dependency-admission checklist in the PR template (M-S7) | Not implemented |
| In-process sandbox against a compromised dependency | Not implemented |
| Guarantee that a parsed artifact is benign | Not implemented (and not claimed) |

---

## 12. What LeakLens does not guarantee

- That a dataset, notebook, model or archive is safe to use elsewhere.
- That a dependency is free of a backdoor.
- That a clean audit means "no leakage"; it means nothing the supported
  detectors know how to check fired.
- That an audit manifest proves authorship or compliance.
- That the AI layer is correct, calibrated for a new domain, or authoritative.
  It is an opt-in, experimental prompt to inspect.
