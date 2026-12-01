# Reporting a result you disagree with

LeakLens is built to be argued with. Every finding carries the evidence it was
computed from, so a reviewer can reject it without re-running anything. This page
says where to send that disagreement, what a useful report contains, and how
reports are ranked.

Nothing here asks for your data. There is no telemetry, no upload and no account.

## Which route

| Situation | Route |
|---|---|
| A finding is wrong | [False positive](https://github.com/eyadstein/leaklens/issues/new?template=false_positive.md) |
| A leak was not reported | [Missed leakage](https://github.com/eyadstein/leaklens/issues/new?template=missed_leakage.md) |
| Crash, wrong exit code, unreadable output | [Bug report](https://github.com/eyadstein/leaklens/issues/new?template=bug_report.md) |
| Slow scan, memory pressure, a limit refusal | [Performance](https://github.com/eyadstein/leaklens/issues/new?template=performance.md) |
| A kind of leakage no rule covers yet | [Detector idea](https://github.com/eyadstein/leaklens/issues/new?template=leak_idea.md) |
| "How do I read this finding?" | [Discussions](https://github.com/eyadstein/leaklens/discussions) |
| A security defect | [SECURITY.md](../SECURITY.md) — privately, never in an issue |

## What makes a report reproducible

Six facts turn an opinion into a test case:

1. `leaklens --version`, and `leaklens doctor` if the install is in doubt.
2. The exact command, with every flag.
3. The input shape: rows, columns, dtypes, and the target and group names.
4. What you expected.
5. What happened instead, pasted rather than paraphrased.
6. Whether it happens every run (a deterministic result is a deterministic
   defect; a changing one points at sampling or an unseeded split).

A few synthetic rows are enough. Replace real values, keep the column names and
dtypes. Never attach data you are not allowed to publish.

## Verified defect, expectation, or request

| Category | Definition | What happens |
|---|---|---|
| Verified defect | Reproducible on the reported version with the reported command, and the output contradicts documented behaviour | Becomes a regression case and is prioritised below |
| Expectation gap | The tool behaves as designed, but the design was not obvious from the output or the docs | Documentation or message change; the docs usually win |
| Unsupported request | A capability the project does not claim, or a detector for a pattern with no measurable signal | Stays open as a labelled idea; no promise of a date |
| Not reproducible | The report cannot be reproduced from its own contents | One round of questions, then closed as `question` if it stays unanswerable |

A false positive that turns out to be a legitimate finding is a good outcome: the
report becomes a benchmark case for the *next* reader who doubts it.

## How reports are ranked

Four factors, in this order:

| Factor | Question |
|---|---|
| Severity of effect | Does it change a score, an exit code, or a result a user acts on? |
| Reproducibility | Does the report contain everything needed to reproduce it today? |
| Reach | Does it affect one schema, one format, or every user? |
| Cost | Is the fix a message, a rule, or a new engine? |

| Band | Meaning | Examples |
|---|---|---|
| P0 | Data or CI correctness is wrong, or a supported install fails | a leak that is reported as clean; exit 1 on a valid scan; a wheel that will not install |
| P1 | A scored finding is wrong or missing on a common pattern | false positive on a scored detector; a supported preprocessing call missed |
| P2 | Diagnostic or message defect, or a narrow scored case | confusing evidence text; a rare dialect |
| P3 | Idea, enhancement, or documentation gap | a new detector; a docs index |

Two rules override the bands:

- A wrong **exit code** outranks a wrong **message**. The exit code is the
  contract CI depends on.
- A **false positive on a scored detector** outranks **any new detector**. A
  detector that cries wolf costs more trust than a missing rule costs coverage.

The severity printed on a finding is not the priority of the report. A `low`
finding that fires on every clean dataset is more urgent than a `high` finding
that is correct.

## Running a real-world test

External testing is how "works on the fixtures" becomes "works on someone else's
data". The protocol is small on purpose:

1. Five to ten people, each with their own dataset or notebook, none of them the
   maintainer.
2. Each session follows the same six tasks, in order:
   install; scan a `.py` folder; audit a CSV; read one finding aloud and say
   whether it is right; apply the suggested fix and re-run; wire the exit code
   into CI.
3. Record, per task: completed / blocked, the exact command, the time it took, and
   the first thing that confused the participant. Do not record their data.
4. Aggregate only: task completion counts and the friction list. Attribute a
   quote to a person only with their permission, and never invent one.
5. Public datasets may be used only when their licence allows the use and any
   redistribution; otherwise the participant uses their own data and reports the
   shape only.

The result is a list of friction points with a command attached to each — not a
satisfaction score.

## What this program will never do

- No dataset upload, no telemetry, no analytics, no session recording.
- No request for confidential data, and no request to weaken a licence.
- No fabricated tester, testimonial or benchmark number.
- No scheduled follow-up disguised as a measurement that happened.

See [ADOPTION.md](ADOPTION.md) for the numbers this feeds and
[REVIEW_GUIDE.md](REVIEW_GUIDE.md) for how labelled corpus cases are reviewed.
