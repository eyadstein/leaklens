# Adoption baseline and growth strategy

**Status:** measured baseline, not a forecast. Every number below was read from a
public API on 2026-11-25 and is reproducible with the commands in
[Reproducing](#reproducing). Nothing here is an estimate of users, demand or
revenue.

The point of this document is to stop the project from confusing motion with
adoption. Downloads are not users, stars are not usage, forks are not
contributors, and a seeded backlog is not demand.

## Baseline

| Signal | Value (2026-11-25) | What it can mean | What it cannot mean |
|---|---:|---|---|
| Repository created | 2026-10-20 | The project is five weeks old. | That anyone outside it depends on it. |
| GitHub stars | 3 | A few people bookmarked it. | Usage. |
| Forks / network | 24 | Includes forks created to open a PR. | 24 independent users. |
| Watchers | 1 | The maintainer watches it. | Interest from a community. |
| Contributors (incl. anonymous) | 25 | Most are single-PR drive-by accounts. | A contributor community. |
| Open issues | 441 | A deliberately seeded backlog, not requests. | Demand, or a healthy triage state. |
| Closed issues | 163 | The backlog is being worked. | That outside users filed them. |
| `good first issue` / `help wanted` / `enhancement` / `bug` | 125 / 365 / 380 / 7 | Contribution paths exist at scale. | That they are all actionable today. |
| PyPI releases | 13 (`0.4.0` → `0.14.0`) | Fast iteration; `0.15.0`–`0.15.2` were uploaded 2026-12-05/07, after this snapshot. | Stability. |
| PyPI downloads, last day / week / month | 11 / 141 / 610 | Some automated installs plus a few humans. | 610 unique users. |
| GitHub views, last 14 days | 459 / 19 unique | Near-zero organic discovery. | A funnel. |
| GitHub clones, last 14 days | 1,755 / 234 unique | CI and bots clone far more than people. | 234 interested developers. |
| Top referrers | `github.com` 80, `typst.app` 5 | Almost no external referrer. | Any community traction. |
| Top paths | repo root 151, `/pulls` 55, `/commits/main` 28 | Visitors arrive from PR activity. | A documentation funnel. |

The release count and latest version in this table were corrected on 2026-12-09
from the PyPI JSON API, which lists 13 versions with files on 2026-11-25
(`0.4.0` → `0.14.0`). The row previously said 15 through `0.15.1`, but `0.15.1`
was uploaded 2026-12-05, after the snapshot date.

## Observation 2026-12-01 (after the launch announcement)

Read at 2026-12-01T20:05Z, the evening after
[Discussion #657](https://github.com/eyadstein/leaklens/discussions/657) was
published to Announcements. Only that one channel is live: LinkedIn, dev.to,
Hacker News and Reddit are prepared but unpublished, so a flat line here measures
the repository's own audience, not the campaign.

| Signal | 2026-11-25 | 2026-12-01 | Note |
|---|---:|---:|---|
| Stars | 3 | 3 | unchanged |
| Forks | 24 | 25 | 25 vs 3 stars is not 25 users |
| Watchers | 1 | 1 | the maintainer |
| Open issues | 441 | 442 | no external issue has ever been opened |
| Discussions / comments / reactions | 1 / 0 / 0 | 2 / 0 / 0 | the second discussion is ours |
| Views, 14 days | 459 / 19 unique | 336 / 21 unique | the window rolled forward |
| Clones, 14 days | 1,755 / 234 unique | 1,580 / 200 unique | CI and bots dominate |
| Referrers | `github.com` 80, `typst.app` 5 | `github.com` 60, `eyadstein.github.io` 1 | one click from the project site |
| PyPI, last day / week / month | 11 / 141 / 610 | unavailable (HTTP 429) | re-read in the 2026-12-15 measurement below |

Open PRs: one, from an outside contributor (`ci(release): validate citation
release date`, #652). Merged outside PRs do exist - for example #560, #561,
#562, #563 and #564 all merged on 2026-11-14 - but a merged drive-by patch is a
contribution, not evidence that its author installed the package, ran an audit
or uses the result. Corrected on 2026-12-10 from the pull-request API; the
earlier wording said no outside contribution had been merged, which the merge
history contradicts.

This is the reference point the 7-, 14- and 30-day follow-ups compare against.

## Release 2026-12-07 — 0.15.2

`leaklens-ml==0.15.2` was published on 2026-12-07 from
`ee2e899337a2246aeb682fc7ae8e2502417dcd58` by the release workflow (run
[47846006001](https://github.com/eyadstein/leaklens/actions/runs/47846006001)).
It carries the declared-time-column fix from 0.15.1's known false positive.

The baseline above is a dated snapshot and is left as measured. A release is
not adoption: no invitation has been sent, no external person has installed
0.15.2, and no independent audit exists. Only the follow-up measurements below
may change those numbers, and only for something that actually happened.

## Next measurement - 2026-12-15 (PENDING)

The next scheduled point is **2026-12-15**, one week after the 0.15.2 release
and inside the article-publication window. It is **not yet due** as of
2026-12-09, so this section records a procedure, not a result. Mark it `PENDING`
until the run actually happens; do not fill in a number in advance.

### Procedure (runs once, unchanged on the day)

1. Record the measurement timestamp in UTC and the exact window each source
   covers. GitHub traffic is a rolling 14 days; PyPI/pypistats are day/week/month
   and are not aligned to the GitHub window.
2. `gh api repos/eyadstein/leaklens/traffic/views` — 14 days, count and uniques.
3. `gh api repos/eyadstein/leaklens/traffic/clones` — 14 days, count and uniques.
4. `gh api repos/eyadstein/leaklens/traffic/popular/referrers` — every referrer,
   including `eyadstein.github.io` and article hosts.
5. `gh api repos/eyadstein/leaklens/traffic/popular/paths` — does traffic reach
   `docs/FIRST_RUN.md`, the tutorial or the demo, or is it still `/pulls`?
6. `gh api repos/eyadstein/leaklens` — stars, forks, watchers, open issues.
7. `https://pypistats.org/api/packages/leaklens-ml/recent` — day / week / month.
   A `429` is `UNAVAILABLE`, not zero.
8. `gh issue list --state all --search 'created:>=2026-12-07'` and
   `gh pr list --state all --search 'created:>=2026-12-07'` — did any outside
   person open anything? This is the closest available proxy for independent
   use, and it is still not proof of an install.
9. Article analytics for dev.to / Medium / LinkedIn — only if the platform shows
   views to the author. Otherwise mark `UNAVAILABLE`; do not infer views from
   likes or shares.
10. Search for a public, independent mention that links to the repository or
    quotes a finding. Record the URL if one exists; record "none found" if not.

### Record format

One row per metric. The `kind` column is mandatory because these values are not
interchangeable.

| Metric | Window | Source | Value | Timestamp (UTC) | kind | Limitation |
|---|---|---|---:|---|---|---|
| Repository views | 14 days | `traffic/views` | | | view | Includes bots and the maintainer |
| Unique repository visitors | 14 days | `traffic/views` | | | unique visitor | Not a person; shared IPs collapse |
| Clones | 14 days | `traffic/clones` | | | clone | CI and automation dominate |
| Unique cloners | 14 days | `traffic/clones` | | | unique cloner | Not a developer |
| PyPI downloads | day/week/month | pypistats | | | download | Mirrors and automation included |
| External referrers | 14 days | `traffic/popular/referrers` | | | referral | A click, not a conversion |
| Confirmed independent installs | — | no source | `UNAVAILABLE` | | install | Cannot be measured from public data |
| Confirmed independent audits | — | no source | `UNAVAILABLE` | | audit | Requires a user to report one |
| Actual user feedback | — | issues/discussions | | | feedback | Absence is not zero usage |

### Comparison rules

- Compare like windows only: 14 days against 14 days, month against month.
- Compare against the dated baseline above, not against a moving memory of it.
- State the delta and the window in the same sentence. A count without a window
  is not a measurement.
- If a source was unavailable at either endpoint, mark the comparison
  `UNVERIFIED` rather than computing a delta across a gap.

### Conclusions that cannot be drawn

- Downloads are not users, and a download spike is not adoption.
- Stars and forks are not usage; forks include PR branches.
- A referrer click is not a conversion.
- A flat line is not a failed campaign when an article was never measured or a
  source was unavailable.
- No independent audit or testimonial may be claimed unless a real one is
  recorded with a URL.

## First-run tutorial (added after the December baseline)

The "no tutorial that starts from a failing CI run" gap in the first-run audit
below is now closed by [CI_LEAKAGE_TUTORIAL.md](CI_LEAKAGE_TUTORIAL.md). Its
commands were reproduced against the published `0.15.2`, not read from the
docs. The gap stays recorded here rather than being rewritten, so the history of
the audit remains visible.

## First-run audit

Observed, from the repository:

- `pip install --upgrade leaklens-ml` has no mandatory extras and supports
  Python 3.10+; the README quick start then runs `leaklens --scan .`.
- There is a planted-leak demo (`examples/make_demo.py` → `leaklens demo.csv
  --target is_fraud`), a walkthrough notebook, and an advanced-example script.
- The documented output includes the trust score, the finding, the severity and
  the exit code, so the first run explains itself.
- Optional engines are opt-in and named by extra (`[sql]`, `[yaml]`, `[images]`,
  `[app]`, `[api]`), and a missing extra raises `ImportError` naming it.
- Integrations that exist today: GitHub Action, pre-commit hook, Docker/Compose,
  FastAPI app, Streamlit UI, SARIF, HTML report.
- The docs site is live at <https://eyadstein.github.io/leaklens/> and is built
  from `docs/` on `main`; CI runs `scripts/build_site.py --check`.

Gaps that a new user meets before they meet the product, re-checked on
2026-12-01 against the released 0.14.0:

1. ~~The quick start does not show what a *clean* scan looks like.~~ **Closed.**
   The README shows the same table before and after the fix, and
   `leaklens examples/data/clean_transactions.csv` prints `100/100` and exits 0
   (reproduced in a clean virtualenv, not taken from the docs).
2. ~~There is no single page that says which detector to use for which
   artifact.~~ **Closed.** The docs site carries a "Which audit should I run?"
   section that maps artifact to command.
3. ~~**Open.** The generated site has no tutorial that starts from a failing CI run
   and ends at a passing one, which is the workflow the exit code is designed
   for.~~ **Closed.** [CI_LEAKAGE_TUTORIAL.md](CI_LEAKAGE_TUTORIAL.md) walks from a
   red `target_leakage` run to a green one using only released `0.15.2`
   behaviour; every command was reproduced in a clean virtual environment.

## Discovery audit

- PyPI summary, keywords and GitHub topics are present and specific
  (`data-leakage`, `machine-learning`, `mlops`, `static-analysis`).
- PyPI metadata carried only a Python-3 classifier and no changelog/source URL
  until this phase; the patch adds `Development Status :: 4 - Beta`, explicit
  3.10-3.12 classifiers, and `Changelog`/`Source` project URLs. They are visible
  on `0.15.0` and later; `0.14.0` predates them.
- The README leads with the problem ("find data leakage before it inflates your
  metrics") rather than a feature list, and ships Arabic and Japanese
  translations.
- Search discoverability cannot be measured honestly here: no data source in this
  repository records impressions or search ranking, so no claim is made.

## Contribution surface

- Three issue templates (`bug_report`, `leak_idea`, `release_checklist`), a PR
  template, `CONTRIBUTING.md` with an explicit verify list, and a claiming rule.
- 125 open `good first issue` items is more than a new contributor can navigate.
  The useful number is not 125; it is whether the first three are correct,
  self-contained and still unfixed.
- Review latency is not measured. Do not claim a 48-hour SLA until a sample of
  outside PRs supports it.

## Growth strategy

Four bets, ordered by expected effect per unit of maintainer time. Each has a
signal and a falsifier, so a bet can lose.

### 1. Make the first five minutes undeniable

Improve the quick start so a newcomer sees a real leak, the fix, and a passing
re-run in one page, then the same thing in CI. Add a "clean scan looks like this"
example so silence is interpretable.

- **Signal:** the quick start is executed in CI on every push, and the docs page
  is the top non-repository path in the 14-day traffic report.
- **Falsified if:** after four weeks, views on the tutorial page stay in single
  digits and no issue references it.

### 2. Publish one real case study instead of ten feature claims

Use a real, legally reusable notebook from the reviewed corpus. Show the finding,
the evidence, the human verdict and the corrected pipeline. Redact where needed.

- **Signal:** a reviewer outside the project reproduces the case and the finding
  on the recorded commit.
- **Falsified if:** the case cannot be published under its licence, or the
  detector does not reproduce on the recorded commit.

### 3. Meet teams where they already run

The GitHub Action and pre-commit hook exist. The Action now carries `path`,
`fail-under`, `baseline`, `fail-on-new` and `sarif`, so the documented adoption
path — record the findings you have reviewed, then fail only on new ones — is
reachable from CI without a hand-written `run:` step, and a code-scanning upload
can follow the scan. The README shows the copy-paste workflow, including the
`security-events: write` permission the upload needs and the fact that
`--write-baseline` exits `1` when it records a high finding. The `baseline`,
`fail-on-new` and `sarif` inputs are unreleased, so they need `@main` until the
next tag. One integration that works beats five adapters that are announced.

- **Signal:** an external repository uses the Action and links back.
- **Falsified if:** no external usage appears after the docs and a single
  announcement, and the Action's own example is the only one in the wild.

### 4. Keep the backlog honest

Do not grow the issue count to look mature. Triage to a small set of
well-specified, currently-actionable issues; archive the rest into a labelled
backlog that does not pretend to be demand. The 700-issue program is a
maintenance tool, not a growth metric.

- **Signal:** the first page of `good first issue` contains only issues that are
  reproducible, scoped and unfixed; median age of open bugs falls.
- **Falsified if:** the open-issue count keeps rising while external engagement
  stays flat.

### What we will not do

No purchased stars, no fabricated testimonials or user counts, no mass-posting to
communities, no claiming a precision number the corpus cannot support, and no
download or fork number presented as a user count.

## Reproducing

```sh
gh api repos/eyadstein/leaklens --jq '{stars:.stargazers_count,forks:.forks_count,watchers:.subscribers_count,open_issues:.open_issues_count,created_at}'
gh api repos/eyadstein/leaklens/traffic/views
gh api repos/eyadstein/leaklens/traffic/clones
gh api repos/eyadstein/leaklens/traffic/popular/referrers
curl -s https://pypi.org/pypi/leaklens-ml/json | python -c "import json,sys;d=json.load(sys.stdin);print(d['info']['version'],len(d['releases']))"
curl -s https://pypistats.org/api/packages/leaklens-ml/recent
```

Traffic endpoints need push access and only cover 14 days; PyPI and pypistats are
public. Re-read all of them before quoting a number in public.
