"""The scikit-learn range stops where the AI layer was last verified.

scikit-learn 1.10 removed ``LogisticRegression(penalty=...)``, which
``leaklens/ai/learned.py`` passes for its L1 candidate. Without an upper bound,
CI resolves 1.10 on the newest interpreter and 67 tests fail (run 48379279131).
The same cap keeps the checked-in model artifact reproducible, so raising it
requires regenerating that artifact, not just editing this string.
"""

from __future__ import annotations

import sys
from pathlib import Path

if sys.version_info < (3, 11):
    import tomli as tomllib
else:
    import tomllib

ROOT = Path(__file__).resolve().parents[2]


def _specifier() -> str:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = [d.replace(" ", "") for d in data["project"]["dependencies"]]
    return next(d for d in deps if d.startswith("scikit-learn"))


def test_scikit_learn_is_capped_below_the_release_that_dropped_penalty():
    assert "<1.10" in _specifier()
