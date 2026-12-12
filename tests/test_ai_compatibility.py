"""The optional AI layer fails clearly on an unsupported scikit-learn.

scikit-learn 1.10 removed ``LogisticRegression(penalty=...)``. The frozen
candidate is constructed eagerly, so before this guard a predictable version
mismatch surfaced as a raw ``TypeError`` during the fallback fit. The library
entry point must raise one actionable error and the CLI must keep the ordinary
scan working with its exit code unchanged.
"""

import pytest

from leaklens.ai import artifact, learned
from leaklens.cli import main

REQUIREMENT = "scikit-learn>=1.3,<1.10"


@pytest.fixture(autouse=True)
def _clear_model_cache():
    learned.reset_model_cache()
    yield
    learned.reset_model_cache()


@pytest.mark.parametrize(
    ("version", "supported"),
    [
        ("1.3.0", True),
        ("1.9.1", True),
        ("1.2.2", False),
        ("1.10.0", False),
        ("1.10.0rc1", False),
        ("2.0.0", False),
        ("not-a-version", False),
    ],
)
def test_supported_library_predicate(version, supported):
    assert artifact.library_supported(version) is supported


@pytest.mark.parametrize("version", ["1.2.2", "1.10.0", "2.0.0", "junk"])
@pytest.mark.parametrize("compare_candidates", [False, True])
def test_unsupported_library_raises_actionable_error(
    monkeypatch, version, compare_candidates
):
    monkeypatch.setattr(artifact, "library_version", lambda: version)
    with pytest.raises(RuntimeError) as excinfo:
        learned.get_model(compare_candidates=compare_candidates)
    message = str(excinfo.value)
    assert REQUIREMENT in message
    assert version in message
    assert "deterministic" in message


def test_ordinary_scan_survives_an_incompatible_ai(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(artifact, "library_version", lambda: "1.10.0")
    clean = tmp_path / "clean.py"
    clean.write_text("x = 1\n", encoding="utf-8")

    assert main(["--scan", str(clean), "--ai"]) == 0

    out, err = capsys.readouterr()
    assert "100/100" in out
    assert "No leakage found" in out
    assert "AI analysis unavailable" in err
    assert REQUIREMENT in err
    assert "TypeError" not in err
