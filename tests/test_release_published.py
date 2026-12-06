"""The index pre-check that makes a retried publish safe.

Every case runs against a local HTTP server, so nothing touches PyPI and no
package is uploaded.
"""

import functools
import hashlib
import http.server
import io
import json
import tarfile
import threading
import zipfile
from pathlib import Path

import pytest

from scripts.check_published_release import classify, main
from scripts.validate_release import expected_members

VERSION = "0.13.0"


def _tree(root: Path) -> Path:
    (root / "leaklens").mkdir(parents=True)
    (root / "leaklens" / "__init__.py").write_text("", encoding="utf-8")
    (root / "leaklens" / "leakage.py").write_text("x = 1\n", encoding="utf-8")
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "leaklens-ml"\nversion = "{VERSION}"\n',
        encoding="utf-8",
    )
    (root / "MANIFEST.in").write_text("", encoding="utf-8")
    return root


def _members(tree: Path, *, sdist: bool = False) -> dict[str, bytes]:
    return {
        name: (tree / name).read_bytes() for name in expected_members(tree, sdist=sdist)
    }


def _wheel_bytes(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
        archive.writestr(
            f"leaklens_ml-{VERSION}.dist-info/METADATA",
            f"Metadata-Version: 2.1\nName: leaklens-ml\nVersion: {VERSION}\n",
        )
    return buffer.getvalue()


def _sdist_bytes(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        root = tarfile.TarInfo(f"leaklens_ml-{VERSION}")
        root.type = tarfile.DIRTYPE
        archive.addfile(root)
        for name, data in members.items():
            info = tarfile.TarInfo(f"leaklens_ml-{VERSION}/{name}")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def _build(tmp_path: Path, tree: Path) -> tuple[Path, Path]:
    wheel = tmp_path / f"leaklens_ml-{VERSION}-py3-none-any.whl"
    wheel.write_bytes(_wheel_bytes(_members(tree)))
    sdist = tmp_path / f"leaklens_ml-{VERSION}.tar.gz"
    sdist.write_bytes(_sdist_bytes(_members(tree, sdist=True)))
    return wheel, sdist


class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):  # noqa: ARG002 - silence the test server
        pass


@pytest.fixture
def index(tmp_path):
    root = tmp_path / "index"
    root.mkdir()
    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(_Quiet, directory=str(root))
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield root, f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def _publish(
    root: Path,
    base: str,
    wheel: bytes,
    sdist: bytes,
    *,
    wheel_digest: str | None = None,
    sdist_digest: str | None = None,
    extra: list[dict] | None = None,
) -> None:
    files = root / "files"
    files.mkdir(exist_ok=True)
    wheel_name = f"leaklens_ml-{VERSION}-py3-none-any.whl"
    sdist_name = f"leaklens_ml-{VERSION}.tar.gz"
    (files / wheel_name).write_bytes(wheel)
    (files / sdist_name).write_bytes(sdist)
    urls = [
        {
            "filename": wheel_name,
            "url": f"{base}/files/{wheel_name}",
            "digests": {"sha256": wheel_digest or hashlib.sha256(wheel).hexdigest()},
        },
        {
            "filename": sdist_name,
            "url": f"{base}/files/{sdist_name}",
            "digests": {"sha256": sdist_digest or hashlib.sha256(sdist).hexdigest()},
        },
        *(extra or []),
    ]
    target = root / "leaklens-ml" / VERSION
    target.mkdir(parents=True, exist_ok=True)
    (target / "json").write_text(
        json.dumps({"info": {"name": "leaklens-ml", "version": VERSION}, "urls": urls}),
        encoding="utf-8",
    )


def test_an_unpublished_version_is_safe_to_publish(tmp_path, index):
    _root, base = index
    tree = _tree(tmp_path / "src")
    wheel, sdist = _build(tmp_path, tree)

    assert classify(VERSION, wheel, sdist, tree, base) == (
        {"state": "absent", "version": VERSION},
        0,
    )


def test_the_same_content_already_published_is_identical(tmp_path, index):
    root, base = index
    tree = _tree(tmp_path / "src")
    wheel, sdist = _build(tmp_path, tree)
    _publish(root, base, wheel.read_bytes(), sdist.read_bytes())

    payload, code = classify(VERSION, wheel, sdist, tree, base)

    assert code == 0
    assert payload["state"] == "identical"
    assert payload["files"] == [wheel.name, sdist.name]


def test_a_crlf_working_tree_still_matches_the_published_lf_archive(tmp_path, index):
    root, base = index
    tree = _tree(tmp_path / "src")
    wheel, sdist = _build(tmp_path, tree)
    _publish(root, base, wheel.read_bytes(), sdist.read_bytes())
    # The Windows checkout the user actually has; the archive keeps LF.
    (tree / "leaklens" / "leakage.py").write_bytes(b"x = 1\r\n")

    payload, code = classify(VERSION, wheel, sdist, tree, base)

    assert (payload["state"], code) == ("identical", 0)


def test_a_different_package_member_is_a_conflict(tmp_path, index):
    root, base = index
    tree = _tree(tmp_path / "src")
    wheel, sdist = _build(tmp_path, tree)
    changed = _members(tree) | {"leaklens/leakage.py": b"x = 2\n"}
    _publish(
        root,
        base,
        _wheel_bytes(changed),
        _sdist_bytes(_members(tree, sdist=True)),
    )

    payload, code = classify(VERSION, wheel, sdist, tree, base)

    assert code == 1
    assert payload["state"] == "conflict"
    assert "leaklens/leakage.py" in payload["members"]


def test_an_extra_published_module_is_a_conflict(tmp_path, index):
    root, base = index
    tree = _tree(tmp_path / "src")
    wheel, sdist = _build(tmp_path, tree)
    extra = _members(tree) | {"leaklens/legacy.py": b"old = 1\n"}
    _publish(root, base, _wheel_bytes(extra), _sdist_bytes(_members(tree, sdist=True)))

    payload, code = classify(VERSION, wheel, sdist, tree, base)

    assert (payload["state"], code) == ("conflict", 1)
    assert "leaklens/legacy.py" in payload["members"]


def test_a_different_file_list_is_a_conflict(tmp_path, index):
    root, base = index
    tree = _tree(tmp_path / "src")
    wheel, sdist = _build(tmp_path, tree)
    _publish(
        root,
        base,
        wheel.read_bytes(),
        sdist.read_bytes(),
        extra=[
            {
                "filename": f"leaklens_ml-{VERSION}-cp312-cp312-win_amd64.whl",
                "url": f"{base}/files/other.whl",
                "digests": {"sha256": "0" * 64},
            }
        ],
    )

    payload, code = classify(VERSION, wheel, sdist, tree, base)

    assert (payload["state"], code) == ("conflict", 1)
    assert "expected" in payload["reason"]


def test_a_published_digest_mismatch_is_an_error(tmp_path, index):
    root, base = index
    tree = _tree(tmp_path / "src")
    wheel, sdist = _build(tmp_path, tree)
    _publish(root, base, wheel.read_bytes(), sdist.read_bytes(), wheel_digest="0" * 64)

    payload, code = classify(VERSION, wheel, sdist, tree, base)

    assert (payload["state"], code) == ("error", 2)
    assert "SHA-256" in payload["reason"]


def test_a_version_that_does_not_match_the_filenames_is_an_error(tmp_path, index):
    _root, base = index
    tree = _tree(tmp_path / "src")
    wheel, sdist = _build(tmp_path, tree)

    payload, code = classify("9.9.9", wheel, sdist, tree, base)

    assert (payload["state"], code) == ("error", 2)


def test_a_missing_local_distribution_is_an_error(tmp_path, index):
    _root, base = index
    tree = _tree(tmp_path / "src")
    wheel, sdist = _build(tmp_path, tree)

    payload, code = classify(VERSION, wheel.with_suffix(".missing"), sdist, tree, base)

    assert (payload["state"], code) == ("error", 2)


def test_main_writes_the_state_for_github(tmp_path, index, capsys):
    root, base = index
    tree = _tree(tmp_path / "src")
    wheel, sdist = _build(tmp_path, tree)
    _publish(root, base, wheel.read_bytes(), sdist.read_bytes())
    output = tmp_path / "github-output.txt"

    code = main(
        [
            "--version",
            VERSION,
            "--wheel",
            str(wheel),
            "--sdist",
            str(sdist),
            "--index-url",
            base,
            "--source-root",
            str(tree),
            "--github-output",
            str(output),
        ]
    )

    assert code == 0
    assert output.read_text(encoding="utf-8") == "state=identical\n"
    assert json.loads(capsys.readouterr().out)["state"] == "identical"
