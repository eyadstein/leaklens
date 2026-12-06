"""Report whether a version already exists on an index and matches this build.

The release workflow builds and validates the distributions, then asks this
script what the index already holds. It never uploads anything and never
overwrites: it only classifies the situation.

``state`` is one of:

* ``absent`` - the version is not published, so the upload may proceed;
* ``identical`` - the same package content is already published, so the upload
  must be skipped (a retry, or a release created after a tag publish);
* ``conflict`` - the version exists but its content differs, so publishing
  would replace a release that is not this one; the caller must fail;
* ``error`` - the index or a local distribution could not be read.

Exit codes are ``0`` for absent/identical, ``1`` for conflict and ``2`` for
error, so a shell ``set -e`` step fails loudly on anything but a clean result.

Identity is compared member by member, never by archive hash: ``python -m
build`` is not byte-reproducible, so a rebuild of the same tag legitimately
produces a different archive. Only packaged source members are compared; build
metadata that records the builder (``WHEEL``) is not part of release identity.
Downloaded files are checked against the SHA-256 digest the index publishes.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import tarfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.validate_release import (  # noqa: E402
    expected_members,
    logical_bytes,
    sdist_version,
    validate_metadata,
    wheel_version,
)

PROJECT = "leaklens-ml"
TIMEOUT = 30
MAX_ARTIFACT_BYTES = 64 * 1024 * 1024


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:  # noqa: S310
        return response.read(MAX_ARTIFACT_BYTES)


def _release_json(index_url: str, version: str) -> dict | None:
    """The index's JSON for one version, or ``None`` when it is not published."""
    url = f"{index_url.rstrip('/')}/{PROJECT}/{version}/json"
    try:
        return json.loads(_get(url))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise


def _local_members(
    wheel: Path, sdist: Path, source_root: Path
) -> tuple[dict[str, bytes], dict[str, bytes]]:
    """The package members of the freshly built wheel and sdist."""
    wheel_names = expected_members(source_root)
    with zipfile.ZipFile(wheel) as archive:
        present = set(archive.namelist())
        missing = [name for name in wheel_names if name not in present]
        if missing:
            raise ValueError(f"local wheel is missing {missing[0]}")
        wheel_members = {name: archive.read(name) for name in wheel_names}

    sdist_names = expected_members(source_root, sdist=True)
    prefix = f"leaklens_ml-{sdist_version(sdist)}/"
    sdist_members: dict[str, bytes] = {}
    with tarfile.open(sdist) as archive:
        for name in sdist_names:
            handle = archive.extractfile(prefix + name)
            if handle is None:
                raise ValueError(f"local sdist is missing {name}")
            sdist_members[name] = handle.read()
    return wheel_members, sdist_members


def _published_members(
    data: bytes, names, *, sdist: bool, version: str
) -> dict[str, bytes]:
    """The published members that ``names`` asks for; absent ones are omitted."""
    found: dict[str, bytes] = {}
    if sdist:
        prefix = f"leaklens_ml-{version}/"
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            for name in names:
                handle = archive.extractfile(prefix + name)
                if handle is not None:
                    found[name] = handle.read()
        return found
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        present = set(archive.namelist())
        for name in names:
            if name in present:
                found[name] = archive.read(name)
    return found


def _differing(local: dict[str, bytes], published: dict[str, bytes]) -> list[str]:
    return [
        name
        for name, content in local.items()
        if name not in published
        or logical_bytes(name, content) != logical_bytes(name, published[name])
    ]


def classify(
    version: str,
    wheel: Path,
    sdist: Path,
    source_root: Path,
    index_url: str,
) -> tuple[dict, int]:
    """Return ``(payload, exit_code)`` for the requested version."""
    if not wheel.is_file():
        return {"state": "error", "reason": f"{wheel} does not exist"}, 2
    if not sdist.is_file():
        return {"state": "error", "reason": f"{sdist} does not exist"}, 2
    if wheel_version(wheel) != version:
        return {"state": "error", "reason": f"{wheel.name} is not {version}"}, 2
    if sdist_version(sdist) != version:
        return {"state": "error", "reason": f"{sdist.name} is not {version}"}, 2

    try:
        local_wheel, local_sdist = _local_members(wheel, sdist, source_root)
    except (OSError, ValueError, zipfile.BadZipFile, tarfile.TarError) as exc:
        return {"state": "error", "reason": f"cannot read the local build: {exc}"}, 2

    try:
        release = _release_json(index_url, version)
    except (OSError, ValueError, urllib.error.URLError) as exc:
        return {"state": "error", "reason": f"cannot read the index: {exc}"}, 2
    if release is None:
        return {"state": "absent", "version": version}, 0

    files = [item for item in release.get("urls") or [] if item.get("filename")]
    expected = {wheel.name, sdist.name}
    if {item["filename"] for item in files} != expected:
        found = sorted(item["filename"] for item in files)
        return (
            {
                "state": "conflict",
                "version": version,
                "reason": f"the index holds {found}, expected {sorted(expected)}",
            },
            1,
        )

    downloaded: dict[str, bytes] = {}
    for item in files:
        try:
            data = _get(item["url"])
        except (OSError, urllib.error.URLError) as exc:
            return {
                "state": "error",
                "reason": f"cannot download {item['filename']}: {exc}",
            }, 2
        digest = (item.get("digests") or {}).get("sha256")
        if not digest or hashlib.sha256(data).hexdigest() != digest:
            return {
                "state": "error",
                "reason": f"{item['filename']} does not match its published SHA-256",
            }, 2
        downloaded[item["filename"]] = data

    wheel_data = downloaded[wheel.name]
    try:
        with zipfile.ZipFile(io.BytesIO(wheel_data)) as archive:
            metadata = archive.read(f"leaklens_ml-{version}.dist-info/METADATA")
            published_names = [
                name for name in archive.namelist() if not name.endswith("/")
            ]
        validate_metadata(metadata.decode("utf-8"), version)
    except (KeyError, UnicodeDecodeError, ValueError, zipfile.BadZipFile) as exc:
        return {"state": "error", "reason": f"published wheel is not valid: {exc}"}, 2

    differing = _differing(
        local_wheel,
        _published_members(wheel_data, local_wheel, sdist=False, version=version),
    )
    differing += _differing(
        local_sdist,
        _published_members(
            downloaded[sdist.name], local_sdist, sdist=True, version=version
        ),
    )
    extras = [
        name
        for name in published_names
        if ".dist-info/" not in name and name not in local_wheel
    ]
    if differing or extras:
        return {
            "state": "conflict",
            "version": version,
            "reason": "the published package content differs",
            "members": sorted(differing + extras)[:10],
        }, 1
    return {"state": "identical", "version": version, "files": sorted(expected)}, 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="version being published")
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--sdist", required=True, type=Path)
    parser.add_argument(
        "--index-url",
        default="https://pypi.org/pypi",
        help="PEP 691 JSON base URL, e.g. a local simulation server",
    )
    parser.add_argument(
        "--source-root",
        default=_ROOT,
        type=Path,
        help="checked-out tree that defines the expected package members",
    )
    parser.add_argument(
        "--github-output",
        default=None,
        help="file to append state=<state> to (GitHub's $GITHUB_OUTPUT)",
    )
    args = parser.parse_args(argv)

    payload, code = classify(
        args.version, args.wheel, args.sdist, args.source_root, args.index_url
    )
    print(json.dumps(payload, sort_keys=True))
    if args.github_output:
        with open(args.github_output, "a", encoding="utf-8") as handle:
            handle.write(f"state={payload['state']}\n")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
