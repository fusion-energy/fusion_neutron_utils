"""Write a release's version into Cargo.toml, from its tag.

    python scripts/set_version.py 0.6.0

The publish workflow runs this before building, with the release's tag, so the
wheels carry the version the tag names: they take it from
``[workspace.package].version`` (``dynamic = ["version"]`` in pyproject.toml). Nothing is committed back, and
nobody has to bump Cargo.toml before a release. Cargo.lock is left alone; cargo
updates the entries of this repository's crates in it when it builds.

The tag is ``X.Y.Z``, with an optional leading ``v`` and an optional SemVer
pre-release (``0.6.0-rc.1``). Anything else is refused: a tag that is not a
version would otherwise build wheels nobody can install by that name.
"""

import re
import sys
from pathlib import Path

CARGO_TOML = Path(__file__).resolve().parent.parent / "Cargo.toml"
VERSION = re.compile(r"\d+\.\d+\.\d+(-[0-9A-Za-z.-]+)?")
# The only `version =` at the start of a line: [workspace.package]'s. The checkout on
# Windows runners has CRLF line endings, so the line may end in \r.
VERSION_LINE = re.compile(r'^version = "[^"]*"(?=\r?$)', re.MULTILINE)


def main(argv: list[str]) -> None:
    """Check the tag given on the command line and write it as the version."""
    if len(argv) != 2:
        raise SystemExit(f"usage: {argv[0]} <tag or version, e.g. 0.6.0>")
    tag = argv[1].strip()
    version = tag.removeprefix("v")
    if not VERSION.fullmatch(version):
        raise SystemExit(
            f"'{argv[1]}' is not a release version: expected X.Y.Z, optionally "
            "with a leading v or a pre-release suffix such as -rc.1"
        )
    # newline="" keeps the file's own line endings on Windows runners.
    with open(CARGO_TOML, encoding="utf-8", newline="") as file:
        text = file.read()
    if len(VERSION_LINE.findall(text)) != 1:
        raise SystemExit("expected exactly one top-level 'version =' line in Cargo.toml")
    with open(CARGO_TOML, "w", encoding="utf-8", newline="") as file:
        file.write(VERSION_LINE.sub(f'version = "{version}"', text))
    print(version)


if __name__ == "__main__":
    main(sys.argv)
