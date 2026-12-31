import shutil
import subprocess
import sys
from pathlib import Path

from pytest import fixture, mark

repository = Path(__file__).parent.parent


@fixture
def set_version(tmp_path):
    """Runs scripts/set_version.py on a copy of Cargo.toml."""
    (tmp_path / "scripts").mkdir()
    shutil.copy(repository / "scripts" / "set_version.py", tmp_path / "scripts")
    shutil.copy(repository / "Cargo.toml", tmp_path)

    def run(tag):
        script = str(tmp_path / "scripts" / "set_version.py")
        result = subprocess.run([sys.executable, script, tag], check=False, capture_output=True, text=True)
        return result, (tmp_path / "Cargo.toml").read_text(encoding="utf-8")

    return run


@mark.parametrize("tag, version", [("1.2.3", "1.2.3"), ("v1.2.3", "1.2.3"), ("1.2.3-rc.1", "1.2.3-rc.1")])
def test_tag_is_written_as_the_version(set_version, tag, version):
    before = (repository / "Cargo.toml").read_text(encoding="utf-8")
    result, after = set_version(tag)
    assert result.returncode == 0
    assert result.stdout.strip() == version
    changed = [new for old, new in zip(before.splitlines(), after.splitlines()) if old != new]
    assert changed == [f'version = "{version}"']


@mark.parametrize("tag", ["", "0.1", "release-1.2.3", "1.2.3.4"])
def test_tag_that_is_not_a_version_is_refused(set_version, tag):
    before = (repository / "Cargo.toml").read_text(encoding="utf-8")
    result, after = set_version(tag)
    assert result.returncode != 0
    assert "is not a release version" in result.stderr
    assert after == before
