"""What the release workflow would publish, and when it must refuse."""
import json
import sys
from pathlib import Path

import pytest

from backend import __version__

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import release_notes

SAFE = "It never declares land safe."


def _project(tmp_path, notes, version="9.8.7"):
    (tmp_path / "backend").mkdir()
    (tmp_path / "backend" / "__init__.py").write_text(f'__version__ = "{version}"\n')
    (tmp_path / "docs").mkdir()
    if notes is not None:
        (tmp_path / "docs" / "release-v9.8.7.md").write_text(notes)
    return tmp_path


def test_a_release_takes_its_version_title_and_notes_from_the_project(tmp_path):
    release = release_notes.build(_project(
        tmp_path, f"# Survey Signal v9.8.7\n\nOne\nline.\n\n- a\n  b\n- c\n\n| x |\n| - |\n{SAFE}\n"), "abc")
    assert release["tag_name"] == "v9.8.7" and release["name"] == "Survey Signal v9.8.7"
    assert release["target_commitish"] == "abc" and not release["draft"]
    assert release["body"] == f"One line.\n\n- a b\n- c\n\n| x |\n| - |\n{SAFE}\n"


def test_code_blocks_keep_their_lines():
    text = "Run\nthis:\n```\npip install x\nminemark serve\n```\nThen\ngo.\n"
    assert release_notes.unwrap(text) == (
        "Run this:\n```\npip install x\nminemark serve\n```\nThen go.\n")


@pytest.mark.parametrize(("notes", "version", "says"), [
    (None, "9.8.7", "does not exist"),
    (f"# Survey Signal v9.8.7 (draft)\n\n{SAFE}\n", "9.8.7", "draft"),
    (f"# Survey Signal v9.8.6\n\n{SAFE}\n", "9.8.7", "must start with"),
    ("# Survey Signal v9.8.7\n\nNothing about safety.\n", "9.8.7", "never declares land safe"),
    (f"# Survey Signal v9.8.7\n\n{SAFE}\n", "9.8.7.dev1", "no version"),
])
def test_an_unready_release_is_refused(tmp_path, monkeypatch, capsys, notes, version, says):
    monkeypatch.setattr(release_notes, "ROOT", _project(tmp_path, notes, version))
    assert release_notes.main(["abc"]) == 1
    printed = capsys.readouterr()
    assert says in printed.err and not printed.out


def test_the_current_notes_give_a_release_or_a_reason(capsys):
    code = release_notes.main(["abc"])
    printed = capsys.readouterr()
    if code == 0:
        assert json.loads(printed.out)["tag_name"] == f"v{__version__}"
    else:  # between releases the next version's notes may be missing or a draft
        assert "Not released" in printed.err
