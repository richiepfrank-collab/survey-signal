"""Print the GitHub release for the current version as JSON, or refuse if it is not ready.

Used by .github/workflows/release.yml. The version comes from ``backend/__init__.py`` and the
text from ``docs/release-vX.Y.Z.md``, whose first line is the title. Standard library only.

    python scripts/release_notes.py COMMIT_SHA
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Every release must repeat this; see the hard constraints in AGENTS.md.
REQUIRED = "never declares land safe"
_OWN_LINE = re.compile(r"\s*(#|[-*] |\d+\. |\||>)")  # headings, list items, tables, quotes


def unwrap(text: str) -> str:
    """Join wrapped lines: GitHub shows every line break in release notes."""
    lines: list[str] = []
    code = False
    for line in text.split("\n"):
        fence = line.lstrip().startswith("```")
        starts = code or fence or not line.strip() or _OWN_LINE.match(line)
        previous = lines[-1] if lines else ""
        closed = not previous.strip() or previous.lstrip().startswith(("#", "|", "```"))
        if starts or closed:
            lines.append(line)
        else:
            lines[-1] += " " + line.strip()
        code ^= fence
    return "\n".join(lines).strip() + "\n"


def build(root: Path, commit: str) -> dict:
    """The request body for GitHub's "create a release"; ValueError says what is missing."""
    found = re.search(r'^__version__ = "(\d+\.\d+\.\d+)"$',
                      (root / "backend" / "__init__.py").read_text(encoding="utf-8"),
                      re.MULTILINE)
    if not found:
        raise ValueError("backend/__init__.py has no version of the form X.Y.Z")
    tag = f"v{found[1]}"
    notes = root / "docs" / f"release-{tag}.md"
    if not notes.is_file():
        raise ValueError(f"docs/{notes.name} does not exist: write the release notes first")
    title, _, body = notes.read_text(encoding="utf-8").partition("\n")
    if title != f"# Survey Signal {tag}":
        raise ValueError(f'docs/{notes.name} must start with "# Survey Signal {tag}", not "{title}". '
                         "Notes still marked as a draft are not published")
    body = unwrap(body)
    if REQUIRED not in body:
        raise ValueError(f'docs/{notes.name} must say that Survey Signal "{REQUIRED}"')
    return {"tag_name": tag, "target_commitish": commit, "name": title.removeprefix("# "),
            "body": body, "draft": False, "prerelease": False, "make_latest": "true"}


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: release_notes.py COMMIT_SHA", file=sys.stderr)
        return 2
    try:
        print(json.dumps(build(ROOT, argv[0])))
    except ValueError as exc:
        print(f"Not released: {exc}.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
