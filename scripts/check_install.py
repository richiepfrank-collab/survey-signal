"""Check that an installed copy of Survey Signal starts and serves its page.

    python check_install.py FOLDER   # where the copy is installed; run it from outside the repository
"""
from __future__ import annotations

import sys
from pathlib import Path


def main(folder: str) -> int:
    from fastapi.testclient import TestClient

    import backend
    from backend.app import app

    if not Path(backend.__file__).resolve().is_relative_to(Path(folder).resolve()):
        print(f"Checked the wrong copy: {backend.__file__}", file=sys.stderr)
        return 1
    client = TestClient(app)
    for path, wanted in {"/": "Never treat unmarked ground as safe", "/vendor/leaflet/leaflet.js": "Leaflet",
                         "/vendor/leaflet/leaflet.css": "leaflet",
                         "/api/export/report": "NOT a clearance document"}.items():
        answer = client.get(path)
        if answer.status_code != 200 or wanted not in answer.text:
            print(f"{path}: status {answer.status_code}, or its text is missing", file=sys.stderr)
            return 1
    print(f"Survey Signal {backend.__version__} starts from {folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
