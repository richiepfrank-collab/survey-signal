"""Browser tests: a review decision must only ever apply to the candidate on screen.

Run against the real frontend in headless Chromium. Skipped when Playwright is not
installed; set ``CHROMIUM_PATH`` to use an already-installed Chromium binary.
"""
import os
import socket
import threading
import time

import pytest
from test_pipeline import _gps_jpeg, upload_and_wait

from backend import detector
from backend.detector import Detection

sync_api = pytest.importorskip("playwright.sync_api")


@pytest.fixture
def server(tmp_path, monkeypatch):
    """Serve the app on a free local port, with a stand-in detector whose output is settable."""
    import uvicorn
    from fastapi.testclient import TestClient

    from backend import app as app_module

    monkeypatch.delenv("MINEMARK_AGL_M", raising=False)
    monkeypatch.delenv("MINEMARK_BASEMAP_URL", raising=False)
    confs = [0.9, 0.4]
    monkeypatch.setattr(detector, "get_model", lambda: None)
    monkeypatch.setattr(detector, "detect_image", lambda path, progress=None: [
        Detection(150 + 20 * i, 140, 170 + 20 * i, 160, conf=c, label="object")
        for i, c in enumerate(confs)])
    original = app_module.DATA_DIR
    app_module.configure(tmp_path / "session")

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    uv = uvicorn.Server(uvicorn.Config(app_module.app, host="127.0.0.1", port=port,
                                       log_level="warning"))
    thread = threading.Thread(target=uv.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not uv.started:
        assert time.monotonic() < deadline, "test server did not start"
        time.sleep(0.05)

    api = TestClient(app_module.app)

    def upload(name: str, detection_confs: list[float]) -> None:
        confs[:] = detection_confs
        path = _gps_jpeg(tmp_path / name, xmp={"RelativeAltitude": "+40.00",
                                               "GimbalYawDegree": "0.00"})
        assert upload_and_wait(api, path)["status"] == "done"

    yield f"http://127.0.0.1:{port}", api, upload
    uv.should_exit = True
    thread.join(timeout=10)
    app_module.configure(original)


@pytest.fixture
def page():
    with sync_api.sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH") or None)
        yield browser.new_page()
        browser.close()


def _set_threshold(page, value: float, refreshed_when: str) -> None:
    """Move the slider, then wait until the page text in ``refreshed_when`` appears."""
    page.eval_on_selector("#threshold", """(el, v) => {
        el.value = v; el.dispatchEvent(new Event('input', {bubbles: true})); }""", str(value))
    page.wait_for_function("t => document.querySelector('header').textContent.includes(t)",
                           arg=refreshed_when)


def _selected_conf(page) -> str:
    return page.text_content("#meta").split("conf ")[1].split(" ")[0]


def test_decision_follows_the_candidate_on_screen_after_the_list_changes(server, page):
    base, api, upload = server
    upload("first.jpg", [0.9, 0.4])
    page.goto(base)
    page.wait_for_function("document.getElementById('counts').textContent.includes('pending: 2')")
    page.keyboard.press("ArrowRight")
    assert _selected_conf(page) == "0.90"
    on_screen = page.get_attribute("#crop", "src").rsplit("/", 1)[1]

    # Another analyst adds imagery with a stronger candidate; any refresh re-sorts the list.
    upload("second.jpg", [0.95, 0.3])
    _set_threshold(page, 0.1, refreshed_when="pending: 4")
    assert _selected_conf(page) == "0.90"
    with page.expect_response(lambda r: "/status/" in r.url):
        page.keyboard.press("y")

    confirmed = [d["id"] for d in api.get("/api/detections").json()["detections"]
                 if d["status"] == "confirmed"]
    assert confirmed == [on_screen]


def test_hiding_the_selected_candidate_clears_the_review_panel(server, page):
    base, api, upload = server
    upload("first.jpg", [0.9, 0.4])
    page.goto(base)
    page.wait_for_function("document.getElementById('counts').textContent.includes('pending: 2')")
    page.keyboard.press("ArrowRight")
    page.keyboard.press("ArrowRight")
    assert _selected_conf(page) == "0.40"

    _set_threshold(page, 0.5, refreshed_when="1 pending below threshold")
    assert page.get_attribute("#crop", "src") is None
    assert "below the confidence threshold" in page.text_content("#meta")
    page.keyboard.press("y")  # nothing is selected, so nothing may be recorded
    page.wait_for_timeout(300)
    assert api.get("/api/audit").json()["review_log"] == []


def test_counts_include_hidden_pending_and_p_skips_reviewed_candidates(server, page):
    base, _api, upload = server
    upload("first.jpg", [0.9, 0.8, 0.7, 0.2])
    page.goto(base)
    page.wait_for_function("document.getElementById('counts').textContent.includes('pending: 4')")
    _set_threshold(page, 0.5, refreshed_when="1 pending below threshold")
    assert "pending: 4" in page.text_content("#counts")  # totals ignore the threshold

    page.keyboard.press("ArrowRight")
    page.keyboard.press("ArrowRight")
    assert _selected_conf(page) == "0.80"
    with page.expect_response(lambda r: "/status/" in r.url):
        page.keyboard.press("n")
    assert _selected_conf(page) == "0.70"  # a decision advances to the next candidate
    page.keyboard.press("p")  # wraps round to 0.90
    assert _selected_conf(page) == "0.90"
    page.keyboard.press("p")  # skips the rejected 0.80
    assert _selected_conf(page) == "0.70"

    for _ in range(2):
        with page.expect_response(lambda r: "/status/" in r.url):
            page.keyboard.press("y")
        page.keyboard.press("p")
    assert "Lower it to review the rest" in page.text_content("#meta")
    assert "pending: 1" in page.text_content("#counts")


def test_upload_returns_at_once_and_shows_tile_progress_until_candidates_arrive(
        server, page, tmp_path, monkeypatch):
    base, _api, _upload = server
    release = threading.Event()

    def slow_detector(path, progress=None):
        progress(1, 4, 0)
        assert release.wait(timeout=20), "test never released the job"
        progress(4, 4, 2)
        return [Detection(190, 140, 210, 160, conf=0.8, label="object")]

    monkeypatch.setattr(detector, "detect_image", slow_detector)
    page.goto(base)
    page.set_input_files("#files", str(_gps_jpeg(tmp_path / "ortho.jpg")))
    page.click("#uploadBtn")

    page.wait_for_function("document.getElementById('jobs').textContent.includes('1/4 tiles')")
    assert page.get_attribute("#jobs progress", "max") == "4"
    assert page.is_enabled("#uploadBtn")  # the request has returned; the job runs on
    assert "ortho.jpg" in page.text_content("#jobs")

    release.set()
    page.wait_for_function("document.getElementById('counts').textContent.includes('pending: 1')")
    page.wait_for_function("document.getElementById('jobs').textContent === ''")
    assert _selected_conf(page) == "0.80"  # the new candidate is put up for review


@pytest.mark.parametrize("width", [1400, 900])
def test_map_fits_the_window_and_no_broken_image_shows_before_selection(server, page, width):
    base, _api, upload = server
    upload("first.jpg", [0.9])
    page.set_viewport_size({"width": width, "height": 700})
    page.goto(base)
    page.wait_for_function("document.getElementById('counts').textContent.includes('pending: 1')")
    box = page.locator("#map").bounding_box()
    assert box["y"] + box["height"] <= 700 + 1  # the header may wrap; the map must not overflow
    assert page.evaluate("document.scrollingElement.scrollHeight") <= 700 + 1
    assert not page.is_visible("#crop")  # nothing selected: no broken-image placeholder
    page.keyboard.press("ArrowRight")
    assert page.is_visible("#crop")
