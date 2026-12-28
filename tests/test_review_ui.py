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
    monkeypatch.setenv("MINEMARK_LEVEL_GROUND", "1")
    monkeypatch.delenv("MINEMARK_BASEMAP_URL", raising=False)
    confs = [0.9, 0.4]
    monkeypatch.setattr(detector, "SECOND_MODEL_PATH", None)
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


def test_candidates_below_the_usual_cutoffs_can_still_be_shown(server, page):
    base, _, upload = server
    upload("first.jpg", [0.9, 0.03])  # possible with a cut-off set below 0.05
    page.goto(base)
    page.wait_for_function("document.getElementById('counts').textContent.includes('pending: 2')")
    assert "1 pending below threshold" in page.text_content("header")
    _set_threshold(page, 0, refreshed_when="pending: 2")
    page.wait_for_function(
        "!document.querySelector('header').textContent.includes('below threshold')")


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


def test_size_filter_hides_only_pending_of_known_size_and_says_how_many(
        server, page, tmp_path, monkeypatch):
    base, api, _upload = server
    # 40 m up with a 24 mm-equivalent lens this 400 x 300 photo has 14.4 cm pixels.
    sized = [Detection(100, 100, 103, 103, conf=0.9, label="in range"),
             Detection(150, 100, 170, 120, conf=0.8, label="too big"),
             Detection(200, 100, 220, 120, conf=0.7, label="too big, confirmed"),
             Detection(250, 100, 270, 120, conf=0.2, label="too big and weak")]
    monkeypatch.setattr(detector, "detect_image", lambda path, progress=None: sized)
    upload_and_wait(api, _gps_jpeg(tmp_path / "sized.jpg", xmp={
        "RelativeAltitude": "+40.00", "GimbalPitchDegree": "-90.00"}))
    confirmed = next(d for d in api.get("/api/detections").json()["detections"] if d["conf"] == 0.7)
    api.post(f"/api/detections/{confirmed['id']}/status/confirmed")
    monkeypatch.setattr(detector, "detect_image", lambda path, progress=None: [
        Detection(150, 100, 170, 120, conf=0.6, label="unknown size")])
    upload_and_wait(api, _gps_jpeg(tmp_path / "unsized.jpg"))  # height above ground unknown

    page.goto(base)
    page.wait_for_function("document.getElementById('counts').textContent.includes('pending: 4')")
    assert not page.is_checked("#sizeFilter")  # nothing is hidden until the analyst asks
    page.keyboard.press("ArrowRight")
    page.keyboard.press("ArrowRight")
    assert _selected_conf(page) == "0.80" and "about 288 cm" in page.text_content("#meta")

    page.check("#sizeFilter")
    page.wait_for_function("document.getElementById('hidden').textContent.includes('outside')")
    assert "2 pending outside 4–80 cm" in page.text_content("#hidden")
    assert "1 pending of unknown size still shown" in page.text_content("#hidden")
    assert "outside 4–80 cm" in page.text_content("#meta")  # the selected one was put away
    assert "pending: 4" in page.text_content("#counts")
    seen = []
    for _ in range(3):
        page.keyboard.press("ArrowRight")
        seen.append(_selected_conf(page))
    assert seen == ["0.90", "0.70", "0.60"]

    _set_threshold(page, 0.5, refreshed_when="1 pending below threshold")
    assert "1 pending outside 4–80 cm" in page.text_content("#hidden")  # each is counted once
    for _ in range(2):
        page.keyboard.press("p")
        with page.expect_response(lambda r: "/status/" in r.url):
            page.keyboard.press("n")
    page.keyboard.press("p")
    assert "Untick the size filter" in page.text_content("#meta")
    assert "Every candidate has been reviewed" not in page.text_content("#meta")


def test_review_panel_names_the_detector_and_calls_the_second_experimental(
        server, page, tmp_path, monkeypatch):
    base, api, _upload = server
    monkeypatch.setattr(detector, "second_model_identity",
                        lambda: {"path": "models/two", "weights_file": "x", "sha256": "cd" * 32})
    both = Detection(100, 100, 140, 140, conf=0.9, label="kite", extra={"found_by": [
        {"detector": "main", "label": "kite", "conf": 0.9},
        {"detector": "second", "label": "PFM-1", "conf": 0.4}]})
    alone = Detection(200, 100, 240, 140, conf=0.5, label="PFM-1", extra={"found_by": [
        {"detector": "second", "label": "PFM-1", "conf": 0.5}]})
    monkeypatch.setattr(detector, "detect_image", lambda path, progress=None: [both, alone])
    upload_and_wait(api, _gps_jpeg(tmp_path / "frame.jpg"))

    page.goto(base)
    page.wait_for_function("document.getElementById('counts').textContent.includes('pending: 2')")
    page.wait_for_selector("#secondNote")
    assert "ran on 1 of 1 image(s)" in page.text_content("#secondNote")
    assert "experimental" in page.text_content("#secondNote")
    page.keyboard.press("ArrowRight")
    assert page.text_content("#foundby") == (
        "Found by main detector: kite 0.90 · second detector (experimental): PFM-1 0.40")
    page.keyboard.press("ArrowRight")
    assert page.text_content("#foundby") == "Found by second detector (experimental): PFM-1 0.50"
    assert page.locator("path.leaflet-interactive[stroke-dasharray='3 3']").count() == 1

    # An image it never looked at must say so, or its silence reads as "nothing here".
    monkeypatch.setattr(detector, "second_model_identity", lambda: None)
    monkeypatch.setattr(detector, "detect_image", lambda path, progress=None: [
        Detection(100, 100, 140, 140, conf=0.95, label="cup")])
    upload_and_wait(api, _gps_jpeg(tmp_path / "later.jpg"))
    page.reload()
    page.wait_for_function("document.getElementById('counts').textContent.includes('pending: 3')")
    assert "_later.jpg)" in page.text_content("#secondNote")
    page.keyboard.press("ArrowRight")
    assert "was not run on this image" in page.text_content("#foundby")


def test_no_false_all_reviewed_message_while_the_list_is_still_loading(server, page):
    base, _api, upload = server
    upload("first.jpg", [0.9, 0.4])
    page.goto(base)
    page.wait_for_function("document.getElementById('counts').textContent.includes('pending: 2')")
    _set_threshold(page, 0.5, refreshed_when="1 pending below threshold")
    page.keyboard.press("p")
    with page.expect_response(lambda r: "/status/" in r.url):
        page.keyboard.press("n")
    page.route("**/api/images", lambda route: (time.sleep(0.5), route.continue_()))
    page.evaluate("""() => {
        const el = document.getElementById('threshold');
        el.value = 0.2; el.dispatchEvent(new Event('input', {bubbles: true}));
        document.dispatchEvent(new KeyboardEvent('keydown', {key: 'p'})); }""")
    assert _selected_conf(page) == "0.40"  # found at once, not reported as finished


def test_size_filter_hides_nothing_when_height_is_only_above_take_off(
        server, page, tmp_path, monkeypatch):
    base, api, _upload = server
    monkeypatch.delenv("MINEMARK_LEVEL_GROUND")
    # Read as height above ground, this box would be 288 cm and hidden. On a slope it may be a mine.
    monkeypatch.setattr(detector, "detect_image", lambda path, progress=None: [
        Detection(150, 100, 170, 120, conf=0.8, label="object")])
    upload_and_wait(api, _gps_jpeg(tmp_path / "slope.jpg", xmp={
        "RelativeAltitude": "+40.00", "GimbalYawDegree": "0.00", "GimbalPitchDegree": "-90.00"}))
    page.goto(base)
    page.wait_for_function("document.getElementById('counts').textContent.includes('pending: 1')")
    page.check("#sizeFilter")
    page.wait_for_function("document.getElementById('hidden').textContent.includes('unknown size')")
    page.keyboard.press("ArrowRight")
    assert _selected_conf(page) == "0.80" and "size unknown" in page.text_content("#meta")
    assert "take-off point" in page.text_content("body")
    assert "(unverified position)" in page.text_content("#meta")


def test_a_decision_saved_during_a_refresh_stays_on_the_map(server, page, tmp_path, monkeypatch):
    base, api, _upload = server
    monkeypatch.setattr(detector, "detect_image", lambda path, progress=None: [
        Detection(150, 100, 170, 120, conf=0.8, label="too big")])
    upload_and_wait(api, _gps_jpeg(tmp_path / "sized.jpg", xmp={
        "RelativeAltitude": "+40.00", "GimbalPitchDegree": "-90.00"}))
    page.goto(base)
    page.wait_for_function("document.getElementById('counts').textContent.includes('pending: 1')")
    page.keyboard.press("ArrowRight")
    page.route("**/status/**", lambda route: (time.sleep(0.5), route.continue_()))
    page.keyboard.press("y")
    page.check("#sizeFilter")  # hides it while it is still pending
    page.wait_for_function("document.getElementById('counts').textContent.includes('confirmed: 1')")
    page.wait_for_timeout(300)
    assert page.locator("path.leaflet-interactive").count() == 1


def test_a_failed_refresh_does_not_lose_new_candidates_or_stop_the_job_panel(server, page, tmp_path):
    base, _api, upload = server
    upload("first.jpg", [0.9])
    page.goto(base)
    page.wait_for_function("document.getElementById('counts').textContent.includes('pending: 1')")
    page.keyboard.press("ArrowRight")
    with page.expect_response(lambda r: "/status/" in r.url):
        page.keyboard.press("n")

    # The job's own refresh is slow; a newer one, from the slider, fails while it is under way.
    # The first job poll after the upload fails as well.
    page.evaluate("""() => {
        const real = window.fetch;
        window.lists = 0; let polls = 0;
        window.fetch = async (url, ...rest) => {
            if (url === '/api/jobs' && ++polls === 1) throw new TypeError('poll failed');
            if (url === '/api/detections') {
                if (++window.lists > 1) throw new TypeError('refresh failed');
                const answer = await real(url, ...rest);
                await new Promise(r => setTimeout(r, 700));
                return answer;
            }
            return real(url, ...rest);
        }; }""")
    page.set_input_files("#files", str(_gps_jpeg(tmp_path / "second.jpg")))
    page.click("#uploadBtn")
    page.wait_for_function("window.lists === 1")
    page.eval_on_selector("#threshold", """el => {
        el.value = 0.2; el.dispatchEvent(new Event('input', {bubbles: true})); }""")
    page.wait_for_function("window.lists === 2")
    page.wait_for_function("document.getElementById('counts').textContent.includes('pending: 1')")
    page.wait_for_function("document.getElementById('jobs').textContent === ''")


def test_fast_decisions_do_not_hold_back_new_candidates_and_are_kept(server, page):
    base, _api, upload = server
    upload("first.jpg", [0.9, 0.8, 0.7, 0.6])
    page.goto(base)
    page.wait_for_function("document.getElementById('counts').textContent.includes('pending: 4')")
    page.keyboard.press("ArrowRight")
    upload("second.jpg", [0.5])
    # The list is read before the decision is saved, and arrives after it.
    page.evaluate("""() => {
        const real = window.fetch;
        window.lists = 0;
        window.fetch = async (url, ...rest) => {
            const answer = await real(url, ...rest);
            if (url === '/api/detections') {
                window.lists++;
                await new Promise(r => { window.deliver = r; });
            }
            return answer;
        }; }""")
    _set_threshold(page, 0.1, refreshed_when="pending: 4")
    page.wait_for_function("Boolean(window.deliver)")
    with page.expect_response(lambda r: "/status/" in r.url):
        page.keyboard.press("y")
    page.wait_for_function("document.getElementById('counts').textContent.includes('confirmed: 1')")
    page.evaluate("window.deliver()")
    page.wait_for_function("document.getElementById('counts').textContent.includes('pending: 4')")
    assert "confirmed: 1" in page.text_content("#counts")
    assert page.evaluate("window.lists") == 1


def test_a_list_that_never_loaded_is_not_reported_as_reviewed(server, page):
    base, _api, upload = server
    upload("first.jpg", [0.9])
    page.route("**/api/detections", lambda route: route.abort())
    page.goto(base)
    page.keyboard.press("p")
    assert "has not loaded" in page.text_content("#meta")
