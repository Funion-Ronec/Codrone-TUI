"""The live dashboard (codrone_tui/dashboard): the app's live.json beacon, the server's API and who may see it, the
trainer through it, and the camera relay."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
import urllib.error
import urllib.request
from test_trainer_service import TOKEN, Service

from codrone_tui.backend.executor import FlightExecutor
from codrone_tui.backend.mock import MockBackend
from codrone_tui.bot import learning
from codrone_tui.dashboard.camera import CameraRelay, split_jpegs
from codrone_tui.dashboard.server import COOKIE, Dashboard, make_server, read_lines
from codrone_tui.live_status import LIVE_NAME, LiveStatus

KEY = "dash-key-xyz"


# the app's side: logs/live.json --------------------------------------------------------------------------

def test_the_app_writes_what_it_is_doing_a_few_times_a_second(tmp_path):
    drone = MockBackend("edu", time_scale=0.0)
    drone.connect(None)
    clock = [100.0]
    app = SimpleNamespace(KIND="edu", demo=True, backend=drone, executor=FlightExecutor(), bot=None)
    live = LiveStatus(app, tmp_path / LIVE_NAME, every_s=0.25, clock=lambda: clock[0])
    t = drone.read_telemetry()
    live.on_sample(t)
    live.on_sample(t)  # too soon: skipped
    assert live.writes == 1
    clock[0] += 0.3
    live.on_sample(t)
    assert live.writes == 2
    data = json.loads((tmp_path / LIVE_NAME).read_text())
    assert data["t"] == 100.3 and data["connected"] and data["app"] == "edu" and data["demo"]
    assert data["telemetry"]["battery"] == t.battery and data["jobs"] == []


def test_a_broken_beacon_never_disturbs_the_telemetry(tmp_path):
    app = SimpleNamespace(KIND="edu", backend=None, executor=None, bot=None)
    live = LiveStatus(app, tmp_path / "no" / "such" / "\0bad", every_s=0.0)
    drone = MockBackend("edu")
    drone.connect(None)
    live.on_sample(drone.read_telemetry())  # can't be written: quietly skipped
    assert live.writes == 0


def test_the_app_feeds_the_dashboard(tmp_path):
    import asyncio

    from codrone_tui.edu_app import EduApp

    async def go():
        app = EduApp(MockBackend("edu", time_scale=0.003), demo=True)
        app.adc_store = tmp_path / "adc.json"
        async with app.run_test(size=(160, 48)) as pilot:
            for _ in range(30):
                await pilot.pause(0.1)
                if (tmp_path / "logs" / LIVE_NAME).exists():
                    break
            data = json.loads((tmp_path / "logs" / LIVE_NAME).read_text())
            assert data["demo"] and data["connected"] and data["settings"]["geofence_cm"] > 0
            assert data["learning"]["trainer"] is None  # conftest keeps tests off the real trainer

    asyncio.run(go())


# the server ----------------------------------------------------------------------------------------------

class Dash:
    def __init__(self, tmp_path, trainer=None, camera=None, local=False):
        self.logs = tmp_path / "logs"
        (self.logs / "flights").mkdir(parents=True)
        self.dash = Dashboard(self.logs, trainer, "http://127.0.0.1:9", camera)
        self.server = make_server(self.dash, "127.0.0.1", 0, KEY, local_without_key=local)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def get(self, path, key: str | None = KEY, raw=False):
        req = urllib.request.Request(self.url + path, headers={"Cookie": f"{COOKIE}={key}"} if key else {})
        with urllib.request.urlopen(req, timeout=10) as r:
            body = r.read()
        return body if raw else json.loads(body)

    def post(self, path, body=None, key=KEY):
        req = urllib.request.Request(self.url + path, data=json.dumps(body or {}).encode(), method="POST",
                                     headers={"Cookie": f"{COOKIE}={key}", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read())

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def dash(tmp_path):
    d = Dash(tmp_path)
    yield d
    d.close()


def test_the_dashboard_needs_its_key_from_other_computers(dash):
    with pytest.raises(urllib.error.HTTPError) as e:
        dash.get("/api/live", key=None)
    assert e.value.code == 401
    with pytest.raises(urllib.error.HTTPError) as e:
        dash.post("/api/trainer/stop", key="wrong")
    assert e.value.code == 401
    # the link with the key: remembered in a cookie, and the key leaves the address bar
    opener = urllib.request.build_opener(type("NoRedirect", (urllib.request.HTTPRedirectHandler,),
                                              {"redirect_request": lambda *a, **k: None}))
    with pytest.raises(urllib.error.HTTPError) as e:
        opener.open(f"{dash.url}/?key={KEY}", timeout=5)
    assert e.value.code == 303 and f"{COOKIE}={KEY}" in e.value.headers["Set-Cookie"]
    assert "HttpOnly" in e.value.headers["Set-Cookie"]
    assert b"Codrone live" in dash.get("/", raw=True)


def test_on_this_computer_it_opens_without_a_key(tmp_path):
    d = Dash(tmp_path, local=True)
    try:
        assert d.get("/api/live", key=None)["flight"] is None
    finally:
        d.close()


def test_the_live_flight_is_read_a_few_new_lines_at_a_time(dash):
    (dash.logs / LIVE_NAME).write_text(json.dumps({"t": time.time(), "learning": {"recording": "flight-1.jsonl"}}))
    f = dash.logs / "flights" / "flight-1.jsonl"
    f.write_text('{"kind":"header","t":0}\n{"kind":"sample","t":1,"pos":[0,0,0]}\n{"kind":"sam')
    r = dash.get("/api/live?flight=&from=0")
    assert r["live_age_s"] < 5 and r["flight"]["name"] == "flight-1.jsonl" and r["flight"]["recording"]
    assert [x["kind"] for x in r["flight"]["lines"]] == ["header", "sample"] and r["flight"]["next"] == 2
    with f.open("a") as fh:  # the unfinished line is finished, and another comes
        fh.write('ple","t":2,"pos":[5,0,0]}\n{"kind":"leg","t":3}\n')
    r = dash.get("/api/live?flight=flight-1.jsonl&from=2")
    assert [x["kind"] for x in r["flight"]["lines"]] == ["sample", "leg"] and r["flight"]["next"] == 4
    (dash.logs / "flights" / "flight-2.jsonl").write_text('{"kind":"header","t":0}\n')
    r = dash.get("/api/live?flight=flight-1.jsonl&from=4")  # a newer flight: from its start
    assert r["flight"]["name"] == "flight-2.jsonl" and r["flight"]["from"] == 0 and len(r["flight"]["lines"]) == 1


def test_a_recorded_flight_can_be_opened_but_nothing_else(dash):
    (dash.logs / "flights" / "flight-1.jsonl").write_text('{"kind":"header","t":0}\n')
    (dash.logs / "learned.json").write_text("{not json")
    assert dash.get("/api/flight?name=flight-1.jsonl")["lines"][0]["kind"] == "header"
    assert dash.get("/api/flights")[0]["name"] == "flight-1.jsonl"
    assert (dash.logs / "learned.json").read_text() == "{not json"  # the dashboard never touches the app's files
    for bad in ("../../config.toml", "flight-1.jsonl/../../x", "learned.json"):
        with pytest.raises(urllib.error.HTTPError) as e:
            dash.get(f"/api/flight?name={bad}")
        assert e.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as e:
        dash.get("/static/../server.py", raw=True)
    assert e.value.code == 404


def test_read_lines_waits_for_a_whole_line(tmp_path):
    p = tmp_path / "f.jsonl"
    p.write_text('{"a":1}\n{"b"')
    assert read_lines(p) == ([{"a": 1}], 1)


def test_the_trainer_through_the_dashboard(tmp_path, monkeypatch):
    monkeypatch.setattr(learning, "FOLLOW_POLL_S", 0.02)
    s = Service(tmp_path / "trainer")
    d = Dash(tmp_path, trainer=s.client())
    try:
        v = d.get("/api/trainer")
        assert v["ok"] and v["status"]["host"] == s.trainer.host and v["events"][0]["kind"] == "up"
        assert v["model"]["estimates"]["stick_cm_s"]["value"] > 0 and v["stock"]["margin_cm"] == 30.0
        assert TOKEN not in json.dumps(v)  # the token stays on the server
        s.trainer._set_profile({"settings": {"geofence_cm": 100.0}})
        r = d.post("/api/trainer/train", {"generations": 1})
        assert r["run"] == 1
        s.wait_idle()
        assert s.trainer.state.trained_info["run"] == 1 and s.trainer.profile["settings"]["geofence_cm"] == 100.0
        assert d.post("/api/trainer/stop")["stopping"] is False
    finally:
        d.close()
        s.close()


def test_a_trainer_that_is_away_is_shown_not_raised(tmp_path):
    from codrone_tui.bot.trainer_client import TrainerClient

    d = Dash(tmp_path, trainer=TrainerClient("http://127.0.0.1:9", TOKEN, timeout_s=1.0))
    try:
        v = d.get("/api/trainer")
        assert not v["ok"] and "unreachable" in v["error"]
        with pytest.raises(urllib.error.HTTPError) as e:
            d.post("/api/trainer/train")
        assert e.value.code == 502
    finally:
        d.close()


# the camera ----------------------------------------------------------------------------------------------

def jpeg(n):
    return b"\xff\xd8" + bytes([n]) * 50 + b"\xff\xd9"


def test_jpeg_frames_are_cut_out_of_a_stream_whatever_the_chunks():
    stream = b"--frame\r\n\r\n" + jpeg(1) + b"\r\n--frame\r\n\r\n" + jpeg(2) + b"\r\n" + jpeg(3)[:20]
    buf, got = bytearray(), []
    for i in range(0, len(stream), 7):
        buf += stream[i:i + 7]
        got += split_jpegs(buf)
    assert got == [jpeg(1), jpeg(2)] and bytes(buf) == jpeg(3)[:20]


class FakeCamera:
    """An MJPEG stream at /video and a snapshot at /shot.jpg, like a phone running IP Webcam."""

    def __init__(self):
        class H(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                pass

            def do_GET(self):
                if self.path == "/shot.jpg":
                    body = jpeg(9)
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    for n in range(200):
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg(n % 250) + b"\r\n")
                        self.wfile.flush()
                        time.sleep(0.02)
                except OSError:
                    pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def test_a_phone_camera_is_relayed_to_the_dashboard(tmp_path):
    cam = FakeCamera()
    relay = CameraRelay(cam.url + "/video")
    d = Dash(tmp_path, camera=relay)
    try:
        still = d.get("/camera.jpg", raw=True)
        assert still.startswith(b"\xff\xd8") and still.endswith(b"\xff\xd9")
        seq, first = relay.next_frame(0)
        seq2, second = relay.next_frame(seq)
        assert seq2 > seq and first and second
        req = urllib.request.Request(d.url + "/camera.mjpg", headers={"Cookie": f"{COOKIE}={KEY}"})
        with urllib.request.urlopen(req, timeout=10) as r:
            assert "multipart/x-mixed-replace" in r.headers["Content-Type"]
            chunk = r.read(400)
        assert b"--frame" in chunk and b"\xff\xd8" in chunk
        assert d.get("/api/config")["camera"]["running"]
    finally:
        d.close()
        cam.close()


def test_a_snapshot_camera_works_too_and_a_missing_one_says_why(tmp_path):
    cam = FakeCamera()
    try:
        assert CameraRelay(cam.url + "/shot.jpg").latest() == jpeg(9)
    finally:
        cam.close()
    gone = CameraRelay("http://127.0.0.1:9/video")
    assert gone.latest(wait_s=3.0) is None and gone.error
    nodev = CameraRelay("/dev/video99", ffmpeg="/bin/false")
    assert nodev.latest(wait_s=3.0) is None and "no picture" in nodev.error


def test_viewers_get_the_frame_rate_asked_for_not_whatever_the_camera_sends(tmp_path):
    cam = FakeCamera()  # sends 50 frames a second
    relay = CameraRelay(cam.url + "/video", fps=10)
    try:
        seq, _ = relay.next_frame(0)
        time.sleep(1.0)
        later, _ = relay.next_frame(seq)
        assert 7 <= later - seq <= 13
    finally:
        cam.close()
