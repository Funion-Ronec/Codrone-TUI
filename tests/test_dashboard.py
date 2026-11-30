"""The live dashboard (codrone_tui/dashboard): the app's live.json beacon, the server's API and who may see it, the
trainer through it, and the camera relay."""

import http.client
import json
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
import urllib.error
import urllib.request
from test_trainer_service import TOKEN, Service, fake_bin, hangs_up_on_a_silent_client, run_script

from codrone_tui.backend.executor import FlightExecutor
from codrone_tui.backend.mock import MockBackend
from codrone_tui.bot import learning
from codrone_tui.dashboard import server as dashboard_server
from codrone_tui.dashboard.camera import CameraRelay, split_jpegs
from codrone_tui.dashboard.server import COOKIE, Dashboard, make_server, read_lines
from codrone_tui.live_status import LIVE_NAME, LiveStatus

KEY = "dash-key-xyz-0123456789"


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
                                     headers={"Cookie": f"{COOKIE}={key}", "Content-Type": "application/json",
                                              "X-Codrone": "1"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read())

    @property
    def host(self):
        return f"127.0.0.1:{self.server.server_address[1]}"

    def raw(self, method, path, headers=None, body=None, timeout=10.0):
        """(status, headers, body), with exactly the headers given (Host too): what a browser or a script sends."""
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_address[1], timeout=timeout)
        try:
            conn.request(method, path, body=body, headers={"Host": self.host, **(headers or {})})
            r = conn.getresponse()
            return r.status, r.headers, r.read()
        finally:
            conn.close()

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
            assert r.headers["X-Content-Type-Options"] == "nosniff" and r.headers["X-Frame-Options"] == "DENY"
            chunk = r.read(400)
        assert b"--frame" in chunk and b"\xff\xd8" in chunk
        assert d.get("/api/config")["camera"]["running"]
    finally:
        d.close()
        cam.close()


def test_a_camera_login_goes_to_the_camera_only_never_where_it_redirects(tmp_path):
    seen = {}

    def streaming(name):
        class H(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                pass

            def do_GET(self):  # noqa: N802
                if self.path in ("/away", "/moved"):  # elsewhere, or another path on the camera itself
                    self.send_response(302)
                    self.send_header("Location", f"http://localhost:{other.server_address[1]}/video"
                                     if self.path == "/away" else "/video")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                seen[name] = self.headers.get("Authorization")
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    for n in range(100):
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg(n) + b"\r\n")
                        time.sleep(0.02)
                except OSError:
                    pass
        return H

    other = ThreadingHTTPServer(("127.0.0.1", 0), streaming("elsewhere"))
    camera = ThreadingHTTPServer(("127.0.0.1", 0), streaming("camera"))
    for srv in (other, camera):
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        login = f"http://me:hunter2@127.0.0.1:{camera.server_address[1]}"
        assert CameraRelay(login + "/away").next_frame(0)[1]
        assert seen["elsewhere"] is None  # the redirect went to another host: no login there
        assert CameraRelay(login + "/moved").next_frame(0)[1]
        assert seen["camera"] == "Basic bWU6aHVudGVyMg=="  # within the camera it still logs in
    finally:
        for srv in (other, camera):
            srv.shutdown()
            srv.server_close()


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


# who may do what, and what a web page elsewhere can't -------------------------------------------------------------

@pytest.fixture
def local(tmp_path):
    d = Dash(tmp_path, local=True)  # no key needed from this computer
    yield d
    d.close()


def test_without_a_key_only_this_computers_own_names_get_in(local):
    port = local.server.server_address[1]
    for host in (f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}", f"LocalHost:{port}"):
        assert local.raw("GET", "/api/config", {"Host": host})[0] == 200, host
    # a web page whose name now points at 127.0.0.1 (DNS rebinding) sends its own name
    for host in (f"evil.example:{port}", "evil.example", f"127.0.0.1:{port + 1}", f"127.0.0.1.evil.example:{port}",
                 "localhost", ""):
        for path in ("/", "/api/config", "/api/live", "/api/trainer", "/camera.jpg"):
            assert local.raw("GET", path, {"Host": host})[0] == 401, (host, path)
    # with the key, any name it was opened by is fine (the LAN address, a hosts entry...)
    assert local.raw("GET", "/api/config", {"Host": f"dronebox.lan:{port}", "Cookie": f"{COOKIE}={KEY}"})[0] == 200


def test_through_a_proxy_on_this_computer_the_key_is_needed_too(local):
    """nginx, `tailscale serve` or an ssh tunnel on this computer make every visitor look like 127.0.0.1, and a proxy
    often sends Host 127.0.0.1:port too: a request that came through one is never taken as this computer's own."""
    port = local.server.server_address[1]
    host = {"Host": f"127.0.0.1:{port}"}
    assert local.raw("GET", "/api/config", host)[0] == 200
    for via in ({"X-Forwarded-For": "100.64.0.7"}, {"Forwarded": "for=100.64.0.7"}, {"X-Real-IP": "100.64.0.7"},
                {"Via": "1.1 nginx"}, {"X-Forwarded-Host": "dronebox.example"}):
        assert local.raw("GET", "/api/config", {**host, **via})[0] == 401, via
    assert local.raw("GET", "/api/config", {**host, "X-Forwarded-For": "100.64.0.7", "Cookie": f"{COOKIE}={KEY}"}
                     )[0] == 200  # the key still works through it


def test_a_post_must_come_from_the_dashboards_own_page(local):
    port = local.server.server_address[1]
    plain = {"Content-Type": "text/plain"}  # what a no-cors fetch or a form from another site can send
    for extra in ({}, {"Origin": "https://evil.example"}, {"Origin": "null"}, {"Sec-Fetch-Site": "cross-site"},
                  {"Sec-Fetch-Site": "same-site", "Origin": f"http://localhost:{port + 1}"}, {"X-Codrone": "0"},
                  {"X-Codrone": "1", "Sec-Fetch-Site": "cross-site"}):
        for path in ("/api/trainer/stop", "/api/trainer/train"):
            assert local.raw("POST", path, {**plain, **extra}, b"{}")[0] == 403, (extra, path)
    # the page's own fetch (app.js sends X-Codrone), or a same-origin one: through (no trainer here, hence 502)
    for ok in ({"X-Codrone": "1"}, {"Origin": f"http://{local.host}"},
               {"Origin": f"http://{local.host}", "Sec-Fetch-Site": "same-origin"}):
        assert local.raw("POST", "/api/trainer/stop", {**plain, **ok}, b"{}")[0] == 502, ok


def test_a_page_elsewhere_cant_embed_this_computers_camera_or_data(local):
    for path in ("/camera.mjpg", "/camera.jpg", "/api/live"):
        for site in ("cross-site", "same-site"):
            assert local.raw("GET", path, {"Sec-Fetch-Site": site, "Sec-Fetch-Mode": "no-cors"})[0] == 401, path
    # but a link to the dashboard from another page still opens it
    assert local.raw("GET", "/", {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate"})[0] == 200
    assert local.raw("GET", "/api/live", {"Sec-Fetch-Site": "same-origin"})[0] == 200


def test_only_the_real_key_ever_goes_into_a_cookie(local):
    for given in ("wrong", "x%0d%0aSet-Cookie:%20evil=1", "x%0aX-Evil:%201", KEY + "%0d%0aX-Evil:%201", KEY + ";a=b"):
        code, headers, _ = local.raw("GET", f"/?key={given}")
        assert headers.get("Set-Cookie") is None and headers.get("X-Evil") is None, given
        assert "evil" not in str(headers).lower(), given
    code, headers, _ = local.raw("GET", f"/?key={KEY}")
    assert code == 303 and headers["Location"] == "/" and headers["Set-Cookie"].startswith(f"{COOKIE}={KEY};")


def test_a_post_body_must_have_a_sane_length(local):
    for length, code in (("-1", 400), ("abc", 400), ("70000", 413)):
        got = local.raw("POST", "/api/trainer/stop", {"X-Codrone": "1", "Content-Length": length}, timeout=3.0)[0]
        assert got == code, length


def test_replies_cant_be_framed_or_sniffed(local, tmp_path):
    for path in ("/", "/static/app.js", "/api/live", "/nope"):
        _, h, _ = local.raw("GET", path)
        assert h["X-Content-Type-Options"] == "nosniff" and h["X-Frame-Options"] == "DENY", path
        assert "frame-ancestors 'none'" in h["Content-Security-Policy"], path
    _, h, _ = local.raw("GET", "/", {"Host": "evil.example"})  # the locked page too
    assert h["X-Frame-Options"] == "DENY" and "frame-ancestors 'none'" in h["Content-Security-Policy"]


def test_a_camera_login_never_shows_on_the_page(tmp_path):
    # /api/config is open to anything on this computer: a login before the host or in the query stays out of it
    for url in ("http://me:hunter2@127.0.0.1:8080/shot.jpg", "http://127.0.0.1:8080/shot.jpg?user=admin&pwd=hunter2",
                "http://127.0.0.1:8080/video?usr=a&pw=hunter2#hunter2", "http://me@[::1]:8080/shot.jpg?key=hunter2",
                "admin:hunter2@127.0.0.1:8080/shot.jpg",  # no scheme: normalise_url adds http://, and it works
                "http://admin:pa/hunter2@127.0.0.1:8080/shot.jpg", "http://127.0.0.1:8080/video.cgi;pwd=hunter2"):
        shown = CameraRelay(url).describe()["source"]
        assert "hunter2" not in shown and "admin" not in shown and ":8080/" in shown, shown
    # an @ after a ? ; or # (an email in the query, or a password with a ? in it): can't tell which, nothing shown
    for url in ("http://127.0.0.1:8080/shot.jpg?user=me@example.com&pwd=hunter2",
                "http://127.0.0.1:8080/v;user=a@b&pwd=hunter2", "http://127.0.0.1:8080/v#me@x&k=hunter2",
                "http://admin:hunter2@127.0.0.1:8080/shot.jpg?mail=a@b",
                "http://admin:pa#hunter2@127.0.0.1:8080/shot.jpg", "http://admin:pa?hunter2@127.0.0.1:8080/shot.jpg",
                "admin:hunter2@127.0.0.1:8080/shot.jpg?next=http://x"):  # no scheme, but a :// further on
        shown = CameraRelay(url).describe()["source"]
        assert "hunter2" not in shown and "admin" not in shown and "example" not in shown, shown
    for url in ("http://192.168.1.50:8080/shot.jpg", "https://cam.lan/video", "http://[fe80::1]:8080/shot.jpg"):
        assert CameraRelay(url).describe()["source"] == url  # nothing to hide: shown as it is


def test_the_dashboard_wont_start_without_a_usable_key(tmp_path):
    dash = Dashboard(tmp_path, None, "", None)
    for bad in ("", "has space", "semi;colon", "new\nline", "x", "short-key-123"):  # 16 characters at least
        with pytest.raises(ValueError, match="key"):
            make_server(dash, "127.0.0.1", 0, bad)


def test_the_dashboard_hangs_up_on_a_client_that_sends_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard_server, "REQUEST_TIMEOUT_S", 0.3, raising=False)
    d = Dash(tmp_path)
    try:
        assert hangs_up_on_a_silent_client(d.server.server_address[1])
        assert d.get("/api/live")["flight"] is None
    finally:
        d.close()


class HostileTrainer:
    """A trainer (or something in the middle of plain http) answering with markup where numbers belong."""

    url = "http://127.0.0.1:9"
    BAD = "<img src=x onerror=alert(1)>"

    def status(self, timeout=None):
        return {"last_event": 0, "run": self.BAD, "last_run": {"run": self.BAD, "reason": "fine"}, "host": "h"}

    def events(self, after=0):
        return []

    def state(self):
        est = {"prior": 130.0, "prior_sd": 20.0, "k": 3.0, "n": 2.0, "mean": 140.0, "m2": 1.0}
        rate = {"prior_hits": 1.0, "prior_total": 30.0, "hits": 1.0, "total": 3.0}
        return {"state": {"model": {"estimates": {"stick_cm_s": est}, "rates": {"stop_loss": rate}}, "trained": {}}}


def test_what_the_trainer_says_reaches_the_page_as_numbers(tmp_path):
    d = Dash(tmp_path, trainer=HostileTrainer())
    try:
        v = d.get("/api/trainer")
        assert v["status"]["last_run"]["run"] is None and v["status"]["run"] is None
        assert HostileTrainer.BAD not in json.dumps(v)
        est = v["model"]["estimates"]["stick_cm_s"]
        assert est["n"] == 2 and isinstance(est["n"], int)
        assert all(isinstance(r["hits"], int) and isinstance(r["total"], int) for r in v["model"]["rates"].values())
    finally:
        d.close()


def test_a_run_number_too_big_for_a_float_doesnt_break_the_trainer_view(tmp_path):
    class HugeRun(HostileTrainer):
        BAD = 10 ** 400

    d = Dash(tmp_path, trainer=HugeRun())
    try:
        v = d.get("/api/trainer")
        assert v["status"]["last_run"]["run"] is None and v["status"]["run"] is None
    finally:
        d.close()
    assert dashboard_server.whole(5) == 5 and dashboard_server.whole(float("inf")) is None


def test_a_camera_login_never_shows_in_the_cameras_error_either(tmp_path):
    # once the camera is gone, its error text would repeat the URL: /api/config is open to this computer
    for url in ("http://127.0.0.1:9/shot.jpg?user=admin&pwd=hunter2", "http://admin:hunter2@127.0.0.1:9/shot.jpg",
                "rtsp://admin:hunter2@127.0.0.1:9/live", "http://127.0.0.1:9/video.cgi;pwd=hunter2",
                # these make http.client repeat the URL's path and query, or a bit of the password, in its error
                "http://127.0.0.1:9/shot.jpg?pwd=hunter2 x", "http://127.0.0.1:9/video.cgi;pwd=hunter2 x",
                "http://admin:hunter2/x@127.0.0.1:9/shot.jpg", "http://admin:hunter2@127.0.0.1:99999/shot.jpg"):
        relay = CameraRelay(url)
        relay.next_frame(0, wait_s=5.0)  # nothing answers there: the relay gives up with an error
        shown = json.dumps(relay.describe())
        assert relay.error and "hunter2" not in shown and "admin" not in shown, shown
    relay = CameraRelay("http://127.0.0.1:9/shot.jpg")  # no login: the whole error is shown
    relay.next_frame(0, wait_s=5.0)
    assert "refused" in relay.error.lower()
    shown = CameraRelay("http://127.0.0.1:9/video.cgi;pwd=hunter2").describe()["source"]
    assert "hunter2" not in shown


def test_camera_viewers_are_counted_one_at_a_time():
    relay = CameraRelay("http://127.0.0.1:9/video")  # never started: nobody asks for a frame

    def churn():
        for _ in range(2000):
            with relay.viewing():
                pass

    threads = [threading.Thread(target=churn) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert relay.viewers == 0
    with relay.viewing():
        assert relay.describe()["viewers"] == 1
    assert not relay.running


def test_with_no_camera_given_the_dashboard_uses_config_tomls_camera_url():
    bot = {"camera_url": "http://me:pw@10.0.0.5:8080/video"}  # a login belongs here, not on a command line
    assert dashboard_server.camera_source(None, bot) == bot["camera_url"]
    assert dashboard_server.camera_source("/dev/video2", bot) == "/dev/video2"
    assert dashboard_server.camera_source("", bot) == "" and dashboard_server.camera_source(None, {}) == ""


# the page itself (static/app.js, run in node with a stand-in DOM) ----------------------------------------------

PAGE_HARNESS = r"""
const fs = require("fs"), vm = require("vm");
const els = {}, posts = [];
const noop = () => {};
const canvas = new Proxy({}, { get: (t, k) => (k in t ? t[k] : noop), set: (t, k, v) => { t[k] = v; return true; } });
const el = (id) => els[id] || (els[id] = { id, style: {}, dataset: {}, textContent: "", innerHTML: "", value: "",
  getContext: () => canvas, getBoundingClientRect: () => ({ width: 100, height: 100 }), addEventListener: noop,
  removeAttribute: noop });
const page = { document: { getElementById: el, querySelectorAll: () => [] }, location: { search: "" },
  window: { addEventListener: noop, devicePixelRatio: 1, open: noop, scrollTo: noop },
  fetch: (path, opts) => { if (opts && opts.method === "POST") posts.push({ path, headers: opts.headers });
                           return new Promise(noop); },  // never answers: the page's polls stay put
  setTimeout: noop, setInterval: noop, requestAnimationFrame: noop, performance: { now: () => 0 },
  confirm: () => true, alert: noop, URLSearchParams, console };
vm.createContext(page);
vm.runInContext(fs.readFileSync(process.argv[2], "utf8"), page, { filename: "app.js" });
vm.runInContext(`
  const BAD = "<img src=x onerror=alert(1)>", out = [];
  for (const lr of [{ run: BAD, error: "e" }, { run: BAD, stopped: true },
                    { run: BAD, accepted: true, reason: BAD, before: BAD, after: BAD, changes: [BAD] }]) {
    S.trainer = { ok: true, stock: {}, limits: {}, events: [{ kind: "trained", text: BAD, t: BAD, before: BAD }],
                  status: { last_run: lr, host: BAD },
                  model: { estimates: { stick_cm_s: { value: 1, se: 1, n: BAD } },
                           rates: { stop_loss: { value: 0.1, hits: BAD, total: BAD } } } };
    showTrainer();
    out.push(document.getElementById("tr-last").innerHTML, document.getElementById("tr-model").innerHTML,
             document.getElementById("events").innerHTML);
  }
  document.getElementById("tr-stop").onclick();
  document.getElementById("tr-train").onclick();
  globalThis.result = out;
`, page);
console.log(JSON.stringify({ html: page.result, posts }));
"""


def run_page(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node isn't installed")
    harness = tmp_path / "harness.js"
    harness.write_text(PAGE_HARNESS)
    app = Path(dashboard_server.STATIC) / "app.js"
    r = subprocess.run([node, str(harness), str(app)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr  # app.js loads (a syntax error would end here)
    return json.loads(r.stdout)


def test_the_page_shows_what_the_trainer_says_as_text_never_as_markup(tmp_path):
    out = run_page(tmp_path)
    assert len(out["html"]) == 9 and all("<img" not in html for html in out["html"]), out["html"]
    assert all("&lt;img src=x" in html for html in out["html"][::3])  # each run number, shown as text


def test_the_pages_posts_say_they_come_from_it(tmp_path):
    posts = run_page(tmp_path)["posts"]
    assert sorted(p["path"] for p in posts) == ["/api/trainer/stop", "/api/trainer/train"]
    assert all(p["headers"]["X-Codrone"] == "1" for p in posts)


# the install script -------------------------------------------------------------------------------------------

def systemd_words(line):
    """An ExecStart= line's words the way systemd reads them: "..." with backslash escapes, %% and $$ undone."""
    words, i = [], 0
    while i < len(line):
        if line[i].isspace():
            i += 1
            continue
        word = ""
        if line[i] == '"':
            i += 1
            while line[i] != '"':
                if line[i] == "\\":
                    i += 1
                word += line[i]
                i += 1
            i += 1
        else:
            while i < len(line) and not line[i].isspace():
                word += line[i]
                i += 1
        words.append(word.replace("%%", "\0").replace("$$", "$").replace("\0", "%"))
    return words


def test_install_dashboard_keeps_camera_logins_out_of_the_unit_and_quotes_the_rest(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    bindir, calls = fake_bin(tmp_path, {"systemctl": "", "curl": "", "sleep": "", "ffmpeg": ""})
    unit = home / ".config" / "systemd" / "user" / "codrone-dashboard.service"
    for cam in ("http://me:hunter2@10.0.0.5:8080/video", "rtsp://me@10.0.0.5/live", "HTTP://:hunter2@cam/x",
                "http://10.0.0.5:8080/shot.jpg?user=me&pwd=hunter2", "http://10.0.0.9:8780/camera.jpg?key=hunter2",
                "http://10.0.0.5/v?usr=a&pw=hunter2", "http://10.0.0.5/v?sig=hunter2"):
        r = run_script("install-dashboard.sh", [cam], bindir, home)
        assert r.returncode != 0 and "config.toml" in r.stderr and "camera_url" in r.stderr, r.stderr
        assert "hunter2" not in r.stdout + r.stderr and not unit.exists() and not calls.exists()
    for bad in (["/dev/video0", "fast"], ["/dev/video0\nExecStartPre=/bin/false"]):
        assert run_script("install-dashboard.sh", bad, bindir, home).returncode != 0 and not unit.exists()
    cam = "http://10.0.0.5:8080/video?w=50%25&who=$USER&q=\"x\"\\y"
    r = run_script("install-dashboard.sh", [cam, "15"], bindir, home)
    assert r.returncode == 0, r.stderr
    line = next(x for x in unit.read_text().splitlines() if x.startswith("ExecStart="))[len("ExecStart="):]
    assert "%" not in line.replace("%%", "") and "$" not in line.replace("$$", "")  # systemd would expand them
    assert systemd_words(line) == ["/usr/bin/python3", "-m", "codrone_tui.dashboard", "--port", "8780", "--camera",
                                   cam, "--camera-fps", "15", "--ffmpeg", str(bindir / "ffmpeg")]
    assert all(c.startswith("systemctl --user") for c in calls.read_text().splitlines() if c.startswith("systemctl"))
    # "" for the camera: none given, so the dashboard uses config.toml [bot] camera_url
    assert run_script("install-dashboard.sh", [""], bindir, home).returncode == 0
    line = next(x for x in unit.read_text().splitlines() if x.startswith("ExecStart="))[len("ExecStart="):]
    assert "--camera" not in systemd_words(line)
