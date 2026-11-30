# The live dashboard: what the drone is doing (logs/live.json from the app, and the flight being recorded), the
# trainer on bebian (through this server, so its token never reaches the browser), the LLM, and a camera.
# Standard library only.
#
#   python3 -m codrone_tui.dashboard [--port 8780] [--camera /dev/video0 | --camera http://<phone>:8080/video]
#
# From this computer it opens without a key, by 127.0.0.1, localhost or [::1] only (a web page elsewhere whose name
# has been pointed at this computer, DNS rebinding, still needs the key). From anywhere else it needs the link with
# the key in it, which is written to ~/.config/codrone-tui/dashboard-url.txt (the key itself is `dashboard` in
# keys.toml). A POST must come from the page itself (same origin, or the X-Codrone: 1 header app.js sends).
#
#   GET  /                     the page (static/)
#   GET  /api/live             live.json, how old it is, and the newest flight file from line `from` on
#   GET  /api/flights          the recorded flights;  GET /api/flight?name=  one of them, whole
#   GET  /api/trainer          the trainer's /status, its newest events and its model's estimates
#   POST /api/trainer/train    start a training there (with the settings the app last sent);  /api/trainer/stop
#   GET  /api/llm              Ollama: up?, the loaded model, how much of it is on the GPU
#   GET  /camera.mjpg          the live picture;  GET /camera.jpg  one still

from __future__ import annotations

import argparse
import hmac
import ipaddress
import json
import math
import os
import re
import secrets
import socket
import sys
import threading
import time
import tomllib
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from ..bot.dynamics import DroneModel
from ..bot.learning import FLIGHTS_NAME, STATE_NAME, LearnedState
from ..bot.llm import KeyStore, key_file
from ..bot.settings import BotSettings
from ..bot.trainer_client import TOKEN_ENV, TrainerClient, TrainerError
from ..bot.training import TUNABLE
from ..live_status import LIVE_NAME
from .camera import CameraRelay, find_ffmpeg

STATIC = Path(__file__).with_name("static")
DEFAULT_PORT = 8780
COOKIE = "codrone_dash"
URL_FILE = "dashboard-url.txt"
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png"}
FLIGHT_NAME_OK = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.")
KEY_OK = re.compile(r"[A-Za-z0-9_-]{16,}")  # what may go into the cookie (secrets.token_urlsafe(18) makes 24 of these)
LOCAL_NAMES = ("127.0.0.1", "localhost", "[::1]")
PROXY_HEADERS = ("Forwarded", "X-Forwarded-For", "X-Forwarded-Host", "X-Real-IP", "Via")
MAX_POST = 64 * 1024
REQUEST_TIMEOUT_S = 15.0  # a connection that goes quiet this long mid-request is dropped (slowloris)
OWN_PAGE = "X-Codrone"  # app.js sends it with every post; a page elsewhere can't without asking (CORS), never granted
SAFE = {"X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer"}
CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; connect-src 'self'; "
       "object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
CSP_LOCKED = "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"


def whole(v: object) -> int | None:
    # a count or run number for the page: anything else (markup, from a trainer that isn't ours) is dropped
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        return int(v) if math.isfinite(float(v)) else None
    except OverflowError:  # an int too big for a float
        return None


class Cached:
    """A value fetched at most every `every_s` seconds, whoever asks (several tabs open won't hammer bebian)."""

    def __init__(self, fetch, every_s: float) -> None:
        self.fetch, self.every_s = fetch, every_s
        self._at, self._value, self._lock = 0.0, None, threading.Lock()

    def get(self):
        with self._lock:
            if self._value is None or time.monotonic() - self._at > self.every_s:
                self._value, self._at = self.fetch(), time.monotonic()
            return self._value

    def drop(self) -> None:
        with self._lock:
            self._value = None


def read_lines(path: Path, start: int = 0) -> tuple[list[dict], int]:
    """JSON lines of a flight file from line `start` on (an unfinished last line waits for the next call)."""
    out: list[dict] = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return out, start
    lines = text.split("\n")
    complete = lines[:-1]  # the part after the last newline may still be being written
    for line in complete[start:]:
        try:
            obj = json.loads(line)
        except ValueError:
            obj = None
        out.append(obj if isinstance(obj, dict) else {"kind": "bad"})
    return out, max(start, len(complete))


class Dashboard:
    def __init__(self, logs: Path, trainer: TrainerClient | None, ollama_url: str, camera: CameraRelay | None,
                 stock: dict[str, float] | None = None) -> None:
        self.logs = Path(logs)
        self.trainer = trainer
        self.ollama_url = ollama_url.rstrip("/")
        self.camera = camera
        self.stock = stock or {k: getattr(BotSettings(), k) for k in TUNABLE}
        self._trainer = Cached(self._fetch_trainer, 1.5)
        self._model = Cached(self._fetch_model, 5.0)
        self._llm = Cached(self._fetch_llm, 3.0)

    # the drone ------------------------------------------------------------------------------------------

    def live(self, flight: str | None, start: int) -> dict:
        now = time.time()
        out: dict = {"now": now, "live": None, "live_age_s": None, "flight": None}
        try:
            out["live"] = json.loads((self.logs / LIVE_NAME).read_text(encoding="utf-8"))
            out["live_age_s"] = round(now - float(out["live"].get("t") or 0), 2)
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        files = sorted((self.logs / FLIGHTS_NAME).glob("flight-*.jsonl"))
        if files:
            newest = files[-1]
            if flight != newest.name:
                start = 0
            lines, nxt = read_lines(newest, start)
            live = out["live"] or {}
            age = out["live_age_s"]
            recording = (live.get("learning") or {}).get("recording") == newest.name and age is not None and age < 5
            out["flight"] = {"name": newest.name, "from": start, "next": nxt, "lines": lines, "recording": recording,
                             "age_s": round(now - newest.stat().st_mtime, 1)}
        return out

    def flights(self) -> list[dict]:
        learned: set[str] = set()
        try:  # read-only: never load_state, which moves a damaged file aside
            data = json.loads((self.logs / STATE_NAME).read_text(encoding="utf-8"))
            learned = set(LearnedState.from_dict(data).model.flights) if isinstance(data, dict) else set()
        except (OSError, ValueError):
            pass
        tr = self._trainer.get()
        stored = set(((tr or {}).get("status") or {}).get("stored") or [])
        out = []
        for p in sorted((self.logs / FLIGHTS_NAME).glob("flight-*.jsonl"), reverse=True):
            st = p.stat()
            out.append({"name": p.name, "kb": round(st.st_size / 1024, 1), "mtime": st.st_mtime,
                        "learned": p.name in learned, "on_trainer": p.name in stored})
        return out

    def flight(self, name: str) -> dict:
        if not name.startswith("flight-") or not name.endswith(".jsonl") or not set(name) <= FLIGHT_NAME_OK \
                or ".." in name:
            raise ValueError("not a flight file name")
        path = self.logs / FLIGHTS_NAME / name
        if not path.exists():
            raise FileNotFoundError(name)
        lines, _ = read_lines(path)
        return {"name": name, "lines": lines}

    # the trainer ----------------------------------------------------------------------------------------

    def _fetch_trainer(self) -> dict:
        if self.trainer is None:
            return {"ok": False, "error": "no trainer_url in config.toml [bot]", "configured": False}
        try:
            st = self.trainer.status(timeout=4.0)
            events = self.trainer.events(max(0, (whole(st.get("last_event")) or 0) - 40))
        except TrainerError as exc:
            return {"ok": False, "error": str(exc), "configured": True, "url": self.trainer.url}
        last = st.get("last_run")
        last = last if isinstance(last, dict) else {}
        st = {**st, "run": whole(st.get("run")), "last_run": {**last, "run": whole(last.get("run"))}}
        return {"ok": True, "url": self.trainer.url, "status": st, "events": events[-40:], "configured": True}

    def _fetch_model(self) -> dict | None:
        if self.trainer is None:
            return None
        try:
            data = self.trainer.state().get("state") or {}
        except TrainerError:
            return None
        data = data if isinstance(data, dict) else {}
        m = DroneModel.from_dict(data.get("model") if isinstance(data.get("model"), dict) else {})
        est = {k: {"value": e.value, "se": e.se, "n": whole(e.n)} for k, e in m.estimates.items()}
        rates = {k: {"value": r.value, "hits": whole(r.hits), "total": whole(r.total)} for k, r in m.rates.items()}
        stick, coast = m.belief()
        return {"estimates": est, "rates": rates, "fastest_cm_s": m.fastest_cm_s, "flights": list(m.flights),
                "belief": {"stick_cm_s": stick, "coast_s": coast},
                "trained": data.get("trained") if isinstance(data.get("trained"), dict) else {}}

    def trainer_view(self) -> dict:
        out = dict(self._trainer.get())
        out["model"] = self._model.get() if out.get("ok") else None
        out["stock"] = self.stock
        out["limits"] = TUNABLE
        return out

    def train(self, generations: int | None) -> dict:
        if self.trainer is None:
            raise TrainerError("no trainer configured")
        r = self.trainer.train({}, generations)  # no settings: the trainer uses the ones the app sent last
        self._trainer.drop()
        return r

    def stop(self) -> dict:
        if self.trainer is None:
            raise TrainerError("no trainer configured")
        r = self.trainer.stop()
        self._trainer.drop()
        return r

    # the LLM --------------------------------------------------------------------------------------------

    def _get(self, url: str) -> dict:
        with urllib.request.urlopen(url, timeout=3.0) as r:
            data = json.loads(r.read() or b"{}")
        return data if isinstance(data, dict) else {}

    def _fetch_llm(self) -> dict:
        if not self.ollama_url:
            return {"ok": False, "error": "no ollama_url"}
        try:
            version = self._get(f"{self.ollama_url}/api/version").get("version")
            models = self._get(f"{self.ollama_url}/api/ps").get("models") or []
        except (urllib.error.URLError, OSError, ValueError) as exc:
            return {"ok": False, "url": self.ollama_url, "error": str(getattr(exc, "reason", exc))}
        return {"ok": True, "url": self.ollama_url, "version": version,
                "models": [{"name": m.get("name"), "size": m.get("size"), "vram": m.get("size_vram"),
                            "until": m.get("expires_at")} for m in models]}

    def llm(self) -> dict:
        return self._llm.get()

    def config(self) -> dict:
        return {"camera": self.camera.describe() if self.camera else None, "logs": str(self.logs),
                "trainer": self.trainer.url if self.trainer else None, "ollama": self.ollama_url,
                "host": socket.gethostname()}


# HTTP ---------------------------------------------------------------------------------------------------------

def make_server(dash: Dashboard, host: str, port: int, key: str, local_without_key: bool = True
                ) -> ThreadingHTTPServer:
    if not key or not KEY_OK.fullmatch(key):
        raise ValueError("the dashboard key (`dashboard` in keys.toml) must be 16 or more letters, digits, - and _")

    class Handler(BaseHTTPRequestHandler):
        server_version = "codrone-dashboard"
        timeout = REQUEST_TIMEOUT_S

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

        # replies --------------------------------------------------------------------------------------
        def _safe_headers(self, csp: str = CSP) -> None:
            # never in a frame (clickjacking the stop button), never sniffed into another type
            for k, v in SAFE.items():
                self.send_header(k, v)
            self.send_header("Content-Security-Policy", csp)

        def _send(self, code: int, body: bytes, kind: str, extra: dict | None = None, csp: str = CSP) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self._safe_headers(csp)
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj: object) -> None:
            self._send(code, json.dumps(obj, default=str).encode("utf-8"), "application/json")

        # who may look ---------------------------------------------------------------------------------
        def _key_given(self, query: dict) -> str:
            if (query.get("key") or [""])[0]:
                return query["key"][0]
            for part in (self.headers.get("Cookie") or "").split(";"):
                name, _, value = part.strip().partition("=")
                if name == COOKIE:
                    return value
            return ""

        def _key_ok(self, given: str) -> bool:
            return hmac.compare_digest(given.encode("utf-8", "replace"), key.encode())

        def _from_here(self) -> bool:
            # this computer, by one of its own names: a web page elsewhere whose name now points at 127.0.0.1
            # (DNS rebinding) sends its own name, and one embedding the camera or posting here says it's cross-site
            try:
                if not ipaddress.ip_address(self.client_address[0]).is_loopback:
                    return False
            except ValueError:
                return False
            if any(self.headers.get(h) for h in PROXY_HEADERS):
                return False  # came through a proxy here (nginx, tailscale serve...): could be anyone
            port = self.server.server_address[1]
            names = {f"{n}:{port}" for n in LOCAL_NAMES} | (set(LOCAL_NAMES) if port == 80 else set())
            if (self.headers.get("Host") or "").strip().lower() not in names:
                return False
            site = self.headers.get("Sec-Fetch-Site")
            return site in (None, "same-origin", "none") or self.headers.get("Sec-Fetch-Mode") == "navigate"

        def _allowed(self, query: dict) -> bool:
            return self._key_ok(self._key_given(query)) or (local_without_key and self._from_here())

        def _own_page(self) -> bool:
            # a post from the dashboard's own page. Another site can make the browser post here (a form, a no-cors
            # fetch), but its browser says so (Sec-Fetch-Site, Origin), and it can't add OWN_PAGE without asking
            # first (a CORS preflight), which nothing here ever answers
            site = self.headers.get("Sec-Fetch-Site")
            origin = self.headers.get("Origin")
            if site is not None and site != "same-origin":
                return False
            if origin is not None:
                where = (self.headers.get("Host") or "").strip().lower()
                if not where or origin.strip().lower() not in (f"http://{where}", f"https://{where}"):
                    return False
            return site == "same-origin" or origin is not None or self.headers.get(OWN_PAGE) == "1"

        def do_GET(self) -> None:  # noqa: N802
            url = urlparse(self.path)
            q = parse_qs(url.query)
            if not self._allowed(q):
                return self._send(401, (STATIC / "locked.html").read_bytes(), TYPES[".html"], csp=CSP_LOCKED)
            if "key" in q and url.path == "/":  # the link with the key: keep it in a cookie, drop it from the URL
                given = q["key"][0]
                extra = {"Location": "/"}
                if KEY_OK.fullmatch(given) and self._key_ok(given):  # only ever the real key, never what was sent
                    extra["Set-Cookie"] = f"{COOKIE}={key}; Path=/; Max-Age=31536000; HttpOnly; SameSite=Strict"
                return self._send(303, b"", "text/plain", extra)
            try:
                if url.path in ("/", "/index.html"):
                    return self._file("index.html")
                if url.path.startswith("/static/"):
                    return self._file(url.path[len("/static/"):])
                if url.path == "/api/live":
                    start = int((q.get("from") or ["0"])[0] or 0)
                    return self._json(200, dash.live((q.get("flight") or [None])[0], max(0, start)))
                if url.path == "/api/flights":
                    return self._json(200, dash.flights())
                if url.path == "/api/flight":
                    return self._json(200, dash.flight((q.get("name") or [""])[0]))
                if url.path == "/api/trainer":
                    return self._json(200, dash.trainer_view())
                if url.path == "/api/llm":
                    return self._json(200, dash.llm())
                if url.path == "/api/config":
                    return self._json(200, dash.config())
                if url.path == "/camera.jpg":
                    return self._still()
                if url.path == "/camera.mjpg":
                    return self._stream()
            except (ValueError, FileNotFoundError) as exc:
                return self._json(400 if isinstance(exc, ValueError) else 404, {"error": str(exc)})
            self._json(404, {"error": f"no {url.path}"})

        def do_POST(self) -> None:  # noqa: N802
            url = urlparse(self.path)
            if not self._own_page():  # before the key: a page elsewhere gets nowhere, key or not
                return self._json(403, {"error": f"only the dashboard's own page can do that (it sends {OWN_PAGE})"})
            if not self._allowed(parse_qs(url.query)):
                return self._json(401, {"error": "this needs the dashboard link with its key"})
            length = (self.headers.get("Content-Length") or "0").strip()
            try:
                size = int(length) if length.isascii() and length.isdigit() else -1
            except ValueError:  # thousands of digits
                size = MAX_POST + 1
            if size < 0:
                return self._json(400, {"error": "bad Content-Length"})
            if size > MAX_POST:
                return self._json(413, {"error": "too big"})
            try:
                body = json.loads(self.rfile.read(size) or b"{}") if size else {}
            except ValueError:
                return self._json(400, {"error": "bad JSON"})
            try:
                if url.path == "/api/trainer/train":
                    gens = body.get("generations") if isinstance(body, dict) else None
                    if gens is not None and (not isinstance(gens, int) or isinstance(gens, bool) or
                                             not 1 <= gens <= 200):
                        return self._json(400, {"error": "generations must be 1-200"})
                    return self._json(200, dash.train(gens))
                if url.path == "/api/trainer/stop":
                    return self._json(200, dash.stop())
            except TrainerError as exc:
                return self._json(502, {"error": str(exc)})
            self._json(404, {"error": f"no {url.path}"})

        # files and pictures ---------------------------------------------------------------------------
        def _file(self, name: str) -> None:
            path = (STATIC / name).resolve()
            if STATIC.resolve() not in path.parents or not path.is_file():
                return self._json(404, {"error": "no such file"})
            self._send(200, path.read_bytes(), TYPES.get(path.suffix, "application/octet-stream"))

        def _still(self) -> None:
            cam = dash.camera
            if cam is None:
                return self._json(404, {"error": "no camera set up (dashboard --camera)"})
            jpg = cam.latest()
            if jpg is None:
                return self._json(503, {"error": cam.error or "no picture yet"})
            self._send(200, jpg, "image/jpeg")

        def _stream(self) -> None:
            cam = dash.camera
            if cam is None:
                return self._json(404, {"error": "no camera set up (dashboard --camera)"})
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self._safe_headers()
            self.end_headers()
            seq = 0
            with cam.viewing():
                try:
                    while True:
                        seq, jpg = cam.next_frame(seq)
                        if jpg is None:
                            if cam.error and not cam.running:
                                return
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server


# setup --------------------------------------------------------------------------------------------------------

def dashboard_key(keys: KeyStore) -> str:
    key, _ = keys.lookup("dashboard", "CODRONE_DASHBOARD_KEY")
    if not key:
        key = secrets.token_urlsafe(18)
        keys.set("dashboard", key, save=True)
    return key


def lan_address() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def write_url_file(url: str) -> Path:
    path = key_file().with_name(URL_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(url + "\n")
    os.chmod(path, 0o600)
    return path


def camera_source(given: str | None, bot: dict) -> str:
    # --camera if given ("" = none); else config.toml [bot] camera_url, where a camera with a login belongs (a unit
    # file and the process list are readable by anyone on the computer)
    return given if given is not None else str(bot.get("camera_url") or "")


def main(argv: list[str] | None = None) -> int:
    from ..commands import LOG_DIR
    from ..config import PROJECT_ROOT

    p = argparse.ArgumentParser(prog="python3 -m codrone_tui.dashboard", description="Codrone-TUI live dashboard")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--logs", type=Path, default=LOG_DIR)
    p.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.toml")
    p.add_argument("--camera", default=None, help="/dev/videoN or a camera URL (default: config [bot] camera_url)")
    p.add_argument("--camera-size", default="1280x720")
    p.add_argument("--camera-fps", type=int, default=10)
    p.add_argument("--ffmpeg", default=None)
    a = p.parse_args(argv)
    try:
        bot = (tomllib.loads(a.config.read_text(encoding="utf-8")).get("bot") or {}) if a.config.exists() else {}
    except (OSError, tomllib.TOMLDecodeError) as exc:
        print(f"config: {exc}", file=sys.stderr)
        bot = {}
    keys = KeyStore()
    trainer = None
    if bot.get("trainer_url"):
        token, _ = keys.lookup("trainer", TOKEN_ENV)
        trainer = TrainerClient(str(bot["trainer_url"]), token or "", timeout_s=5.0)
    source = camera_source(a.camera, bot)
    camera = CameraRelay(source, ffmpeg=a.ffmpeg or find_ffmpeg(), size=a.camera_size, fps=a.camera_fps) \
        if source else None
    dash = Dashboard(a.logs, trainer, str(bot.get("ollama_url") or "http://127.0.0.1:11434"), camera)
    key = dashboard_key(keys)
    try:
        server = make_server(dash, a.host, a.port, key)
    except ValueError as exc:
        print(f"dashboard: {exc}", file=sys.stderr)
        return 2
    where = write_url_file(f"http://{lan_address()}:{a.port}/?key={key}")
    print(f"dashboard on http://127.0.0.1:{a.port}/ (this computer, no key needed); from other devices: the link "
          f"in {where}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
