# A phone (or any network camera) watching the flight from outside. Live mode saves stills (one per step, and one
# every few seconds) next to the flight's log, so a run can be reviewed afterwards: where the drone thought it was
# and what the room actually looked like at that moment. The frames are for people (and reviewers) only; the model never sees them.
#
# Works with a snapshot URL (IP Webcam: http://<phone>:8080/shot.jpg) and with an MJPEG stream (the first frame is
# taken). Grabs run on one background thread and are skipped while the previous one is still loading, so a slow
# camera never holds the drone in a hover.

from __future__ import annotations

import base64
import http.client
import queue
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_STREAM_SCAN = 4 * 1024 * 1024  # how much of an MJPEG stream to read looking for one whole frame
SOI, EOI = b"\xff\xd8", b"\xff\xd9"
PNG = b"\x89PNG\r\n\x1a\n"
HINT = "for IP Webcam (Android) use http://<phone-ip>:8080/shot.jpg; any URL that returns a JPEG or MJPEG works"

class _LoginStaysHome(urllib.request.HTTPRedirectHandler):
    # urllib copies the camera's login onto wherever a redirect points: it goes to the camera itself only
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and _site(new.full_url) != _site(req.full_url):
            new.remove_header("Authorization")
        return new


def _site(url: str) -> tuple[str, str]:
    p = urllib.parse.urlsplit(url)
    return p.scheme.lower(), p.netloc.lower()


_OPENER = urllib.request.build_opener(_LoginStaysHome)


class CameraError(Exception):
    pass


def normalise_url(url: str) -> str:
    url = url.strip()
    if url and not _SCHEME.match(url):
        url = "http://" + url
    try:
        parts = urllib.parse.urlsplit(url)
        ok = parts.scheme in ("http", "https") and bool(parts.hostname) and (parts.port or 0) >= 0
    except ValueError:  # (its text repeats the URL)
        ok = False
    if not ok:
        raise CameraError(f"not a camera URL: {safe_url(url)!r} ({HINT})")
    return url


_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://")


def _first(text: str, chars: str) -> int:
    return min((i for i in (text.find(c) for c in chars) if i >= 0), default=-1)


def safe_url(url: str) -> str:
    # what gets printed, logged or shown. Done on the string, not urlsplit (a password with a / # or ? in it, or a
    # URL without http://, fools that): a login (up to the last @) goes, and so does everything from the first ? ; or
    # # (a password or key often sits there). An @ after one of those (an email in the query, or a ? in a password)
    # can't be told apart: then only the scheme is shown. Masking a bit too much of a URL on show does no harm.
    url = url.strip()
    m = _SCHEME.match(url)
    scheme, rest = (m.group(0), url[m.end():]) if m else ("", url)
    at, cut = rest.rfind("@"), _first(rest, "?;#")
    if at >= 0 and 0 <= cut < at:
        return scheme + "***"
    if at >= 0:
        rest = "***@" + rest[at + 1:]
        cut = _first(rest, "?;#")
    if cut >= 0:
        rest = rest[:cut + 1] + "***"
    return scheme + rest


def may_hold_login(url: str) -> bool:
    """Whether safe_url hides part of `url`: then anything that repeats bits of it (an error) mustn't be shown."""
    return any(c in url for c in "@?;#")


def _split_login(url: str) -> tuple[str, dict[str, str]]:
    # urllib can't take user:password@ in the URL itself; send it as basic auth instead
    parts = urllib.parse.urlsplit(url)
    if not (parts.username or parts.password):
        return url, {}
    host = parts.hostname or ""
    if parts.port:
        host += f":{parts.port}"
    cred = f"{urllib.parse.unquote(parts.username or '')}:{urllib.parse.unquote(parts.password or '')}"
    plain = urllib.parse.urlunsplit(parts._replace(netloc=host))
    return plain, {"Authorization": "Basic " + base64.b64encode(cred.encode()).decode()}


class Camera:
    def __init__(self, url: str, timeout_s: float = 3.0) -> None:
        self.url = normalise_url(url)
        self.timeout_s = float(timeout_s)

    def __repr__(self) -> str:
        return f"Camera({safe_url(self.url)!r})"

    def snapshot(self) -> tuple[bytes, str]:
        # (image bytes, file extension); raises CameraError
        try:
            plain, auth = _split_login(self.url)  # (a bad port or IPv6 address raises here)
            req = urllib.request.Request(plain, headers={"User-Agent": "codrone-tui", **auth})
            with _OPENER.open(req, timeout=self.timeout_s) as resp:
                kind = (resp.headers.get("Content-Type") or "").lower()
                if kind.startswith("multipart/"):
                    return _first_frame(resp), "jpg"
                data = resp.read(MAX_IMAGE_BYTES + 1)
        except urllib.error.HTTPError as exc:
            raise CameraError(f"camera answered HTTP {exc.code}") from None
        except urllib.error.URLError as exc:
            raise CameraError(f"cannot reach the camera at {safe_url(self.url)} ({exc.reason})") from None
        except (TimeoutError, OSError) as exc:
            raise CameraError(f"camera did not send a picture ({exc or 'timed out'})") from None
        except (ValueError, http.client.InvalidURL):  # (their texts repeat the URL)
            raise CameraError(f"that camera URL can't be used: {safe_url(self.url)} -- {HINT}") from None
        except http.client.HTTPException as exc:
            raise CameraError(f"camera sent a broken HTTP reply ({type(exc).__name__})") from None
        if len(data) > MAX_IMAGE_BYTES:
            raise CameraError("camera sent more than 8 MB for one picture")
        if data.startswith(SOI):
            return data, "jpg"
        if data.startswith(PNG):
            return data, "png"
        what = kind.split(";")[0] or "something that isn't an image"
        raise CameraError(f"that URL sent {what}, not a picture -- {HINT}")


def _first_frame(resp) -> bytes:
    buf = b""
    while len(buf) < MAX_STREAM_SCAN:
        chunk = resp.read1(64 * 1024) if hasattr(resp, "read1") else resp.read(64 * 1024)
        if not chunk:
            break
        buf += chunk
        start = buf.find(SOI)
        if start >= 0:
            end = buf.find(EOI, start + 2)
            if end >= 0:
                return buf[start:end + 2]
    raise CameraError("no whole JPEG frame in the camera's stream")


class FrameRecorder:
    """Saves stills into one folder from a background thread. grab() never blocks."""

    def __init__(self, camera: Camera, folder: Path, say: Callable[[str, str], object] = lambda t, k="info": None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.camera = camera
        self.folder = folder
        self.say = say
        self.clock = clock
        self.saved = 0
        self.skipped = 0
        self.failed = 0
        self.last_error = ""
        self._busy = threading.Event()
        self._jobs: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._work, name="live-camera", daemon=True)
        self._thread.start()

    def grab(self, name: str) -> str | None:
        # queue one still; returns its file name (without extension: the camera decides jpg or png), or None if
        # the last one is still loading
        if self._busy.is_set():
            self.skipped += 1
            return None
        self._busy.set()
        self._jobs.put(name)
        return name

    def idle(self, timeout_s: float) -> None:
        # wait for the grab in progress, if any
        deadline = self.clock() + timeout_s
        while self._busy.is_set() and self.clock() < deadline:
            time.sleep(0.02)

    def close(self, timeout_s: float = 5.0) -> None:
        self._jobs.put(None)
        self._thread.join(timeout_s)

    def _work(self) -> None:
        while True:
            name = self._jobs.get()
            if name is None:
                return
            try:
                data, ext = self.camera.snapshot()
                self.folder.mkdir(parents=True, exist_ok=True)
                (self.folder / f"{name}.{ext}").write_bytes(data)
                self.saved += 1
            except (CameraError, OSError) as exc:
                self.failed += 1
                if str(exc) != self.last_error:  # say each different problem once, not every frame
                    self.say(f"camera: {exc}", "warn")
                self.last_error = str(exc)
            finally:
                self._busy.clear()
