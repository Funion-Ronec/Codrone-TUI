# One camera, any number of viewers: the dashboard's live picture, and stills for anything else that wants them
# (the bot's camera_url can point at /camera.jpg). Runs only while someone is watching, and stops IDLE_S after the
# last viewer leaves, so the camera light is off the rest of the time.
#
# Sources:
#   /dev/videoN          a webcam, through ffmpeg; the camera's own MJPEG frames are copied, not re-encoded
#   http://.../video     an MJPEG stream (e.g. a phone running an IP camera app)
#   http://.../shot.jpg  a snapshot URL, fetched FPS times a second

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
import urllib.request
from glob import glob
from pathlib import Path

SOI, EOI = b"\xff\xd8", b"\xff\xd9"
IDLE_S = 10.0
MAX_FRAME = 4 * 1024 * 1024


def find_ffmpeg() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    bundled = sorted(glob(str(Path.home() / ".hermes" / "tools" / "ffmpeg-*" / "bin" / "ffmpeg")))
    return bundled[-1] if bundled else None


def split_jpegs(buf: bytearray) -> list[bytes]:
    """Whole JPEG frames from the front of `buf` (which keeps the unfinished rest)."""
    out = []
    while True:
        start = buf.find(SOI)
        if start < 0:
            del buf[:max(0, len(buf) - 1)]
            return out
        end = buf.find(EOI, start + 2)
        if end < 0:
            if start:
                del buf[:start]
            if len(buf) > MAX_FRAME:
                buf.clear()
            return out
        out.append(bytes(buf[start:end + 2]))
        del buf[:end + 2]


class CameraRelay:
    def __init__(self, source: str, ffmpeg: str | None = None, size: str = "1280x720", fps: int = 10) -> None:
        self.source = source.strip()
        self.ffmpeg = ffmpeg or find_ffmpeg()
        self.size = size
        self.fps = max(1, int(fps))
        self.frame: bytes | None = None
        self.frame_at = 0.0
        self.seq = 0
        self.error = ""
        self.viewers = 0
        self._last_wanted = 0.0
        self._cond = threading.Condition()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen | None = None

    @property
    def kind(self) -> str:
        return "device" if self.source.startswith("/dev/") else "url"

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def describe(self) -> dict:
        return {"source": self.source if self.kind == "device" else self._safe(self.source), "kind": self.kind,
                "running": self.running, "error": self.error, "viewers": self.viewers,
                "frame_age_s": round(time.time() - self.frame_at, 2) if self.frame_at else None}

    @staticmethod
    def _safe(url: str) -> str:
        from urllib.parse import urlsplit, urlunsplit

        p = urlsplit(url)
        return urlunsplit(p._replace(netloc="***@" + (p.hostname or ""))) if p.username or p.password else url

    # viewers --------------------------------------------------------------------------------------------

    def want(self) -> None:
        """Someone is looking: make sure frames are coming."""
        with self._cond:
            self._last_wanted = time.monotonic()
            if not self.running:
                self.error = ""
                self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
                self._thread.start()

    def latest(self, max_age_s: float = 3.0, wait_s: float = 4.0) -> bytes | None:
        self.want()
        end = time.monotonic() + wait_s
        with self._cond:
            while self.frame is None or time.time() - self.frame_at > max_age_s:
                left = end - time.monotonic()
                if left <= 0 or (self.error and not self.running):
                    return None
                self._cond.wait(min(left, 0.5))
            return self.frame

    def next_frame(self, after: int, wait_s: float = 5.0) -> tuple[int, bytes | None]:
        self.want()
        end = time.monotonic() + wait_s
        with self._cond:
            while self.seq <= after:
                left = end - time.monotonic()
                if left <= 0 or (self.error and not self.running):
                    return self.seq, None
                self._cond.wait(min(left, 0.5))
            return self.seq, self.frame

    def _publish(self, jpg: bytes) -> None:
        # the camera may send faster than asked (the laptop's: about 26 fps when asked for 15); viewers get `fps`
        now = time.time()
        if self.frame_at and now - self.frame_at < 0.9 / self.fps:
            return
        with self._cond:
            self.frame, self.frame_at = jpg, now
            self.seq += 1
            self._cond.notify_all()

    def _idle(self) -> bool:
        return self.viewers <= 0 and time.monotonic() - self._last_wanted > IDLE_S

    # sources --------------------------------------------------------------------------------------------

    def _run(self) -> None:
        try:
            if self.kind == "device":
                self._run_device()
            else:
                self._run_url()
        except Exception as exc:  # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            with self._cond:
                self._cond.notify_all()

    def _run_device(self) -> None:
        if not self.ffmpeg:
            self.error = "ffmpeg not found (needed for a webcam)"
            return
        cmd = [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "v4l2", "-input_format", "mjpeg",
               "-video_size", self.size, "-framerate", str(self.fps), "-i", self.source,
               "-c:v", "copy", "-f", "mjpeg", "pipe:1"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL)
        self._proc = proc
        buf = bytearray()
        got = False
        try:
            assert proc.stdout is not None
            out = proc.stdout
            while not self._idle():
                chunk = os.read(out.fileno(), 65536)
                if not chunk:
                    break
                buf += chunk
                for jpg in split_jpegs(buf):
                    got = True
                    self._publish(jpg)
        finally:
            proc.kill()
            try:
                _, err = proc.communicate(timeout=3)
            except subprocess.TimeoutExpired:
                err = b""
            self._proc = None
            if not got:
                why = (err or b"").decode("utf-8", "replace").strip().splitlines()
                self.error = f"the webcam gave no picture: {why[-1] if why else 'ffmpeg ended'}" + \
                    (" (is another app, e.g. a Discord call, using it?)" if why and "busy" in why[-1].lower() else "")

    def _run_url(self) -> None:
        from ..bot.camera import Camera, _split_login, normalise_url

        url = normalise_url(self.source)
        plain, auth = _split_login(url)
        req = urllib.request.Request(plain, headers={"User-Agent": "codrone-tui", **auth})
        with urllib.request.urlopen(req, timeout=5.0) as r:
            if "multipart" in (r.headers.get("Content-Type") or "").lower():
                buf = bytearray()
                while not self._idle():
                    chunk = r.read1(65536)
                    if not chunk:
                        self.error = "the camera stream ended"
                        return
                    buf += chunk
                    for jpg in split_jpegs(buf):
                        self._publish(jpg)
                return
            first = r.read(MAX_FRAME)
            if first.startswith(SOI):
                self._publish(first)
        # a snapshot URL: ask again and again
        cam = Camera(url, timeout_s=5.0)
        while not self._idle():
            began = time.monotonic()
            jpg, _ = cam.snapshot()
            self._publish(jpg)
            time.sleep(max(0.0, 1.0 / self.fps - (time.monotonic() - began)))
