# The flight recorder: what a real flight did, written as it happens, for calibrate.py to learn from.
# One JSON object per line in logs/flights/flight-<date>.jsonl:
#   header   when, which backend, what the bot believed (speed, coast) and its settings
#   sample   a telemetry sample (the app's 5 Hz poller): the drone's own position, front/bottom range, yaw, state
#   leg      one creep (Navigator._creep): stick, start/sync/rest positions with times, when the sticks centred, why
#   turn     one turn: the angle asked for, start and end time
#   note     anything the pilot adds (`learn note it touched the wall`)
# Every time in a flight file comes from the same clock (time.monotonic in the app, the virtual clock in a
# simulated flight), so calibration only ever compares times within one file.

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..backend.base import Telemetry


def _clean(value):
    # JSON has no inf/nan: those become null, tuples become lists
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    return value


class FlightRecorder:
    def __init__(self, path: str | Path, clock: Callable[[], float] = time.monotonic) -> None:
        self.path = Path(path)
        self.clock = clock
        self._file = None
        self._lock = threading.Lock()
        self.lines = 0

    @property
    def active(self) -> bool:
        return self._file is not None

    def start(self, header: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._file = self.path.open("w", encoding="utf-8", buffering=1)
        self._write({"kind": "header", "t": self.clock(), "started": time.strftime("%Y-%m-%d %H:%M:%S"), **header})

    def event(self, kind: str, data: dict) -> None:
        self._write({"kind": kind, "t": self.clock(), **data})

    def sample(self, t: Telemetry, at: float | None = None) -> None:
        yaw = t.angles_deg[2] if t.angles_deg is not None else None
        self._write({"kind": "sample", "t": self.clock() if at is None else at,
                     "pos": t.pos_cm if not t.pos_is_estimate else None, "front": t.front_range_cm,
                     "bottom": t.bottom_range_cm, "yaw": yaw, "state": t.flight_state, "battery": t.battery})

    def note(self, text: str) -> None:
        self.event("note", {"text": str(text)})

    def close(self) -> None:
        with self._lock:
            f, self._file = self._file, None
        if f is not None:
            f.close()

    def _write(self, obj: dict) -> None:
        line = json.dumps(_clean(obj), separators=(",", ":"))
        with self._lock:
            if self._file is None:
                return
            try:
                self._file.write(line + "\n")
                self.lines += 1
            except (OSError, ValueError):  # a full disk must never take a flight down with it
                pass


@dataclass
class Flight:
    name: str
    header: dict = field(default_factory=dict)
    samples: list[dict] = field(default_factory=list)
    legs: list[dict] = field(default_factory=list)
    turns: list[dict] = field(default_factory=list)
    notes: list[dict] = field(default_factory=list)
    bad_lines: int = 0


def read_flight(path: str | Path) -> Flight:
    p = Path(path)
    f = Flight(p.name)
    for raw in p.read_text(encoding="utf-8").splitlines():
        try:
            obj = json.loads(raw)
        except ValueError:
            f.bad_lines += 1  # e.g. the last line of a flight cut short
            continue
        if not isinstance(obj, dict):
            f.bad_lines += 1
            continue
        kind = obj.get("kind")
        if kind == "header":
            f.header = obj
        elif kind == "sample":
            f.samples.append(obj)
        elif kind == "leg":
            f.legs.append(obj)
        elif kind == "turn":
            f.turns.append(obj)
        elif kind == "note":
            f.notes.append(obj)
    return f


HEADER_MAX_CHARS = 1 << 16  # a recorder's header line is well under 1 kB


def is_flight_record(path: str | Path) -> bool:
    """Whether `path` is a flight record: a file whose first line is a recorder header. `learn calibrate` and the
    uploads to the trainer read nothing else, so no other file (keys.toml...) is ever read or sent, whatever its
    name or wherever it lies (a flight-*.jsonl name or a link in logs/flights proves nothing)."""
    p = Path(path)
    try:
        if not p.is_file():
            return False
        with p.open("r", encoding="utf-8") as f:
            obj = json.loads(f.readline(HEADER_MAX_CHARS))
    except (OSError, ValueError):  # UnicodeDecodeError is a ValueError
        return False
    if not isinstance(obj, dict) or obj.get("kind") != "header":
        return False
    t = obj.get("t")
    return isinstance(t, (int, float)) and not isinstance(t, bool)
