# What the app is doing right now, for the dashboard (codrone_tui/dashboard): logs/live.json, rewritten a few times a
# second from the telemetry poller's thread (only while a drone is connected; the dashboard shows how old it is).
# Nothing in the app waits on it or reads it back, and a failed write is simply tried again with the next sample.

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Callable

from .backend.base import Telemetry
from .bot.flightlog import _clean

LIVE_NAME = "live.json"
SETTINGS = ("margin_cm", "creep_cm_s", "creep_brake_s", "creep_tick_cm", "geofence_cm", "sensor_max_cm", "max_alt_cm")


class LiveStatus:
    def __init__(self, app: object, path: Path, every_s: float = 0.25, clock: Callable[[], float] = time.time) -> None:
        self.app = app
        self.path = Path(path)
        self.every_s = every_s
        self.clock = clock
        self._last = -1e9
        self.writes = 0

    def on_sample(self, t: Telemetry) -> None:
        now = self.clock()
        if now - self._last < self.every_s:
            return
        self._last = now
        try:
            self.write(self.snapshot(t, now))
        except Exception:  # noqa: BLE001 - the dashboard is never worth a telemetry hiccup
            pass

    def write(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.name}.tmp")
        tmp.write_text(json.dumps(_clean(data), separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, self.path)
        self.writes += 1

    def snapshot(self, t: Telemetry, now: float) -> dict:
        app = self.app
        b = getattr(app, "backend", None)
        ex = getattr(app, "executor", None)
        pose = getattr(b, "pose", None)
        data: dict = {
            "t": now, "app": getattr(app, "KIND", ""), "demo": bool(getattr(app, "demo", False)),
            "backend": getattr(b, "title", ""), "kind": getattr(b, "kind", ""),
            "connected": bool(getattr(b, "connected", False)), "flying": bool(getattr(b, "flying", False)),
            "telemetry": {
                "at": t.timestamp, "battery": t.battery, "state": t.flight_state, "front_cm": t.front_range_cm,
                "bottom_cm": t.bottom_range_cm, "pos_cm": None if t.pos_is_estimate else t.pos_cm,
                "angles_deg": t.angles_deg, "flow_cm_s": t.flow_cm_s, "flight_time_s": t.flight_time_s,
            },
            "pose": None if pose is None else {"x": pose.x, "y": pose.y, "z": pose.z, "heading": pose.heading},
            "busy": bool(getattr(ex, "busy", False)),
            "jobs": [{"label": j.label, "state": j.state, "error": j.error, "elapsed_s": round(j.elapsed, 1)}
                     for j in list(getattr(ex, "jobs", []))[-4:]],
        }
        bot = getattr(app, "bot", None)
        if bot is not None:
            s, learn = bot.settings, bot.learn
            rec = learn.recorder
            data["settings"] = {k: getattr(s, k) for k in SETTINGS}
            data["learning"] = {
                "recording": rec.path.name if rec is not None else None, "training": learn.is_training,
                "progress": learn.progress, "trainer": learn.remote.url if learn.remote is not None else None,
                "note": learn.remote_note, "pending": learn._pending is not None,
                "flights": len(learn.state.model.flights),
            }
            run = getattr(bot, "live_run", None)
            if run is not None and run.phase != "ready":
                data["live_run"] = {"goal": run.goal, "phase": run.phase, "current": run.current,
                                    "events": list(run.events)[-4:]}
        return data
