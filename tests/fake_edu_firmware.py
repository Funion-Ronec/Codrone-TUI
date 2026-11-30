"""A CoDrone EDU firmware stand-in for the REAL codrone_edu vendor code.

The vendor Drone object is real, so all of its blocking loops (takeoff, move_*, land) run unmodified. Only
`transfer()`, the serial write, is replaced: a small state machine models the drone's flight and movement state
(and where its position moves take it) and answers requests at once by filling the vendor's cached arrays.
"""

from __future__ import annotations

import math
import threading
import time

from codrone_tui.backend.edu import EduBackend, load_edu_lib

lib = load_edu_lib()
MF, MM = lib.ModeFlight, lib.ModeMovement


class FakeFirmware:
    def __init__(self, drone, *, start_s=0.3, takeoff_s=0.6, land_s=0.5, min_gap_s=0.004):
        self.d = drone
        self.flight = MF.Ready
        self.move = MM.Ready
        self.t_evt = 0.0
        self.move_end = 0.0
        self.start_s, self.takeoff_s, self.land_s = start_s, takeoff_s, land_s
        # Measured on a real EDU (fw 25.2.1): any packet sent within a few ms of the previous one is lost -- a request
        # 0-2 ms after another request or after a control packet got no reply 0 times in 40, 5 ms after: 39 in 40.
        self.min_gap_s = min_gap_s
        self.drop_packets = 0  # the next this-many packets of any kind are lost (a lossy link)
        self._last_packet = -1.0
        self.control = (0, 0, 0, 0)  # the stick values the drone last received
        self.drop: set[str] = set()  # request kinds (e.g. "Range") the drone stops answering
        # kind -> how many of its next requests go unanswered (a lossy link); "ControlPosition" loses position moves
        self.drop_next: dict[str, int] = {}
        self.fail: set[str] = set()  # request kinds whose write raises, like a serial error
        self.front_mm = 1500
        self.bottom_mm: int | None = None  # what the bottom sensor reads once airborne (None: 800)
        self.pos_m = (0.5, -0.25, 1.0)  # the drone's own position estimate, metres; position moves change it
        self.yaw_deg = 90.0  # the drone's own yaw, counter-clockwise
        self._leg: tuple | None = None  # the position move under way: (t0, t1, start, delta in metres)
        self.events: list[tuple[float, str]] = []
        self.answered: dict[str, int] = {}  # kind -> requests answered so far
        self.on_reply = None  # called with the kind once a reply is in (a test's hook: a key press at that moment)
        self.lock = threading.Lock()
        drone.isOpen = lambda: True
        drone.disconnect = lambda: None  # the vendor __del__ would close a serial port that was never opened
        drone.transfer = self.transfer  # an instance attribute, so EduBackend._wrap_transfer wraps this

    def ev(self, what: str) -> None:
        self.events.append((time.monotonic(), what))

    def count(self, prefix: str, after: float = 0.0) -> int:
        return sum(1 for t, e in list(self.events) if t >= after and e.startswith(prefix))

    def first(self, prefix: str, after: float = 0.0) -> float | None:
        return next((t for t, e in list(self.events) if t >= after and e.startswith(prefix)), None)

    def _advance(self) -> None:
        now = time.monotonic()
        if self.flight is MF.Start and now - self.t_evt > self.start_s:
            self.flight, self.t_evt = MF.TakeOff, now
        if self.flight is MF.TakeOff and now - self.t_evt > self.takeoff_s:
            self.flight, self.move = MF.Flight, MM.Hovering
        if self.flight is MF.Landing and now - self.t_evt > self.land_s:
            self.flight, self.move = MF.Ready, MM.Ready
        if self._leg is not None:
            t0, t1, start, delta = self._leg
            f = 1.0 if now >= t1 else (now - t0) / (t1 - t0)
            self.pos_m = tuple(p + dp * f for p, dp in zip(start, delta))
            if f >= 1.0:
                self._leg = None
        if self.move is MM.Moving and now > self.move_end:
            self.move = MM.Hovering

    def transfer(self, header, data):
        with self.lock:
            self._advance()
            now = time.monotonic()
            dt = header.dataType
            too_soon = now - self._last_packet < self.min_gap_s
            self._last_packet = now
            lost = self.drop_packets > 0
            if lost:
                self.drop_packets -= 1
            if too_soon or lost:
                self.ev(f"{dt.name} {getattr(getattr(data, 'dataType', None), 'name', '')} dropped".replace("  ", " "))
                return b"ok"
            if dt is lib.DataType.Command:
                if data.commandType is lib.CommandType.Stop:
                    self.ev("Stop")
                    self.flight, self.move, self._leg = MF.Ready, MM.Ready, None
                elif data.commandType is lib.CommandType.FlightEvent:
                    if data.option == lib.FlightEvent.TakeOff.value:
                        self.ev(f"TakeOff ({self.flight.name})")
                        if self.flight is MF.Ready:
                            self.flight, self.t_evt = MF.Start, now
                    elif data.option == lib.FlightEvent.Landing.value:
                        self.ev(f"Landing ({self.flight.name})")
                        if self.flight in (MF.Start, MF.TakeOff, MF.Flight):
                            self.flight, self.t_evt = MF.Landing, now
            elif dt is lib.DataType.Control:
                if type(data).__name__ == "ControlPosition":
                    if self.drop_next.get("ControlPosition", 0) > 0:
                        self.drop_next["ControlPosition"] -= 1
                        self.ev("ControlPosition dropped")
                        return b"ok"
                    self.ev(f"ControlPosition ({self.flight.name}/{self.move.name})")
                    if self.flight is MF.Flight and self.move is MM.Hovering:
                        # relative to where it is and the way it faces: every copy it gets is flown again
                        far = max(abs(data.positionX), abs(data.positionY), abs(data.positionZ))
                        end = now + far / max(0.1, data.velocity)
                        a = math.radians(self.yaw_deg)
                        delta = (data.positionX * math.cos(a) - data.positionY * math.sin(a),
                                 data.positionX * math.sin(a) + data.positionY * math.cos(a), data.positionZ)
                        self._leg = (now, max(end, now + 1e-6), self.pos_m, delta)
                        self.move, self.move_end = MM.Moving, end
                else:
                    self.control = (data.roll, data.pitch, data.yaw, data.throttle)
                    self.ev(f"Control {self.control}")
            elif dt is lib.DataType.Request:
                kind = data.dataType.name
                if kind in self.fail:
                    self.ev(f"Request {kind} failed")
                    raise OSError(f"write failed ({kind} request)")
                lossy = self.drop_next.get(kind, 0) > 0
                if lossy:
                    self.drop_next[kind] -= 1
                if kind in self.drop or lossy:
                    self.ev(f"Request {kind} dropped")
                    return b"ok"
                if kind == "State":
                    s = self.d.state_data
                    s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8] = (
                        now, lib.ModeSystem.Running, self.flight, 0, 0, 0, 80, self.move, 2)
                elif kind == "Range":
                    air = 800 if self.bottom_mm is None else self.bottom_mm
                    self.d.range_data[:] = [now, self.front_mm, 20 if self.flight is MF.Ready else air]
                elif kind == "Position":
                    self.d.position_data[:] = [now, *self.pos_m]
                elif kind == "Motion":
                    self.d.motion_data[:] = [now, 5, -3, -98, 1, 2, 3, 4, -5, self.yaw_deg]
                elif kind == "RawFlow":
                    self.d.flow_data[:] = [now, 0.1, -0.2]
                elif kind == "Altitude":
                    self.d.altitude_data[:] = [now, 38.8, 101640.0, 83.0, 0.0]
                self.answered[kind] = self.answered.get(kind, 0) + 1
                if self.on_reply is not None:
                    self.on_reply(kind)
            return b"ok"


def make_backend(flying: bool = False) -> tuple[EduBackend, FakeFirmware]:
    """An EduBackend wired to a real vendor Drone over the fake link, as if `pair` had succeeded."""
    b = EduBackend()
    drone = lib.Drone(flagShowDepLibraryVersion=False)
    fw = FakeFirmware(drone)
    b._wrap_transfer(drone)
    b._lib, b._drone, b._port = lib, drone, "fake"
    if flying:
        fw.flight, fw.move = MF.Flight, MM.Hovering
        b.flying = True
        b.pose.z = 80.0
    return b, fw
