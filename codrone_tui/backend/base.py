from __future__ import annotations

import abc
import enum
import math
import threading
import time
from dataclasses import dataclass, field


class BackendError(RuntimeError):
    pass


class Aborted(Exception):
    """A stop request (soft stop, urgent land, emergency stop) ended the running command."""


class NotSupported(BackendError):
    pass


class Cap(str, enum.Enum):

    TELEMETRY = "telemetry"
    POSITION = "position"
    RANGE = "range"
    VERTICAL = "vertical"
    FLIP = "flip"
    SHAPES = "shapes"
    LED = "led"
    BUZZER = "buzzer"
    GRAB = "grab"
    TELEPORT = "teleport"
    ESTOP = "estop"
    COLOR = "color"
    TRIM = "trim"


class Direction(str, enum.Enum):
    FORWARD = "forward"
    BACKWARD = "backward"
    LEFT = "left"
    RIGHT = "right"
    UP = "up"
    DOWN = "down"


@dataclass
class Telemetry:
    timestamp: float = field(default_factory=time.time)
    battery: int | None = None
    flight_state: str | None = None
    movement_state: str | None = None
    front_range_cm: float | None = None
    bottom_range_cm: float | None = None
    wall_detected: bool | None = None
    pos_cm: tuple[float, float, float] | None = None
    angles_deg: tuple[float, float, float] | None = None
    accel: tuple[float, float, float] | None = None
    gyro: tuple[float, float, float] | None = None
    flow_cm_s: tuple[float, float] | None = None
    temperature_c: float | None = None
    pressure_pa: float | None = None
    flight_time_s: float | None = None
    pos_is_estimate: bool = False


@dataclass
class Pose:

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    heading: float = 0.0  # degrees, clockwise is positive

    def reset(self) -> None:
        self.x = self.y = self.z = self.heading = 0.0

    def copy(self) -> "Pose":
        return Pose(self.x, self.y, self.z, self.heading)

    def apply_move(self, direction: Direction, distance_cm: float) -> None:
        h = math.radians(self.heading)
        fx, fy = math.cos(h), -math.sin(h)
        lx, ly = -fy, fx
        d = float(distance_cm)
        if direction is Direction.FORWARD:
            self.x, self.y = self.x + fx * d, self.y + fy * d
        elif direction is Direction.BACKWARD:
            self.x, self.y = self.x - fx * d, self.y - fy * d
        elif direction is Direction.LEFT:
            self.x, self.y = self.x + lx * d, self.y + ly * d
        elif direction is Direction.RIGHT:
            self.x, self.y = self.x - lx * d, self.y - ly * d
        elif direction is Direction.UP:
            self.z += d
        elif direction is Direction.DOWN:
            self.z = max(0.0, self.z - d)

    def apply_turn(self, degrees_clockwise: float) -> None:
        self.heading = (self.heading + degrees_clockwise) % 360.0

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)


class DroneBackend(abc.ABC):
    # Everything the TUI / ADC routines may ask of a drone

    kind: str = "base"
    title: str = "Drone"
    caps: frozenset[Cap] = frozenset()
    stick_hz: float = 20.0
    realtime: bool = True  # False for mocks: their flying time isn't wall-clock time
    stick_cm_s: float = 100.0  # estimated speed at full forward stick (creep and dead reckoning use it)
    coast_s: float = 0.0  # after the sticks centre it keeps going about speed x this (a real drone brakes, a mock doesn't)
    stick_deg_s: float = 120.0  # estimated turn rate at full yaw stick (smooth flight steers by the drone's own yaw)
    stick_climb_cm_s: float = 100.0  # estimated climb rate at full throttle (smooth flight goes by measured height)

    def __init__(self) -> None:
        self.pose = Pose()
        self.flying = False
        self.estops = 0  # bumped by every emergency stop, so a running command can tell one happened
        self._stop = threading.Event()  # the flight executor's stop event, once bind_stop_event() is called
        self._stop_bound = False

    def bind_stop_event(self, event: threading.Event) -> None:
        # The app hands over FlightExecutor.stop_event: abort() sets it, and every job starts with it clear.
        self._stop, self._stop_bound = event, True

    def _pause(self, seconds: float) -> None:
        """A wait that a stop request ends early: raises Aborted as soon as the stop event is set."""
        if self._stop.wait(max(0.0, float(seconds))):
            raise Aborted()

    @abc.abstractmethod
    def connect(self, port: str | None = None) -> str: ...

    @abc.abstractmethod
    def disconnect(self) -> None: ...

    @property
    @abc.abstractmethod
    def connected(self) -> bool: ...

    def has(self, cap: Cap) -> bool:
        return cap in self.caps

    def require(self, cap: Cap, what: str = "") -> None:
        if cap not in self.caps:
            raise NotSupported(f"{what or cap.value} is not available on {self.title}")

    @abc.abstractmethod
    def takeoff(self) -> None: ...

    @abc.abstractmethod
    def land(self) -> None: ...

    @abc.abstractmethod
    def emergency_stop(self) -> None: ...

    @abc.abstractmethod
    def hover(self, seconds: float = 1.0) -> None: ...

    @abc.abstractmethod
    def move(self, direction: Direction, distance_cm: float, speed: float | None = None) -> None: ...

    @abc.abstractmethod
    def turn(self, degrees: float) -> None: ...

    @abc.abstractmethod
    def go(self, roll: int, pitch: int, yaw: int, throttle: int, seconds: float) -> None: ...

    def stick(self, roll: int, pitch: int, yaw: int, throttle: int, hold_s: float) -> None:
        raise NotSupported(f"live stick control is not available on {self.title}")

    def stick_time(self, seconds: float) -> float:
        # how long to really wait while the sticks fly for `seconds` (mocks run faster than life)
        return seconds

    def _drift(self, roll: int, pitch: int, yaw: int, throttle: int, seconds: float,
               cm_s: float, deg_s: float) -> None:
        s = cm_s * seconds / 100.0
        self.pose.apply_move(Direction.FORWARD, pitch * s)
        self.pose.apply_move(Direction.RIGHT, roll * s)
        self.pose.z = max(0.0, self.pose.z + throttle * s)
        self.pose.apply_turn(yaw * deg_s * seconds / 100.0)

    def flip(self, direction: str = "back") -> None:
        raise NotSupported(f"flip is not available on {self.title}")

    def shape(self, name: str, **kwargs) -> None:
        raise NotSupported(f"shape '{name}' is not available on {self.title}")

    def set_led(self, r: int, g: int, b: int, brightness: int = 255) -> None:
        raise NotSupported(f"LED is not available on {self.title}")

    def led_off(self) -> None:
        self.set_led(0, 0, 0, 0)

    def beep(self, hz: int = 440, ms: int = 200) -> None:
        raise NotSupported(f"buzzer is not available on {self.title}")

    def grab(self) -> None:
        raise NotSupported(f"gripper is not available on {self.title}")

    def release(self) -> None:
        raise NotSupported(f"gripper is not available on {self.title}")

    def teleport(self, x: float, y: float, z: float) -> None:
        raise NotSupported(f"teleport is not available on {self.title}")

    def reset_position(self) -> None:
        o = self._xy_origin
        axis = o[2] if o is not None else (self._xy_axis or 0.0)
        self._mark_xy_origin(axis + self.pose.heading)  # the new x axis: where it faces now
        self.pose.reset()

    def measured_xy(self) -> tuple[float, float] | None:
        """Where the drone itself says it is (cm, in its own fixed frame, which need not line up with `pose`), if it
        can tell and has just said so; None otherwise. The bot uses it for how far a leg really went."""
        return None

    # Where `pose` was last zeroed, in the drone's own frame: (x cm, y cm, which way pose's x axis points there, in
    # degrees clockwise from the drone's own x axis). Set at takeoff and by reset_position(); None when the drone
    # can't tell where it is.
    _xy_origin: tuple[float, float, float] | None = None
    # The axis of an origin still to be found: the drone didn't say where it was when `pose` was zeroed (one lost
    # reply used to leave the whole flight on dead reckoning). It is asked again on the next pose_xy().
    _xy_axis: float | None = None

    def _mark_xy_origin(self, axis_deg: float) -> None:
        # call where `pose` x/y are zeroed
        self._xy_origin, self._xy_axis = None, float(axis_deg)
        self._find_xy_origin(0.0, 0.0)

    def _find_xy_origin(self, px: float, py: float) -> None:
        # the origin still to be found, from where the drone says it is now and where `pose` has it (px, py)
        a = self._xy_axis
        if a is None:
            return
        try:
            m = self.measured_xy()
        except Exception:  # noqa: BLE001 - a serial error here mustn't fail the takeoff or move that came first
            m = None
        if m is None:
            return
        r = math.radians(a)  # the inverse of the turn in pose_xy()
        ox = m[0] - (px * math.cos(r) + py * math.sin(r))
        oy = m[1] - (py * math.cos(r) - px * math.sin(r))
        self._xy_origin, self._xy_axis = (ox, oy, a), None

    def _mark_takeoff_origin(self) -> None:
        # At takeoff the drone's own frame lines up with the way it faces (its yaw read 0 there on every recorded
        # flight; whatever it reads is allowed for), while `pose` keeps the heading it had (only x and y are zeroed).
        try:
            h = self.measured_heading()
        except Exception:  # noqa: BLE001
            h = None
        self._mark_xy_origin((0.0 if h is None else h) - self.pose.heading)

    def measured_heading(self) -> float | None:
        """Which way the drone itself says it faces (degrees clockwise, in its own frame), or None if it can't tell."""
        return None

    def _late_origin(self) -> None:
        # the drone didn't answer when `pose` was zeroed: start its frame from the dead reckoning now
        if self._xy_origin is None and self._xy_axis is not None and self.flying:
            self._find_xy_origin(self.pose.x, self.pose.y)

    def pose_heading(self) -> float | None:
        """measured_heading() in the frame of `pose`, or None. The bot goes by it after turns, which come out long or
        short, and in smooth flight, which steers on the yaw stick."""
        self._late_origin()
        o = self._xy_origin
        axis = o[2] if o is not None else self._xy_axis
        h = None if axis is None else self.measured_heading()
        return None if axis is None or h is None else (h - axis) % 360.0

    def pose_xy(self) -> tuple[float, float] | None:
        """Where the drone itself says it is, in the frame of `pose` (cm from where `pose` was last zeroed), or None if
        it can't tell. The bot goes by this rather than its dead reckoning, which misses the drift while turning and
        hovering (3-10 cm/s on a real EDU) and any sideways slide."""
        self._late_origin()
        o = self._xy_origin
        m = None if o is None else self.measured_xy()
        if o is None or m is None:
            return None
        dx, dy = m[0] - o[0], m[1] - o[1]
        a = math.radians(o[2])
        return dx * math.cos(a) - dy * math.sin(a), dx * math.sin(a) + dy * math.cos(a)

    def set_belief(self, stick_cm_s: float, coast_s: float) -> None:
        """What the bot should assume about this drone from now on: speed at full stick, and how long it keeps
        going after the sticks centre (bot/learning.py sets these from what real flights showed)."""
        self.stick_cm_s = float(stick_cm_s)
        self.coast_s = float(coast_s)

    def measured_age_s(self) -> float:
        """How old the last measured_xy() answer was when it was given (it may come from a cached reply)."""
        return 0.0

    @abc.abstractmethod
    def read_telemetry(self) -> Telemetry:...

    def info(self) -> dict[str, str]:
        return {"backend": self.title}
