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

    def bind_stop_event(self, event: threading.Event) -> None:
        # The app hands over FlightExecutor.stop_event: abort() sets it, and every job starts with it clear.
        self._stop = event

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
        self._mark_xy_origin((0.0 if o is None else o[2]) + self.pose.heading)  # the new x axis: where it faces now
        self.pose.reset()

    def measured_xy(self) -> tuple[float, float] | None:
        """Where the drone itself says it is (cm, in its own fixed frame, which need not line up with `pose`), if it
        can tell and has just said so; None otherwise. The bot uses it for how far a leg really went."""
        return None

    # Where `pose` was last zeroed, in the drone's own frame: (x cm, y cm, which way pose's x axis points there, in
    # degrees clockwise from the drone's own x axis). Set at takeoff and by reset_position(); None when the drone
    # can't tell where it is.
    _xy_origin: tuple[float, float, float] | None = None

    def _mark_xy_origin(self, axis_deg: float) -> None:
        # call where `pose` x/y are zeroed
        m = self.measured_xy()
        self._xy_origin = None if m is None else (m[0], m[1], axis_deg)

    def _mark_takeoff_origin(self) -> None:
        # At takeoff the drone's own frame lines up with the way it faces (its yaw read 0 there on every recorded
        # flight; whatever it reads is allowed for), while `pose` keeps the heading it had (only x and y are zeroed).
        h = self.measured_heading()
        self._mark_xy_origin((0.0 if h is None else h) - self.pose.heading)

    def measured_heading(self) -> float | None:
        """Which way the drone itself says it faces (degrees clockwise, in its own frame), or None if it can't tell."""
        return None

    def pose_heading(self) -> float | None:
        """measured_heading() in the frame of `pose`, or None. The bot goes by it after turns, which come out long or
        short, and in smooth flight, which steers on the yaw stick."""
        o = self._xy_origin
        h = None if o is None else self.measured_heading()
        return None if o is None or h is None else (h - o[2]) % 360.0

    def pose_xy(self) -> tuple[float, float] | None:
        """Where the drone itself says it is, in the frame of `pose` (cm from where `pose` was last zeroed), or None if
        it can't tell. The bot goes by this rather than its dead reckoning, which misses the drift while turning and
        hovering (3-10 cm/s on a real EDU) and any sideways slide."""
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
