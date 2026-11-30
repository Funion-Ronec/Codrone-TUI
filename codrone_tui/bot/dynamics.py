# How the real CoDrone EDU moves, as a model that real flights keep correcting, and a simulated drone that flies
# by it. The trainer (training.py) flies the bot's behaviours against ModelDrone thousands of times; calibrate.py
# updates DroneModel from each recorded real flight, so the next round of training is done on a truer drone.
#
#   DroneModel   what is known about the drone: each quantity is a prior (from the first real flights) plus every
#                observation since, with how sure we are. sample() gives one plausible drone, so training covers
#                what isn't known yet; belief() is what the bot itself is told (speed, coast).
#   Physics      one drone's true behaviour, plain numbers (one simulated flight).
#   ModelDrone   a WorldMock on a virtual clock: real speed vs the bot's belief, spin-up, braking distance after the
#                sticks centre, stops that never arrive (it flies on until the next control packet, as on the second
#                real explore), range replies that never come, sensor noise, sideways wander, turn error, and the
#                time every read and turn takes. The world sees the truth; `pose` is the bot's dead reckoning.

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field, fields
from typing import Callable, TypeGuard

from ..backend.base import BackendError, Direction, Pose, Telemetry
from ..backend.mock import MockBackend
from .world import BOTTOM_CONE_DEG, World, WorldMock

# Priors, from the real flights on 2026-11-27/28 (docs/DEVELOPMENT.md, "Learning"):
#   full stick about 130 cm/s (pitch 25 flew 31-34 cm/s), about 20 cm of braking at 33 cm/s once a centre arrived,
#   about 1 range reply in 12 never answered, the front reading steady to a couple of cm at hover.
PRIOR_STICK_CM_S = (130.0, 15.0)
PRIOR_COAST_S = (0.6, 0.4)  # with nothing learned yet the bot assumes 0.6 + 0.4 = the stock 1.0 s
PRIOR_NOISE_CM = (1.5, 1.0)
PRIOR_TURN_ERROR = (0.0, 0.05)
PRIOR_STOP_LOSS = (1.0, 30.0)  # 1 lost in 30: the centre is sent 3 times now, but a lost one is what hit the wall
PRIOR_DROPOUT = (8.0, 100.0)
PRIOR_DRIFT_CM_S = (2.0, 2.0)  # for a drone nothing is known about yet (the real EDU's turns showed about 4)
# Not measured on the real EDU yet; smooth flight closes its loops on the drone's own yaw and height, so training
# samples a wide spread of these instead.
PRIOR_YAW_DEG_S = (120.0, 40.0)
PRIOR_CLIMB_CM_S = (100.0, 40.0)
FIRST_FLIGHTS_CM_S = 25.0  # the fastest creep a real flight has measured braking at, before any recording
# What each estimate can sanely stand for (its prior, and every observation), far wider than any CoDrone EDU: a
# damaged learned.json or a bad trainer reply outside these makes the model forget that entry, never go wild.
SANE: dict[str, tuple[float, float]] = {
    "stick_cm_s": (30.0, 300.0), "coast_s": (0.0, 5.0), "range_noise_cm": (0.0, 100.0), "turn_error": (-0.5, 0.5),
    "drift_cm_s": (0.0, 100.0), "yaw_deg_s": (10.0, 720.0), "climb_cm_s": (10.0, 500.0),
}
MAX_PRIOR_WEIGHT = 100.0  # an estimate's prior is worth at most this many observations
MAX_RATE_PRIOR = 1e6


@dataclass
class Estimate:
    """A learned number: a prior worth `k` observations, plus the observations (running mean and spread)."""

    prior: float
    prior_sd: float
    k: float = 3.0
    n: int = 0
    mean: float = 0.0
    m2: float = 0.0  # sum of squared deviations from `mean`

    def add(self, x: float) -> None:
        x = float(x)
        if not math.isfinite(x):
            return
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self.m2 += d * (x - self.mean)

    @property
    def value(self) -> float:
        return (self.k * self.prior + self.n * self.mean) / (self.k + self.n)

    @property
    def sd(self) -> float:
        # how much it varies from one leg (or turn, or reading) to the next
        return math.sqrt((self.k * self.prior_sd ** 2 + self.m2) / (self.k + self.n))

    @property
    def se(self) -> float:
        # how unsure `value` itself still is
        return self.sd / math.sqrt(self.k + self.n)


@dataclass
class Rate:
    """A learned probability: prior hits out of a prior total, plus what was counted."""

    prior_hits: float
    prior_total: float
    hits: int = 0
    total: int = 0

    def add(self, hit: bool) -> None:
        self.total += 1
        self.hits += bool(hit)

    @property
    def value(self) -> float:
        return (self.prior_hits + self.hits) / (self.prior_total + self.total)

    def sample(self, rng: random.Random) -> float:
        a = self.prior_hits + self.hits
        return rng.betavariate(max(a, 1e-3), max(self.prior_total + self.total - a, 1e-3))


@dataclass
class Physics:
    """One drone's true behaviour."""

    stick_cm_s: float = PRIOR_STICK_CM_S[0]  # speed at full forward stick
    coast_s: float = PRIOR_COAST_S[0]  # once a centre arrives it travels speed x this more (linear braking)
    coast_sd: float = 0.15  # ...varying this much from stop to stop
    stop_loss: float = PRIOR_STOP_LOSS[0] / PRIOR_STOP_LOSS[1]  # chance a stop never arrives
    range_dropout: float = PRIOR_DROPOUT[0] / PRIOR_DROPOUT[1]  # chance a range reply never comes
    range_noise_cm: float = PRIOR_NOISE_CM[0]
    drift_cm_s: float = PRIOR_DRIFT_CM_S[0]  # sideways wander (spread of a slowly varying sideways speed)
    turn_error_sd: float = 0.03  # a turn comes out this fraction long or short
    accel_s: float = 0.3  # spin-up: it reaches a new stick speed with this time constant
    yaw_deg_s: float = PRIOR_YAW_DEG_S[0]  # turn rate at full yaw stick
    yaw_accel_s: float = 0.15  # it reaches a new turn rate with this time constant
    climb_cm_s: float = PRIOR_CLIMB_CM_S[0]  # climb rate at full throttle
    read_s: float = 0.042  # one full telemetry read on the real link
    turn_s_per_90: float = 1.0
    turn_overhead_s: float = 0.9  # the vendor turn's hover(0.1) before and hover(0.8) after
    sensor_range_cm: float = 200.0
    far_reading: float = 999.9  # what the front sensor says with nothing in range
    hover_cm: float = 78.0
    takeoff_s: float = 4.7
    land_s: float = 4.1
    battery_start: float = 95.0  # percent at takeoff
    battery_drain_pct_s: float = 0.32  # the explore 60 took a real EDU from 100% to 79% in about 65 s airborne


def _estimates() -> dict[str, Estimate]:
    return {
        "stick_cm_s": Estimate(*PRIOR_STICK_CM_S, k=3.0),
        "coast_s": Estimate(*PRIOR_COAST_S, k=3.0),
        "range_noise_cm": Estimate(*PRIOR_NOISE_CM, k=5.0),
        "turn_error": Estimate(*PRIOR_TURN_ERROR, k=3.0),
        "drift_cm_s": Estimate(*PRIOR_DRIFT_CM_S, k=3.0),
        "yaw_deg_s": Estimate(*PRIOR_YAW_DEG_S, k=3.0),
        "climb_cm_s": Estimate(*PRIOR_CLIMB_CM_S, k=3.0),
    }


def _rates() -> dict[str, Rate]:
    return {"stop_loss": Rate(*PRIOR_STOP_LOSS), "range_dropout": Rate(*PRIOR_DROPOUT)}


@dataclass
class DroneModel:
    estimates: dict[str, Estimate] = field(default_factory=_estimates)
    rates: dict[str, Rate] = field(default_factory=_rates)
    flights: list[str] = field(default_factory=list)  # recorded flights already learned from
    fastest_cm_s: float = FIRST_FLIGHTS_CM_S  # the fastest creep real flights have shown (training stays near it)

    def est(self, name: str) -> Estimate:
        return self.estimates[name]

    def physics(self) -> Physics:
        """The best guess, nothing random."""
        e, r = self.estimates, self.rates
        return Physics(stick_cm_s=e["stick_cm_s"].value, coast_s=max(0.05, e["coast_s"].value),
                       coast_sd=e["coast_s"].sd, stop_loss=r["stop_loss"].value,
                       range_dropout=r["range_dropout"].value, range_noise_cm=max(0.0, e["range_noise_cm"].value),
                       drift_cm_s=max(0.0, e["drift_cm_s"].value),
                       yaw_deg_s=max(20.0, e["yaw_deg_s"].value), climb_cm_s=max(20.0, e["climb_cm_s"].value),
                       turn_error_sd=math.hypot(e["turn_error"].value, e["turn_error"].sd))

    def sample(self, rng: random.Random) -> Physics:
        """One drone that fits what is known: the less evidence, the wider the spread."""
        e, r = self.estimates, self.rates
        p = self.physics()
        p.stick_cm_s = max(30.0, rng.gauss(e["stick_cm_s"].value, e["stick_cm_s"].se))
        p.coast_s = max(0.05, rng.gauss(e["coast_s"].value, e["coast_s"].se))
        p.drift_cm_s = max(0.0, rng.gauss(e["drift_cm_s"].value, e["drift_cm_s"].se))
        p.stop_loss = r["stop_loss"].sample(rng)
        p.range_dropout = r["range_dropout"].sample(rng)
        p.yaw_deg_s = max(20.0, rng.gauss(e["yaw_deg_s"].value, e["yaw_deg_s"].sd))
        p.climb_cm_s = max(20.0, rng.gauss(e["climb_cm_s"].value, e["climb_cm_s"].sd))
        return p

    def belief(self) -> tuple[float, float]:
        """What the bot is told: full-stick speed, and a coast it is unlikely to exceed (mean + one spread)."""
        c = self.estimates["coast_s"]
        return self.estimates["stick_cm_s"].value, max(0.05, c.value) + c.sd

    def to_dict(self) -> dict:
        return {"estimates": {k: asdict(v) for k, v in self.estimates.items()},
                "rates": {k: asdict(v) for k, v in self.rates.items()}, "flights": list(self.flights),
                "fastest_cm_s": self.fastest_cm_s}

    def observe(self, name: str, x: float) -> bool:
        """Add an observation of estimate `name`, unless it is outside what the estimate can sanely be (SANE)."""
        lo, hi = SANE[name]
        if not (_real(x) and lo <= x <= hi):
            return False
        self.estimates[name].add(x)
        return True

    @classmethod
    def from_dict(cls, data: object, problems: list[str] | None = None) -> "DroneModel":
        # Unknown entries are ignored; broken ones keep the prior and are listed in `problems`: a damaged file or
        # a bad trainer reply can make the model forget, never go wild.
        m = cls()
        bad = problems if problems is not None else []
        if not isinstance(data, dict):
            bad.append("the drone model is not an object; using the first-flight priors")
            return m
        for key, entry in _entries(data, "estimates", bad).items():
            if key in m.estimates:
                est, why = _estimate(key, entry, m.estimates[key])
                if est is None:
                    bad.append(f"{key}: {why}; using the first-flight prior")
                else:
                    m.estimates[key] = est
        for key, entry in _entries(data, "rates", bad).items():
            if key in m.rates:
                rate, why = _rate(entry)
                if rate is None:
                    bad.append(f"{key}: {why}; using the first-flight prior")
                else:
                    m.rates[key] = rate
        flights = data.get("flights") or []
        if isinstance(flights, list):
            m.flights = [f for f in flights if isinstance(f, str)]
        else:
            bad.append("the list of flights learned from is not a list; forgot it")
        fast = data.get("fastest_cm_s")
        if _real(fast) and 5.0 <= fast <= 200.0:
            m.fastest_cm_s = float(fast)
        elif fast is not None:
            bad.append(f"fastest_cm_s {fast!r} is not a speed from 5 to 200 cm/s; using {m.fastest_cm_s:g}")
        return m


def _real(v: object) -> TypeGuard[float]:
    # a finite number, and not a bool or a number written as text (or an int too big for a float)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(float(v))
    except OverflowError:
        return False


def _count(v: object) -> TypeGuard[float]:
    return _real(v) and v >= 0 and float(v).is_integer()


def _entries(data: dict, part: str, bad: list[str]) -> dict:
    raw = data.get(part) or {}
    if isinstance(raw, dict):
        return raw
    bad.append(f"the model's {part} are not an object; using the first-flight priors")
    return {}


def _estimate(key: str, raw: object, default: Estimate) -> tuple[Estimate | None, str]:
    # `default` (the first-flight one) gives the prior's weight k if the entry leaves it out
    if not isinstance(raw, dict):
        return None, "not an object"
    lo, hi = SANE[key]
    vals = {f.name: raw[f.name] for f in fields(Estimate) if f.name in raw}
    for k, v in vals.items():
        if not _real(v):
            return None, f"{k} {v!r} is not a number"
    if "prior" not in vals or "prior_sd" not in vals:
        return None, "no prior"
    n = vals.pop("n", 0)
    if not _count(n):
        return None, f"n {n!r} is not a count"
    e = Estimate(**{"k": default.k, **{k: float(v) for k, v in vals.items()}}, n=int(n))
    if not lo <= e.prior <= hi:
        return None, f"prior {e.prior:g} is outside {lo:g}-{hi:g}"
    if not 0.0 <= e.prior_sd <= hi - lo:
        return None, f"prior_sd {e.prior_sd:g} is outside 0-{hi - lo:g}"
    if not 0.0 < e.k <= MAX_PRIOR_WEIGHT:
        return None, f"k {e.k:g} is outside 0-{MAX_PRIOR_WEIGHT:g}"
    if e.n == 0:
        e.mean = 0.0
    elif not lo <= e.mean <= hi:
        return None, f"the mean of {e.n} observation(s), {e.mean:g}, is outside {lo:g}-{hi:g}"
    # n values within lo..hi are never further apart than that
    if not 0.0 <= e.m2 <= e.n * ((hi - lo) / 2.0) ** 2 * (1.0 + 1e-9) + 1e-9:
        return None, f"m2 {e.m2:g} doesn't fit {e.n} observation(s) within {lo:g}-{hi:g}"
    return e, ""


def _rate(raw: object) -> tuple[Rate | None, str]:
    if not isinstance(raw, dict):
        return None, "not an object"
    vals = {"hits": 0, "total": 0, **{k: raw[k] for k in ("prior_hits", "prior_total", "hits", "total") if k in raw}}
    for k, v in vals.items():
        if not _real(v):
            return None, f"{k} {v!r} is not a number"
    if "prior_hits" not in vals or "prior_total" not in vals:
        return None, "no prior"
    ph, pt, hits, total = (vals[k] for k in ("prior_hits", "prior_total", "hits", "total"))
    if not 0.0 < ph < pt <= MAX_RATE_PRIOR:
        return None, f"prior {ph:g} of {pt:g} is not a probability between 0 and 1"
    if not (_count(hits) and _count(total) and hits <= total):
        return None, f"{hits!r} of {total!r} is not a count"
    return Rate(float(ph), float(pt), int(hits), int(total)), ""


class SimClock:
    def __init__(self) -> None:
        self.t = 0.0

    def now(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += max(0.0, float(seconds))


class SimExecutor:
    """The flight executor for a simulated flight: its waits pass on the drone's virtual clock."""

    def __init__(self, drone: "ModelDrone") -> None:
        self.drone = drone

    def check(self) -> None:
        pass

    def sleep(self, seconds: float) -> None:
        self.drone.clock.advance(seconds)


STEP_S = 0.02


class ModelDrone(WorldMock):
    title = "Simulated CoDrone EDU"

    def __init__(self, world: World, physics: Physics, *, seed: int = 0, belief_stick_cm_s: float | None = None,
                 belief_coast_s: float | None = None) -> None:
        super().__init__("edu", world, time_scale=0.0, sensor_max_cm=physics.sensor_range_cm,
                         far_reading=physics.far_reading, seed=seed)
        self.title = type(self).title
        self.physics = physics
        self.clock = SimClock()
        self.rng = random.Random(seed)
        # what the bot believes about the drone (the backend's stick_cm_s / coast_s, as EduBackend has them)
        self.speed_cm_s = physics.stick_cm_s if belief_stick_cm_s is None else float(belief_stick_cm_s)
        self.coast_s = physics.coast_s if belief_coast_s is None else float(belief_coast_s)
        self.truth = Pose()
        # velocity in the room's frame: turning the drone doesn't turn a slide it is still in
        self._vx = self._vy = 0.0
        self._v_target = 0.0  # forward speed the last stick that arrived asks for, along the heading
        self._side_target = 0.0  # ...and to the right (the roll stick)
        self._yaw_target = self._yaw_rate = 0.0  # degrees a second, clockwise (the yaw stick)
        self._vz_target = self._vz = 0.0  # cm/s up (the throttle)
        self._decel = 0.0  # braking rate once a centre has arrived
        self._wx = self._wy = 0.0  # sideways wander
        self._t = 0.0  # physics integrated up to here
        self.stops = 0
        self.lost_stops = 0
        self.flown_cm = 0.0
        self.air_s = 0.0  # seconds flown, for the battery
        self.max_from_takeoff_cm = 0.0
        self.min_clearance_cm = math.inf
        self.cells: set[tuple[int, int]] = set()
        # a telemetry sample every sample_every_s of virtual time, as the app's 5 Hz poller takes them on the real
        # drone: on_sample(telemetry, at) (the flight recorder's sample() in a recorded simulated flight)
        self.on_sample: Callable[[Telemetry, float], object] | None = None
        self.sample_every_s = 0.2
        self._next_sample = 0.0
        self._sample_rng = random.Random(seed ^ 0x5A5A5A)  # its own stream: sampling doesn't change the flight

    def stick_time(self, seconds: float) -> float:
        return seconds  # virtual seconds: SimExecutor.sleep moves the clock

    # physics ---------------------------------------------------------------------------------------------

    def _advance(self) -> None:
        end = self.clock.t
        while self._t < end - 1e-9 and self.crashed is None:
            dt = min(STEP_S, end - self._t)
            self._step(dt)
            self._t += dt
            if self.on_sample is not None and self._t >= self._next_sample:
                self._next_sample = self._t + self.sample_every_s
                self.on_sample(self._telemetry(self._sample_rng), self._t)
        self._t = max(self._t, end)

    def _step(self, dt: float) -> None:
        if not self.flying:
            return
        self.air_s += dt
        p = self.physics
        tr = self.truth
        if self._v_target or self._side_target:  # a forward/sideways stick: head for that velocity
            h = math.radians(tr.heading)
            fx, fy = math.cos(h), -math.sin(h)  # forward along the heading
            rx, ry = -math.sin(h), -math.cos(h)  # right: the heading turned 90 degrees clockwise
            tx = self._v_target * fx + self._side_target * rx
            ty = self._v_target * fy + self._side_target * ry
            k = min(1.0, dt / max(1e-3, p.accel_s))
            self._vx += (tx - self._vx) * k
            self._vy += (ty - self._vy) * k
        else:  # braking (linear, from when the centre arrived) or holding still
            speed = math.hypot(self._vx, self._vy)
            if speed > 0:
                f = max(0.0, speed - self._decel * dt) / speed if self._decel > 0 else 0.0
                self._vx, self._vy = self._vx * f, self._vy * f
        if self._yaw_target or self._yaw_rate:
            self._yaw_rate += (self._yaw_target - self._yaw_rate) * min(1.0, dt / max(1e-3, p.yaw_accel_s))
            if not self._yaw_target and abs(self._yaw_rate) < 0.1:
                self._yaw_rate = 0.0
            tr.heading = (tr.heading + self._yaw_rate * dt) % 360.0
        if self._vz_target or self._vz:
            self._vz += (self._vz_target - self._vz) * min(1.0, dt / max(1e-3, p.accel_s))
            if not self._vz_target and abs(self._vz) < 0.1:
                self._vz = 0.0
            nz = tr.z + self._vz * dt
            for b in self.world.boxes:  # climbing or coming down into something
                if b.at_height(nz) and not b.at_height(tr.z) and b.distance(tr.x, tr.y) < self.radius_cm:
                    self._crash(b.name)
                    return
            if nz <= 2.0:
                self._crash("floor")
                return
            tr.z = nz
        if p.drift_cm_s > 0:
            g = p.drift_cm_s * math.sqrt(2.0 * dt)
            self._wx += -self._wx * dt + self.rng.gauss(0.0, g)
            self._wy += -self._wy * dt + self.rng.gauss(0.0, g)
        nx = tr.x + (self._vx + self._wx) * dt
        ny = tr.y + (self._vy + self._wy) * dt
        hit = self.world.collision(tr.x, tr.y, nx, ny, tr.z, self.radius_cm)
        if hit is not None:
            b, f = hit
            f = max(0.0, f - 0.02)
            tr.x, tr.y = tr.x + (nx - tr.x) * f, tr.y + (ny - tr.y) * f
            self._crash(b.name)
            return
        self.flown_cm += math.hypot(nx - tr.x, ny - tr.y)
        tr.x, tr.y = nx, ny
        self.cells.add((int(math.floor(nx / 10.0)), int(math.floor(ny / 10.0))))
        self.max_from_takeoff_cm = max(self.max_from_takeoff_cm, math.hypot(nx, ny))
        for b in self.world.boxes:
            if b.at_height(tr.z, 5.0):
                self.min_clearance_cm = min(self.min_clearance_cm, b.distance(nx, ny) - self.radius_cm)

    def _crash(self, name: str) -> None:
        self.crashed = name
        self.flying = False
        self._stop_dead()
        self.min_clearance_cm = min(self.min_clearance_cm, 0.0)
        self.truth.z = self.pose.z = 0.0
        self.log.append(("crash", name))

    def _stop_dead(self) -> None:
        self._vx = self._vy = self._wx = self._wy = self._v_target = self._decel = 0.0
        self._side_target = self._yaw_target = self._yaw_rate = self._vz_target = self._vz = 0.0

    @property
    def speed_now(self) -> float:
        return math.hypot(self._vx, self._vy)

    def _raise_if_crashed(self) -> None:
        if self.crashed is not None:
            raise BackendError(f"CRASH: the drone hit {self.crashed} at ({self.truth.x:.0f}, {self.truth.y:.0f})")

    def _control(self, pitch: float, roll: float = 0.0, yaw: float = 0.0, throttle: float = 0.0) -> None:
        # one control packet: a forward/sideways stick sets the velocity it heads for; sticks centred (if that packet
        # arrives) start braking. Yaw and throttle set a turn rate and a climb rate, and stop when centred.
        p = self.physics
        if pitch or roll:
            self._v_target = pitch / 100.0 * p.stick_cm_s
            self._side_target = roll / 100.0 * p.stick_cm_s
        elif self._v_target or self._side_target:
            self.stops += 1
            if self.rng.random() < p.stop_loss:
                self.lost_stops += 1
                return  # never got there: it flies on at the last stick until the next packet
            coast = max(0.05, self.rng.gauss(p.coast_s, p.coast_sd))
            self._v_target = self._side_target = 0.0
            self._decel = self.speed_now / (2.0 * coast)
        self._yaw_target = yaw / 100.0 * p.yaw_deg_s
        self._vz_target = throttle / 100.0 * p.climb_cm_s

    # the backend ----------------------------------------------------------------------------------------

    def takeoff(self) -> None:
        self._check("takeoff")
        self.log.append(("takeoff",))
        self.clock.advance(self.physics.takeoff_s)
        self._t = self.clock.t
        self.crashed = None
        self.flying = True
        self._stop_dead()
        self.pose.x = self.pose.y = 0.0
        self.pose.z = self.physics.hover_cm
        self.truth = self.pose.copy()
        self._mark_xy_origin(0.0)  # measured_xy() here is the truth in the pose frame itself

    def land(self) -> None:
        self._advance()
        self._check("land")
        self.log.append(("land",))
        self._control(0)
        self.clock.advance(self.physics.land_s)
        self._advance()
        self.flying = False
        self.pose.z = self.truth.z = 0.0

    def emergency_stop(self) -> None:
        self._advance()
        self.log.append(("emergency_stop",))
        self.flying = False
        self._stop_dead()
        self.pose.z = self.truth.z = 0.0

    def hover(self, seconds: float = 1.0) -> None:
        self._advance()
        self._raise_if_crashed()
        self._check("hover")
        self.log.append(("hover", seconds))
        self._control(0)
        self.clock.advance(seconds)
        self._advance()

    def stick(self, roll: int, pitch: int, yaw: int, throttle: int, hold_s: float) -> None:
        self._advance()
        self._raise_if_crashed()
        MockBackend.stick(self, roll, pitch, yaw, throttle, hold_s)  # the bot's dead reckoning, at its belief
        if self.flying:
            self._control(pitch, roll, yaw, throttle)

    def turn(self, degrees: float) -> None:
        self._advance()
        self._raise_if_crashed()
        self._check("turn")
        if not self.flying:
            raise BackendError("drone is not flying")
        p = self.physics
        self.log.append(("turn", degrees))
        self._control(0)  # the vendor turn starts with hover(0.1): a control packet
        self.clock.advance(0.1)
        self._advance()
        self._raise_if_crashed()
        err = self.rng.gauss(0.0, p.turn_error_sd) if p.turn_error_sd > 0 else 0.0
        self.truth.heading = (self.truth.heading + degrees * (1.0 + err)) % 360.0
        self.pose.apply_turn(degrees)
        self.clock.advance(max(0.0, p.turn_overhead_s - 0.1) + abs(degrees) / 90.0 * p.turn_s_per_90)
        self._advance()

    def move(self, direction: Direction, distance_cm: float, speed: float | None = None) -> None:
        self._advance()
        self._raise_if_crashed()
        self._check("move")
        direction = Direction(direction)
        if not self.flying:
            raise BackendError("drone is not flying")
        self.log.append(("move", direction.value, distance_cm, speed))
        self._control(0)
        end = self.truth.copy()
        end.apply_move(direction, distance_cm)
        if direction not in (Direction.UP, Direction.DOWN):
            hit = self.world.collision(self.truth.x, self.truth.y, end.x, end.y, self.truth.z, self.radius_cm)
            if hit is not None:
                b, f = hit
                f = max(0.0, f - 0.02)
                self.truth.x += (end.x - self.truth.x) * f
                self.truth.y += (end.y - self.truth.y) * f
                self._crash(b.name)
                self._raise_if_crashed()
        self.flown_cm += math.hypot(end.x - self.truth.x, end.y - self.truth.y)
        self.truth.x, self.truth.y, self.truth.z = end.x, end.y, end.z
        self.pose.apply_move(direction, distance_cm)
        self.clock.advance(abs(distance_cm) / (100.0 * (0.5 if speed is None else max(0.1, float(speed)))) + 1.0)
        self._t = self.clock.t

    def measured_xy(self) -> tuple[float, float] | None:
        if not self.connected:
            return None
        self._advance()
        return self.truth.x, self.truth.y

    def measured_heading(self) -> float | None:
        if not self.connected:
            return None
        self._advance()
        return self.truth.heading

    def read_telemetry(self) -> Telemetry:
        if not self.connected:
            raise BackendError("not connected")
        self.clock.advance(self.physics.read_s)
        self._advance()
        return self._telemetry(self.rng)

    def _telemetry(self, rng: random.Random) -> Telemetry:
        p, tr = self.physics, self.truth
        front = bottom = None
        if rng.random() >= p.range_dropout:
            d = self.world.raycast(tr.x, tr.y, tr.z, tr.heading, p.sensor_range_cm)
            noise = rng.gauss(0.0, p.range_noise_cm) if p.range_noise_cm > 0 else 0.0
            front = p.far_reading if d is None else round(max(0.0, d + noise), 1)
            # the bottom sensor: the floor, or the top of whatever is in its cone (as WorldMock, BOTTOM_CONE_DEG)
            reach = max(3.0, tr.z * math.tan(math.radians(BOTTOM_CONE_DEG / 2)))
            under = max((b.z1 for b in self.world.boxes if b.z1 < tr.z and b.distance(tr.x, tr.y) < reach),
                        default=0.0)
            bottom = round(max(0.0, tr.z - under + noise), 1)
        yaw = ((-tr.heading + 180.0) % 360.0) - 180.0  # the EDU's yaw is counter-clockwise
        return Telemetry(
            battery=max(0, round(p.battery_start - p.battery_drain_pct_s * self.air_s)),
            flight_state="Flight" if self.flying else "Ready",
            movement_state="Moving" if self.speed_now > 1.0 else ("Hovering" if self.flying else "Ready"),
            front_range_cm=front, bottom_range_cm=bottom, wall_detected=None if front is None else front < 50,
            pos_cm=(round(tr.x, 1), round(tr.y, 1), round(tr.z, 1)), angles_deg=(0.0, 0.0, round(yaw, 1)),
        )

    def info(self) -> dict[str, str]:
        return {**super().info(), "physics": f"{self.physics.stick_cm_s:.0f} cm/s, coast {self.physics.coast_s:.2f} s"}
