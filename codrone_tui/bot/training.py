# Training the bot in simulation: fly its behaviours against ModelDrone (dynamics.py) in random rooms, many times,
# and tune the settings that decide how it flies so that it stays clear of walls and still covers ground.
#
#   random_room   four walls 2.2-5.2 m across with the takeoff point somewhere inside, plus some furniture: boxes
#                 below and above the hover height, and thin posts the beam can slide past
#   run_episode   one `explore` in one room, on one plausible drone (DroneModel.sample), on a virtual clock
#   evaluate      a batch of episodes for one set of settings, scored: ground covered, minus crashes, near misses
#                 and geofence overruns (a crash costs far more than any amount of ground)
#   train         cross-entropy search over TUNABLE settings, then a safety gate on rooms it never trained on:
#                 the result is only offered if it crashes no more than the current settings and scores better
#   run_jobs      the episodes, one after another in this process; ParallelRunner spreads them over worker
#                 processes instead (the trainer service, trainer_service.py), with the same results

from __future__ import annotations

import concurrent.futures
import dataclasses
import math
import multiprocessing
import random
import statistics
from dataclasses import dataclass
from typing import Callable, Sequence

from ..adc.field import FieldConfig
from ..backend.base import BackendError
from . import behaviours
from .context import BotContext
from .dynamics import DroneModel, ModelDrone, SimExecutor
from .settings import BotSettings
from .world import World, box

WALL_CM = 10.0
END_GAP_S = 0.5  # after explore ends, about this long before the `land` that follows reaches the drone


@dataclass
class Episode:
    seed: int
    crashed: str | None
    coverage_cells: int  # 10 cm cells the drone really passed over
    flown_cm: float
    max_from_takeoff_cm: float
    min_clearance_cm: float  # closest it came to anything at its height (negative = touched)
    lost_stops: int
    stops: int
    virtual_s: float
    error: str | None = None


def random_room(rng: random.Random) -> World:
    hx, hy = rng.uniform(110.0, 260.0), rng.uniform(110.0, 260.0)
    # the takeoff point (0, 0) anywhere at least 60 cm from the walls
    cx, cy = rng.uniform(-(hx - 60.0), hx - 60.0), rng.uniform(-(hy - 60.0), hy - 60.0)
    boxes = [
        box("north wall", cx, cy + hy, 2 * hx + WALL_CM, WALL_CM, 0, 300),
        box("south wall", cx, cy - hy, 2 * hx + WALL_CM, WALL_CM, 0, 300),
        box("east wall", cx + hx, cy, WALL_CM, 2 * hy + WALL_CM, 0, 300),
        box("west wall", cx - hx, cy, WALL_CM, 2 * hy + WALL_CM, 0, 300),
    ]
    for i in range(rng.randint(0, 4)):
        thin = rng.random() < 0.3
        sx, sy = (8.0, 8.0) if thin else (rng.uniform(25.0, 80.0), rng.uniform(25.0, 80.0))
        top = 200.0 if thin else rng.choice((45.0, 75.0, 110.0, 200.0))
        for _ in range(20):
            x, y = rng.uniform(cx - hx + sx, cx + hx - sx), rng.uniform(cy - hy + sy, cy + hy - sy)
            if math.hypot(x, y) > 50.0 + max(sx, sy):
                boxes.append(box(f"{'post' if thin else 'box'} {i + 1}", x, y, sx, sy, 0, top))
                break
    return World(boxes, name="room")


def run_episode(model: DroneModel, settings: BotSettings, seed: int, seconds: float = 30.0, *,
                field: FieldConfig | None = None, world: World | None = None) -> Episode:
    rng = random.Random(seed)
    world = world if world is not None else random_room(rng)
    physics = model.sample(rng)
    stick, coast = model.belief()
    drone = ModelDrone(world, physics, seed=rng.randrange(2 ** 31), belief_stick_cm_s=stick, belief_coast_s=coast)
    drone.connect(None)
    drone.takeoff()
    start = drone.clock.t
    ctx = BotContext(drone, SimExecutor(drone), field=field if field is not None else FieldConfig(),
                     settings=settings, log=lambda message: None, clock=drone.clock.now)
    error = None
    try:
        behaviours.explore(ctx, seconds, seed=rng.randrange(2 ** 31))
    except BackendError as exc:  # a crash, or the bot giving up
        if drone.crashed is None:
            error = str(exc)
    if drone.crashed is None:
        # the real flight ends with `land`: until it arrives, a drone whose last stop was lost keeps going
        drone.clock.advance(END_GAP_S)
        try:
            drone.land()
        except BackendError:
            pass
    return Episode(seed=seed, crashed=drone.crashed, coverage_cells=len(drone.cells), flown_cm=drone.flown_cm,
                   max_from_takeoff_cm=drone.max_from_takeoff_cm, min_clearance_cm=drone.min_clearance_cm,
                   lost_stops=drone.lost_stops, stops=drone.stops, virtual_s=drone.clock.t - start, error=error)


# scoring ---------------------------------------------------------------------------------------------------

# What training may change, and how far. The limits are safety limits: however well it does in simulation, it never
# flies closer to things than the stock 30 cm margin, faster than 35 cm/s, or with a brake wait under 0.3 s, because
# the simulator doesn't know everything (glass, cables, a person walking in). It can only get more careful there.
TUNABLE: dict[str, tuple[float, float]] = {
    "margin_cm": (30.0, 70.0),
    "creep_cm_s": (12.0, 35.0),
    "creep_brake_s": (0.3, 1.5),
    "creep_tick_cm": (3.0, 10.0),
}
# Costs are in 10 cm cells of ground covered (a 30 s explore covers about 40). Crashes are rare in any one batch,
# so how close every flight came counts too (CLOSE_COST per cm inside CLOSE_CM): without it the search learned to
# fly faster for more ground and paid in near misses.
CRASH_COST = 600.0
NEAR_MISS_CM = 5.0
NEAR_MISS_COST = 150.0
CLOSE_CM = 15.0
CLOSE_COST = 2.0
FENCE_SLACK_CM = 15.0
FENCE_COST = 60.0


@dataclass
class Score:
    episodes: int = 0
    crashes: int = 0
    near_misses: int = 0
    fence_overruns: int = 0
    coverage: float = 0.0  # mean cells per episode
    closest_cm: float = math.inf
    value: float = -math.inf

    def line(self) -> str:
        return (f"{self.crashes} crash(es), {self.near_misses} near miss(es), {self.fence_overruns} fence overrun(s) in "
                f"{self.episodes} flights; {self.coverage * 0.01:.2f} m2 covered per flight; score {self.value:.1f}")


def penalty(e: Episode, settings: BotSettings) -> float:
    """What one simulated flight costs, in cells of ground: a crash, a near miss, how close it came, the fence."""
    cost = 0.0
    if e.crashed is not None:
        cost += CRASH_COST
    elif e.min_clearance_cm < NEAR_MISS_CM:
        cost += NEAR_MISS_COST
    cost += CLOSE_COST * max(0.0, CLOSE_CM - max(0.0, e.min_clearance_cm))
    if e.max_from_takeoff_cm > settings.geofence_cm + FENCE_SLACK_CM:
        cost += FENCE_COST
    return cost


# running many episodes -------------------------------------------------------------------------------------

# one episode to fly: (model, settings, seed, seconds, field)
Job = tuple[DroneModel, BotSettings, int, float, "FieldConfig | None"]
# runs jobs in order and returns their episodes; fewer than asked once `stop()` says so
Runner = Callable[[Sequence[Job], "Callable[[], bool] | None"], list[Episode]]


def run_jobs(jobs: Sequence[Job], stop: Callable[[], bool] | None = None) -> list[Episode]:
    out = []
    for model, settings, seed, seconds, field in jobs:
        if stop is not None and stop():
            break
        out.append(run_episode(model, settings, seed, seconds, field=field))
    return out


def _run_chunk(jobs: Sequence[Job]) -> list[Episode]:
    return run_jobs(jobs)


class ParallelRunner:
    """Episodes on `workers` processes. Each episode has its own seed, so the results are the same as run_jobs',
    in the same order. Fresh ("spawn") workers: the trainer service also runs threads, which don't mix with fork."""

    def __init__(self, workers: int, chunk: int = 8) -> None:
        self.workers = max(1, int(workers))
        self.chunk = max(1, int(chunk))
        self._pool = concurrent.futures.ProcessPoolExecutor(self.workers, mp_context=multiprocessing.get_context("spawn"))

    def __call__(self, jobs: Sequence[Job], stop: Callable[[], bool] | None = None) -> list[Episode]:
        futures = [self._pool.submit(_run_chunk, list(jobs[i:i + self.chunk])) for i in range(0, len(jobs), self.chunk)]
        out: list[Episode] = []
        for f in futures:
            while True:
                if stop is not None and stop():
                    for g in futures:
                        g.cancel()
                    return out
                try:
                    out.extend(f.result(timeout=0.2))
                    break
                except concurrent.futures.TimeoutError:
                    continue
        return out

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)

    def __enter__(self) -> "ParallelRunner":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def score(eps: Sequence[Episode], settings: BotSettings) -> Score:
    sc = Score(episodes=len(eps))
    sc.crashes = sum(e.crashed is not None for e in eps)
    sc.near_misses = sum(e.crashed is None and e.min_clearance_cm < NEAR_MISS_CM for e in eps)
    sc.fence_overruns = sum(e.max_from_takeoff_cm > settings.geofence_cm + FENCE_SLACK_CM for e in eps)
    sc.coverage = statistics.fmean(e.coverage_cells for e in eps) if eps else 0.0
    sc.closest_cm = min((e.min_clearance_cm for e in eps), default=math.inf)
    sc.value = sc.coverage - (statistics.fmean(penalty(e, settings) for e in eps) if eps else 0.0)
    return sc


def evaluate(model: DroneModel, settings: BotSettings, seeds: list[int], seconds: float = 30.0, *,
             field: FieldConfig | None = None, runner: Runner | None = None) -> Score:
    return score((runner or run_jobs)([(model, settings, s, seconds, field) for s in seeds], None), settings)


def clamp_bounds(bounds: dict[str, tuple[float, float]] | None) -> dict[str, tuple[float, float]]:
    """TUNABLE, narrowed by `bounds` (never widened: the TUNABLE limits are the hard ones)."""
    out = dict(TUNABLE)
    for k, (lo, hi) in (bounds or {}).items():
        if k in out:
            tlo, thi = out[k]
            nlo, nhi = max(tlo, float(lo)), min(thi, float(hi))
            out[k] = (nlo, nhi) if nlo <= nhi else (tlo, tlo)
    return out


def tuned(base: BotSettings, values: dict[str, float], bounds: dict[str, tuple[float, float]] | None = None
          ) -> BotSettings:
    """A copy of `base` with the tunable settings in `values`, clamped to TUNABLE (and `bounds`)."""
    limits = clamp_bounds(bounds)
    s = dataclasses.replace(base)
    for k, v in values.items():
        if k in limits:
            lo, hi = limits[k]
            setattr(s, k, round(min(hi, max(lo, float(v))), 2))
    return s


@dataclass
class TrainResult:
    before: Score
    after: Score
    start: dict[str, float]
    settings: dict[str, float]  # the trained values; equal to `start` when not accepted
    accepted: bool
    reason: str
    generations: int = 0
    episodes: int = 0
    stopped: bool = False
    candidate: dict[str, float] | None = None  # the best it found, used or not


def train(model: DroneModel, base: BotSettings, *, generations: int = 8, population: int = 10, episodes: int = 12,
          seconds: float = 30.0, gate_episodes: int = 40, seed: int = 0, field: FieldConfig | None = None,
          keys: list[str] | None = None, bounds: dict[str, tuple[float, float]] | None = None,
          progress: Callable[[str], object] | None = None,
          should_stop: Callable[[], bool] | None = None, runner: Runner | None = None) -> TrainResult:
    """Tune `keys` (default: all of TUNABLE, within `bounds`) for `explore` on drones drawn from `model`.
    Each generation's flights go to `runner` in one batch (default: one after another, here)."""
    rng = random.Random(seed)
    say = progress or (lambda message: None)
    stop = should_stop or (lambda: False)
    run = runner or run_jobs
    limits = clamp_bounds(bounds)
    names = [k for k in limits if keys is None or k in keys]
    start = {k: float(getattr(base, k)) for k in names}
    if not names:
        empty = Score()
        return TrainResult(empty, empty, start, start, False, "nothing left to tune (config.toml sets it all)")

    def to_u(values: dict[str, float]) -> list[float]:
        return [min(1.0, max(0.0, (values[k] - limits[k][0]) / max(1e-9, limits[k][1] - limits[k][0])))
                for k in names]

    def from_u(u: list[float]) -> dict[str, float]:
        return {k: round(limits[k][0] + min(1.0, max(0.0, x)) * (limits[k][1] - limits[k][0]), 2)
                for k, x in zip(names, u)}

    def fly(settings: list[BotSettings], seeds: list[int]) -> list[Score] | None:
        # every settings on every seed, in one batch; None if it was stopped part way
        jobs = [(model, s, seed, seconds, field) for s in settings for seed in seeds]
        if stop():
            return None
        eps = run(jobs, stop)
        if len(eps) < len(jobs):
            return None
        n = len(seeds)
        return [score(eps[i * n:(i + 1) * n], s) for i, s in enumerate(settings)]

    def stopped_result() -> TrainResult:
        empty = Score()
        return TrainResult(empty, empty, start, start, False, "stopped before it finished", done_gens, flown, True)

    mean, sd = to_u(start), [0.25] * len(names)
    finalists: list[tuple[float, dict[str, float]]] = []
    flown = 0
    done_gens = 0
    for g in range(generations):
        seeds = [rng.randrange(2 ** 31) for _ in range(episodes)]
        pool = [mean] + [[x + s * rng.gauss(0.0, 1.0) for x, s in zip(mean, sd)] for _ in range(population - 1)]
        values = [from_u(u) for u in pool]
        scores = fly([tuned(base, v, limits) for v in values], seeds)
        if scores is None:
            return stopped_result()
        flown += len(values) * episodes
        scored = sorted(((sc.value, to_u(v)) for sc, v in zip(scores, values)), key=lambda item: -item[0])
        elite = [u for _, u in scored[:max(2, population // 4)]]
        mean = [statistics.fmean(col) for col in zip(*elite)]
        sd = [max(0.04, 0.7 * s + 0.3 * statistics.pstdev(col)) for s, col in zip(sd, zip(*elite))]
        finalists.append((scored[0][0], from_u(scored[0][1])))
        done_gens = g + 1
        say(f"training {done_gens}/{generations}: best {scored[0][0]:.1f}, "
            + ", ".join(f"{k} {v:g}" for k, v in from_u(scored[0][1]).items()))

    gate_seeds = [random.Random(seed * 7919 + 1).randrange(2 ** 31) + i for i in range(gate_episodes)]
    if not finalists:
        before = evaluate(model, base, gate_seeds, seconds, field=field, runner=run)
        return TrainResult(before, before, start, start, False, "stopped before it finished", done_gens,
                           flown + gate_episodes, True)
    say("safety check on rooms it never trained in…")
    candidates: list[dict[str, float]] = []
    seen: set[tuple] = set()
    for values in [v for _, v in sorted(finalists, key=lambda f: -f[0])[:4]] + [from_u(mean)]:
        key = tuple(values.values())
        if key not in seen:
            seen.add(key)
            candidates.append(values)
    scores = fly([base] + [tuned(base, v, limits) for v in candidates], gate_seeds)
    if scores is None:
        return stopped_result()
    flown += (1 + len(candidates)) * gate_episodes
    before, tried = scores[0], list(zip(scores[1:], candidates))
    after, best = min(tried, key=lambda t: (t[0].crashes, t[0].fence_overruns, t[0].near_misses, -t[0].value))
    ok, why = decide(before, after)
    return TrainResult(before, after, start, best if ok else start, ok, why, done_gens, flown, False, best)


def decide(before: Score, after: Score) -> tuple[bool, str]:
    """Whether trained settings (scored `after`) may replace the current ones (`before`), on the same rooms.
    Safety first: never more crashes or geofence overruns; with as many crashes, never more near misses either
    (going faster for more ground mustn't buy closer shaves). Only then does ground covered count."""
    if after.crashes > before.crashes or after.fence_overruns > before.fence_overruns:
        return False, "the best it found was not safer than the current settings"
    if after.crashes < before.crashes:
        why = "fewer crashes"
    elif after.near_misses > before.near_misses:
        return False, "the best it found covers more ground but comes closer to things"
    elif after.near_misses < before.near_misses:
        why = "fewer near misses"
    elif after.value > before.value:
        why = "as safe, and covers more ground"
    else:
        return False, "the current settings already do as well"
    if after.crashes:
        why += f" (but it still crashed {after.crashes} time(s) in {after.episodes} simulated flights)"
    return True, why
