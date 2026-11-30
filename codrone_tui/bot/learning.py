# The sim-to-real loop, as the app runs it:
#
#   1. every real CoDrone EDU flight is recorded (flightlog.py): the poller's samples plus the bot's legs and turns
#   2. when it lands, the drone model is recalibrated from that flight (calibrate.py), and the bot is told the
#      drone's real speed and coasting straight away
#   3. then (`learn auto on`, the default) the bot's settings are retrained in simulation on the updated model
#      (training.py), in the background, and only while the drone is on the ground; settings that pass the safety
#      gate are used from the next flight on
#
# With `trainer_url` in config.toml [bot], steps 2 and 3 happen on the trainer service on another computer
# (trainer_service.py, e.g. bebian) instead: the flight is sent there after landing, and what it learned comes back
# and is used once the drone is on the ground. Flights it couldn't send wait in logs/flights and go with the next one
# (or `learn sync`). This computer then never trains.
#
# Everything learned is kept in logs/learned.json (with a trainer: a copy of the trainer's). Precedence, lowest first:
# the built-in defaults, what training chose, then anything config.toml [bot] sets explicitly (training leaves those
# alone).

from __future__ import annotations

import dataclasses
import json
import math
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..backend.base import DroneBackend, Telemetry
from .calibrate import calibrate
from .dynamics import DroneModel
from .flightlog import FlightRecorder, read_flight
from .navigator import Navigator
from .settings import BotSettings
from .trainer_client import TrainerClient, TrainerError, profile
from .training import TUNABLE, Runner, TrainResult, train

STATE_NAME = "learned.json"
FLIGHTS_NAME = "flights"
SPEED_HEADROOM = 1.2
LANDED_WAIT_S = 20.0  # after a flight, how long retraining waits for the flight thread to go idle
DEFAULT_BUDGET = {"generations": 8, "population": 10, "episodes": 12, "gate_episodes": 40, "seconds": 30.0}
BUDGET_KEYS = tuple(DEFAULT_BUDGET)
FOLLOW_POLL_S = 2.0  # with a trainer: how often to ask how its training is going
FOLLOW_MAX_S = 1800.0

Out = Callable[..., object]


@dataclass
class LearnedState:
    model: DroneModel = field(default_factory=DroneModel)
    trained: dict[str, float] = field(default_factory=dict)  # the tunable settings training chose
    trained_info: dict = field(default_factory=dict)  # how the last training went
    auto: bool = True  # recalibrate and retrain after every real flight

    def to_dict(self) -> dict:
        return {"version": 1, "model": self.model.to_dict(), "trained": dict(self.trained),
                "trained_info": dict(self.trained_info), "auto": self.auto}

    @classmethod
    def from_dict(cls, data: dict) -> "LearnedState":
        trained = {}
        for k, v in (data.get("trained") or {}).items():
            if k in TUNABLE and isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
                lo, hi = TUNABLE[k]
                trained[k] = min(hi, max(lo, float(v)))
        info = data.get("trained_info")
        return cls(model=DroneModel.from_dict(data.get("model") or {}), trained=trained,
                   trained_info=info if isinstance(info, dict) else {}, auto=data.get("auto") is not False)


def load_state(path: Path) -> tuple[LearnedState, str | None]:
    if not path.exists():
        return LearnedState(), None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("not a JSON object")
    except (OSError, ValueError) as exc:
        aside = path.with_name(path.name + ".damaged")
        try:
            path.replace(aside)
        except OSError:
            pass
        return LearnedState(), (f"{path.name} could not be read ({exc}); starting again from the first-flight "
                                f"priors (the old file is now {aside.name})")
    return LearnedState.from_dict(data), None


def save_state(state: LearnedState, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state.to_dict(), indent=1), encoding="utf-8")
    os.replace(tmp, path)


# training, the same here and on the trainer service ----------------------------------------------------------

def speed_bounds(model: DroneModel) -> dict[str, tuple[float, float]]:
    # Braking was only ever measured at the speeds real flights flew: train no more than SPEED_HEADROOM faster.
    # As real flights at higher speed come in, the limit moves up with them (to TUNABLE's 35 cm/s at most).
    lo, hi = TUNABLE["creep_cm_s"]
    return {"creep_cm_s": (lo, min(hi, SPEED_HEADROOM * model.fastest_cm_s))}


def budget_size(budget: dict) -> int:
    """About how many simulated explores a training with this budget flies (the gate tries up to 5 + the current;
    the trainer's second check flies the current settings and the winner on confirm_episodes rooms each)."""
    return int(budget["generations"] * budget["population"] * budget["episodes"] + 6 * budget["gate_episodes"]
               + 2 * int(budget.get("confirm_episodes") or 0))


def train_model(model: DroneModel, settings: BotSettings, explicit: set[str] | frozenset[str], field: object,
                budget: dict, *, progress: Callable[[str], object] | None = None,
                should_stop: Callable[[], bool] | None = None, runner: Runner | None = None,
                seed: int | None = None) -> TrainResult:
    # the same seed for the same model, unless asked (the trainer's constant training wants new rooms every run)
    keys = [k for k in TUNABLE if k not in explicit]
    return train(model, dataclasses.replace(settings), keys=keys, bounds=speed_bounds(model),
                 field=field, progress=progress, should_stop=should_stop,  # type: ignore[arg-type]
                 seed=1000 * len(model.flights) + 1 if seed is None else int(seed), runner=runner,
                 **{k: budget[k] for k in BUDGET_KEYS})


def training_info(r: TrainResult, flights: int) -> dict:
    return {"when": time.strftime("%Y-%m-%d %H:%M"), "flights": flights, "accepted": r.accepted, "reason": r.reason,
            "before": r.before.line(), "after": r.after.line(), "candidate": r.candidate or {}, "episodes": r.episodes}


def setting_changes(start: dict[str, float], settings: dict[str, float]) -> list[str]:
    return [f"{k} {start[k]:g} -> {v:g}" for k, v in settings.items() if k in start and v != start[k]]


class Learner:
    def __init__(self, *, settings: BotSettings, backend: Callable[[], DroneBackend | None], out: Out,
                 directory: Path | None, explicit: set[str] | frozenset[str] = frozenset(),
                 field: Callable[[], object] | None = None, background: bool = True,
                 records: Callable[[DroneBackend], bool] | None = None, clock: Callable[[], float] = time.monotonic,
                 busy: Callable[[], bool] | None = None, auto: bool | None = None,
                 train_budget: dict | None = None, remote: TrainerClient | None = None) -> None:
        self.settings = settings
        self._backend = backend
        self._out = out
        self.directory = directory
        self.explicit = set(explicit)
        self._field = field or (lambda: None)
        self.background = background
        # only a real EDU is learned from: a mock's or the simulator app's flights say nothing about the drone
        self.records = records or (lambda b: getattr(b, "kind", "") == "edu")
        self.clock = clock
        self._busy = busy or (lambda: False)
        self.budget = {**DEFAULT_BUDGET, **(train_budget or {})}
        self.remote = remote  # the trainer service, when training happens on another computer
        self.remote_note = ""  # how the last exchange with the trainer went
        self._pending: LearnedState | None = None  # the trainer's newer state, used once the drone is down
        self.recorder: FlightRecorder | None = None
        self.last_flight: Path | None = None
        self.training: threading.Thread | None = None
        self.progress = ""
        self._stop = threading.Event()
        self._closing = threading.Event()
        self._lock = threading.Lock()
        self._stock = {k: getattr(settings, k) for k in TUNABLE}
        self._stock_belief: tuple[float, float] | None = None
        problem = None
        if directory is None:
            self.state = LearnedState()
        else:
            self.state, problem = load_state(directory / STATE_NAME)
        if auto is not None:
            self.state.auto = auto
        if problem:
            self.out(problem, "warn")
        self.apply()
        if remote is not None:
            # flights recorded while the trainer was away go now, and what it learned meanwhile comes back
            self.training = self._spawn(lambda: self.sync(train=self.state.auto, quiet=True), "bot-trainer-sync")

    def out(self, text: str, kind: str = "info") -> None:
        self._out(f"learning: {text}", kind)

    def _spawn(self, work: Callable[[], object], name: str) -> threading.Thread | None:
        if not self.background:
            work()
            return None
        t = threading.Thread(target=work, name=name, daemon=True)
        t.start()
        return t

    # what has been learned, in use ---------------------------------------------------------------------

    def apply(self) -> None:
        for k, v in self.state.trained.items():
            if k in TUNABLE and k not in self.explicit:
                lo, hi = TUNABLE[k]
                setattr(self.settings, k, min(hi, max(lo, float(v))))
        b = self._backend()
        if b is not None and self.records(b) and self.state.model.flights:
            if self._stock_belief is None:
                self._stock_belief = (b.stick_cm_s, b.coast_s)
            b.set_belief(*self.state.model.belief())

    def attach(self, nav: Navigator) -> Navigator:
        nav.recorder = self.event
        return nav

    def _save(self) -> None:
        if self.directory is None:
            return
        try:
            save_state(self.state, self.directory / STATE_NAME)
        except OSError as exc:
            self.out(f"could not save {STATE_NAME}: {exc}", "warn")

    # recording (called on the poller's and the flight thread) ------------------------------------------

    def on_sample(self, t: Telemetry) -> None:
        b = self._backend()
        if b is None:
            return
        if self._pending is not None and not b.flying:
            self._use_pending()
        if self.directory is None or not self.records(b):
            return
        with self._lock:
            if b.flying and self.recorder is None:
                self._start(b)
            rec = self.recorder
        if rec is None:
            return
        rec.sample(t)
        if not b.flying:
            self._finish()

    def close(self) -> None:
        """The app is quitting: finish a recording in progress (learn from it, but don't start training here;
        a trainer service may still train on it)."""
        self._closing.set()
        with self._lock:
            rec, self.recorder = self.recorder, None
        if rec is not None:
            rec.close()
            self.last_flight = rec.path
            if self.remote is not None:
                self._send([rec.path], train=self.state.auto, follow=False, timeout=5.0)
            else:
                self.learn_from(rec.path, then_train=False)
        self._stop.set()

    def event(self, kind: str, data: dict) -> None:
        rec = self.recorder
        if rec is not None:
            rec.event(kind, data)

    def note(self, text: str) -> bool:
        rec = self.recorder
        if rec is not None:
            rec.note(text)
            return True
        if self.last_flight is not None and self.last_flight.exists():
            with self.last_flight.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"kind": "note", "t": None, "text": str(text), "after_landing": True}) + "\n")
            return True
        return False

    def _start(self, b: DroneBackend) -> None:
        assert self.directory is not None
        folder = self.directory / FLIGHTS_NAME
        stem = f"flight-{time.strftime('%Y_%m_%d_%H_%M_%S')}"
        path, n = folder / f"{stem}.jsonl", 1
        while path.exists():
            n += 1
            path = folder / f"{stem}-{n}.jsonl"
        rec = FlightRecorder(path, clock=self.clock)
        rec.start({"backend": b.title, "belief": {"stick_cm_s": b.stick_cm_s, "coast_s": b.coast_s},
                   "settings": {k: getattr(self.settings, k) for k in (*TUNABLE, "geofence_cm")},
                   "model_flights": len(self.state.model.flights)})
        self.recorder = rec
        self.out(f"recording this flight to {FLIGHTS_NAME}/{path.name}", "dim")

    def _finish(self) -> None:
        with self._lock:
            rec, self.recorder = self.recorder, None
        if rec is None:
            return
        rec.close()
        self.last_flight = rec.path
        self.learn_from(rec.path, then_train=self.state.auto)

    def learn_from(self, path: Path, then_train: bool = False) -> bool:
        if self.remote is not None:
            # off the poller's thread: the trainer may be slow or away
            t = self._spawn(lambda: self.sync(train=then_train, also=[path]), "bot-trainer-send")
            if t is not None:
                self.training = t
            return True
        try:
            flight = read_flight(path)
        except OSError as exc:
            self.out(f"could not read {path.name}: {exc}", "error")
            return False
        if not flight.legs:
            self.out(f"{path.name}: {len(flight.samples)} samples but no bot legs, so nothing to learn from "
                     "(the bot learns from its own creeps: explore, ahead, nav…)")
            return False
        model, report = calibrate(self.state.model, flight)
        changed = len(model.flights) > len(self.state.model.flights)
        self.state.model = model
        self._save()
        self.apply()
        self.out(("recalibrated from " if changed else "") + report[0], "ok" if changed else "info")
        for line in report[1:]:
            self._out(f"  {line}", "info")
        if changed and then_train:
            # the poller can see the drone down while the land job is still finishing: give it time
            self.start_training(wait_s=LANDED_WAIT_S)
        return changed

    # the trainer service ---------------------------------------------------------------------------------

    def calibrate_file(self, path: Path) -> None:
        """`learn calibrate`: learn from a recorded flight (here, or on the trainer even if it already has it)."""
        if self.remote is None:
            self.learn_from(path, then_train=False)
            return
        t = self._spawn(lambda: self._send([path], train=False, follow=False), "bot-trainer-send")
        if t is not None:
            self.training = t

    def sync_now(self) -> None:
        """`learn sync`, in the background."""
        def work() -> None:
            if self.sync(train=self.state.auto):
                self.out("in touch with the trainer: it has every recorded flight", "ok")

        t = self._spawn(work, "bot-trainer-sync")
        if t is not None:
            self.training = t

    def _profile(self) -> dict:
        return profile(self.settings, self.explicit, self._field())

    def _unreachable(self, exc: TrainerError, what: str) -> None:
        self.remote_note = f"{exc} at {time.strftime('%H:%M:%S')}"
        self.out(f"{exc}: {what}", "warn")

    def _adopt(self, data: object) -> None:
        """The trainer's state: used now if the drone is on the ground, otherwise as soon as it is."""
        if not isinstance(data, dict):
            return
        new = LearnedState.from_dict(data)
        new.auto = self.state.auto  # auto is this app's choice
        self._pending = new
        if self._grounded():
            self._use_pending()

    def _use_pending(self) -> None:
        with self._lock:
            new, self._pending = self._pending, None
        if new is None:
            return
        self.state = new
        self._save()
        self.apply()

    def sync(self, train: bool = False, also: list[Path] | None = None, quiet: bool = False) -> bool:
        """Send the trainer every recorded flight it doesn't have yet, take what it learned, and (train) retrain
        there if any of them taught it something. False if the trainer couldn't be reached."""
        assert self.remote is not None
        try:
            have = set(self.remote.status().get("stored") or [])
        except TrainerError as exc:
            names = ", ".join(p.name for p in also or [])
            if not quiet or names:
                self._unreachable(exc, (f"{names} stays in {FLIGHTS_NAME}/ and goes " if names else "flights go ")
                                  + "to the trainer once it's back (`learn sync`)")
            return False
        rec = self.recorder
        local = sorted(self.directory.joinpath(FLIGHTS_NAME).glob("flight-*.jsonl")) if self.directory else []
        todo = [p for p in [*local, *(also or [])] if p.name not in have and (rec is None or p != rec.path)]
        run = 0
        for p in dict.fromkeys(todo):
            # the upload itself asks for the training: if this app quits right after, the trainer still trains
            # (flights sent together queue one more training run, not one each)
            got = self._send([p], train=train, follow=False)
            if got is None:
                return False
            run = max(run, got[1])
        self.remote_note = f"in touch at {time.strftime('%H:%M:%S')}"
        if not todo:
            try:
                self._adopt(self.remote.state().get("state"))
            except TrainerError as exc:
                self._unreachable(exc, "couldn't fetch what it learned")
                return False
        if run:
            self.out(f"training on the trainer ({self.remote.url}) on what it learned…")
            self._follow(run)
        return True

    def _send(self, paths: list[Path], train: bool, follow: bool = True,
              timeout: float | None = None) -> tuple[int, int] | None:
        """Upload flights: (how many taught the trainer something, the training run it started or queued, else 0),
        or None if it couldn't be reached."""
        assert self.remote is not None
        learned = run = 0
        for path in paths:
            try:
                r = self.remote.upload(path, self._profile(), train, timeout=timeout)
            except TrainerError as exc:
                self._unreachable(exc, f"{path.name} stays in {FLIGHTS_NAME}/ and goes to the trainer once it's "
                                       "back (`learn sync`)")
                return None
            except OSError as exc:
                self.out(f"could not read {path.name}: {exc}", "error")
                continue
            self._adopt(r.get("state"))
            report = [str(line) for line in r.get("report") or []]
            changed = bool(r.get("changed"))
            learned += changed
            if report:
                self.out(("recalibrated on the trainer from " if changed else "trainer: ") + report[0],
                         "ok" if changed else "info")
                for line in report[1:]:
                    self._out(f"  {line}", "info")
            if r.get("training"):
                run = max(run, int(r.get("run") or 0))
        if run and follow:
            self._follow(run)
        return learned, run

    def _remote_train(self, generations: int | None) -> bool:
        assert self.remote is not None
        try:
            r = self.remote.train(self._profile(), generations)
        except TrainerError as exc:
            self._unreachable(exc, "couldn't start training there (this computer doesn't train)")
            return False
        self.out(f"training on the trainer ({self.remote.url}): about {r.get('size', '?')} simulated explores "
                 f"on {r.get('workers', '?')} worker(s)" + (", after the one it's running now" if r.get("queued")
                                                             else "") + "…")
        self._follow(int(r.get("run") or 0))
        return True

    def _follow(self, run: int) -> None:
        """Wait (here, or on the training thread) for the trainer's training `run`, then take its result."""
        assert self.remote is not None
        end = time.monotonic() + FOLLOW_MAX_S
        while not self._closing.is_set() and time.monotonic() < end:
            try:
                st = self.remote.status()
            except TrainerError as exc:
                self.remote_note = f"{exc} at {time.strftime('%H:%M:%S')}"
                if self._closing.wait(5.0):
                    return
                continue
            last = st.get("last_run") or {}
            self.progress = str(st.get("progress") or "")
            if int(last.get("run") or 0) >= run or not (st.get("training") or st.get("pending")):
                try:
                    self._adopt(self.remote.state().get("state"))
                except TrainerError as exc:
                    self._unreachable(exc, "couldn't fetch the training result")
                    return
                self.progress = ""
                self._report(last if int(last.get("run") or 0) >= run else None)
                return
            if self._closing.wait(FOLLOW_POLL_S):
                return
        if not self._closing.is_set():
            self.out("the trainer is still training; `learn sync` fetches the result when it's done", "warn")

    def _report(self, last: dict | None) -> None:
        if not last:
            self.out("the trainer's training ended without a result")
            return
        if last.get("stopped"):
            self.out("training on the trainer stopped (`learn stop`): nothing changed", "warn")
            return
        if last.get("error"):
            self.out(f"training on the trainer failed: {last['error']}", "error")
            return
        self._out(f"  now:     {last.get('before')}", "info")
        self._out(f"  trained: {last.get('after')}", "info")
        if last.get("candidate"):
            self._out("           (" + ", ".join(f"{k} {v:g}" for k, v in last["candidate"].items()) + ")", "dim")
        took = f" ({last['took_s']:.0f} s on the trainer)" if isinstance(last.get("took_s"), (int, float)) else ""
        if last.get("accepted"):
            when = "from now on" if self._pending is None else "once the drone is down"
            self.out(f"{last.get('reason')}: flying {when} with "
                     + (", ".join(last.get("changes") or []) or "the same values") + took, "ok")
        else:
            self.out(f"kept the current settings: {last.get('reason')}{took}")

    # training -----------------------------------------------------------------------------------------

    @property
    def is_training(self) -> bool:
        return self.training is not None and self.training.is_alive()

    def bounds(self) -> dict[str, tuple[float, float]]:
        return speed_bounds(self.state.model)

    def _grounded(self) -> bool:
        b = self._backend()
        return not ((b is not None and b.flying) or self._busy())

    def start_training(self, generations: int | None = None, wait_s: float = 0.0) -> bool:
        """Train now, or (wait_s) as soon as the drone is down and nothing is queued, within wait_s. With a trainer
        service it trains there, flying or not (it never touches the drone; its result waits for the landing)."""
        if self.is_training:
            self.out("already training -- `learn stop` ends it", "warn")
            return False
        self._stop.clear()
        if self.remote is not None:
            if self.background:
                self.training = threading.Thread(target=lambda: self._remote_train(generations),
                                                 name="bot-training", daemon=True)
                self.training.start()
                return True
            return self._remote_train(generations)
        if not self._grounded() and wait_s <= 0:
            self.out("not while flying: it trains once the drone is down", "warn")
            return False
        budget = dict(self.budget)
        if generations:
            budget["generations"] = int(generations)

        def work() -> None:
            try:
                end = time.monotonic() + wait_s
                while not self._grounded():
                    if time.monotonic() >= end or self._stop.wait(0.1):
                        if not self._stop.is_set():
                            self.out("didn't retrain: the drone kept flying (`learn train` once it's down)", "warn")
                        return
                self._train(budget)
            except Exception as exc:  # noqa: BLE001
                self.out(f"training failed: {type(exc).__name__}: {exc}", "error")
            finally:
                self.progress = ""

        if self.background:
            self.training = threading.Thread(target=work, name="bot-training", daemon=True)
            self.training.start()
        else:
            work()
        return True

    def stop_training(self) -> bool:
        if self.remote is not None:
            try:
                return bool(self.remote.stop().get("stopping"))
            except TrainerError as exc:
                self._unreachable(exc, "couldn't stop its training")
                return False
        if not self.is_training:
            return False
        self._stop.set()
        return True

    def set_constant(self, on: bool) -> dict | None:
        """`learn constant on|off`: the trainer trains one run after another on new simulated rooms (it keeps
        that across its restarts). The trainer's answer, or None if there's no trainer or it couldn't be reached."""
        if self.remote is None:
            return None
        try:
            return self.remote.continuous(on)
        except TrainerError as exc:
            self._unreachable(exc, "constant training is as it was")
            return None

    def _progress(self, text: str) -> None:
        self.progress = text
        self._out(f"  {text}", "dim")

    def _train(self, budget: dict) -> None:
        m = self.state.model
        n = len(m.flights)
        self.out(f"training in simulation on the drone model from {n} real flight(s): about "
                 f"{budget_size(budget)} simulated explores…")
        r = train_model(m, self.settings, self.explicit, self._field(), budget, progress=self._progress,
                        should_stop=lambda: self._stop.is_set() or not self._grounded())
        if r.stopped:
            self.out("training stopped (the drone took off, or `learn stop`): nothing changed", "warn")
            return
        self._out(f"  now:     {r.before.line()}", "info")
        self._out(f"  trained: {r.after.line()}", "info")
        if r.candidate:
            self._out("           (" + ", ".join(f"{k} {v:g}" for k, v in r.candidate.items()) + ")", "dim")
        self.state.trained_info = training_info(r, n)
        if r.accepted and self._grounded():
            changes = setting_changes(r.start, r.settings)
            self.state.trained.update(r.settings)
            self._save()
            self.apply()
            self.out(f"{r.reason}: flying from now on with " + (", ".join(changes) or "the same values"), "ok")
        else:
            self._save()
            self.out(f"kept the current settings: {r.reason}")

    # the rest of `learn` ---------------------------------------------------------------------------------

    def reset(self) -> bool:
        if self.remote is not None:
            try:
                fresh = self.remote.reset().get("state")
            except TrainerError as exc:
                self._unreachable(exc, "nothing was reset (the trainer keeps the model; try again once it's back)")
                return False
        else:
            fresh = None
        if self.directory is not None and (self.directory / STATE_NAME).exists():
            try:
                (self.directory / STATE_NAME).replace(self.directory / (STATE_NAME + ".bak"))
            except OSError:
                pass
        auto = self.state.auto
        self.state = LearnedState.from_dict(fresh) if isinstance(fresh, dict) else LearnedState()
        self.state.auto = auto
        self._pending = None
        for k, v in self._stock.items():
            if k not in self.explicit:
                setattr(self.settings, k, v)
        b = self._backend()
        if b is not None and self._stock_belief is not None:
            b.set_belief(*self._stock_belief)
        self._stock_belief = None
        self._save()
        return True

    def status_lines(self) -> list[str]:
        st, m = self.state, self.state.model
        e, r = m.estimates, m.rates
        stick, coast = m.belief()
        lines = [f"learning: {'auto (recalibrates after every real flight, then retrains)' if st.auto else 'auto off'}"]
        if self.remote is not None:
            lines.append(f"trainer: {self.remote.url} does the calibrating and training (this computer never "
                         f"trains); last contact: {self.remote_note or 'not yet'}")
        if m.flights:
            lines.append(f"drone model, from {len(m.flights)} real flight(s) (last {m.flights[-1]}):")
        else:
            lines.append("drone model: the first-flight priors (no recorded flight learned from yet)")
        lines += [
            f"  speed at full stick  {e['stick_cm_s'].value:.0f} cm/s +/- {e['stick_cm_s'].se:.0f}  ({e['stick_cm_s'].n} legs)",
            f"  coast after a stop   {e['coast_s'].value:.2f} s +/- {e['coast_s'].se:.2f}  ({e['coast_s'].n} stops); "
            f"the bot allows {coast:.2f} s",
            f"  stops lost {r['stop_loss'].value:.1%} ({r['stop_loss'].hits} of {r['stop_loss'].total}), range replies "
            f"lost {r['range_dropout'].value:.1%}, front jitter {e['range_noise_cm'].value:.1f} cm, "
            f"turns {e['turn_error'].value:+.1%}",
        ]
        if st.trained:
            info = st.trained_info
            lines.append("trained settings" + (f" ({info.get('when')}, {info.get('flights')} flight(s))" if info else "")
                         + ": " + ", ".join(f"{k} {v:g}" for k, v in st.trained.items()))
        else:
            lines.append("trained settings: none yet (stock defaults)")
        if st.trained_info:
            lines.append(f"  last training: {'used' if st.trained_info.get('accepted') else 'not used'} -- "
                         f"{st.trained_info.get('reason')}")
        for k in sorted(self.explicit & set(TUNABLE)):
            lines.append(f"  config.toml sets {k} = {getattr(self.settings, k):g}, so training leaves {k} alone")
        lines.append("in use now: " + ", ".join(f"{k} {getattr(self.settings, k):g}" for k in TUNABLE))
        if self._pending is not None:
            lines.append("  the trainer has newer results: they're used once the drone is down")
        rec = self.recorder
        b = self._backend()
        if rec is not None:
            lines.append(f"recording: {rec.path.name} ({rec.lines} lines)")
        elif b is not None and not self.records(b):
            lines.append("recording: only real CoDrone EDU flights are recorded and learned from")
        elif self.directory is None:
            lines.append("recording: off (no log folder)")
        else:
            lines.append("recording: starts with the next real flight")
        if self.is_training:
            lines.append(f"training: running -- {self.progress or 'starting'}")
        return lines
