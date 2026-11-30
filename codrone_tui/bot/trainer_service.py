# The trainer service: learning.py's calibrating and training, on another computer (bebian), so the computer flying
# the drone never trains. After each real flight the app sends it here (trainer_client.py); this recalibrates the
# drone model from it, retrains the bot's settings in simulation on many worker processes, and the app fetches the
# result. Standard library only: any Python 3.11+ runs it with nothing installed.
#
#   CODRONE_TRAINER_TOKEN=... python3 -m codrone_tui.bot.trainer_service --data ~/codrone-trainer/data
#
# HTTP + JSON. Every call but /health needs "Authorization: Bearer <token>".
#   GET  /health           alive? (says nothing else)
#   GET  /status           training or not, its progress, the last run's result, the flights it has
#   GET  /state            what it learned (the learned.json the app keeps a copy of)
#   GET  /events?after=N   what happened since event N, for a monitor (also kept in events.jsonl)
#   POST /flights          {name, body, settings, explicit, field_toml, train}: keep, recalibrate, (train) retrain
#   POST /train            {settings, explicit, field_toml, generations}: retrain now
#   POST /stop             stop the training, constant training too
#   POST /continuous       {on}: constant training on or off (it stays that way across restarts)
#   POST /reset            forget the model and the trained settings (learned.json.bak keeps them)
#
# Constant training: one run after another, each on new simulated rooms (the same rooms again would only find the same
# thing), a short rest between runs, a new flight's run first. Trying again and again would sooner or later get a
# candidate past one safety check by luck, so every winner (constant or not) must also beat the current settings on a
# second set of rooms it has never seen before it is used.
#
# The app's settings come with every flight, so training uses its geofence and leaves what its config.toml sets
# alone. Results only replace the app's settings once the drone is on the ground (learning.py).

from __future__ import annotations

import argparse
import dataclasses
import hmac
import json
import os
import random
import re
import socket
import sys
import threading
import time
from contextlib import AbstractContextManager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, urlparse

from ..adc.field import FieldConfig, load_field
from .calibrate import calibrate
from .flightlog import read_flight
from .learning import (FLIGHTS_NAME, STATE_NAME, LearnedState, budget_size, load_state, run_of, save_state,
                       setting_changes, train_model, training_info)
from .settings import BotSettings
from .trainer_client import DEFAULT_PORT, TOKEN_ENV, for_training
from .training import ParallelRunner, Runner, Score, decide, evaluate, tuned

SERVICE = "codrone-trainer"
VERSION = 1
# About 14x what the app trains with by itself, and a five times bigger safety gate (200 rooms it never trained in)
# and a second check of any winner on 400 rooms more.
SERVICE_BUDGET = {"generations": 16, "population": 24, "episodes": 40, "gate_episodes": 200, "seconds": 30.0,
                  "confirm_episodes": 400}
CONSTANT = "constant training"
CONTINUOUS_NAME = "continuous.json"
CONTINUOUS_PAUSE_S = 30.0  # rest between constant runs: bebian stays usable and a new flight's run goes first
NAME_RE = re.compile(r"flight-[A-Za-z0-9_-]{1,80}\.jsonl")
MAX_BODY = 32 * 1024 * 1024
REQUEST_TIMEOUT_S = 15.0  # a connection that goes quiet this long mid-request is dropped (slowloris)
EVENTS_NAME = "events.jsonl"
PROFILE_NAME = "client.json"
FIELD_NAME = "field.toml"
_REST = {"rest": True}  # _next: rest first, then a constant run


class BadRequest(Exception):
    code = 400


class Conflict(Exception):
    code = 409


class Trainer:
    def __init__(self, data: Path, workers: int, budget: dict | None = None,
                 runner: Callable[[], AbstractContextManager[Runner]] | None = None, say: Callable[[str], object] = print,
                 pause_s: float = CONTINUOUS_PAUSE_S) -> None:
        self.data = Path(data)
        self.flights = self.data / FLIGHTS_NAME
        self.flights.mkdir(parents=True, exist_ok=True)
        self.workers = max(1, int(workers))
        self.budget = {**SERVICE_BUDGET, **(budget or {})}
        self._make_runner = runner or (lambda: ParallelRunner(self.workers))
        self._say = say
        self.host = socket.gethostname()
        self.lock = threading.RLock()
        self._elock = threading.Lock()
        self._stop = threading.Event()
        self._wake = threading.Event()  # ends a rest between constant runs early (a flight came in, or stop)
        self.pause_s = float(pause_s)
        self.running = False
        self.pending: dict | None = None
        self.progress = ""
        self.resets = 0  # a run started before a reset must not bring back what the reset forgot
        self.state, problem = load_state(self.data / STATE_NAME)
        info = self.state.trained_info
        self.run_seq = run_of(self.state)  # (a damaged run number counts as none)
        self.last_run: dict = {"run": self.run_seq, "accepted": info.get("accepted"), "reason": info.get("reason"),
                               "before": info.get("before"), "after": info.get("after"),
                               "candidate": info.get("candidate") or {}, "changes": [],
                               "took_s": info.get("took_s")} if info else {}
        kept = self._read_json(self.data / PROFILE_NAME)
        self.profile = self._clean_profile(kept)
        if self.profile != kept:  # an older app sent its camera login and addresses too: not kept any more
            self._write(self.data / PROFILE_NAME, json.dumps(self.profile, indent=1))
        self.last_event = max((e["id"] for e in self.events(0, limit=1)), default=0)
        if problem:
            self.event("error", problem)
        self.continuous = bool(self._read_json(self.data / CONTINUOUS_NAME).get("on"))
        self.event("up", f"trainer up on {self.host}: {self.workers} worker(s), "
                         f"{len(self.state.model.flights)} real flight(s) learned so far"
                         + (", constant training on" if self.continuous else ""))
        if self.continuous:
            self.start_training(why=CONSTANT)

    # files ----------------------------------------------------------------------------------------------

    @staticmethod
    def _read_json(path: Path) -> dict:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _write(self, path: Path, text: str) -> None:
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)

    def _save(self) -> None:
        save_state(self.state, self.data / STATE_NAME)

    def event(self, kind: str, text: str, **extra: object) -> dict:
        with self._elock:
            self.last_event += 1
            rec = {"id": self.last_event, "t": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": kind, "text": text, **extra}
            with (self.data / EVENTS_NAME).open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        self._say(f"{kind}: {text}")
        return rec

    def events(self, after: int, limit: int = 200) -> list[dict]:
        try:
            lines = (self.data / EVENTS_NAME).read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        out = []
        for line in lines:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if isinstance(e, dict) and isinstance(e.get("id"), int) and e["id"] > after:
                out.append(e)
        return out[-limit:]

    # what the app sends ---------------------------------------------------------------------------------

    @staticmethod
    def _clean_profile(prof: dict) -> dict:
        # only what training reads: an older app sent all its settings, its camera's login and the LLM's address too
        known = {f.name for f in dataclasses.fields(BotSettings)}
        out = dict(prof)
        if isinstance(out.get("settings"), dict):
            out["settings"] = {k: v for k, v in out["settings"].items() if k in known and for_training(k)}
        if isinstance(out.get("explicit"), list):
            out["explicit"] = [k for k in out["explicit"] if isinstance(k, str) and k in known and for_training(k)]
        return out

    def _set_profile(self, req: dict) -> None:
        prof = dict(self.profile)
        if "settings" in req:
            if not isinstance(req["settings"], dict):
                raise BadRequest("settings must be an object")
            prof["settings"] = req["settings"]
        if "explicit" in req:
            if not isinstance(req["explicit"], list) or not all(isinstance(k, str) for k in req["explicit"]):
                raise BadRequest("explicit must be a list of setting names")
            prof["explicit"] = req["explicit"]
        if "field_toml" in req:
            if req["field_toml"] is not None and not isinstance(req["field_toml"], str):
                raise BadRequest("field_toml must be text")
            prof["field_toml"] = req["field_toml"]
        prof = self._clean_profile(prof)
        if prof != self.profile:
            self.profile = prof
            self._write(self.data / PROFILE_NAME, json.dumps(prof, indent=1))

    def _base(self) -> tuple[BotSettings, set[str], FieldConfig | None]:
        # the app's settings, with what training here chose on top (unless its config.toml pins them)
        known = {f.name for f in dataclasses.fields(BotSettings)}
        raw = {k: v for k, v in (self.profile.get("settings") or {}).items() if k in known}
        settings, _ = BotSettings.from_config(raw)
        explicit = {str(k) for k in self.profile.get("explicit") or []}
        for k, v in self.state.trained.items():
            if k not in explicit:
                setattr(settings, k, v)
        field = None
        if self.profile.get("field_toml"):
            path = self.data / FIELD_NAME
            self._write(path, self.profile["field_toml"])
            field = load_field(path)
        return settings, explicit, field

    def receive(self, req: dict) -> dict:
        name, body = req.get("name"), req.get("body")
        if not isinstance(name, str) or not NAME_RE.fullmatch(name):
            raise BadRequest("name must look like flight-<when>.jsonl")
        if not isinstance(body, str) or not body.strip():
            raise BadRequest("the flight is empty")
        with self.lock:
            self._set_profile(req)
            path = self.flights / name
            if path.exists():
                if path.read_text(encoding="utf-8") != body:
                    raise Conflict(f"{name} is already here with different contents")
                stored = False
            else:
                self._write(path, body)
                stored = True
            try:
                flight = read_flight(path)
            except Exception as exc:  # noqa: BLE001
                raise BadRequest(f"{name} could not be read: {exc}") from None
            if not flight.legs:
                changed = False
                report = [f"{name}: {len(flight.samples)} samples but no bot legs, so nothing to learn from"]
            else:
                model, report = calibrate(self.state.model, flight)
                changed = len(model.flights) > len(self.state.model.flights)
                if changed:
                    self.state.model = model
                    self._save()
        if changed:
            self.event("flight", f"learned from {name}: {report[0]}", report=report, flight=name)
        elif stored:
            self.event("flight", f"kept {report[0]}", flight=name)
        run = queued = None
        if changed and req.get("train"):
            run, queued = self.start_training(why=f"after {name}")
        return {"stored": stored, "changed": changed, "report": report, "training": run is not None, "run": run,
                "queued": queued, "state": self.state.to_dict()}

    # training -------------------------------------------------------------------------------------------

    @property
    def is_training(self) -> bool:
        return self.running

    def start_training(self, generations: int | None = None, why: str = "") -> tuple[int, bool]:
        """(run number, queued): a training already running finishes first, then this one runs on the newer model
        (several asked for meanwhile become one)."""
        with self.lock:
            if self.running:
                self.pending = {"generations": generations, "why": why}
                self._wake.set()
                return self.run_seq + 1, True
            self.run_seq += 1
            self.running = True
            self._stop.clear()
            run = self.run_seq
        threading.Thread(target=self._work, args=(run, generations, why), name=f"training-{run}", daemon=True).start()
        return run, False

    def stop(self) -> bool:
        """`learn stop`: the training, and constant training for good."""
        with self.lock:  # both halves at once: a /continuous on can't start a run between them
            was = self.halt()
            if self.continuous:
                self.set_continuous(False, why=" (stopped)")
            return was

    def halt(self) -> bool:
        # stop what runs now, leaving constant training as it is (the service shutting down)
        with self.lock:
            was = self.running
            self.pending = None
            self._stop.set()
            self._wake.set()
        return was

    def set_continuous(self, on: bool, why: str = "") -> dict:
        with self.lock:
            changed = bool(on) != self.continuous
            self.continuous = bool(on)
            self._write(self.data / CONTINUOUS_NAME, json.dumps({"on": self.continuous}))
            busy = self.running
            if not on:
                if self.pending is not None and self.pending["why"] == CONSTANT:
                    self.pending = None  # a constant run that hasn't started yet
                self._wake.set()  # resting between runs: done
            elif busy and self._stop.is_set() and self.pending is None:
                # the worker is ending a stopped run and would stop there: it gets a constant run to go on with
                self.pending = {"generations": None, "why": CONSTANT}
                self._wake.set()
            run = None
            if on and not busy:
                # still under the lock: a /stop can't land between this and the run, and find nothing to stop
                run, _ = self.start_training(why=CONSTANT)
            if changed:  # (the run reads the model under the lock first, so this event still comes before its own)
                self.event("continuous", (f"constant training on: one run after another on new simulated rooms, "
                                          f"{self.pause_s:g} s rest between; a winner is used only if it passes two "
                                          f"safety checks") if on else f"constant training off{why}")
            return {"continuous": self.continuous, "run": run, "training": self.running}

    def _work(self, run: int, generations: int | None, why: str) -> None:
        try:
            self._runs(run, generations, why)
        except BaseException:
            with self.lock:  # this thread is gone: never leave every later /train queued behind it
                self.running = False
                self.pending = None  # nobody would run it: it'd only fire after some later run
            raise

    def _runs(self, run: int, generations: int | None, why: str) -> None:
        while True:
            try:
                self._train(run, generations, why)
            except Exception as exc:  # noqa: BLE001
                self.last_run = {"run": run, "error": f"{type(exc).__name__}: {exc}"}
                try:
                    self.event("error", f"training run {run} failed: {type(exc).__name__}: {exc}", run=run)
                except Exception:  # noqa: BLE001, S110 - e.g. the disk is full: last_run still says it
                    pass
            finally:
                self.progress = ""
            nxt = self._next(may_rest=True)
            if nxt is _REST:  # constant training: rest, unless a flight or a stop comes first
                self.progress = f"resting {self.pause_s:g} s before the next constant run"
                self._wake.wait(self.pause_s)
                self.progress = ""
                nxt = self._next(may_rest=False)
            if nxt is None:
                return
            run, generations, why = nxt["run"], nxt["generations"], nxt["why"]

    def _next(self, may_rest: bool) -> dict | None:
        # between runs: the next one (numbered here, so a /train meanwhile is told the right number), _REST (constant
        # training rests first), or None: done, no longer running
        with self.lock:
            nxt, self.pending = self.pending, None
            if nxt is None:
                if self._stop.is_set() or not self.continuous:
                    self.running = False
                    return None
                if may_rest:
                    self._wake.clear()
                    return _REST
                nxt = {"generations": None, "why": CONSTANT}
            # halt and reset drop what is pending, so this was asked for after any stop: the stop is over
            self._stop.clear()
            self.run_seq += 1
            return {**nxt, "run": self.run_seq}

    def _progress(self, text: str) -> None:
        self.progress = text
        self._say(f"  {text}")

    def _train(self, run: int, generations: int | None, why: str) -> None:
        budget = dict(self.budget)
        if generations:
            budget["generations"] = int(generations)
        with self.lock:
            model = self.state.model
            settings, explicit, field = self._base()
            resets = self.resets
        stopped = self._stop.is_set
        n = len(model.flights)
        constant = why == CONSTANT
        seed = 7919 * run + 1000 * n + 1 if constant else None  # constant runs: new rooms every time
        confirm = int(budget.get("confirm_episodes") or 0)
        self.event("training", f"training run {run} started{f' ({why})' if why else ''}: about {budget_size(budget)} "
                               f"simulated explores on the drone model from {n} real flight(s), {self.workers} "
                               f"worker(s), geofence {settings.geofence_cm:g} cm", run=run, constant=constant)
        t0 = time.monotonic()
        with self._make_runner() as runner:
            r = train_model(model, settings, explicit, field, budget, progress=self._progress,
                            should_stop=stopped, runner=runner, seed=seed)
            if r.accepted and not r.stopped and confirm > 0:
                # a second check on rooms it has never seen: one lucky pass isn't enough
                self._progress(f"run {run}: checking the winner again on {confirm} new rooms")
                rng = random.Random(104729 * run + 7 * n + 3)
                rooms = [rng.randrange(2 ** 31) for _ in range(confirm)]

                def check(s: BotSettings) -> Score | None:
                    # evaluate() runs its batch without a stop, so the runner is handed this run's; None once stopped
                    sc = evaluate(model, s, rooms, budget["seconds"], field=field,
                                  runner=lambda jobs, _=None: runner(jobs, stopped))
                    return None if stopped() else sc

                now = check(settings)
                then = None if now is None else check(tuned(settings, r.settings))
                if now is None or then is None:
                    r.stopped = True
                else:
                    ok, why2 = decide(now, then)
                    r.episodes += 2 * confirm
                    if ok:
                        r.reason += f"; confirmed on {confirm} more rooms"
                    else:
                        r.accepted, r.settings = False, dict(r.start)
                        r.reason = (f"the best it found passed the safety check but not a second one on {confirm} "
                                    f"new rooms ({why2}): now {now.line()}; it {then.line()}")
        took = round(time.monotonic() - t0, 1)
        with self.lock:
            if stopped() or self.resets != resets:
                r.stopped = True  # a stop or a reset since it started: nothing from this run is used
            changes = setting_changes(r.start, r.settings) if r.accepted and not r.stopped else []
            if r.stopped:
                self.last_run = {"run": run, "stopped": True, "took_s": took}
            else:
                self.state.trained_info = {**training_info(r, n), "run": run, "took_s": took, "where": self.host}
                if r.accepted:
                    self.state.trained.update(r.settings)
                self._save()
                self.last_run = {"run": run, "accepted": r.accepted, "reason": r.reason, "before": r.before.line(),
                                 "after": r.after.line(), "candidate": r.candidate or {}, "changes": changes,
                                 "took_s": took, "episodes": r.episodes, "constant": constant, "seed": seed}
        if r.stopped:
            self.event("stopped", f"training run {run} stopped after {took:g} s: nothing changed", run=run)
            return
        verdict = (f"USED ({r.reason}); from the next flight: " + (", ".join(changes) or "the same values")
                   if r.accepted else f"not used: {r.reason}")
        self.event("trained", f"training run {run} done in {took:g} s ({r.episodes} simulated explores). {verdict}",
                   run=run, accepted=r.accepted, before=r.before.line(), after=r.after.line(),
                   candidate=r.candidate or {}, changes=changes, constant=constant, seed=seed)

    def reset(self) -> dict:
        with self.lock:
            self.pending = None
            self._stop.set()  # the run now ends, and nothing it finds is used (resets)
            self.resets += 1
            path = self.data / STATE_NAME
            if path.exists():
                path.replace(self.data / (STATE_NAME + ".bak"))
            self.state = LearnedState()
            self.last_run = {}
            self._save()
            state = self.state.to_dict()
            self.event("reset", "forgot the drone model and the trained settings (learned.json.bak keeps them)")
            if self.continuous and self.running:
                # constant training goes on, on the fresh model, as soon as the worker is done with the stopped run
                self.pending = {"generations": None, "why": CONSTANT}
                self._wake.set()
            elif self.continuous:
                self.start_training(why=CONSTANT)  # under the lock, like set_continuous
        return {"state": state}

    def status(self) -> dict:
        with self.lock:
            m = self.state.model
            return {"service": SERVICE, "version": VERSION, "host": self.host, "training": self.running,
                    "pending": self.pending is not None, "progress": self.progress, "run": self.run_seq,
                    "last_run": dict(self.last_run), "workers": self.workers, "budget": dict(self.budget),
                    "size": budget_size(self.budget),
                    "stored": sorted(p.name for p in self.flights.glob("flight-*.jsonl")),
                    "learned": list(m.flights), "trained": dict(self.state.trained),
                    "trained_info": dict(self.state.trained_info), "belief": list(m.belief()),
                    "geofence_cm": (self.profile.get("settings") or {}).get("geofence_cm"),
                    "last_event": self.last_event, "continuous": self.continuous, "pause_s": self.pause_s}


# HTTP ---------------------------------------------------------------------------------------------------------

def make_server(trainer: Trainer, host: str, port: int, token: str) -> ThreadingHTTPServer:
    if not token:
        raise ValueError("the trainer needs a token")
    want = f"Bearer {token}".encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        server_version = SERVICE
        timeout = REQUEST_TIMEOUT_S

        def log_message(self, format: str, *args: object) -> None:
            pass

        def _send(self, code: int, obj: dict) -> None:
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authorized(self) -> bool:
            got = self.headers.get("Authorization", "").encode("utf-8", "replace")
            return hmac.compare_digest(got, want)

        def do_GET(self) -> None:
            url = urlparse(self.path)
            if url.path == "/health":
                return self._send(200, {"ok": True, "service": SERVICE, "version": VERSION})
            if not self._authorized():
                return self._send(401, {"error": "missing or wrong token"})
            if url.path == "/status":
                return self._send(200, trainer.status())
            if url.path == "/state":
                with trainer.lock:
                    return self._send(200, {"state": trainer.state.to_dict()})
            if url.path == "/events":
                try:
                    after = int((parse_qs(url.query).get("after") or ["0"])[0])
                except ValueError:
                    return self._send(400, {"error": "after must be a number"})
                return self._send(200, {"events": trainer.events(after), "last_event": trainer.last_event})
            self._send(404, {"error": f"no {url.path}"})

        def do_POST(self) -> None:
            if not self._authorized():
                return self._send(401, {"error": "missing or wrong token"})
            try:
                size = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                size = -1
            if size < 0:
                return self._send(400, {"error": "bad Content-Length"})
            if size > MAX_BODY:
                return self._send(413, {"error": "too big"})
            try:
                req = json.loads(self.rfile.read(size) or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("expected a JSON object")
            except ValueError as exc:
                return self._send(400, {"error": f"bad JSON: {exc}"})
            path = urlparse(self.path).path
            try:
                if path == "/flights":
                    return self._send(200, trainer.receive(req))
                if path == "/train":
                    gens = req.get("generations")
                    if gens is not None and (isinstance(gens, bool) or not isinstance(gens, int)
                                             or not 1 <= gens <= 200):
                        raise BadRequest("generations must be 1-200")
                    with trainer.lock:
                        trainer._set_profile(req)
                    run, queued = trainer.start_training(gens, why="asked for")
                    size = budget_size({**trainer.budget, **({"generations": gens} if gens else {})})
                    return self._send(200, {"run": run, "queued": queued, "size": size, "workers": trainer.workers})
                if path == "/stop":
                    return self._send(200, {"stopping": trainer.stop()})
                if path == "/continuous":
                    if not isinstance(req.get("on"), bool):
                        raise BadRequest("on must be true or false")
                    return self._send(200, trainer.set_continuous(req["on"]))
                if path == "/reset":
                    return self._send(200, trainer.reset())
                return self._send(404, {"error": f"no {path}"})
            except (BadRequest, Conflict) as exc:
                return self._send(exc.code, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                trainer.event("error", f"{path} failed: {type(exc).__name__}: {exc}")
                return self._send(500, {"error": f"{type(exc).__name__}: {exc}"})

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python3 -m codrone_tui.bot.trainer_service",
                                description="Trains Codrone-TUI's bot from the real flights the app sends it.")
    p.add_argument("--data", type=Path, default=Path.home() / "codrone-trainer" / "data")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4),
                   help="simulation worker processes (default: all CPUs but 4)")
    a = p.parse_args(argv)
    token = os.environ.get(TOKEN_ENV, "").strip()
    if not token:
        print(f"set {TOKEN_ENV} (the app has the same token in keys.toml as `trainer`)", file=sys.stderr)
        return 2
    trainer = Trainer(a.data.expanduser(), a.workers, say=lambda text: print(text, flush=True))
    server = make_server(trainer, a.host, a.port, token)
    print(f"listening on {a.host}:{a.port}, data in {trainer.data}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        trainer.halt()  # constant training stays on for the next start
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
