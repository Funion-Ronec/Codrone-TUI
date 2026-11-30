"""Regression tests for bugs a review found in the learning loop and smooth flight: a damaged model flying the drone
blind, `learn` changing what the bot flies with mid-flight, training results dropped or overwritten, sticks left on
after a failed centre, flow climbing into field.toml elements, a deadlock on exit, racing saves, and `learn calibrate`
uploading files that aren't flight records."""

import json
import math
import os
import queue
import random
import threading
from dataclasses import asdict

import pytest
from fake_edu_firmware import make_backend
from test_bot_commands import drain
from test_bot_learning import SMALL, fly_recorded, make_learner, make_shell, record_flight, room, still

from codrone_tui.adc.field import Element, FieldConfig
from codrone_tui.backend.base import Aborted, BackendError, Telemetry
from codrone_tui.backend.mock import MockBackend
from codrone_tui.bot import BotContext, BotSettings, World, WorldMock, behaviours, box, flow, learning
from codrone_tui.bot.calibrate import calibrate
from codrone_tui.bot.dynamics import DroneModel, ModelDrone, SimExecutor
from codrone_tui.bot.flightlog import read_flight
from codrone_tui.bot.learning import LearnedState, Learner, load_state, save_state
from codrone_tui.bot.navigator import Blocked, NavError, Navigator
from codrone_tui.bot.training import Score, TrainResult
from codrone_tui.bot.world import field_world


class FakeTrainer:
    """Stands in for TrainerClient: replies with `data` as its state and keeps what it was sent."""

    url = "http://trainer.invalid"

    def __init__(self, state=None):
        self.data = (state or LearnedState()).to_dict()
        self.uploads = []
        self.resets = 0
        self.on_state = None
        self.on_reset = None

    def status(self):
        return {"stored": [], "last_run": {}, "training": False, "pending": False}

    def state(self):
        return self.on_state() if self.on_state else {"state": self.data}

    def upload(self, path, prof, train, timeout=None):
        path.read_text(encoding="utf-8")  # as the real client: the whole file goes
        self.uploads.append(path.name)
        return {"stored": True, "changed": False, "report": [], "training": False, "run": None, "state": self.data}

    def reset(self):
        self.resets += 1
        if self.on_reset:
            self.on_reset()
        self.data = LearnedState().to_dict()
        return {"state": self.data}

    def train(self, prof, generations=None):
        return {"run": 0}

    def stop(self):
        return {"stopping": False}

    def continuous(self, on):
        return {"continuous": on}


class Instant:
    """The flight executor for a mock that doesn't keep time: every wait is over at once."""

    def check(self):
        pass

    def sleep(self, seconds):
        pass


def flown_by(*flights, **trained):
    m = DroneModel()
    m.flights.extend(flights)
    return LearnedState(m, trained=dict(trained))


# 1. a damaged model or trainer state never reaches the drone ----------------------------------------------------

@pytest.mark.parametrize("key, entry", [
    ("stick_cm_s", {"prior": 5.0, "prior_sd": 15.0}),  # 5 cm/s: every creep tick held 26 times too long
    ("stick_cm_s", {"prior": 0.0, "prior_sd": 15.0}),  # a ZeroDivisionError in the creep's hold
    ("stick_cm_s", {"prior": "150", "prior_sd": 15.0}),  # a number as text: a TypeError much later
    ("stick_cm_s", {"prior": 130.0, "prior_sd": 15.0, "k": True}),
    ("stick_cm_s", {"prior": 130.0, "prior_sd": 15.0, "n": 4, "mean": -20.0, "m2": 1.0}),
    ("stick_cm_s", {"prior": 130.0, "prior_sd": 15.0, "n": 2.5, "mean": 140.0, "m2": 1.0}),
    ("stick_cm_s", {"prior": 130.0, "prior_sd": 15.0, "n": 2, "mean": 140.0, "m2": 1e12}),
    ("stick_cm_s", {"prior": 130.0, "prior_sd": 1e9}),
    ("coast_s", {"prior": 50.0, "prior_sd": 0.4}),
    ("coast_s", {"prior": 0.6, "prior_sd": 0.4, "k": 0}),
    ("coast_s", [0.6, 0.4]),
])
def test_a_damaged_model_entry_keeps_its_prior_and_is_reported(key, entry):
    data = DroneModel().to_dict()
    data["estimates"][key] = entry
    problems = []
    m = DroneModel.from_dict(data, problems)
    assert asdict(m.est(key)) == asdict(DroneModel().est(key))
    assert len(problems) == 1 and key in problems[0]
    assert all(type(v) in (int, float) for v in asdict(m.est(key)).values())


@pytest.mark.parametrize("entry", [
    {"prior_hits": 1.0, "prior_total": 30.0, "hits": "2", "total": 5},
    {"prior_hits": True, "prior_total": 30.0},
    {"prior_hits": 1.0, "prior_total": 30.0, "hits": 1.5, "total": 5},
    {"prior_hits": 30.0, "prior_total": 30.0},
])
def test_a_damaged_rate_keeps_its_prior_and_is_reported(entry):
    data = DroneModel().to_dict()
    data["rates"]["stop_loss"] = entry
    problems = []
    m = DroneModel.from_dict(data, problems)
    assert asdict(m.rates["stop_loss"]) == asdict(DroneModel().rates["stop_loss"])
    assert len(problems) == 1 and "stop_loss" in problems[0]


def test_a_sound_model_round_trips_without_a_problem():
    m = DroneModel()
    for v in (150.0, 140.0, 160.0):
        m.est("stick_cm_s").add(v)
    m.est("coast_s").add(0.0)  # it stopped dead once
    m.rates["stop_loss"].add(True)
    problems = []
    back = DroneModel.from_dict(json.loads(json.dumps(m.to_dict())), problems)
    assert problems == [] and back.to_dict() == m.to_dict()


def test_a_measurement_no_drone_could_give_is_ignored_so_the_saved_model_always_loads(tmp_path):
    record_flight(tmp_path / "f.jsonl", still(stick_cm_s=20.0), seconds=40.0)  # 20 cm/s at full stick: no CoDrone
    model, report = calibrate(DroneModel(), read_flight(tmp_path / "f.jsonl"))
    assert model.est("stick_cm_s").n == 0 and any("ignored" in line for line in report)
    problems = []
    DroneModel.from_dict(json.loads(json.dumps(model.to_dict())), problems)
    assert problems == []


def test_a_state_file_of_the_wrong_shape_is_reported_not_a_crash(tmp_path):
    (tmp_path / "learned.json").write_text(json.dumps({"model": [1, 2], "trained": "fast"}))
    state, problem = load_state(tmp_path / "learned.json")
    assert state.model.to_dict() == DroneModel().to_dict() and state.trained == {}
    assert problem and "learned.json" in problem


def test_a_learned_json_saying_5_cm_s_doesnt_fly_the_drone_into_the_wall(tmp_path):
    data = flown_by("flight-1.jsonl").to_dict()
    data["model"]["estimates"]["stick_cm_s"]["prior"] = 5.0
    (tmp_path / "learned.json").write_text(json.dumps(data))
    drone = ModelDrone(World([box("wall", 130, 0, 10, 400)]), still(), seed=1)
    drone.connect(None)
    drone.takeoff()
    _, out = make_learner(tmp_path, drone, records=lambda b: True)
    assert any("stick_cm_s" in line for line in out)  # said so, on startup
    assert drone.stick_cm_s == pytest.approx(130.0, abs=1.0)  # the first-flight prior, not 5
    nav = Navigator(drone, SimExecutor(drone), settings=BotSettings(settle_s=0.0, geofence_cm=100.0))
    with pytest.raises(NavError):
        nav.forward(300)
    assert drone.crashed is None and drone.max_from_takeoff_cm <= 115.0


def test_the_bot_is_never_told_a_wild_speed_or_coast(tmp_path):
    # whatever the model says (e.g. a state built in memory, past from_dict), the backend gets a real EDU's range
    edu, _ = make_backend()
    learner, _ = make_learner(tmp_path, edu)
    m = DroneModel()
    m.flights.append("flight-1.jsonl")
    m.est("stick_cm_s").prior, m.est("coast_s").prior = 5.0, 40.0
    learner.state.model = m
    learner.apply()
    assert (edu.stick_cm_s, edu.coast_s) == (30.0, 3.0)
    m.est("stick_cm_s").prior, m.est("coast_s").prior = 1e6, math.nan
    learner.apply()
    assert edu.stick_cm_s == 300.0 and 0.05 <= edu.coast_s <= 3.0


def test_a_trainer_state_with_a_wild_speed_is_reported_and_not_flown(tmp_path):
    edu, _ = make_backend()
    bad = flown_by("flight-1.jsonl").to_dict()
    bad["model"]["estimates"]["stick_cm_s"]["prior"] = 5.0
    remote = FakeTrainer()
    remote.data = bad
    _, out = make_learner(tmp_path, edu, remote=remote)
    assert any("trainer" in line and "stick_cm_s" in line for line in out)
    assert edu.stick_cm_s == pytest.approx(130.0, abs=1.0)


def test_creep_refuses_a_stick_speed_that_makes_no_sense():
    m = WorldMock("edu", World(), time_scale=0.0, far_reading=999.9)
    m.connect(None)
    m.takeoff()
    m.set_belief(0.0, 0.5)
    nav = Navigator(m, Instant(), settings=BotSettings(settle_s=0.0))
    with pytest.raises(NavError, match="stick"):
        nav.forward(50)


@pytest.mark.parametrize("full", [0.0, -130.0, math.nan, math.inf, 1e-9])
def test_flow_never_turns_a_speed_it_cant_convert_into_full_stick(full):
    assert flow._stick(10.0, full) == 0


def test_flow_stick_conversion():
    assert flow._stick(13.0, 130.0) == 10 and flow._stick(-500.0, 130.0) == -100


# 2. `learn reset` and `learn calibrate` never change the flight in the air ------------------------------------

def test_learn_reset_and_calibrate_wait_for_the_ground(tmp_path):
    record_flight(tmp_path / "flights" / "flight-old.jsonl", still(stick_cm_s=150.0), seconds=30.0)
    sh, ctl, host = make_shell(tmp_path)
    L = ctl.learn
    L.state.trained = {"margin_cm": 60.0, "creep_cm_s": 15.0}
    L.apply()
    L._save()
    sh.run_line("pair")
    drain(host)
    sh.run_line("takeoff")
    drain(host)
    assert host.backend.flying
    sh.run_line("learn reset")
    assert (ctl.settings.margin_cm, ctl.settings.creep_cm_s) == (60.0, 15.0)  # not 30 and 25 mid-flight
    assert "not while flying" in host.text() and not (tmp_path / "learned.json.bak").exists()
    sh.run_line("learn calibrate flight-old.jsonl")
    assert L.state.model.flights == [] and L._pending is None
    sh.run_line("land")
    drain(host)
    sh.run_line("learn calibrate flight-old.jsonl")
    assert L.state.model.flights == ["flight-old.jsonl"]
    sh.run_line("learn reset")
    assert (ctl.settings.margin_cm, ctl.settings.creep_cm_s) == (30.0, 25.0) and L.state.model.flights == []


def test_with_a_trainer_learn_reset_waits_for_the_ground_too(tmp_path):
    mock = MockBackend("edu", time_scale=0.0)
    mock.connect(None)
    remote = FakeTrainer(LearnedState(trained={"margin_cm": 60.0, "creep_cm_s": 15.0}, trained_info={"run": 3}))
    learner, out = make_learner(tmp_path, mock, remote=remote)
    assert learner.settings.margin_cm == 60.0
    mock.takeoff()
    assert not learner.reset()
    assert remote.resets == 0 and learner.settings.margin_cm == 60.0 and "not while flying" in out[-1]
    mock.land()
    remote.on_reset = mock.takeoff  # it takes off while the trainer resets: the fresh state waits for the landing
    assert learner.reset()
    assert remote.resets == 1 and learner.settings.margin_cm == 60.0 and learner._pending is not None
    mock.land()
    learner.on_sample(Telemetry())
    assert (learner.settings.margin_cm, learner.settings.creep_cm_s) == (30.0, 25.0) and learner.state.trained == {}


def test_a_flight_learned_while_the_land_job_still_runs_is_used_once_it_is_done(tmp_path):
    busy = threading.Event()
    busy.set()
    drone = ModelDrone(room(220.0), still(stick_cm_s=155.0), seed=2, belief_stick_cm_s=130.0, belief_coast_s=1.0)
    learner, _ = make_learner(tmp_path, drone, records=lambda b: True, clock=drone.clock.now, busy=busy.is_set,
                              auto=False)
    fly_recorded(learner, drone, seconds=40.0)
    assert drone.stick_cm_s == 130.0  # not yet: the flight thread is still busy
    assert learner._pending is not None and learner._pending.model.flights
    busy.clear()
    learner.on_sample(drone.read_telemetry())
    assert learner._pending is None and learner.state.model.flights
    assert drone.stick_cm_s == pytest.approx(learner.state.model.belief()[0]) and drone.stick_cm_s > 140.0


# 3. a training accepted as the drone takes off is kept for the landing ------------------------------------------

def test_a_training_accepted_as_the_drone_takes_off_is_used_once_it_is_down(tmp_path, monkeypatch):
    busy = threading.Event()

    def found(model, settings, explicit, field, budget, **kw):
        busy.set()  # the drone takes off just as the training ends
        return TrainResult(Score(episodes=1), Score(episodes=1), {"margin_cm": 30.0}, {"margin_cm": 45.0}, True,
                           "fewer near misses", candidate={"margin_cm": 45.0})

    monkeypatch.setattr(learning, "train_model", found)
    mock = MockBackend("edu", time_scale=0.0)
    learner, out = make_learner(tmp_path, mock, busy=busy.is_set)
    assert learner.start_training()
    assert learner.settings.margin_cm == 30.0
    assert "once the drone is down" in out[-1] and "kept the current settings" not in "\n".join(out)
    busy.clear()
    learner.on_sample(Telemetry())
    assert learner.settings.margin_cm == 45.0 and learner.state.trained_info["accepted"]
    assert load_state(tmp_path / "learned.json")[0].trained == {"margin_cm": 45.0}


# 4. sticks that couldn't be centred are an error, not a normal end ----------------------------------------------

class CentreFails(ModelDrone):
    fail = False

    def stick(self, roll, pitch, yaw, throttle, hold_s):
        if self.fail and not (roll or pitch or yaw or throttle):
            raise BackendError("the centre never got through")
        super().stick(roll, pitch, yaw, throttle, hold_s)


def big_room(half=400.0):
    t = 10.0
    return World([box("north wall", 0, half, 2 * half, t), box("south wall", 0, -half, 2 * half, t),
                  box("east wall", half, 0, t, 2 * half), box("west wall", -half, 0, t, 2 * half)])


def test_flow_says_so_when_it_couldnt_centre_the_sticks_after_a_normal_end():
    m = CentreFails(big_room(), still(battery_start=40.0, battery_drain_pct_s=0.5), seed=1)
    m.connect(None)
    m.takeoff()

    def log(msg):
        if "ending explore" in msg:
            m.fail = True

    ctx = BotContext(m, SimExecutor(m), field=FieldConfig(), clock=m.clock.now, log=log,
                     settings=BotSettings(geofence_cm=100.0, motion="flow", min_battery=35))
    with pytest.raises(BackendError, match="centre"):
        behaviours.explore(ctx, 60.0, seed=2)  # not {"ended": "battery"} with the last sticks still on


def test_flow_keeps_the_original_error_when_the_centre_fails_too():
    class AbortAt(SimExecutor):
        def check(self):
            if self.drone.clock.t > 10.0:
                self.drone.fail = True
                raise Aborted("esc")

    m = CentreFails(big_room(), still(), seed=1)
    m.connect(None)
    m.takeoff()
    ctx = BotContext(m, AbortAt(m), field=FieldConfig(), clock=m.clock.now, log=lambda msg: None,
                     settings=BotSettings(geofence_cm=100.0, motion="flow"))
    with pytest.raises(Aborted):
        behaviours.explore(ctx, 60.0, seed=2)


def test_creep_says_so_when_it_couldnt_centre_the_sticks():
    class CentreFailsMock(WorldMock):
        def stick(self, roll, pitch, yaw, throttle, hold_s):
            if not (roll or pitch or yaw or throttle):
                raise BackendError("the centre never got through")
            super().stick(roll, pitch, yaw, throttle, hold_s)

    m = CentreFailsMock("edu", World(), time_scale=0.0, far_reading=999.9)
    m.connect(None)
    m.takeoff()
    legs = []
    nav = Navigator(m, Instant(), settings=BotSettings(settle_s=0.0))
    nav.recorder = lambda kind, data: legs.append(dict(data, kind=kind))
    with pytest.raises(BackendError, match="centre"):
        nav.forward(30)
    assert [g["end"] for g in legs if g["kind"] == "leg"] == ["error"]  # the leg is still on record


@pytest.mark.parametrize("how", ["blocked", "fence"])
def test_creep_says_so_when_it_couldnt_centre_the_sticks_at_a_wall_or_the_fence(how):
    """After Blocked or the geofence the bot flies on (explore turns away, goto replans), so a centre that didn't get
    through mustn't pass for one of those there either: the pitch toward the wall could still be on."""
    class CentreFailsMock(WorldMock):
        def stick(self, roll, pitch, yaw, throttle, hold_s):
            if not (roll or pitch or yaw or throttle):
                raise BackendError("the centre never got through")
            super().stick(roll, pitch, yaw, throttle, hold_s)

    m = CentreFailsMock("edu", World(), time_scale=0.0, far_reading=999.9)
    m.connect(None)
    m.takeoff()
    legs = []
    nav = Navigator(m, Instant(), settings=BotSettings(settle_s=0.0, geofence_cm=60.0 if how == "fence" else 500.0))
    nav.recorder = lambda kind, data: legs.append(dict(data, kind=kind))
    if how == "blocked":
        looks = iter([True, True])
        nav.corridor_clear = lambda heading, length: next(looks, False)  # clear for two ticks, then something's there
    with pytest.raises(BackendError, match="centre") as caught:
        nav.forward(200, corridor=True)
    assert not isinstance(caught.value, NavError)  # not something the caller flies on from
    assert isinstance(caught.value.__context__, Blocked if how == "blocked" else NavError)
    assert [g["end"] for g in legs if g["kind"] == "leg"] == ["error"]


@pytest.mark.parametrize("value", [10 ** 400, -(10 ** 400)], ids=["huge", "-huge"])
def test_a_number_too_big_for_a_float_is_damage_not_a_crash(tmp_path, value):
    data = DroneModel().to_dict()
    data["estimates"]["stick_cm_s"]["n"] = value
    problems = []
    m = DroneModel.from_dict(data, problems)
    assert asdict(m.est("stick_cm_s")) == asdict(DroneModel().est("stick_cm_s")) and len(problems) == 1
    (tmp_path / "learned.json").write_text(json.dumps({"model": DroneModel().to_dict(), "trained": {"margin_cm": value}}))
    state, problem = load_state(tmp_path / "learned.json")
    assert problem and "margin_cm" not in state.trained


# 5. flow never climbs or descends into a field.toml element ----------------------------------------------------

def test_flow_never_climbs_into_a_field_element_overhead():
    # a 3 m cube over the takeoff point: its top is 96-100 cm up, the drone hovers at 78 cm under it
    field = FieldConfig(elements={"cube": Element("cube", "cube", 0.0, 0.0, width=300.0, height=100.0, kind="cube")})
    m = ModelDrone(field_world(field), still(coast_s=0.55), seed=3, belief_stick_cm_s=130.0, belief_coast_s=0.6)
    m.connect(None)
    m.takeoff()
    seen = []
    m.on_sample = lambda t, at: seen.append(m.truth.z)
    ctx = BotContext(m, SimExecutor(m), field=field, clock=m.clock.now, log=lambda msg: None,
                     settings=BotSettings(geofence_cm=100.0, motion="flow", margin_cm=40.0, creep_cm_s=35.0))
    out = behaviours.explore(ctx, 40.0, seed=3)
    assert m.crashed is None
    assert max(seen) < 96.0
    assert out["height_changes"] >= 2  # it still explores the heights there are


def test_flow_never_climbs_or_comes_down_into_a_field_element_it_flies_under_or_over():
    # a 3 m cube beside the takeoff point (its corner posts outside the geofence): heights are picked in the open, then
    # it flies in under the cube's top (91-95 cm up) or over it, where the throttle has to stop short of it
    field = FieldConfig(elements={"cube": Element("cube", "cube", 200.0, 0.0, width=300.0, height=95.0, kind="cube")})
    for seed in range(4):
        m = ModelDrone(field_world(field), still(coast_s=0.55), seed=5 + seed, belief_stick_cm_s=130.0,
                       belief_coast_s=0.6)
        m.connect(None)
        m.takeoff()
        ctx = BotContext(m, SimExecutor(m), field=field, clock=m.clock.now, log=lambda msg: None,
                         settings=BotSettings(geofence_cm=100.0, motion="flow", margin_cm=40.0, creep_cm_s=35.0))
        out = behaviours.explore(ctx, 40.0, seed=seed)
        assert m.crashed is None, seed
        assert out["height_changes"] >= 2


# 6. the recorder never reports while holding its lock -----------------------------------------------------------

def test_a_recording_starting_as_the_app_quits_doesnt_deadlock(tmp_path):
    ui = {}
    calls = queue.Queue()

    def out(text, kind="info"):
        # like the app's call_from_thread: off the UI thread it waits until the UI thread has written the line
        if threading.get_ident() == ui.get("id"):
            return
        done = threading.Event()
        calls.put(done)
        done.wait(10.0)

    mock = MockBackend("edu", time_scale=0.0)
    mock.connect(None)
    mock.takeoff()
    learner = Learner(settings=BotSettings(), backend=lambda: mock, out=out, directory=tmp_path, background=False,
                      records=lambda b: True)

    def ui_main():
        ui["id"] = threading.get_ident()
        started.set()
        first = calls.get(timeout=5.0)  # the poller waits for the UI to write "recording this flight..."
        learner.close()  # ...while the UI thread is quitting the app
        first.set()
        while True:
            try:
                calls.get(timeout=0.3).set()
            except queue.Empty:
                return

    started = threading.Event()
    ui_thread = threading.Thread(target=ui_main, daemon=True)
    ui_thread.start()
    assert started.wait(5.0)
    poller = threading.Thread(target=lambda: learner.on_sample(mock.read_telemetry()), daemon=True)
    poller.start()
    ui_thread.join(5.0)
    poller.join(5.0)
    assert not ui_thread.is_alive() and not poller.is_alive()
    assert list((tmp_path / "flights").glob("flight-*.jsonl"))


def lock_is_free(lock):
    # from another thread: an RLock its owner holds would let the owner itself in again
    got = []

    def probe():
        if lock.acquire(timeout=1.0):
            lock.release()
            got.append(True)

    t = threading.Thread(target=probe)
    t.start()
    t.join()
    return bool(got)


def test_nothing_is_reported_while_the_learner_holds_a_lock(tmp_path):
    # every report goes to the UI thread (call_from_thread), which may itself be waiting for one of these locks
    said_locked = []
    me = {}

    def out(text, kind="info"):
        L = me.get("learner")
        if L is not None and not all(lock_is_free(lock) for lock in (L._lock, getattr(L, "_state_lock", L._lock))):
            said_locked.append(text)

    drone = ModelDrone(room(220.0), still(stick_cm_s=155.0), seed=2, belief_stick_cm_s=130.0, belief_coast_s=1.0)
    me["learner"] = learner = Learner(settings=BotSettings(geofence_cm=100.0), backend=lambda: drone, out=out,
                                      directory=tmp_path, background=False, records=lambda b: True,
                                      clock=drone.clock.now, train_budget=SMALL)
    fly_recorded(learner, drone, seconds=30.0)  # recording, recalibrating, training
    assert learner.state.model.flights and learner.state.trained_info
    bad = flown_by("flight-x.jsonl").to_dict()
    bad["model"]["estimates"]["stick_cm_s"]["prior"] = "fast"
    learner._adopt(bad)  # a damaged trainer state is reported
    learner.reset()
    assert said_locked == []


# 7. saves and trainer replies from several threads --------------------------------------------------------------

def test_two_saves_at_once_never_move_a_half_written_file_into_place(tmp_path, monkeypatch):
    path = tmp_path / "learned.json"
    real_replace, real_fsync = os.replace, os.fsync
    synced = []
    other = []

    def replace(src, dst):
        if not other:  # another thread saves between this one's write and its replace
            other.append(1)
            save_state(LearnedState(trained={"margin_cm": 50.0}), path)
        real_replace(src, dst)

    def fsync(fd):
        synced.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(os, "replace", replace)
    monkeypatch.setattr(os, "fsync", fsync)
    save_state(LearnedState(trained={"margin_cm": 40.0}), path)
    state, problem = load_state(path)
    assert problem is None and state.trained == {"margin_cm": 40.0}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["learned.json"]  # no temp file left behind
    assert len(synced) >= 2


def test_an_older_trainer_reply_never_replaces_the_flight_just_learned(tmp_path):
    mock = MockBackend("edu", time_scale=0.0)
    remote = FakeTrainer()
    learner, _ = make_learner(tmp_path, mock, remote=remote)
    old = remote.data
    entered, release = threading.Event(), threading.Event()

    def slow_state():  # bot-trainer-sync asked first, and its answer is slow to come back
        entered.set()
        release.wait(5.0)
        return {"state": old}

    remote.on_state = slow_state
    t = threading.Thread(target=learner.sync, daemon=True)
    t.start()
    assert entered.wait(5.0)
    remote.data = flown_by("flight-new.jsonl").to_dict()  # bot-trainer-send: the flight that just landed
    flight = tmp_path / "flight-new.jsonl"
    flight.write_text(json.dumps({"kind": "header", "t": 0.0}) + "\n")
    learner._send([flight], train=False, follow=False)
    assert learner.state.model.flights == ["flight-new.jsonl"]
    release.set()
    t.join(5.0)
    assert learner.state.model.flights == ["flight-new.jsonl"]
    assert load_state(tmp_path / "learned.json")[0].model.flights == ["flight-new.jsonl"]
    learner._adopt(old)  # however it comes: a state without a flight this app has is older
    assert learner.state.model.flights == ["flight-new.jsonl"]


def test_trainer_answers_on_many_threads_end_with_the_newest_in_use_and_on_disk(tmp_path):
    mock = MockBackend("edu", time_scale=0.0)
    learner, out = make_learner(tmp_path, mock)
    answers = [LearnedState(trained={"margin_cm": 30.0 + run}, trained_info={"run": run}).to_dict()
               for run in range(1, 41)]
    random.Random(1).shuffle(answers)
    threads = [threading.Thread(target=lambda part=answers[i::8]: [learner._adopt(a) for a in part])
               for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10.0)
    assert learner.state.trained_info["run"] == 40 and learner.settings.margin_cm == 70.0
    saved, problem = load_state(tmp_path / "learned.json")
    assert problem is None and saved.to_dict() == learner.state.to_dict()
    assert not any("could not save" in line for line in out)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["learned.json"]


def test_an_older_training_result_never_replaces_a_newer_one(tmp_path):
    mock = MockBackend("edu", time_scale=0.0)
    remote = FakeTrainer()
    learner, _ = make_learner(tmp_path, mock, remote=remote)
    run1 = LearnedState(trained={"margin_cm": 40.0}, trained_info={"run": 1}).to_dict()
    run2 = LearnedState(trained={"margin_cm": 50.0}, trained_info={"run": 2}).to_dict()
    entered, release = threading.Event(), threading.Event()
    asked = []

    def state():
        asked.append(1)
        if len(asked) == 1:  # asked first, answered last
            entered.set()
            release.wait(5.0)
            return {"state": run1}
        return {"state": run2}

    remote.on_state = state
    first = threading.Thread(target=learner.sync, daemon=True)
    first.start()
    assert entered.wait(5.0)
    learner.sync()
    assert learner.settings.margin_cm == 50.0
    release.set()
    first.join(5.0)
    assert learner.settings.margin_cm == 50.0 and learner.state.trained_info["run"] == 2


# 8. `learn calibrate` only takes flight records -----------------------------------------------------------------

def test_learn_calibrate_only_takes_flight_records(tmp_path):
    secret = tmp_path / "keys.toml"
    secret.write_text('trainer = "s3cret"\n')
    sh, ctl, host = make_shell(tmp_path)
    remote = FakeTrainer()
    ctl.learn.remote = remote
    sh.run_line(f"learn calibrate {secret}")
    assert remote.uploads == [] and "not a flight record" in host.text()
    named = tmp_path / "flights" / "flight-2026_11_29_00_00_00.jsonl"  # named like one, but isn't
    named.parent.mkdir()
    named.write_text(secret.read_text())
    sh.run_line(f"learn calibrate {named.name}")
    assert remote.uploads == []
    real = tmp_path / "flights" / "flight-2026_11_29_01_00_00.jsonl"
    record_flight(real, still(), seconds=20.0)
    sh.run_line(f"learn calibrate {real.name}")
    assert remote.uploads == [real.name]
    remote.uploads.clear()
    ctl.learn.sync()  # `learn sync` sends every flight the trainer lacks: still not the one that isn't
    assert remote.uploads == [real.name]


def test_learn_calibrate_without_a_trainer_refuses_other_files_too(tmp_path):
    secret = tmp_path / "keys.toml"
    secret.write_text('trainer = "s3cret"\n')
    sh, ctl, host = make_shell(tmp_path)
    sh.run_line(f"learn calibrate {secret}")
    assert "not a flight record" in host.text() and "s3cret" not in host.text()
    assert ctl.learn.state.model.flights == []
