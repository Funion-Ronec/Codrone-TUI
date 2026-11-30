"""Training on another computer: the trainer service (bot/trainer_service.py) gets the real flights, recalibrates
and retrains there, and the app's Learner (bot/learning.py with a TrainerClient) flies with what comes back."""

import contextlib
import dataclasses
import json
import os
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from test_bot_learning import SMALL, fly_recorded, make_learner, record_flight, room, still

from codrone_tui.adc.field import FieldConfig
from codrone_tui.backend.mock import MockBackend
from codrone_tui.bot import BotSettings, learning, trainer_service
from codrone_tui.bot.dynamics import DroneModel, ModelDrone
from codrone_tui.bot.learning import load_state
from codrone_tui.bot.llm import KeyStore
from codrone_tui.bot.trainer_client import TOKEN_ENV, TrainerClient, TrainerError, profile
from codrone_tui.bot.trainer_service import Trainer, make_server
from codrone_tui.bot.training import ParallelRunner, run_jobs, train

TOKEN = "test-token-123"
BUDGET = {**SMALL, "confirm_episodes": 4}  # the service's second check, on 4 rooms instead of 400


@contextlib.contextmanager
def here():
    yield run_jobs  # the tests train in this process: spawning workers for every one would be slow


class Service:
    def __init__(self, data, budget=BUDGET, pause_s=60.0, runner=here):
        self.lines = []
        self.trainer = Trainer(data, workers=1, budget=budget, runner=runner, say=self.lines.append, pause_s=pause_s)
        self.server = make_server(self.trainer, "127.0.0.1", 0, TOKEN)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def client(self, token=TOKEN):
        return TrainerClient(self.url, token, timeout_s=10.0)

    def wait_idle(self, timeout=60.0):
        end = time.monotonic() + timeout
        while self.trainer.running and time.monotonic() < end:
            time.sleep(0.02)
        assert not self.trainer.running

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.setattr(learning, "FOLLOW_POLL_S", 0.02)
    s = Service(tmp_path / "trainer")
    yield s
    s.close()


def test_training_on_worker_processes_gives_the_same_result_as_here():
    def run(runner=None):
        return train(DroneModel(), BotSettings(geofence_cm=100.0), generations=2, population=4, episodes=3,
                     gate_episodes=6, seed=3, seconds=15.0, runner=runner)
    alone = run()
    with ParallelRunner(2, chunk=2) as runner:
        spread = run(runner)
    assert (spread.before, spread.after, spread.settings, spread.accepted, spread.episodes) == \
        (alone.before, alone.after, alone.settings, alone.accepted, alone.episodes)


def test_the_trainer_wants_its_token(service):
    assert service.client("").health()["ok"]  # alive? needs no token, and says nothing else
    with pytest.raises(TrainerError, match="token"):
        service.client("wrong").status()
    assert "stored" in service.client().status()
    assert "test-token" not in repr(service.client())


def test_a_flight_sent_to_the_trainer_recalibrates_and_retrains_there(service, tmp_path):
    path = tmp_path / "flight-2026_11_28_10_00_00.jsonl"
    record_flight(path, still(stick_cm_s=155.0), seconds=40.0)
    c = service.client()
    prof = profile(BotSettings(geofence_cm=100.0, margin_cm=40.0), {"margin_cm"}, FieldConfig())
    r = c.upload(path, prof, train=True)
    assert r["stored"] and r["changed"] and r["training"] and "cm/s" in " ".join(r["report"])
    service.wait_idle()
    st = c.status()
    assert st["learned"] == [path.name] and st["stored"] == [path.name] and st["last_run"]["run"] == r["run"]
    assert st["trained_info"]["flights"] == 1 and st["geofence_cm"] == 100.0
    assert "margin_cm" not in st["trained_info"]["candidate"]  # the app's config.toml pins it: not trained
    kinds = [e["kind"] for e in c.events()]
    assert kinds[0] == "up" and {"flight", "training", "trained"} <= set(kinds)
    assert c.events(after=st["last_event"]) == []
    # the same flight again: kept once, learned once
    again = c.upload(path, prof, train=True)
    assert not again["stored"] and not again["changed"] and not again["training"]
    path.write_text(path.read_text() + "\n")
    with pytest.raises(TrainerError, match="different"):
        c.upload(path, prof, train=False)
    # and after a restart it still knows it all
    back = Trainer(service.trainer.data, workers=1, budget=BUDGET, runner=here, say=lambda text: None)
    assert back.state.model.flights == [path.name] and back.run_seq == r["run"]
    assert back.last_event > st["last_event"]


def test_a_new_flight_during_training_retrains_once_that_one_is_done(service, tmp_path):
    c = service.client()
    prof = profile(BotSettings(geofence_cm=100.0), set(), None)
    first = c.train(prof)
    second, third = c.train(prof), c.train(prof)  # asked for while it trains: one more run, on the newer model
    assert not first["queued"] and second["queued"] and second["run"] == third["run"] == first["run"] + 1
    service.wait_idle()
    assert c.status()["last_run"]["run"] == second["run"]


def test_the_app_sends_its_flights_to_the_trainer_and_flies_with_what_comes_back(service, tmp_path):
    drone = ModelDrone(room(220.0), still(stick_cm_s=155.0), seed=2, belief_stick_cm_s=130.0, belief_coast_s=1.0)
    learner, out = make_learner(tmp_path / "app", drone, records=lambda b: True, clock=drone.clock.now,
                                remote=service.client())
    fly_recorded(learner, drone)
    files = list((tmp_path / "app" / "flights").glob("flight-*.jsonl"))
    assert len(files) == 1
    assert service.trainer.state.model.flights == [files[0].name]  # learned there...
    assert learner.state.model.flights == [files[0].name]  # ...and the app has what it learned
    assert learner.state.trained_info.get("where") == service.trainer.host  # trained there
    assert (drone.stick_cm_s, drone.coast_s) == pytest.approx(learner.state.model.belief())
    text = "\n".join(out)
    assert "recalibrated on the trainer" in text and "now:" in text and "trained:" in text
    assert "safety check on rooms it never trained in" not in text  # nothing trained here
    saved, problem = load_state(tmp_path / "app" / "learned.json")
    assert problem is None and saved.model.flights == [files[0].name]  # a copy, for when the trainer is away


def test_what_the_trainer_learned_waits_until_the_drone_is_down(service, tmp_path):
    mock = MockBackend("edu", time_scale=0.0)
    mock.connect(None)
    mock.takeoff()
    learner, _ = make_learner(tmp_path, mock, remote=service.client())
    service.trainer.state.trained = {"margin_cm": 45.0}
    assert learner.sync()
    assert learner.settings.margin_cm == 30.0  # not mid-flight
    assert any("once the drone is down" in line for line in learner.status_lines())
    mock.land()
    learner.on_sample(mock.read_telemetry())
    assert learner.settings.margin_cm == 45.0


def test_with_the_trainer_away_flights_wait_and_go_when_it_is_back(tmp_path, monkeypatch):
    monkeypatch.setattr(learning, "FOLLOW_POLL_S", 0.02)
    away = TrainerClient("http://127.0.0.1:9", TOKEN, timeout_s=1.0)  # nothing listens there
    drone = ModelDrone(room(220.0), still(stick_cm_s=150.0), seed=2, belief_stick_cm_s=130.0, belief_coast_s=1.0)
    learner, out = make_learner(tmp_path / "app", drone, records=lambda b: True, clock=drone.clock.now, remote=away)
    fly_recorded(learner, drone, seconds=30.0)
    name = next((tmp_path / "app" / "flights").glob("flight-*.jsonl")).name
    assert any("unreachable" in line and name in line and "learn sync" in line for line in out)
    assert learner.state.model.flights == [] and not learner.state.trained_info  # and nothing trained here
    s = Service(tmp_path / "trainer")
    try:
        learner.remote = s.client()
        assert learner.sync(train=True)
        s.wait_idle()
        assert s.trainer.state.model.flights == [name] == learner.state.model.flights
        assert learner.state.trained_info.get("where") == s.trainer.host
    finally:
        s.close()


def test_learn_commands_go_to_the_trainer(service, tmp_path):
    from test_bot_commands import BotHost

    from codrone_tui.bot_ui import BotController
    from codrone_tui.commands import Shell

    host = BotHost()
    sh = Shell(host, log_dir=tmp_path)
    ctl = BotController(sh, settings=BotSettings(settle_s=0.0, llm="off", geofence_cm=100.0, trainer_url=service.url),
                        field=lambda: FieldConfig(), background=False, learn_dir=tmp_path, learn_budget=SMALL,
                        keys=KeyStore(tmp_path / "keys.toml", env={TOKEN_ENV: TOKEN}))
    sh.run_line("learn")
    assert f"trainer: {service.url}" in host.text()
    sh.run_line("learn train 1")
    assert "training on the trainer" in host.text() and "trained:" in host.text()
    assert service.trainer.state.trained_info["run"] == 1
    sh.run_line("learn sync")
    assert "it has every recorded flight" in host.text()
    service.trainer.state.trained = {"margin_cm": 50.0}
    sh.run_line("learn sync")
    assert ctl.settings.margin_cm == 50.0
    sh.run_line("learn reset")
    assert ctl.settings.margin_cm == BotSettings().margin_cm and service.trainer.state.trained == {}
    assert ctl.learn.state.trained == {}


def test_a_trainer_without_a_token_is_reported(tmp_path):
    from test_bot_commands import BotHost

    from codrone_tui.bot_ui import BotController
    from codrone_tui.commands import Shell

    host = BotHost()
    sh = Shell(host, log_dir=tmp_path)
    BotController(sh, settings=BotSettings(llm="off", trainer_url="http://127.0.0.1:9"), background=False,
                  keys=KeyStore(tmp_path / "keys.toml", env={}))
    assert "no token" in host.text()


def test_apps_built_in_tests_never_use_the_real_trainer():
    from codrone_tui import app

    assert "trainer_url" not in (app.load_config().get("bot") or {})  # conftest's no_local_config


def test_the_trainer_trains_on_a_flight_even_if_the_app_quits_right_after_sending_it(service, tmp_path):
    # the flight script disconnects and exits a second after landing: the upload itself must ask for the training
    drone = ModelDrone(room(220.0), still(stick_cm_s=150.0), seed=2, belief_stick_cm_s=130.0, belief_coast_s=1.0)
    learner, _ = make_learner(tmp_path / "app", drone, records=lambda b: True, clock=drone.clock.now,
                              remote=service.client())
    on_sample = learner.on_sample

    def quitting(t):  # the app is quitting once the flight is being recorded: it won't wait for the result
        on_sample(t)
        if learner.recorder is not None:
            learner._closing.set()

    learner.on_sample = quitting
    fly_recorded(learner, drone, seconds=30.0)
    service.wait_idle()
    assert service.trainer.state.trained_info.get("flights") == 1


# constant training -------------------------------------------------------------------------------------------------

def wait_for(cond, timeout=60.0):
    end = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.02)


def test_constant_training_keeps_going_on_new_rooms_every_run_until_stopped(tmp_path):
    s = Service(tmp_path / "trainer", pause_s=0.0)
    try:
        c = s.client()
        assert c.continuous(True)["continuous"]
        wait_for(lambda: s.trainer.run_seq >= 3)
        st = c.status()
        assert st["continuous"] and st["training"]
        runs = [e for e in c.events() if e["kind"] == "trained"]
        assert len(runs) >= 2 and all(e["constant"] for e in runs)
        assert len({e["seed"] for e in runs}) == len(runs)  # the same search again would find the same thing
        c.stop()  # `learn stop` stops it for good, not just this run
        s.wait_idle()
        assert not c.status()["continuous"]
        back = Trainer(s.trainer.data, workers=1, budget=BUDGET, runner=here, say=lambda text: None)
        assert not back.continuous and not back.running
    finally:
        s.close()


def test_constant_training_is_back_on_after_the_trainer_restarts(tmp_path):
    s = Service(tmp_path / "trainer")
    try:
        s.client().continuous(True)
        back = Trainer(s.trainer.data, workers=1, budget=BUDGET, runner=here, say=lambda text: None, pause_s=60.0)
        try:
            assert back.continuous and back.running
        finally:
            back.stop()
    finally:
        s.trainer.stop()
        s.close()


def test_a_new_flight_goes_ahead_of_constant_training(tmp_path):
    s = Service(tmp_path / "trainer", pause_s=600.0)
    try:
        c = s.client()
        c.continuous(True)
        wait_for(lambda: s.trainer.run_seq >= 1 and "next constant run" in s.trainer.progress)  # resting between runs
        path = tmp_path / "flight-2026_11_28_10_00_00.jsonl"
        record_flight(path, still(stick_cm_s=155.0), seconds=30.0)
        c.upload(path, profile(BotSettings(geofence_cm=100.0), set(), None), train=True)
        wait_for(lambda: s.trainer.state.trained_info.get("flights") == 1, timeout=30.0)  # not 10 minutes later
    finally:
        s.trainer.stop()
        s.close()


def winner(monkeypatch, second_check):
    import codrone_tui.bot.trainer_service as ts
    from codrone_tui.bot.training import Score, TrainResult

    def found(model, settings, explicit, field, budget, **kw):  # the run's own check passes a candidate
        return TrainResult(Score(episodes=1), Score(episodes=1), {"margin_cm": 30.0}, {"margin_cm": 45.0}, True,
                           "fewer crashes", candidate={"margin_cm": 45.0})

    monkeypatch.setattr(ts, "train_model", found)
    monkeypatch.setattr(ts, "decide", lambda before, after: second_check)


def test_a_winner_is_used_only_if_it_also_passes_a_second_check_on_new_rooms(service, monkeypatch):
    winner(monkeypatch, (False, "more crashes"))
    c = service.client()
    c.train(profile(BotSettings(geofence_cm=100.0), set(), None))
    service.wait_idle()
    assert service.trainer.state.trained == {}
    assert "second" in c.status()["last_run"]["reason"]
    winner(monkeypatch, (True, "fewer crashes"))
    c.train(profile(BotSettings(geofence_cm=100.0), set(), None))
    service.wait_idle()
    assert service.trainer.state.trained == {"margin_cm": 45.0}


def test_learn_constant_turns_it_on_and_learn_stop_turns_it_off(service, tmp_path):
    from test_bot_commands import BotHost

    from codrone_tui.bot_ui import BotController
    from codrone_tui.commands import Shell

    host = BotHost()
    sh = Shell(host, log_dir=tmp_path)
    BotController(sh, settings=BotSettings(settle_s=0.0, llm="off", geofence_cm=100.0, trainer_url=service.url),
                  field=lambda: FieldConfig(), background=False, learn_dir=tmp_path, learn_budget=SMALL,
                  keys=KeyStore(tmp_path / "keys.toml", env={TOKEN_ENV: TOKEN}))
    sh.run_line("learn constant on")
    assert service.trainer.continuous and "constant training on" in host.text()
    sh.run_line("learn stop")
    assert not service.trainer.continuous
    sh.run_line("learn constant off")
    assert "constant training off" in host.text()


def test_learn_constant_without_a_trainer_says_where_it_runs(tmp_path):
    from test_bot_commands import BotHost

    from codrone_tui.bot_ui import BotController
    from codrone_tui.commands import Shell

    host = BotHost()
    sh = Shell(host, log_dir=tmp_path)
    BotController(sh, settings=BotSettings(llm="off"), background=False, learn_dir=tmp_path,
                  keys=KeyStore(tmp_path / "keys.toml", env={}))
    sh.run_line("learn constant on")
    assert "constant training runs on a trainer" in host.text()
    sh.run_line("learn constant sometimes")
    assert ("learn constant on|off", "error") in host.lines


# stops, resets and constant training meeting each other -------------------------------------------------------------

class Gate:
    """A runner that holds the first batch it gets until `go` (a busy worker pool), heeding the stop or not."""

    def __init__(self, heeds_stop):
        self.heeds_stop = heeds_stop
        self.entered, self.go = threading.Event(), threading.Event()

    @contextlib.contextmanager
    def runner(self):
        def run(jobs, stop=None):
            self.entered.set()
            end = time.monotonic() + 30.0
            while not self.go.wait(0.01) and time.monotonic() < end:
                if self.heeds_stop and stop is not None and stop():
                    return []
            return run_jobs(jobs, stop)
        yield run


def prof():
    return profile(BotSettings(geofence_cm=100.0), set(), None)


def test_a_reset_while_the_winner_is_checked_again_keeps_nothing_from_before(tmp_path, monkeypatch):
    winner(monkeypatch, (True, "fewer crashes"))  # train_model is instant: the gate holds the second check
    gate = Gate(heeds_stop=False)
    s = Service(tmp_path / "trainer", runner=gate.runner)
    try:
        c = s.client()
        c.train(prof())
        assert gate.entered.wait(10)  # checking the winner again
        c.reset()
        gate.go.set()
        s.wait_idle()
        assert s.trainer.state.trained == {} and not s.trainer.state.trained_info.get("accepted")
        saved, _ = load_state(s.trainer.data / "learned.json")
        assert saved.trained == {}  # what it found on the forgotten model doesn't come back
    finally:
        gate.go.set()
        s.trainer.halt()
        s.close()


def test_a_stop_reaches_the_second_check(tmp_path, monkeypatch):
    winner(monkeypatch, (True, "fewer crashes"))
    gate = Gate(heeds_stop=True)
    s = Service(tmp_path / "trainer", runner=gate.runner)
    try:
        c = s.client()
        c.train(prof())
        assert gate.entered.wait(10)
        c.stop()
        s.wait_idle(timeout=5.0)  # not after 400 more rooms
        assert s.trainer.state.trained == {} and c.status()["last_run"].get("stopped")
    finally:
        gate.go.set()
        s.trainer.halt()
        s.close()


def test_training_asked_for_right_after_a_stop_still_runs(tmp_path):
    gate = Gate(heeds_stop=False)  # the stopped run takes a moment to notice
    s = Service(tmp_path / "trainer", runner=gate.runner)
    try:
        c = s.client()
        first = c.train(prof())
        assert gate.entered.wait(10)
        c.stop()
        again = c.train(prof())
        assert again["queued"] and again["run"] == first["run"] + 1
        gate.go.set()
        s.wait_idle()
        last = c.status()["last_run"]
        assert last["run"] == again["run"] and not last.get("stopped")
    finally:
        gate.go.set()
        s.trainer.halt()
        s.close()


def test_constant_training_turned_on_right_after_a_stop_really_trains(tmp_path):
    gate = Gate(heeds_stop=False)
    s = Service(tmp_path / "trainer", pause_s=600.0, runner=gate.runner)
    try:
        c = s.client()
        c.train(prof())
        assert gate.entered.wait(10)
        c.stop()
        assert c.continuous(True)["continuous"]
        gate.go.set()
        wait_for(lambda: any(e["kind"] == "training" and e.get("constant") for e in c.events()), timeout=15.0)
        st = c.status()
        assert st["continuous"] and st["training"]
    finally:
        gate.go.set()
        s.trainer.stop()
        s.close()


def test_a_reset_with_constant_training_on_goes_on_training_the_fresh_model(tmp_path):
    s = Service(tmp_path / "trainer", pause_s=600.0)
    try:
        c = s.client()
        c.continuous(True)
        wait_for(lambda: s.trainer.run_seq >= 1 and "next constant run" in s.trainer.progress)
        c.reset()
        wait_for(lambda: s.trainer.run_seq >= 2, timeout=15.0)
        wait_for(lambda: "next constant run" in s.trainer.progress)
        st = c.status()
        assert st["continuous"] and st["training"] and st["last_run"]["run"] == 2 and st["last_run"]["constant"]
        after = [e["kind"] for e in c.events()]
        assert after[after.index("reset"):].count("trained") == 1
    finally:
        s.trainer.stop()
        s.close()


# what goes over the wire -----------------------------------------------------------------------------------------

SECRET = "hunter2-camera-password"
LOCAL = dict(camera_url=f"http://me:{SECRET}@10.0.0.5:8080/video", api_url="https://llm.example/v1",
             ollama_url="http://10.0.0.87:11434", trainer_url="http://10.0.0.87:8765", api_key_env="MY_KEY")


def test_the_trainer_is_sent_only_what_training_needs():
    p = profile(BotSettings(geofence_cm=100.0, margin_cm=40.0, **LOCAL), {"margin_cm"}, FieldConfig())
    assert SECRET not in json.dumps(p) and not {"camera_url", "api_url", "ollama_url", "trainer_url", "api_key_env",
                                                "llm", "model"} & set(p["settings"])
    assert p["settings"]["geofence_cm"] == 100.0 and p["settings"]["margin_cm"] == 40.0
    assert p["explicit"] == ["margin_cm"] and p["field_toml"]


def test_the_trainer_keeps_no_logins_or_addresses_an_older_app_sends(service):
    old = {"settings": dataclasses.asdict(BotSettings(geofence_cm=100.0, **LOCAL)), "explicit": ["camera_url"],
           "field_toml": None}
    service.client().train(old, 1)
    service.wait_idle()
    saved = (service.trainer.data / "client.json").read_text()
    assert SECRET not in saved and "camera_url" not in saved and "ollama_url" not in saved
    assert service.trainer.profile["settings"]["geofence_cm"] == 100.0
    # and one kept from before this was fixed is cleaned up when the trainer starts
    (service.trainer.data / "client.json").write_text(json.dumps(old))
    back = Trainer(service.trainer.data, workers=1, budget=BUDGET, runner=here, say=lambda text: None)
    assert SECRET not in (back.data / "client.json").read_text() and SECRET not in json.dumps(back.profile)


def test_the_token_never_follows_a_redirect():
    seen = []

    class Elsewhere(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            pass

        def do_GET(self):  # noqa: N802
            seen.append(self.headers.get("Authorization"))
            body = b'{"ok": true}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    other = ThreadingHTTPServer(("127.0.0.1", 0), Elsewhere)

    class Moved(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            pass

        def do_GET(self):  # noqa: N802
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(302)
            self.send_header("Location", f"http://localhost:{other.server_address[1]}{self.path}")
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_POST = do_GET

    moved = ThreadingHTTPServer(("127.0.0.1", 0), Moved)
    for srv in (other, moved):
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        c = TrainerClient(f"http://127.0.0.1:{moved.server_address[1]}", TOKEN, timeout_s=5.0)
        with pytest.raises(TrainerError, match="redirect"):
            c.status()
        with pytest.raises(TrainerError, match="redirect"):
            c.stop()
        assert seen == []
    finally:
        for srv in (other, moved):
            srv.shutdown()
            srv.server_close()


def hangs_up_on_a_silent_client(port, within_s=3.0):
    """True if the server drops a connection that starts a request and then sends nothing (slowloris)."""
    import socket

    with socket.create_connection(("127.0.0.1", port), timeout=within_s) as conn:
        conn.sendall(b"GET /status HTTP/1.1\r\n")
        try:
            return conn.recv(1024) == b""
        except ConnectionResetError:
            return True
        except TimeoutError:
            return False


def test_the_trainer_hangs_up_on_a_client_that_sends_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(trainer_service, "REQUEST_TIMEOUT_S", 0.3, raising=False)
    s = Service(tmp_path / "trainer")
    try:
        assert hangs_up_on_a_silent_client(s.server.server_address[1])
        assert s.client().status()["service"] == "codrone-trainer"  # and still answers everyone else
    finally:
        s.close()


def test_the_trainer_wants_a_body_length_it_can_believe(service):
    import http.client

    for length, code in (("-1", 400), ("abc", 400), (str(64 * 1024 * 1024), 413), ("9" * 5000, 400)):
        conn = http.client.HTTPConnection("127.0.0.1", service.server.server_address[1], timeout=5.0)
        try:
            conn.putrequest("POST", "/train")
            conn.putheader("Authorization", f"Bearer {TOKEN}")
            conn.putheader("Content-Length", length)
            conn.endheaders()
            assert conn.getresponse().status == code, length
        finally:
            conn.close()
    assert not service.trainer.running  # nothing was started by any of them


# the scripts ------------------------------------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]


def fake_bin(where, outputs):
    """Stand-ins for the commands a script runs (ssh, systemctl...): they only note how they were called, so a script
    under test never reaches a real host or service."""
    d = where / "fake bin %h"  # a space and a systemd specifier in the path, for the unit file's quoting
    d.mkdir(parents=True, exist_ok=True)
    calls = where / "calls.txt"
    for name, out in outputs.items():
        p = d / name
        p.write_text(f"#!/bin/sh\nprintf '%s\\n' \"{name} $*\" >> '{calls}'\ncat > /dev/null\n{out}\n")
        p.chmod(0o755)
        assert os.access(p, os.X_OK)
    return d, calls


def run_script(name, args, bindir, home, **env):
    # nothing from this session: no user bus (a real `systemctl --user` couldn't reach it), HOME in tmp
    return subprocess.run(["bash", str(ROOT / "scripts" / name), *args], capture_output=True, text=True, timeout=60,
                          stdin=subprocess.DEVNULL, cwd=home,
                          env={"HOME": str(home), "PATH": f"{bindir}:/usr/bin:/bin", "LANG": "C.UTF-8", **env})


def test_deploy_trainer_refuses_a_bad_port_or_host_before_doing_anything(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    bindir, calls = fake_bin(tmp_path, {"ssh": "", "python3": "echo not-a-token"})
    for args in (["bebian", "8765; touch ~/owned"], ["bebian", "99999"], ["bebian", "0"], ["-oProxyCommand=x", "8765"]):
        r = run_script("deploy-trainer.sh", args, bindir, home, PYTHON=str(bindir / "python3"))
        assert r.returncode != 0 and ("port" in r.stderr or "host" in r.stderr), (args, r.stderr)
        assert not calls.exists(), args  # refused before the token, the copy or any ssh
    r = run_script("deploy-trainer.sh", ["bebian", "8765"], bindir, home, PYTHON=str(bindir / "python3"))
    assert r.returncode == 0, r.stderr
    assert "ssh bebian" in calls.read_text() and not (home / "owned").exists()


def test_a_stop_while_constant_training_is_being_turned_on_wins(tmp_path, monkeypatch):
    """A /stop from another thread that lands just as /continuous on starts its run stops that run, instead of
    finding nothing to stop and leaving it to train."""
    t = Trainer(tmp_path / "data", workers=1, budget=BUDGET, runner=here, say=lambda text: None, pause_s=60.0)
    real = t.start_training
    stopper = []

    def start_training(*a, **kw):
        if not stopper:
            stopper.append(threading.Thread(target=t.stop))
            stopper[0].start()
            stopper[0].join(0.3)  # done at once if nothing holds the lock it needs
        return real(*a, **kw)

    monkeypatch.setattr(t, "start_training", start_training)
    t.set_continuous(True)
    stopper[0].join(10)
    wait_for(lambda: not t.running)
    kinds = [e["kind"] for e in t.events(0)]
    assert not t.continuous and "trained" not in kinds and not t.state.trained


def test_continuous_on_while_a_stop_is_under_way_isnt_lost_in_it(tmp_path, monkeypatch):
    """/continuous on landing between the two halves of a /stop (halt, then constant training off) waits for the
    stop, then turns it on: never off with its run training on regardless."""
    t = Trainer(tmp_path / "data", workers=1, budget=BUDGET, runner=here, say=lambda text: None, pause_s=60.0)
    real = t.halt
    other = []

    def halt():
        was = real()
        if not other:
            other.append(threading.Thread(target=t.set_continuous, args=(True,)))
            other[0].start()
            other[0].join(0.3)  # done at once if stop() doesn't hold the lock
        return was

    monkeypatch.setattr(t, "halt", halt)
    t.set_continuous(False)
    t.continuous = True  # stop() turns constant training off only when it's on
    t.stop()
    other[0].join(10)
    assert t.continuous and t.running  # the "on" came last, and its run is going
    t.stop()
    wait_for(lambda: not t.running)


@pytest.mark.parametrize("run", ["seven", [1], 10 ** 400, -3, True])
def test_a_damaged_run_number_in_learned_json_doesnt_stop_the_trainer_starting(tmp_path, run):
    data = tmp_path / "data"
    data.mkdir()
    (data / "learned.json").write_text(json.dumps({"model": DroneModel().to_dict(), "trained": {},
                                                   "trained_info": {"run": run, "accepted": True}}))
    t = Trainer(data, workers=1, budget=BUDGET, runner=here, say=lambda text: None)
    assert t.run_seq == 0 and t.start_training()[0] == 1
    wait_for(lambda: not t.running)


def test_a_training_thread_that_dies_doesnt_leave_the_trainer_busy_for_good(tmp_path, monkeypatch):
    t = Trainer(tmp_path / "data", workers=1, budget=BUDGET, runner=here, say=lambda text: None)

    go = threading.Event()

    def boom(*a, **k):
        go.wait(10)
        raise RuntimeError("the run broke")

    real = t.event

    def event(kind, text, **extra):
        if kind == "error":
            raise OSError("no space left on device")  # and so did reporting it
        return real(kind, text, **extra)

    monkeypatch.setattr(t, "_train", boom)
    monkeypatch.setattr(t, "event", event)
    t.start_training()
    assert t.start_training()[1] is True  # queued behind it...
    go.set()
    wait_for(lambda: not t.running)
    assert "the run broke" in t.last_run["error"]
    assert t.pending is None  # ...and dropped with it, not left to fire after some later run
    monkeypatch.setattr(t, "event", real)
    assert t.start_training()[1] is False  # starts, not queued behind a run that will never end
