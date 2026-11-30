"""Training on another computer: the trainer service (bot/trainer_service.py) gets the real flights, recalibrates
and retrains there, and the app's Learner (bot/learning.py with a TrainerClient) flies with what comes back."""

import contextlib
import threading
import time

import pytest
from test_bot_learning import SMALL, fly_recorded, make_learner, record_flight, room, still

from codrone_tui.adc.field import FieldConfig
from codrone_tui.backend.mock import MockBackend
from codrone_tui.bot import BotSettings, learning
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
    def __init__(self, data, budget=BUDGET, pause_s=60.0):
        self.lines = []
        self.trainer = Trainer(data, workers=1, budget=budget, runner=here, say=self.lines.append, pause_s=pause_s)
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
    learner._closing.set()  # quitting: it won't wait for the result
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
