"""The sim-to-real loop: a simulated EDU whose physics are learned from real flights (ModelDrone, DroneModel), the
bot's settings tuned over many simulated explores, and real flights recorded and used to recalibrate the model."""

import pytest
from fake_edu_firmware import make_backend

from codrone_tui.adc.field import FieldConfig
from codrone_tui.backend.base import BackendError
from codrone_tui.backend.mock import MockBackend
from codrone_tui.bot import BotContext, BotSettings, World, behaviours, box
from codrone_tui.bot.calibrate import calibrate
from codrone_tui.bot.dynamics import DroneModel, ModelDrone, Physics, SimExecutor
from codrone_tui.bot.flightlog import FlightRecorder, read_flight
from codrone_tui.bot.learning import LearnedState, Learner, load_state, save_state
from codrone_tui.bot.training import Episode, Score, decide, penalty, run_episode, train, tuned


def still(**kw):
    # a drone with no randomness unless asked for
    base = dict(stick_cm_s=130.0, coast_s=0.6, coast_sd=0.0, stop_loss=0.0, range_dropout=0.0, range_noise_cm=0.0,
                drift_cm_s=0.0, turn_error_sd=0.0)
    base.update(kw)
    return Physics(**base)


def flying(world=None, **kw):
    m = ModelDrone(world or World(), still(**kw), seed=1)
    m.connect(None)
    m.takeoff()
    return m


# the simulated drone ---------------------------------------------------------------------------------------

def test_model_drone_flies_at_its_true_speed_not_the_bots_belief():
    m = flying(stick_cm_s=150.0)
    x0 = m.measured_xy()[0]
    m.stick(0, 20, 0, 0, 3.0)
    m.clock.advance(3.0)
    # 30 cm/s for 3 s, less the spin-up
    assert m.measured_xy()[0] - x0 == pytest.approx(90.0 - 30.0 * m.physics.accel_s, abs=3.0)


def test_model_drone_coasts_its_braking_distance_after_the_sticks_centre():
    m = flying(coast_s=0.6)
    m.stick(0, 25, 0, 0, 2.0)
    m.clock.advance(2.0)
    at_centre = m.measured_xy()[0]
    m.stick(0, 0, 0, 0, 0.0)
    m.clock.advance(2.0)
    assert m.measured_xy()[0] - at_centre == pytest.approx(32.5 * 0.6, abs=1.5)


def test_a_lost_stop_flies_on_until_the_next_control_packet():
    # what the second real explore did: the centre was lost and the drone kept creep speed into the wall
    m = flying(stop_loss=1.0, coast_s=0.6)
    m.stick(0, 25, 0, 0, 1.0)
    m.clock.advance(1.0)
    at_centre = m.measured_xy()[0]
    m.stick(0, 0, 0, 0, 0.0)
    m.clock.advance(1.0)
    assert m.measured_xy()[0] - at_centre == pytest.approx(32.5, abs=1.5)  # still at full creep speed
    assert m.lost_stops == 1
    m.physics.stop_loss = 0.0
    m.hover(0.0)  # the next control packet: now it brakes
    before = m.measured_xy()[0]
    m.clock.advance(3.0)
    assert m.measured_xy()[0] - before == pytest.approx(32.5 * 0.6, abs=1.5)


def test_reading_the_sensors_takes_time_and_the_drone_flies_on_meanwhile():
    m = flying()
    m.stick(0, 25, 0, 0, 2.0)
    m.clock.advance(2.0)
    t0, x0 = m.clock.t, m.measured_xy()[0]
    m.read_telemetry()
    assert m.clock.t - t0 == pytest.approx(m.physics.read_s)
    assert m.measured_xy()[0] - x0 == pytest.approx(32.5 * m.physics.read_s, abs=0.3)


def test_model_drone_sees_walls_with_its_front_sensor_and_reports_far_reading_when_clear():
    m = flying(World([box("wall", 105, 0, 10, 400)]))
    assert m.read_telemetry().front_range_cm == pytest.approx(100.0, abs=0.5)
    m.turn(180)
    assert m.read_telemetry().front_range_cm == 999.9  # the real EDU's "nothing in range"


def test_model_drone_drops_range_replies_like_the_real_link():
    m = ModelDrone(World([box("wall", 105, 0, 10, 400)]), still(range_dropout=0.5), seed=3)
    m.connect(None)
    m.takeoff()
    fronts = [m.read_telemetry().front_range_cm for _ in range(200)]
    assert 70 <= sum(f is None for f in fronts) <= 130


def test_model_drone_crashes_into_a_wall_and_stops_taking_commands():
    m = flying(World([box("wall", 55, 0, 10, 400)]))
    m.stick(0, 50, 0, 0, 3.0)
    m.clock.advance(3.0)
    m.measured_xy()
    assert m.crashed == "wall"
    assert m.truth.x < 50 - m.radius_cm + 1.0
    with pytest.raises(BackendError, match="CRASH"):
        m.stick(0, 0, 0, 0, 0.0)


def test_model_drone_turns_take_time_like_the_vendor_turn():
    m = flying()
    t0 = m.clock.t
    m.turn(90)
    assert m.clock.t - t0 == pytest.approx(m.physics.turn_overhead_s + m.physics.turn_s_per_90, abs=0.01)
    assert m.pose.heading == pytest.approx(90.0) and m.truth.heading == pytest.approx(90.0)


# one simulated explore -------------------------------------------------------------------------------------

def test_an_episode_flies_explore_on_the_virtual_clock():
    s = BotSettings(geofence_cm=100.0)
    ep = run_episode(DroneModel(), s, seed=3, seconds=20.0)
    assert 20.0 <= ep.virtual_s <= 40.0
    assert ep.coverage_cells > 10 and ep.flown_cm > 50
    assert ep.crashed is None or isinstance(ep.crashed, str)


def room(half):
    t = 10.0
    return World([box("north wall", 0, half, 2 * half, t), box("south wall", 0, -half, 2 * half, t),
                  box("east wall", half, 0, t, 2 * half), box("west wall", -half, 0, t, 2 * half)])


def record_flight(path, physics, seconds=90.0, seed=11, belief=(130.0, 0.85)):
    """Fly `explore` on a ModelDrone standing in for the real drone, recorded the way the app records a real
    flight: the navigator's legs and turns, plus 5 Hz telemetry samples."""
    m = ModelDrone(room(220.0), physics, seed=seed, belief_stick_cm_s=belief[0], belief_coast_s=belief[1])
    m.connect(None)
    m.takeoff()
    rec = FlightRecorder(path, clock=m.clock.now)
    rec.start({"backend": m.title})
    m.on_sample = rec.sample
    ctx = BotContext(m, SimExecutor(m), field=FieldConfig(), settings=BotSettings(geofence_cm=150.0),
                     log=lambda msg: None, clock=m.clock.now)
    ctx.nav.recorder = rec.event
    behaviours.explore(ctx, seconds, seed=seed)
    m.land()
    rec.close()
    return m


def test_a_recorded_flight_has_legs_turns_and_samples(tmp_path):
    record_flight(tmp_path / "f.jsonl", still(), seconds=30.0)
    f = read_flight(tmp_path / "f.jsonl")
    assert f.header["backend"] == "Simulated CoDrone EDU"
    assert len(f.legs) >= 3 and len(f.turns) >= 3 and len(f.samples) > 100
    leg = f.legs[0]
    assert leg["start"] is not None and leg["rest"] is not None and leg["t_centre"] > leg["t0"]
    assert len(leg["syncs"]) >= 3 and leg["end"] in ("done", "blocked", "fence")


def test_calibration_moves_the_model_toward_how_the_drone_really_flew(tmp_path):
    truth = still(stick_cm_s=155.0, coast_s=0.9, range_dropout=0.1, range_noise_cm=2.0)
    record_flight(tmp_path / "f.jsonl", truth)
    model, report = calibrate(DroneModel(), read_flight(tmp_path / "f.jsonl"))
    stick, coast = model.est("stick_cm_s"), model.est("coast_s")
    assert stick.n >= 6 and coast.n >= 6
    assert 145.0 <= stick.value <= 160.0  # prior 130
    assert 0.78 <= coast.value <= 1.0  # prior 0.6
    assert 0.06 <= model.rates["range_dropout"].value <= 0.13
    assert model.rates["stop_loss"].value < 0.05  # every stop arrived
    assert model.flights == ["f.jsonl"]
    assert any("cm/s" in line for line in report)


def test_calibration_learns_how_far_the_drone_wanders_while_it_turns(tmp_path):
    # the real EDU wandered about 5 cm/s while turning: a sideways speed spread of about 4 cm/s
    record_flight(tmp_path / "f.jsonl", still(drift_cm_s=4.0))
    model, report = calibrate(DroneModel(), read_flight(tmp_path / "f.jsonl"))
    drift = model.est("drift_cm_s")
    assert drift.n >= 6
    assert 3.0 <= drift.value <= 5.0  # prior 2
    assert model.physics().drift_cm_s == pytest.approx(drift.value)
    assert any("wander" in line for line in report)


def test_a_drone_that_holds_still_teaches_a_small_drift(tmp_path):
    record_flight(tmp_path / "f.jsonl", still(drift_cm_s=0.0))
    model, _ = calibrate(DroneModel(), read_flight(tmp_path / "f.jsonl"))
    assert model.est("drift_cm_s").value < 1.0


def test_calibration_counts_stops_that_never_arrived(tmp_path):
    record_flight(tmp_path / "f.jsonl", still(stop_loss=0.5, coast_s=0.6))
    model, report = calibrate(DroneModel(), read_flight(tmp_path / "f.jsonl"))
    lost = model.rates["stop_loss"]
    assert lost.total >= 5 and 0.25 <= lost.hits / lost.total <= 0.75
    assert model.est("coast_s").value < 0.75  # a lost stop's long slide is not taken for braking
    assert any("lost" in line for line in report)


def test_the_same_flight_is_not_learned_twice(tmp_path):
    record_flight(tmp_path / "f.jsonl", still(stick_cm_s=155.0), seconds=30.0)
    f = read_flight(tmp_path / "f.jsonl")
    once, _ = calibrate(DroneModel(), f)
    twice, report = calibrate(once, f)
    assert twice.est("stick_cm_s").n == once.est("stick_cm_s").n
    assert any("already" in line for line in report)


def test_a_model_survives_a_round_trip_and_ignores_damage():
    m = DroneModel()
    m.est("stick_cm_s").add(150.0)
    m.rates["stop_loss"].add(True)
    back = DroneModel.from_dict(m.to_dict())
    assert back.est("stick_cm_s").value == pytest.approx(m.est("stick_cm_s").value)
    assert back.rates["stop_loss"].hits == 1
    data = m.to_dict()
    data["estimates"]["coast_s"] = {"prior": "nan?", "prior_sd": 1}
    data["rates"]["stop_loss"] = {"prior_hits": 5, "prior_total": 2}
    hurt = DroneModel.from_dict(data)
    assert hurt.est("coast_s").value == pytest.approx(DroneModel().est("coast_s").value)
    assert hurt.rates["stop_loss"].value == pytest.approx(DroneModel().rates["stop_loss"].value)


def test_episodes_are_repeatable_for_a_seed():
    s = BotSettings(geofence_cm=100.0)
    a = run_episode(DroneModel(), s, seed=5, seconds=15.0)
    b = run_episode(DroneModel(), s, seed=5, seconds=15.0)
    assert (a.coverage_cells, a.crashed, round(a.max_from_takeoff_cm, 3)) == \
        (b.coverage_cells, b.crashed, round(b.max_from_takeoff_cm, 3))


# training ------------------------------------------------------------------------------------------------

def lossy_model(lost=40, of=100):
    m = DroneModel()
    m.rates["stop_loss"].hits, m.rates["stop_loss"].total = lost, of
    return m


def test_trained_settings_never_go_past_the_safety_limits():
    s = tuned(BotSettings(), {"margin_cm": 5.0, "creep_cm_s": 99.0, "creep_brake_s": 0.0, "geofence_cm": 5000})
    assert (s.margin_cm, s.creep_cm_s, s.creep_brake_s) == (30.0, 35.0, 0.3)
    assert s.geofence_cm == BotSettings().geofence_cm  # not a training knob


def test_training_makes_a_drone_that_loses_stops_crash_less():
    # 40% of stops lost: with the stock settings it slides into walls (as the real drone did before the fix)
    r = train(lossy_model(), BotSettings(geofence_cm=100.0), generations=4, population=8, episodes=6,
              gate_episodes=24, seed=1)
    assert r.before.crashes >= 3
    assert r.accepted and r.after.crashes < r.before.crashes
    assert r.settings != r.start
    assert r.after.episodes == r.before.episodes == 24


def test_training_stops_when_asked_and_offers_nothing():
    calls = []
    r = train(DroneModel(), BotSettings(geofence_cm=100.0), generations=3, population=4, episodes=2,
              gate_episodes=4, should_stop=lambda: calls.append(1) or len(calls) > 2)
    assert r.stopped and not r.accepted and r.settings == r.start


@pytest.mark.parametrize("before, after, ok", [
    (Score(crashes=1, value=10), Score(crashes=2, value=50), False),  # more crashes: never, whatever it covers
    (Score(crashes=0, fence_overruns=0, value=10), Score(crashes=0, fence_overruns=1, value=50), False),
    (Score(crashes=3, value=10), Score(crashes=1, value=5), True),  # fewer crashes wins even with less ground
    (Score(crashes=3, fence_overruns=1, value=10), Score(crashes=1, fence_overruns=2, value=50), False),
    (Score(crashes=1, near_misses=0, value=35), Score(crashes=1, near_misses=2, value=42), False),  # faster, closer
    (Score(crashes=2, near_misses=0, value=10), Score(crashes=1, near_misses=1, value=10), True),  # a crash became a near miss
    (Score(crashes=0, value=10), Score(crashes=0, value=12), True),
    (Score(crashes=0, value=10), Score(crashes=0, value=10), False),
])
def test_the_safety_gate(before, after, ok):
    assert decide(before, after)[0] is ok


# the loop in the app: record real flights, recalibrate after each, retrain ---------------------------------

SMALL = dict(generations=2, population=4, episodes=2, gate_episodes=4, seconds=15.0)


def make_learner(tmp_path, backend, settings=None, explicit=(), **kw):
    out = []
    kw.setdefault("train_budget", SMALL)
    learner = Learner(settings=settings or BotSettings(geofence_cm=100.0), backend=lambda: backend,
                      out=lambda text, kind="info": out.append(text), directory=tmp_path, explicit=set(explicit),
                      background=False, **kw)
    return learner, out


def test_edu_dead_reckoning_uses_the_learned_speed():
    b, _ = make_backend()
    b.flying = True
    b.stick_cm_s = 150.0
    b.stick(0, 20, 0, 0, 1.0)
    assert b.pose.x == pytest.approx(30.0)


def test_trained_settings_apply_over_the_defaults_but_config_toml_wins(tmp_path):
    save_state(LearnedState(DroneModel(), trained={"margin_cm": 42.0, "creep_cm_s": 20.0}), tmp_path / "learned.json")
    s = BotSettings(creep_cm_s=28.0)
    learner, _ = make_learner(tmp_path, MockBackend("edu"), settings=s, explicit={"creep_cm_s"})
    assert s.margin_cm == 42.0 and s.creep_cm_s == 28.0
    assert any("config.toml" in line and "creep_cm_s" in line for line in learner.status_lines())


def test_the_bot_is_told_the_learned_speed_and_coast_on_a_real_edu_only(tmp_path):
    m = DroneModel()
    for _ in range(20):
        m.est("stick_cm_s").add(150.0)
        m.est("coast_s").add(0.7)
    m.flights.append("flight-1.jsonl")
    save_state(LearnedState(m), tmp_path / "learned.json")
    edu, _ = make_backend()
    make_learner(tmp_path, edu)
    assert (edu.stick_cm_s, edu.coast_s) == pytest.approx(m.belief())
    mock = MockBackend("edu")
    make_learner(tmp_path, mock)
    assert (mock.stick_cm_s, mock.coast_s) == (80.0, 0.0)


def test_with_nothing_learned_yet_the_edu_keeps_its_stock_speed_and_coast(tmp_path):
    edu, _ = make_backend()
    stock = (edu.stick_cm_s, edu.coast_s)
    make_learner(tmp_path, edu)
    assert (edu.stick_cm_s, edu.coast_s) == pytest.approx(stock)


def test_a_damaged_state_file_is_reported_and_set_aside(tmp_path):
    (tmp_path / "learned.json").write_text("{not json")
    learner, out = make_learner(tmp_path, MockBackend("edu"))
    assert learner.state.trained == {} and any("learned.json" in line for line in out)


def fly_recorded(learner, drone, seconds=60.0):
    # the app wiring, by hand: the poller's samples go to the learner, the bot's navigator reports to it
    drone.on_sample = lambda t, at: learner.on_sample(t)
    drone.connect(None)
    drone.takeoff()
    ctx = BotContext(drone, SimExecutor(drone), field=FieldConfig(), settings=learner.settings,
                     log=lambda msg: None, clock=drone.clock.now)
    learner.attach(ctx.nav)
    behaviours.explore(ctx, seconds, seed=4)
    drone.land()
    drone.clock.advance(1.0)
    drone.read_telemetry()  # the poller's next sample sees it has landed: that ends the recording


def test_a_real_flight_is_recorded_then_learned_from_and_trained_on_after_landing(tmp_path):
    drone = ModelDrone(room(220.0), still(stick_cm_s=155.0), seed=2, belief_stick_cm_s=130.0, belief_coast_s=1.0)
    learner, out = make_learner(tmp_path, drone, records=lambda b: True, clock=drone.clock.now)
    fly_recorded(learner, drone)
    files = list((tmp_path / "flights").glob("flight-*.jsonl"))
    assert len(files) == 1 and learner.recorder is None
    assert learner.state.model.est("stick_cm_s").n >= 5 and learner.state.model.est("stick_cm_s").value > 140.0
    assert learner.state.model.flights == [files[0].name]
    text = "\n".join(out)
    assert "speed at full stick" in text and "safety check" in text
    saved, problem = load_state(tmp_path / "learned.json")
    assert problem is None and saved.model.est("stick_cm_s").n == learner.state.model.est("stick_cm_s").n
    assert saved.trained_info.get("flights") == 1


def test_nothing_is_recorded_from_a_mock_drone(tmp_path):
    mock = MockBackend("edu")
    learner, _ = make_learner(tmp_path, mock)
    mock.connect(None)
    mock.takeoff()
    learner.on_sample(mock.read_telemetry())
    mock.land()
    learner.on_sample(mock.read_telemetry())
    assert not (tmp_path / "flights").exists()


def test_training_waits_until_the_drone_is_down(tmp_path):
    mock = MockBackend("edu", time_scale=0.0)
    mock.connect(None)
    mock.takeoff()
    learner, out = make_learner(tmp_path, mock)
    assert not learner.start_training()
    assert "flying" in out[-1]
    mock.land()
    assert learner.start_training()
    assert learner.state.trained_info and (tmp_path / "learned.json").exists()


def test_a_note_lands_in_the_flight_being_recorded(tmp_path):
    drone = ModelDrone(room(220.0), still(), seed=2)
    learner, _ = make_learner(tmp_path, drone, records=lambda b: True, clock=drone.clock.now, auto=False)
    drone.connect(None)
    drone.takeoff()
    learner.on_sample(drone.read_telemetry())
    learner.note("touched the wall")
    drone.land()
    learner.on_sample(drone.read_telemetry())
    f = read_flight(next((tmp_path / "flights").glob("flight-*.jsonl")))
    assert [n["text"] for n in f.notes] == ["touched the wall"]


# the `learn` command, and the app wiring ------------------------------------------------------------------

def make_shell(tmp_path):
    from test_bot_commands import BotHost

    from codrone_tui.bot_ui import BotController
    from codrone_tui.commands import Shell

    host = BotHost()
    sh = Shell(host, log_dir=tmp_path)
    ctl = BotController(sh, settings=BotSettings(settle_s=0.0, llm="off", geofence_cm=100.0), field=lambda: FieldConfig(),
                        background=False, learn_dir=tmp_path, learn_budget=SMALL)
    return sh, ctl, host


def test_learn_status_train_auto_and_reset_in_the_shell(tmp_path):
    sh, ctl, host = make_shell(tmp_path)
    sh.run_line("learn")
    assert "drone model: the first-flight priors" in host.text()
    assert "only real CoDrone EDU flights" in host.text()
    sh.run_line("learn train 1")
    assert "trained:" in host.text() and (tmp_path / "learned.json").exists()
    sh.run_line("learn auto off")
    assert load_state(tmp_path / "learned.json")[0].auto is False
    sh.run_line("learn note it touched the wall")
    assert "no flight" in host.text()
    ctl.learn.state.trained = {"margin_cm": 50.0}
    ctl.learn.apply()
    assert ctl.settings.margin_cm == 50.0
    sh.run_line("learn reset")
    assert ctl.settings.margin_cm == BotSettings().margin_cm and ctl.learn.state.trained == {}
    assert (tmp_path / "learned.json.bak").exists()


def test_learn_calibrate_reads_an_older_flight_file(tmp_path):
    record_flight(tmp_path / "flights" / "flight-old.jsonl", still(stick_cm_s=150.0), seconds=40.0)
    sh, ctl, host = make_shell(tmp_path)
    sh.run_line("learn calibrate flight-old.jsonl")
    assert ctl.learn.state.model.flights == ["flight-old.jsonl"]
    assert "recalibrated from flight-old.jsonl" in host.text()
    sh.run_line("learn flights")
    assert "flight-old.jsonl" in host.text() and "learned" in host.text()


def test_the_bots_flights_report_to_the_recorder(tmp_path):
    sh, ctl, host = make_shell(tmp_path)
    assert ctl._ctx().nav.recorder == ctl.learn.event
    assert ctl.mission_context(host.backend, host.executor).nav.recorder == ctl.learn.event


def test_the_app_feeds_its_telemetry_to_the_learner(tmp_path):
    import asyncio

    from codrone_tui.edu_app import EduApp

    async def go():
        app = EduApp(MockBackend("edu", time_scale=0.003), demo=True)
        app.adc_store = tmp_path / "adc.json"
        async with app.run_test(size=(160, 48)) as pilot:
            await pilot.pause(0.3)
            assert app.bot is not None and app.bot.learn.on_sample in app.poller.listeners
            app.shell.run_line("learn status")
            await pilot.pause(0.3)
            text = "\n".join(s.text for s in app.console_panel.log_widget.lines)
            assert "drone model" in text

    asyncio.run(go())


def test_training_doesnt_go_much_faster_than_real_flights_have_flown(tmp_path):
    # the braking it learned was measured at creep speed; far beyond that the model is guessing
    learner, _ = make_learner(tmp_path, MockBackend("edu"))
    assert DroneModel().fastest_cm_s == pytest.approx(25.0)  # the first real flights
    assert learner.bounds()["creep_cm_s"][1] == pytest.approx(30.0)
    m = DroneModel()
    m.fastest_cm_s = 40.0
    learner.state.model = m
    assert learner.bounds()["creep_cm_s"][1] == pytest.approx(35.0)  # and never past the hard limit
    s = tuned(BotSettings(), {"creep_cm_s": 33.0}, bounds={"creep_cm_s": (12.0, 30.0)})
    assert s.creep_cm_s == 30.0


def test_calibration_remembers_the_fastest_real_creep(tmp_path):
    record_flight(tmp_path / "f.jsonl", still(stick_cm_s=155.0), seconds=40.0)
    model, _ = calibrate(DroneModel(), read_flight(tmp_path / "f.jsonl"))
    assert model.fastest_cm_s == pytest.approx(155.0 * 19 / 100.0, abs=1.5)  # pitch 19 at 130 belief: 29.5 cm/s
    assert DroneModel.from_dict(model.to_dict()).fastest_cm_s == pytest.approx(model.fastest_cm_s)


def test_training_scores_how_close_it_came_not_just_whether_it_crashed():
    # crashes are rare in a batch of flights; how close each flight came is a signal on every one of them
    def ep(clearance, crashed=None, far=50.0):
        return Episode(seed=0, crashed=crashed, coverage_cells=30, flown_cm=300.0, max_from_takeoff_cm=far,
                       min_clearance_cm=clearance, lost_stops=0, stops=4, virtual_s=30.0)
    s = BotSettings(geofence_cm=100.0)
    assert penalty(ep(40.0), s) == 0.0
    assert 0.0 < penalty(ep(12.0), s) < penalty(ep(6.0), s) < penalty(ep(2.0), s)  # 2 cm is a near miss
    assert penalty(ep(2.0), s) < penalty(ep(0.0, crashed="wall"), s)
    assert penalty(ep(40.0, far=130.0), s) > 0.0  # past the geofence


def test_after_landing_the_retraining_waits_for_the_land_job_to_finish(tmp_path):
    # the poller can see the drone down while the `land` job is still finishing on the flight thread
    import threading
    import time as _time

    busy = threading.Event()
    busy.set()
    drone = ModelDrone(room(220.0), still(stick_cm_s=150.0), seed=2, belief_stick_cm_s=130.0, belief_coast_s=1.0)
    learner, out = make_learner(tmp_path, drone, records=lambda b: True, clock=drone.clock.now, busy=busy.is_set)
    learner.background = True
    fly_recorded(learner, drone, seconds=40.0)
    threading.Timer(0.3, busy.clear).start()
    end = _time.monotonic() + 30
    while (learner.is_training or not learner.state.trained_info) and _time.monotonic() < end:
        _time.sleep(0.05)
    assert learner.state.trained_info, "\n".join(out)
    assert not any("not while flying" in line for line in out)
