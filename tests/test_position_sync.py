"""Where the bot thinks it is. The real EDU drifts 3-10 cm/s while it turns and hovers (measured on the first three
recorded flights), and a leg can slide sideways. Dead reckoning sees none of that: on the first 60 s explore the bot
believed it was 59 cm from takeoff when it was 11 cm out, planned a 121 cm leg on that, and the watchdog had to land it
135 cm out, next to a glass plant stand. The EDU's own position is in the bot's frame (x forward, y left, from where it
took off; the legs it measured point the way the bot steered them), so the bot now goes by it."""

import math

import pytest
from fake_edu_firmware import make_backend
from test_bot_learning import still

import codrone_tui.backend.edu as edu_mod
from codrone_tui.adc.field import FieldConfig
from codrone_tui.backend.base import Direction
from codrone_tui.backend.mock import MockBackend
from codrone_tui.bot import BotContext, BotSettings, World, behaviours
from codrone_tui.bot.dynamics import ModelDrone, SimExecutor
from codrone_tui.bot.training import FENCE_SLACK_CM

GEOFENCE_CM = 100.0
REAL_DRIFT_CM_S = 4.0  # a sideways speed spread of 4 cm/s averages 5 cm/s, what the real turns showed


def explore(seed, seconds=60.0, drift=REAL_DRIFT_CM_S):
    m = ModelDrone(World(), still(drift_cm_s=drift, coast_s=0.55), seed=seed, belief_stick_cm_s=130.0,
                   belief_coast_s=0.6)
    m.connect(None)
    m.takeoff()
    s = BotSettings(geofence_cm=GEOFENCE_CM, margin_cm=40.37, creep_cm_s=35.0, creep_brake_s=0.3, creep_tick_cm=3.03)
    ctx = BotContext(m, SimExecutor(m), field=FieldConfig(), settings=s, log=lambda msg: None, clock=m.clock.now)
    behaviours.explore(ctx, seconds, seed=seed)
    return m


@pytest.mark.parametrize("seed", range(10))
def test_a_drifting_drone_stays_inside_the_geofence_for_a_whole_minute(seed):
    m = explore(seed)
    assert m.max_from_takeoff_cm <= GEOFENCE_CM + FENCE_SLACK_CM


def test_the_bot_knows_where_the_drone_really_is_after_exploring():
    m = explore(3, seconds=40.0)
    assert math.hypot(m.pose.x - m.truth.x, m.pose.y - m.truth.y) < 5.0


def test_the_edu_position_counts_from_where_it_took_off(monkeypatch):
    monkeypatch.setattr(edu_mod, "TAKEOFF_SETTLE_S", 0.0)
    b, fw = make_backend()
    fw.pos_m = (0.3, -0.2, 0.0)  # metres: left over from the last flight, if the firmware doesn't zero it
    fw.yaw_deg = 0.0  # as on every recorded flight
    b.takeoff()
    fw.pos_m = (0.8, 0.1, 0.8)  # 50 cm forward and 30 cm left of the takeoff spot
    b._pos_seen = None
    assert b.pose_xy() == pytest.approx((50.0, 30.0), abs=0.5)


def test_a_heading_kept_from_the_last_flight_turns_the_edu_position_with_it(monkeypatch):
    # takeoff zeroes x and y only; the drone's own frame starts with x the way it faces, which pose calls 90 degrees
    monkeypatch.setattr(edu_mod, "TAKEOFF_SETTLE_S", 0.0)
    b, fw = make_backend()
    fw.pos_m = (0.0, 0.0, 0.0)
    fw.yaw_deg = 0.0
    b.pose.heading = 90.0
    b.takeoff()
    fw.pos_m = (0.5, 0.0, 0.8)  # 50 cm straight ahead
    b._pos_seen = None
    ahead = b.pose.copy()
    ahead.apply_move(Direction.FORWARD, 50.0)
    assert b.pose_xy() == pytest.approx((ahead.x, ahead.y), abs=0.5)


def test_reset_position_starts_the_frame_where_the_drone_is_and_faces():
    m = ModelDrone(World(), still(), seed=0)
    m.connect(None)
    m.takeoff()
    m.move(Direction.FORWARD, 40.0)
    m.turn(90.0)
    m.reset_position()
    m.move(Direction.FORWARD, 30.0)
    assert m.pose_xy() == pytest.approx((30.0, 0.0), abs=1.0)


def test_the_bot_goes_by_the_drones_own_heading_after_a_turn():
    m = ModelDrone(World(), still(turn_error_sd=0.2), seed=1)  # vendor turns come out long or short (this one 113)
    m.connect(None)
    m.takeoff()
    nav = BotContext(m, SimExecutor(m), field=FieldConfig(), settings=BotSettings(), log=lambda msg: None,
                     clock=m.clock.now).nav
    nav.face(90.0)
    assert abs(m.truth.heading - 90.0) > 2.0  # it did come out wrong
    assert nav.pose.heading == pytest.approx(m.truth.heading, abs=0.5)


def test_the_edu_heading_counts_from_the_way_it_faced_at_takeoff(monkeypatch):
    monkeypatch.setattr(edu_mod, "TAKEOFF_SETTLE_S", 0.0)
    b, fw = make_backend()
    fw.pos_m = (0.0, 0.0, 0.0)
    fw.yaw_deg = 0.0
    b.takeoff()
    fw.yaw_deg = -30.0  # counter-clockwise -30: turned 30 degrees clockwise
    b._pos_seen = None
    b._yaw_seen = None
    assert b.pose_heading() == pytest.approx(30.0, abs=0.5)


def test_a_drone_without_its_own_position_keeps_dead_reckoning():
    mock = MockBackend("edu", time_scale=0.0)
    mock.connect(None)
    mock.takeoff()
    assert mock.pose_xy() is None
