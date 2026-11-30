"""How explore flies: the battery floor, height changes, and (motion = "flow") one smooth continuous motion instead of
fly straight -> stop -> turn on the spot -> fly straight."""

import pytest
from test_bot_learning import still

from codrone_tui.adc.field import FieldConfig
from codrone_tui.bot import BotContext, BotSettings, World, behaviours, box
from codrone_tui.bot.dynamics import ModelDrone, SimExecutor


def drone(world=None, **physics):
    m = ModelDrone(world or World(), still(**physics), seed=1)
    m.connect(None)
    m.takeoff()
    return m


def context(m, **settings):
    s = BotSettings(**{"geofence_cm": 100.0, **settings})
    return BotContext(m, SimExecutor(m), field=FieldConfig(), settings=s, log=lambda msg: None, clock=m.clock.now)


def test_the_model_drone_battery_runs_down_while_it_flies():
    m = drone(battery_start=80.0, battery_drain_pct_s=0.5)
    m.hover(10.0)
    assert m.read_telemetry().battery == pytest.approx(75, abs=1)


def test_explore_ends_when_the_battery_reaches_the_floor():
    m = drone(battery_start=40.0, battery_drain_pct_s=0.5)  # 35% after about 10 s
    t0 = m.clock.t
    out = behaviours.explore(context(m, min_battery=35), 60.0, seed=2)
    assert m.clock.t - t0 < 20.0
    assert out["ended"] == "battery"
    assert m.flying  # landing is up to whatever runs explore


# the model drone flies every stick, not only forward ----------------------------------------------------------------

def after(m, seconds):
    m.clock.advance(seconds)
    return m.read_telemetry()


def test_a_yaw_stick_turns_the_model_drone_at_its_yaw_rate():
    m = drone(yaw_deg_s=100.0)
    m.stick(0, 0, 50, 0, 2.0)  # half stick: 50 degrees a second, clockwise
    t = after(m, 2.0)
    assert -t.angles_deg[2] == pytest.approx(100.0, abs=10.0)  # the EDU's yaw is counter-clockwise
    assert m.speed_now < 1.0  # turning on the spot


def test_forward_and_yaw_together_fly_a_curve():
    m = drone(stick_cm_s=130.0, yaw_deg_s=90.0)
    m.stick(0, 20, 50, 0, 4.0)  # 26 cm/s while turning 45 degrees a second: half a circle of radius 33 cm in 4 s
    t = after(m, 4.0)
    x, y, _ = t.pos_cm
    assert abs(x) < 20.0 and y == pytest.approx(-66.0, abs=15.0)  # clockwise from heading 0 (+x) goes toward -y


def test_throttle_climbs_and_descends():
    m = drone(climb_cm_s=100.0)
    z0 = m.read_telemetry().pos_cm[2]
    m.stick(0, 0, 0, 30, 1.0)
    assert after(m, 1.0).pos_cm[2] == pytest.approx(z0 + 30.0, abs=8.0)
    m.stick(0, 0, 0, -30, 1.0)
    assert after(m, 1.0).pos_cm[2] == pytest.approx(z0, abs=8.0)


def test_the_bottom_sensor_sees_a_table_and_coming_down_on_it_is_a_crash():
    m = drone(World([box("table", 0.0, 0.0, 80.0, 80.0, 0.0, 60.0)]))  # takes off at 78 cm, over the table
    assert m.read_telemetry().bottom_range_cm == pytest.approx(18.0, abs=2.0)
    m.stick(0, 0, 0, -40, 2.0)
    after(m, 2.0)
    assert m.crashed == "table"


# heights -------------------------------------------------------------------------------------------------------------

def heights_flown(m, ctx, seconds=40.0, seed=3, **kw):
    seen = []
    m.on_sample = lambda t, at: seen.append(m.truth.z)
    m.sample_every_s = 0.2
    out = behaviours.explore(ctx, seconds, seed=seed, **kw)
    return out, seen


def test_explore_changes_height_without_being_asked():
    m = drone()
    out, seen = heights_flown(m, context(m))
    assert out["height_changes"] >= 3
    assert max(seen) - min(seen) >= 30.0
    assert min(seen) >= behaviours.EXPLORE_LOW_CM - 5 and max(seen) <= BotSettings().explore_top_cm + 5


def test_explore_top_cm_0_keeps_the_takeoff_height():
    m = drone()
    out, seen = heights_flown(m, context(m, explore_top_cm=0.0))
    assert out["height_changes"] == 0 and max(seen) - min(seen) < 3.0


# smooth flight (motion = "flow") -------------------------------------------------------------------------------------

def big_room(half=400.0):
    t = 10.0
    return World([box("north wall", 0, half, 2 * half, t), box("south wall", 0, -half, 2 * half, t),
                  box("east wall", half, 0, t, 2 * half), box("west wall", -half, 0, t, 2 * half)])


def flow_flight(world, seconds=30.0, seed=3, drift=0.0, **settings):
    m = ModelDrone(world, still(drift_cm_s=drift, coast_s=0.55), seed=seed, belief_stick_cm_s=130.0,
                   belief_coast_s=0.6)
    m.connect(None)
    m.takeoff()
    seen = []
    m.on_sample = lambda t, at: seen.append((m.speed_now, m.truth.z, m.truth.heading))
    ctx = context(m, motion="flow", margin_cm=40.0, creep_cm_s=35.0, **settings)
    out = behaviours.explore(ctx, seconds, seed=seed)
    return m, out, seen


def test_flow_never_stops_to_turn_on_the_spot_in_open_space():
    m, out, seen = flow_flight(big_room())
    assert not [e for e in m.log if e[0] in ("turn", "move")]  # everything on the sticks
    moving = sum(1 for v, _, _ in seen if v > 5.0)
    assert moving >= 0.85 * len(seen)
    turned = sum(abs(((b[2] - a[2] + 180.0) % 360.0) - 180.0) for a, b in zip(seen, seen[1:]))
    assert turned >= 360.0  # it curves around, it doesn't fly a straight line


def test_flow_changes_height_while_it_flies():
    m, out, seen = flow_flight(big_room())
    zs = [z for _, z, _ in seen]
    assert max(zs) - min(zs) >= 30.0
    climbing_while_moving = sum(1 for (v, z1, _), (_, z2, _) in zip(seen, seen[1:]) if v > 10.0 and abs(z2 - z1) > 1.0)
    assert climbing_while_moving >= 10


@pytest.mark.parametrize("seed", range(8))
def test_flow_stays_inside_the_geofence_at_the_real_drift(seed):
    m, _, _ = flow_flight(big_room(), seconds=60.0, seed=seed, drift=4.6)
    assert m.max_from_takeoff_cm <= 100.0 + 15.0


@pytest.mark.parametrize("seed", range(6))
def test_flow_slows_down_and_steers_away_from_walls_without_touching_them(seed):
    m, _, _ = flow_flight(big_room(110.0), seconds=40.0, seed=seed, geofence_cm=300.0)
    assert m.crashed is None
    assert m.min_clearance_cm > 5.0  # not even a near miss


def test_flow_ends_with_the_sticks_centred_and_the_drone_stopped():
    m, out, _ = flow_flight(big_room(), seconds=10.0)
    assert m.log[-1][0] == "stick" and m.log[-1][1:] == (0, 0, 0, 0) or m.last_stick == (0, 0, 0, 0)
    assert m.speed_now < 2.0
    assert out["ended"] == "time"


@pytest.mark.parametrize("true_deg_s", [25.0, 60.0, 120.0, 300.0])
def test_flow_measures_how_fast_the_yaw_stick_really_turns_it(true_deg_s):
    m = ModelDrone(big_room(), still(yaw_deg_s=true_deg_s), seed=3)
    m.connect(None)
    m.takeoff()
    out = behaviours.explore(context(m, motion="flow", margin_cm=40.0, creep_cm_s=35.0), 30.0, seed=3)
    assert out["turn_deg_s"] == pytest.approx(true_deg_s, rel=0.3)  # it starts out guessing 120


def test_flow_finds_out_when_the_yaw_and_throttle_sticks_work_the_other_way_round():
    # nothing has checked which way a yaw or throttle stick moves the real EDU (the creep only uses pitch)
    m = ModelDrone(big_room(), still(yaw_deg_s=-120.0, climb_cm_s=-100.0), seed=3)
    m.connect(None)
    m.takeoff()
    seen = []
    m.on_sample = lambda t, at: seen.append(m.truth.z)
    out = behaviours.explore(context(m, motion="flow", margin_cm=40.0, creep_cm_s=35.0), 30.0, seed=3)
    assert out["turn_sign"] == -1 and out["climb_sign"] == -1
    assert m.crashed is None and m.max_from_takeoff_cm <= 115.0
    assert behaviours.EXPLORE_LOW_CM - 10 <= min(seen) and max(seen) <= BotSettings().explore_top_cm + 10
