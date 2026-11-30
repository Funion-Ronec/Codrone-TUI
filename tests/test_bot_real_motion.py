"""Creep flight on a drone that behaves like the real CoDrone EDU did on its first explore: it flew about 30% further
than stick-time dead reckoning said, and kept going about 1 s worth of speed after the sticks centred. The bot has
to stay inside its geofence and its obstacle margin by where the drone really is, using the drone's own position
sensor (whose frame need not line up with the bot's)."""

import math
import time

import pytest
from fake_edu_firmware import make_backend

import codrone_tui.backend.edu as edu_mod
from codrone_tui.backend.base import Direction, Pose
from codrone_tui.bot import BotSettings, World, WorldMock, box
from codrone_tui.bot.navigator import Blocked, NavError, Navigator

# the drone's own position frame: rotated and offset from the bot's (where it powered on, which way it faced)
FRAME_DEG, FRAME_X, FRAME_Y = 37.0, 500.0, -300.0


class Overshooting(WorldMock):
    """`pose` is the backend's dead reckoning (what the bot believes); `truth` is where the drone is. The world
    (range sensor, collisions) sees the truth."""

    def __init__(self, world, scale=1.3, coast_s=1.0):
        super().__init__("edu", world, time_scale=0.0, far_reading=999.9)  # the EDU's "nothing in range"
        self.scale, self.coast_s = scale, coast_s
        self.reads = 0
        self.lost_reads: set[int] = set()  # these range replies never come
        self.truth = Pose()
        self.speed_now = 0.0  # cm/s along the heading, real
        self.max_from_takeoff = 0.0

    def _on_truth(self, fn, *a):
        self.pose, self.truth = self.truth, self.pose
        try:
            return fn(*a)
        finally:
            self.pose, self.truth = self.truth, self.pose

    def takeoff(self):
        super().takeoff()
        self.truth = self.pose.copy()

    def turn(self, degrees):
        super().turn(degrees)
        self.truth.heading = self.pose.heading

    def stick(self, roll, pitch, yaw, throttle, hold_s):
        assert roll == yaw == throttle == 0  # creep only flies forward
        # what the bot believes: nominal speed, nothing after the sticks centre
        self.pose.apply_move(Direction.FORWARD, pitch * self.stick_cm_s / 100.0 * hold_s)
        if pitch:
            self._on_truth(WorldMock.stick, self, 0, pitch, 0, 0, hold_s * self.scale)
            self.speed_now = pitch * self.stick_cm_s / 100.0 * self.scale
        else:
            if self.speed_now:  # it coasts on
                coast = self.speed_now * self.coast_s
                self._on_truth(WorldMock.stick, self, 0, 100, 0, 0, coast / self.stick_cm_s)
            self._on_truth(WorldMock.stick, self, 0, 0, 0, 0, 0.0)
            self.speed_now = 0.0
        self.max_from_takeoff = max(self.max_from_takeoff, math.hypot(self.truth.x, self.truth.y))

    def read_telemetry(self):
        self.reads += 1
        t = self._on_truth(WorldMock.read_telemetry, self)
        if self.reads in self.lost_reads:
            t.front_range_cm = None
        return t

    def measured_xy(self):
        h = math.radians(FRAME_DEG)
        x, y = self.truth.x, self.truth.y
        return (FRAME_X + x * math.cos(h) - y * math.sin(h), FRAME_Y + x * math.sin(h) + y * math.cos(h))


class _Exe:
    def check(self):
        pass

    def sleep(self, seconds):
        pass


def flying(world, s, **kw):
    m = Overshooting(world, **kw)
    m.connect(None)
    m.takeoff()
    return m, Navigator(m, _Exe(), settings=s)


def fence_stop(nav, cm):
    with pytest.raises(NavError) as exc:
        nav.forward(cm)
    assert not isinstance(exc.value, Blocked) and "geofence" in str(exc.value)


def test_creep_keeps_the_real_drone_inside_the_geofence():
    s = BotSettings(settle_s=0.0, geofence_cm=100.0)
    m, nav = flying(World(), s)
    fence_stop(nav, 300)
    assert m.max_from_takeoff >= 80.0  # it did fly most of the way
    assert m.max_from_takeoff <= 100.0 + 2.0  # coast included
    assert math.hypot(m.pose.x, m.pose.y) == pytest.approx(math.hypot(m.truth.x, m.truth.y), abs=2.0)


def test_creep_keeps_the_margin_to_a_wall_after_the_coast():
    s = BotSettings(settle_s=0.0)
    m, nav = flying(World([box("wall", 205, 0, 10, 400)]), s)  # face at x=200
    with pytest.raises(Blocked):
        nav.forward(300)
    assert m.crashed is None
    assert 200 - s.margin_cm - 8.0 <= m.truth.x <= 200 - s.margin_cm + 2.0
    assert m.pose.x == pytest.approx(m.truth.x, abs=2.0)  # the bot knows where it ended up


def test_creep_turns_and_flies_again_with_a_true_pose():
    # two legs at right angles: the bot's position stays right through a turn, in its own frame
    s = BotSettings(settle_s=0.0)
    m, nav = flying(World(), s)
    nav.forward(80)
    nav.face(90.0)
    nav.forward(60)
    assert (m.pose.x, m.pose.y) == pytest.approx((m.truth.x, m.truth.y), abs=3.0)


def test_without_a_position_sensor_the_coast_is_still_allowed_for():
    s = BotSettings(settle_s=0.0, geofence_cm=100.0)
    m, nav = flying(World(), s, scale=1.0)
    m.measured_xy = lambda: None
    fence_stop(nav, 300)
    assert 80.0 <= m.max_from_takeoff <= 100.0 + 2.0
    assert m.pose.x == pytest.approx(m.truth.x, abs=2.0)


def test_edu_reports_its_own_position_for_the_bot(monkeypatch):
    b, fw = make_backend()
    fw.pos_m = (1.25, -0.5, 0.8)
    b.read_telemetry()  # the poller, or the bot's own range reading, just asked
    assert b.measured_xy() == pytest.approx((125.0, -50.0))
    monkeypatch.setattr(edu_mod, "MEASURED_MAX_AGE_S", 0.0, raising=False)  # that one is too old now: ask again
    fw.pos_m = (1.5, -0.5, 0.8)
    assert b.measured_xy() == pytest.approx((150.0, -50.0))
    fw.drop = {"Position"}
    assert b.measured_xy() is None  # no reply is no position, not the last one


def test_edu_speed_and_coast_match_the_first_real_flight():
    # explore at creep 25 cm/s flew about 31-34 cm/s at pitch 25 and coasted 25-30 cm after the sticks centred
    b, _ = make_backend()
    assert 124 <= b.stick_cm_s <= 136
    assert 0.8 <= b.coast_s <= 1.2


def test_a_lost_range_reply_mid_leg_does_not_stop_it():
    s = BotSettings(settle_s=0.0)
    m, nav = flying(World(), s)
    m.lost_reads = {4, 9}
    assert nav.forward(80) == pytest.approx(80, abs=3.0)


# the link: a packet within a few ms of the previous one is lost ----------------------------------------------

def test_edu_centring_the_sticks_right_after_a_forward_stick_reaches_the_drone():
    # what ended every creep on the second real explore: forward stick, then centre a fraction of a ms later
    b, fw = make_backend()
    b.flying = True
    b.stick(0, 19, 0, 0, 0.05)
    b.stick(0, 0, 0, 0, 0.0)
    assert fw.control == (0, 0, 0, 0)


def test_edu_centring_survives_a_lost_packet():
    b, fw = make_backend()
    b.flying = True
    b.stick(0, 19, 0, 0, 0.05)
    time.sleep(0.02)
    fw.drop_packets = 2  # about 1 packet in 8 is lost on the real link; two in a row happens
    b.stick(0, 0, 0, 0, 0.0)
    assert fw.control == (0, 0, 0, 0)


def test_edu_hover_centres_the_sticks_even_right_after_a_stick():
    b, fw = make_backend()
    b.flying = True
    b.stick(0, 19, 0, 0, 0.05)
    fw.drop_packets = 1
    b.hover(0.05)
    assert fw.control == (0, 0, 0, 0)


def test_edu_emergency_stop_gets_through_right_after_a_request():
    b, fw = make_backend()
    b.read_telemetry()
    fw.drop_packets = 1
    b.emergency_stop()
    assert fw.count("Stop") >= 1
