"""Review findings in the EDU backend, each reproduced on the firmware model (fake_edu_firmware.py) first: a takeoff
that followed an e-stop, relative position moves flown many times over or not counted, a takeoff origin lost to one
dropped reply, a 'no reading' taken for a 10 m hover height, and stick packets sent after the motors were cut."""

import math
import threading
import time

import pytest
from fake_edu_firmware import MF, MM, make_backend
from test_stop_interrupts import estop, finished, wait_until

import codrone_tui.backend.edu as edu_mod
from codrone_tui.backend import Aborted, Direction, FlightExecutor


@pytest.fixture
def ex():
    executor = FlightExecutor()
    yield executor
    executor.shutdown()


@pytest.fixture(autouse=True)
def short_takeoff(monkeypatch):
    monkeypatch.setattr(edu_mod, "TAKEOFF_SETTLE_S", 0.3)


def held_at_started(label):
    """A listener that keeps the executor in its 'started' call for `label`, as the app's call_from_thread does
    while the UI thread is busy (say, handling ctrl+x). Returns (listener, entered, release)."""
    entered, release = threading.Event(), threading.Event()

    def listener(kind, job):
        if kind == "started" and job.label == label:
            entered.set()
            release.wait(2.0)

    return listener, entered, release


# 1. a stop that comes after the job was dequeued, before takeoff() gets going


@pytest.mark.parametrize("press", ["ctrl+x", "esc"])
def test_a_stop_while_the_ui_hears_a_takeoff_started_sends_no_takeoff(press):
    b, fw = make_backend()
    listener, entered, release = held_at_started("takeoff")
    ex = FlightExecutor(listener)
    try:
        b.bind_stop_event(ex.stop_event)
        job = ex.submit("takeoff", b.takeoff)
        assert entered.wait(2.0)
        if press == "ctrl+x":
            estop(ex, b)
        else:
            ex.abort()
        release.set()
        assert wait_until(lambda: finished(job), 3.0)
        assert job.state == "cancelled"
        assert fw.count("TakeOff") == 0, "the takeoff went ahead after the stop"
        assert not b.flying and fw.flight is MF.Ready
    finally:
        release.set()
        ex.shutdown()


def test_takeoff_sends_nothing_once_a_stop_was_requested():
    b, fw = make_backend()
    stop = threading.Event()
    b.bind_stop_event(stop)
    stop.set()
    with pytest.raises(Aborted):
        b.takeoff()
    assert fw.count("TakeOff") == 0 and fw.count("Control") == 0
    assert not b.flying


def test_an_abort_just_before_the_executor_clears_the_stop_event_still_cancels_the_job():
    ran = []
    ex = FlightExecutor()

    class AbortedRightBeforeClear(threading.Event):
        fired = False

        def clear(self):
            if not self.fired:
                self.fired = True
                ex.abort()  # after the job left the queue, so abort() can't drop it
            super().clear()

    try:
        ex.stop_event = AbortedRightBeforeClear()
        job = ex.submit("takeoff", lambda: ran.append("takeoff"))
        assert wait_until(lambda: finished(job), 2.0)
        assert job.state == "cancelled" and ran == []
        after = ex.submit("hover", lambda: ran.append("hover"))  # what was submitted after the abort runs as normal
        assert wait_until(lambda: finished(after), 2.0)
        assert after.state == "done" and ran == ["hover"]
    finally:
        ex.shutdown()


# 2. a stop while the move is starting: the drone already has the position command


def test_a_move_sends_nothing_once_a_stop_was_requested():
    b, fw = make_backend(flying=True)
    stop = threading.Event()
    b.bind_stop_event(stop)
    stop.set()  # e.g. esc after the job was dequeued
    with pytest.raises(Aborted):
        b.move(Direction.FORWARD, 50)
    assert fw.count("ControlPosition") == 0 and b.pose.x == 0.0


def test_a_soft_stop_while_a_move_starts_still_counts_the_move(ex):
    b, fw = make_backend(flying=True)
    b.bind_stop_event(ex.stop_event)
    job = ex.submit("forward 100", lambda: b.move(Direction.FORWARD, 100, speed=0.5))
    assert wait_until(lambda: fw.count("ControlPosition (Flight/Hovering)") == 1, 1.0)
    ex.abort()
    assert wait_until(lambda: finished(job), 0.5)
    assert job.state == "cancelled"
    assert fw.move is MM.Moving  # it flies the move all the same
    assert b.pose.x == pytest.approx(100.0)


def test_an_estop_while_a_move_starts_does_not_count_it(ex):
    b, fw = make_backend(flying=True)
    b.bind_stop_event(ex.stop_event)
    job = ex.submit("forward 100", lambda: b.move(Direction.FORWARD, 100, speed=0.5))
    assert wait_until(lambda: fw.count("ControlPosition (Flight/Hovering)") == 1, 1.0)
    estop(ex, b)
    assert wait_until(lambda: finished(job), 0.5)
    assert job.state == "cancelled" and fw.flight is MF.Ready
    assert b.pose.x == 0.0  # motors cut: it went nowhere


# 3. a relative position command is flown once per copy received


def test_a_short_fast_move_is_sent_once_and_counted_once(ex):
    b, fw = make_backend(flying=True)
    b.bind_stop_event(ex.stop_event)
    start = fw.pos_m
    job = ex.submit("forward 5", lambda: b.move(Direction.FORWARD, 5, 0.5))  # over in 0.1 s, before the first look
    assert wait_until(lambda: finished(job), 3.0)
    assert job.state == "done", job.error
    assert fw.count("ControlPosition") == 1
    assert math.dist(start, fw.pos_m) == pytest.approx(0.05, abs=1e-6)
    assert b.pose.x == pytest.approx(5.0)


def test_a_lost_position_move_is_sent_again_but_only_once(ex):
    b, fw = make_backend(flying=True)
    b.bind_stop_event(ex.stop_event)
    fw.drop_next = {"ControlPosition": 1}
    job = ex.submit("forward 50", lambda: b.move(Direction.FORWARD, 50, 1.0))
    assert wait_until(lambda: finished(job), 4.0)
    assert job.state == "done", job.error
    assert fw.count("ControlPosition dropped") == 1 and fw.count("ControlPosition (") == 1
    assert b.pose.x == pytest.approx(50.0)


def test_a_move_the_drone_never_takes_is_sent_at_most_three_times_and_not_counted(ex, monkeypatch):
    monkeypatch.setattr(edu_mod, "MOVE_START_TIMEOUT_S", 1.0)
    b, fw = make_backend(flying=True)
    b.bind_stop_event(ex.stop_event)
    fw.drop_next = {"ControlPosition": 1000}
    job = ex.submit("forward 50", lambda: b.move(Direction.FORWARD, 50, 1.0))
    assert wait_until(lambda: finished(job), 3.0)
    assert job.state == "failed" and "did not take" in job.error
    assert fw.count("ControlPosition") == 3
    assert b.pose.x == 0.0  # it said where it was, and it hadn't moved


def test_a_short_move_is_not_repeated_when_the_drone_wont_say_where_it_is(ex, monkeypatch):
    monkeypatch.setattr(edu_mod, "MOVE_START_TIMEOUT_S", 0.6)
    b, fw = make_backend(flying=True)
    b.bind_stop_event(ex.stop_event)
    fw.drop = {"Position"}
    job = ex.submit("forward 5", lambda: b.move(Direction.FORWARD, 5, 0.5))
    assert wait_until(lambda: finished(job), 3.0)
    assert fw.count("ControlPosition") == 1
    assert job.state == "failed" and "could not tell" in job.error
    assert b.pose.x == pytest.approx(5.0)  # counted once: it may well have flown it


# 4. the takeoff origin of the drone's own position


def test_a_lost_position_reply_at_takeoff_is_asked_again_after_the_climb():
    b, fw = make_backend()
    fw.pos_m, fw.yaw_deg = (0.3, -0.2, 0.0), 0.0
    fw.drop_next = {"Position": 2}  # the takeoff's question and its retry
    b.takeoff()
    fw.pos_m = (0.8, 0.1, 0.8)  # 50 cm forward and 30 cm left of the takeoff spot
    b._pos_seen = None
    assert b.pose_xy() == pytest.approx((50.0, 30.0), abs=0.5)


def test_the_origin_is_marked_on_first_use_when_takeoff_never_got_a_position():
    b, fw = make_backend()
    fw.pos_m, fw.yaw_deg = (0.0, 0.0, 0.0), 0.0
    fw.drop = {"Position"}
    b.takeoff()
    assert b.pose_xy() is None  # no answer yet: dead reckoning it is
    fw.yaw_deg = -30.0  # the heading needs no position: turned 30 degrees clockwise
    b._yaw_seen = None
    assert b.pose_heading() == pytest.approx(30.0, abs=0.5)
    fw.yaw_deg = 0.0
    b._yaw_seen = None
    b.pose.x = 30.0  # dead reckoning has it 30 cm out when the drone starts answering
    fw.drop = set()
    fw.pos_m = (0.35, 0.0, 0.8)
    b.read_telemetry()  # the poller's next round gets a position
    assert b.pose_xy() == pytest.approx((30.0, 0.0), abs=0.5)
    fw.pos_m = (0.55, 0.1, 0.8)  # then 20 cm further forward and 10 cm left
    b._pos_seen = None
    assert b.pose_xy() == pytest.approx((50.0, 10.0), abs=0.5)


def test_a_serial_error_while_marking_the_origin_does_not_fail_the_takeoff(ex):
    b, fw = make_backend()
    b.bind_stop_event(ex.stop_event)
    fw.pos_m, fw.yaw_deg = (0.0, 0.0, 0.0), 0.0
    fw.fail = {"Position", "Motion"}
    job = ex.submit("takeoff", b.takeoff)
    assert wait_until(lambda: finished(job), 4.0)
    assert job.state == "done", job.error
    assert b.flying and b.pose.z == pytest.approx(80.0)
    fw.fail = set()
    b._pos_seen = None
    assert b.pose_xy() == pytest.approx((0.0, 0.0), abs=0.5)


# 6. 999.9 cm from the bottom sensor is "no reading", not a height


def test_a_no_reading_from_the_bottom_sensor_is_not_taken_as_the_hover_height():
    b, fw = make_backend()
    fw.bottom_mm = 9999  # the sensor reads 0-200 cm, and 999.9 when nothing comes back
    b.takeoff()
    assert b.pose.z == edu_mod.DEFAULT_HOVER_CM


def test_telemetry_drops_a_bottom_no_reading_but_keeps_the_front_one():
    b, fw = make_backend(flying=True)
    fw.bottom_mm = fw.front_mm = 9999
    t = b.read_telemetry()
    assert t.bottom_range_cm is None
    assert t.front_range_cm == 999.9  # the bot reads that as clear ahead
    fw.bottom_mm = 750
    assert b.read_telemetry().bottom_range_cm == 75.0


# 7. stick packets after an emergency stop


def sticks_after(fw, t: float) -> list[str]:
    return [e for when, e in list(fw.events) if when >= t and e.startswith("Control (") and e != "Control (0, 0, 0, 0)"]


def test_no_stick_packet_goes_out_after_an_estop_until_the_next_takeoff():
    b, fw = make_backend(flying=True)
    b.emergency_stop()
    stopped = fw.first("Stop")
    assert stopped is not None
    with pytest.raises(Aborted):
        b.stick(0, 40, 0, 0, 0.1)
    b.stick(0, 0, 0, 0, 0.0)  # centring is always allowed
    assert sticks_after(fw, stopped) == []
    b.takeoff()
    b.stick(0, 40, 0, 0, 0.1)
    assert fw.control == (0, 40, 0, 0)


class HeldCompare:
    """Stands in for an int the backend compares against: the comparison waits for `release`, so a test can hold a
    thread right between its check and its send."""

    def __init__(self, value):
        self.value, self.entered, self.release = value, threading.Event(), threading.Event()

    def __ne__(self, other):
        self.entered.set()
        self.release.wait(2.0)
        return other != self.value

    def __eq__(self, other):
        return not self.__ne__(other)


def test_a_stick_tick_already_under_way_cannot_follow_the_stop():
    b, fw = make_backend(flying=True)
    held = HeldCompare(b.estops)
    b._stick_estops = held  # type: ignore[assignment]  # a pilot tick that has checked, and is about to send
    tick = threading.Thread(target=b.stick, args=(0, 40, 0, 0, 0.0), daemon=True)
    stopper = threading.Thread(target=b.emergency_stop, daemon=True)
    try:
        tick.start()
        assert held.entered.wait(2.0)
        stopper.start()  # ctrl+x on the UI thread meanwhile
        wait_until(lambda: fw.first("Stop") is not None, 0.3)
    finally:
        held.release.set()
        tick.join(2.0)
        stopper.join(2.0)
    stopped = fw.first("Stop")
    assert stopped is not None and fw.count("Control (0, 40") >= 1
    assert sticks_after(fw, stopped) == [], "a stick went out after the Stop"


def test_sticks_still_work_after_a_soft_stop_with_no_job_running(ex):
    b, fw = make_backend(flying=True)
    b.bind_stop_event(ex.stop_event)
    ex.abort()  # esc with nothing running: the stop event stays set until the next job starts
    b.stick(0, 40, 0, 0, 0.05)
    assert fw.control == (0, 40, 0, 0)


# round 2. A: no copy of a move goes out after a stop request, the first or a later one


def test_a_stop_while_a_lost_move_is_looked_for_sends_no_second_copy(ex):
    b, fw = make_backend(flying=True)
    b.bind_stop_event(ex.stop_event)
    fw.drop_next = {"ControlPosition": 1}  # the first copy is lost: two looks find it hovering, then it goes again
    pressed, jobs = [], []

    def esc_during_the_second_look(kind):  # Position questions: where it starts from, look 1, look 2
        if kind == "Position" and fw.answered["Position"] == 3 and not pressed:
            pressed.append(time.monotonic())
            ex.abort()  # what esc / ctrl+l do: abort, then the urgent land
            jobs.append(ex.submit("land -e", b.land))

    fw.on_reply = esc_during_the_second_look
    job = ex.submit("forward 100", lambda: b.move(Direction.FORWARD, 100, 0.5))
    assert wait_until(lambda: finished(job), 2.0)
    assert job.state == "cancelled" and pressed
    assert fw.count("ControlPosition", after=pressed[0]) == 0, "a fresh 1 m leg went out after the stop"
    assert b.pose.x == 0.0  # neither copy got there
    assert wait_until(lambda: finished(jobs[0]), 5.0) and jobs[0].state == "done"
    assert fw.count("Landing (Flight)", after=pressed[0]) >= 1


# round 2. B: a lost reply to where the move starts from


def test_a_lost_reply_to_where_a_move_starts_from_is_asked_again(ex):
    b, fw = make_backend(flying=True)
    b.bind_stop_event(ex.stop_event)
    start = fw.pos_m
    fw.drop_next = {"Position": 2}  # the question before the move, and its retry
    job = ex.submit("forward 5", lambda: b.move(Direction.FORWARD, 5, 0.5))  # over before the first look
    assert wait_until(lambda: finished(job), 3.0)
    assert job.state == "done", job.error
    assert job.elapsed < 2.0
    assert fw.count("ControlPosition") == 1
    assert math.dist(start, fw.pos_m) == pytest.approx(0.05, abs=1e-6)
    assert b.pose.x == pytest.approx(5.0)


def test_a_move_starts_from_a_fresh_position_the_poller_got_when_its_own_question_is_lost(ex, monkeypatch):
    monkeypatch.setattr(edu_mod, "MOVE_BEFORE_TRIES", 1, raising=False)
    b, fw = make_backend(flying=True)
    b.bind_stop_event(ex.stop_event)
    b.read_telemetry()  # the poller has just heard where it is
    fw.drop_next = {"Position": 2}
    job = ex.submit("forward 5", lambda: b.move(Direction.FORWARD, 5, 0.5))
    assert wait_until(lambda: finished(job), 3.0)
    assert job.state == "done", job.error
    assert fw.count("ControlPosition") == 1 and b.pose.x == pytest.approx(5.0)


# round 2. C: an e-stop from the backend alone (watchdog, flight script) also ends what the executor is doing


def test_a_backend_estop_while_the_ui_hears_a_takeoff_started_sends_no_takeoff():
    b, fw = make_backend()
    listener, entered, release = held_at_started("takeoff")
    ex = FlightExecutor(listener)
    try:
        b.bind_stop_event(ex.stop_event)
        job = ex.submit("takeoff", b.takeoff)
        assert entered.wait(2.0)
        b.emergency_stop()  # no abort(): a watchdog
        release.set()
        assert wait_until(lambda: finished(job), 3.0)
        assert job.state == "cancelled" and fw.count("TakeOff") == 0
        assert not b.flying and fw.flight is MF.Ready
        again = ex.submit("takeoff", b.takeoff)  # one asked for after the e-stop flies
        assert wait_until(lambda: finished(again), 4.0)
        assert again.state == "done", again.error
        assert b.flying
    finally:
        release.set()
        ex.shutdown()


def test_a_backend_estop_just_before_the_executor_clears_the_stop_event_still_cancels_the_takeoff():
    b, fw = make_backend()
    ex = FlightExecutor()

    class EstopRightBeforeClear(type(ex.stop_event)):
        fired = False

        def clear(self):
            if not self.fired:
                self.fired = True
                b.emergency_stop()  # after the job left the queue
            super().clear()

    try:
        ex.stop_event = EstopRightBeforeClear()
        b.bind_stop_event(ex.stop_event)
        job = ex.submit("takeoff", b.takeoff)
        assert wait_until(lambda: finished(job), 3.0)
        assert job.state == "cancelled"
        assert fw.count("TakeOff") == 0 and not b.flying
    finally:
        ex.shutdown()


def test_an_estop_cannot_slip_between_a_takeoffs_count_and_its_stop_event_check():
    b, fw = make_backend()
    entered, gate = threading.Event(), threading.Event()

    class SlowToSet(threading.Event):  # an e-stop held up after counting, before the stop event is set
        def set(self):
            entered.set()
            gate.wait(2.0)
            super().set()

    b.bind_stop_event(SlowToSet())
    outcome = []

    def take_off():
        try:
            b.takeoff()
            outcome.append("flew")
        except Aborted:
            outcome.append("aborted")

    stopper = threading.Thread(target=b.emergency_stop, daemon=True)
    flight = threading.Thread(target=take_off, daemon=True)
    try:
        stopper.start()
        assert entered.wait(2.0)
        flight.start()  # the takeoff job starts meanwhile
        time.sleep(0.15)
    finally:
        gate.set()
        stopper.join(2.0)
        flight.join(6.0)
    stopped = fw.first("Stop")
    assert stopped is not None
    assert fw.count("TakeOff", after=stopped) == 0, "a takeoff undid the e-stop"
    assert outcome == ["aborted"] and not b.flying


def test_an_estop_with_no_executor_bound_does_not_block_the_next_takeoff():
    b, fw = make_backend(flying=True)
    b.emergency_stop()
    stopped = fw.first("Stop")
    b.takeoff()
    assert b.flying and fw.count("TakeOff (Ready)", after=stopped) >= 1


# round 2. D: asking again for the takeoff origin is rate limited


def test_a_missing_origin_is_asked_for_at_most_once_a_second(monkeypatch):
    b, fw = make_backend()
    fw.pos_m, fw.yaw_deg = (0.0, 0.0, 0.0), 0.0
    fw.drop = {"Position"}
    b.takeoff()
    asked = fw.count("Request Position")
    t0 = time.monotonic()
    for _ in range(10):  # a bot loop: Navigator.locate() asks for both, every tick
        assert b.pose_xy() is None
        assert b.pose_heading() is not None
    assert fw.count("Request Position") - asked <= 1 + edu_mod.REQUEST_RETRIES  # one question (and its retry)
    assert time.monotonic() - t0 < 0.4
    fw.drop = set()
    b.read_telemetry()  # the poller hears where it is: that is used at once, with no question of its own
    asked = fw.answered.get("Position", 0)
    assert b.pose_xy() == pytest.approx((0.0, 0.0), abs=0.5)
    assert fw.answered.get("Position", 0) == asked


def test_a_missing_origin_is_asked_for_again_after_a_while(monkeypatch):
    monkeypatch.setattr(edu_mod, "LATE_ORIGIN_ASK_S", 0.2, raising=False)
    b, fw = make_backend()
    fw.pos_m, fw.yaw_deg = (0.0, 0.0, 0.0), 0.0
    fw.drop = {"Position"}
    b.takeoff()
    assert b.pose_xy() is None
    fw.drop = set()
    time.sleep(0.25)
    assert b.pose_xy() == pytest.approx((0.0, 0.0), abs=0.5)


# round 2. F: a third copy when the drone plainly didn't take the move, never one without its position


def test_a_move_lost_twice_goes_a_third_time_and_is_counted_once(ex):
    b, fw = make_backend(flying=True)
    b.bind_stop_event(ex.stop_event)
    start = fw.pos_m
    fw.drop_next = {"ControlPosition": 2}
    job = ex.submit("forward 50", lambda: b.move(Direction.FORWARD, 50, 1.0))
    assert wait_until(lambda: finished(job), 4.0)
    assert job.state == "done", job.error
    assert fw.count("ControlPosition dropped") == 2 and fw.count("ControlPosition (") == 1
    fw._advance()  # (the model moves on with each packet; none came since)
    assert math.dist(start, fw.pos_m) == pytest.approx(0.5, abs=1e-6)
    assert b.pose.x == pytest.approx(50.0)


def test_a_lost_move_is_not_sent_again_when_the_drone_wont_say_where_it_is(ex, monkeypatch):
    monkeypatch.setattr(edu_mod, "MOVE_START_TIMEOUT_S", 1.0)
    b, fw = make_backend(flying=True)
    b.bind_stop_event(ex.stop_event)
    fw.drop = {"Position"}
    fw.drop_next = {"ControlPosition": 1}
    job = ex.submit("forward 100", lambda: b.move(Direction.FORWARD, 100, 0.5))
    assert wait_until(lambda: finished(job), 4.0)
    assert fw.count("ControlPosition") == 1
    assert job.state == "failed" and "did not take" in job.error
    assert b.pose.x == 0.0  # it said it hovered all through the time the move would take
