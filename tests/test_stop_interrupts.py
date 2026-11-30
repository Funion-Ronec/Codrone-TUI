"""Emergency stop, urgent land and soft stop must take effect while a backend call is still running.

The EDU tests drive the REAL codrone_edu Drone, with only its serial write replaced by a firmware model
(fake_edu_firmware.py). The simulator tests use the UDP FakeSimServer from test_real_backends.py.
"""

import time

import pytest
from fake_edu_firmware import MF, MM, make_backend
from test_real_backends import FakeSimServer

import codrone_tui.backend.edu as edu_mod
from codrone_tui.backend import Direction, FlightExecutor
from codrone_tui.backend.sim import SimBackend


def wait_until(pred, timeout: float) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.01)
    return pred()


def finished(job) -> bool:
    return job.state in ("done", "failed", "cancelled")


def estop(ex: FlightExecutor, backend) -> None:
    """What ctrl+x does (commands.h_estop)."""
    ex.abort()
    backend.emergency_stop()


@pytest.fixture
def ex():
    executor = FlightExecutor()
    yield executor
    executor.shutdown()


@pytest.fixture
def sim_server():
    server = FakeSimServer()
    yield server
    server.close()


@pytest.fixture(autouse=True)
def short_takeoff(monkeypatch):
    # the vendor waits 4 s after takeoff for the drone to settle; the tests don't need to
    monkeypatch.setattr(edu_mod, "TAKEOFF_SETTLE_S", 0.5)


def test_edu_estop_during_spin_up_is_not_undone_by_takeoff(ex):
    b, fw = make_backend()
    job = ex.submit("takeoff", b.takeoff)
    assert wait_until(lambda: fw.flight is MF.Start, 1.0)
    estop(ex, b)
    stopped_at = fw.first("Stop")
    assert stopped_at is not None
    assert wait_until(lambda: finished(job), 2.0), "takeoff kept running after the e-stop"
    assert fw.count("TakeOff", after=stopped_at) == 0, "TakeOff was sent again after the motor cut"
    assert fw.flight is MF.Ready
    assert not b.flying
    assert job.state == "cancelled"


def test_edu_estop_while_climbing_leaves_the_backend_not_flying(ex):
    b, fw = make_backend()
    job = ex.submit("takeoff", b.takeoff)
    assert wait_until(lambda: fw.flight is MF.TakeOff, 2.0)
    estop(ex, b)
    assert wait_until(lambda: finished(job), 2.0)
    assert job.state == "cancelled"
    assert fw.flight is MF.Ready and not b.flying


def test_edu_takeoff_without_a_stop_still_flies_and_reads_the_height(ex):
    b, fw = make_backend()
    job = ex.submit("takeoff", b.takeoff)
    assert wait_until(lambda: finished(job), 6.0)
    assert job.state == "done", job.error
    assert b.flying and fw.flight in (MF.TakeOff, MF.Flight)
    assert b.pose.z == pytest.approx(80.0)  # the fake's bottom range once airborne


def test_sim_estop_during_takeoff_leaves_the_backend_not_flying(ex, sim_server):
    b = SimBackend(cm_per_s=100000)
    b.connect(f"127.0.0.1:{sim_server.port}")
    b.bind_stop_event(ex.stop_event)
    job = ex.submit("takeoff", b.takeoff)
    time.sleep(0.2)  # the simulator library sleeps 1 s after sending takeoff
    estop(ex, b)
    assert wait_until(lambda: finished(job), 2.0)
    assert not b.flying
    assert job.state == "cancelled"
    b.disconnect()


def drone_down_but_flagged_flying():
    # after an auto-land or a crash the firmware is back on the floor while the backend still says flying
    b, fw = make_backend(flying=True)
    fw.flight, fw.move = MF.Ready, MM.Ready
    return b, fw


def test_edu_move_gives_up_when_the_drone_never_starts_moving(ex, monkeypatch):
    monkeypatch.setattr(edu_mod, "MOVE_START_TIMEOUT_S", 0.5)
    b, fw = drone_down_but_flagged_flying()
    job = ex.submit("forward 50", lambda: b.move(Direction.FORWARD, 50))
    assert wait_until(lambda: finished(job), 3.0), "the move is still re-sending position commands"
    assert job.state == "failed" and "did not start" in job.error
    sent = fw.count("ControlPosition")
    time.sleep(0.3)
    assert fw.count("ControlPosition") == sent


def test_edu_estop_ends_a_move_that_is_waiting_to_start(ex):
    b, fw = drone_down_but_flagged_flying()
    b.bind_stop_event(ex.stop_event)
    job = ex.submit("forward 50", lambda: b.move(Direction.FORWARD, 50))
    time.sleep(0.3)
    estop(ex, b)
    assert wait_until(lambda: finished(job), 1.0), "the e-stop did not end the move"
    assert job.state == "cancelled" and not ex.busy


def test_edu_move_still_flies_and_updates_the_pose(ex):
    b, fw = make_backend(flying=True)
    b.bind_stop_event(ex.stop_event)
    job = ex.submit("forward 50", lambda: b.move(Direction.FORWARD, 50, speed=1.0))
    assert wait_until(lambda: finished(job), 4.0)
    assert job.state == "done", job.error
    assert fw.count("ControlPosition") >= 1
    assert b.pose.x == pytest.approx(50.0)


def urgent_land(ex: FlightExecutor, backend) -> float:
    """What ctrl+l does (commands.h_land with -e). Returns when it was pressed."""
    pressed = time.monotonic()
    ex.abort()
    ex.submit("land -e", backend.land)
    return pressed


def test_edu_urgent_land_does_not_wait_for_a_long_hover(ex):
    b, fw = make_backend(flying=True)
    b.bind_stop_event(ex.stop_event)
    hover = ex.submit("hover 30s", lambda: b.hover(30))
    time.sleep(0.2)
    pressed = urgent_land(ex, b)
    assert wait_until(lambda: fw.first("Landing", after=pressed) is not None, 1.0), "Landing waited for the hover"
    assert hover.state == "cancelled"


def test_edu_soft_stop_ends_the_wait_after_a_long_move(ex):
    b, fw = make_backend(flying=True)
    b.bind_stop_event(ex.stop_event)
    job = ex.submit("forward 200", lambda: b.move(Direction.FORWARD, 200, speed=0.5))  # about 5 s
    # the move is counted once it has started, so this stop lands in the pacing wait, not the start wait
    assert wait_until(lambda: b.pose.x == 200, 1.5), "the move never got past its start"
    assert fw.move is MM.Moving
    ex.abort()
    assert wait_until(lambda: finished(job), 0.5), "the stop waited for the move's pacing sleep"
    assert job.state == "cancelled"
    assert b.pose.x == 200


@pytest.fixture
def sim(ex, sim_server):
    b = SimBackend(cm_per_s=80.0)
    b.connect(f"127.0.0.1:{sim_server.port}")
    b.bind_stop_event(ex.stop_event)
    b.flying = True
    yield b
    b.disconnect()


def test_sim_urgent_land_does_not_wait_for_move_pacing(ex, sim, sim_server):
    job = ex.submit("forward 1000", lambda: sim.move(Direction.FORWARD, 1000, 0.1))  # paced for 125 s
    time.sleep(0.2)
    urgent_land(ex, sim)
    assert wait_until(lambda: "land" in sim_server.received, 1.0), "land waited for the move's pacing"
    assert job.state == "cancelled"


@pytest.mark.parametrize("label", ["hover 30", "turn 90", "up 100"])
def test_sim_hover_turn_and_climb_stop_on_request(ex, sim, label):
    fn = {"hover 30": lambda: sim.hover(30), "turn 90": lambda: sim.turn(90),
          "up 100": lambda: sim.move(Direction.UP, 100)}[label]
    job = ex.submit(label, fn)
    time.sleep(0.2)
    ex.abort()
    assert wait_until(lambda: finished(job), 0.5), f"{label} ignored the stop"
    assert job.state == "cancelled"


def test_ctrl_l_in_the_app_lands_without_waiting_for_hover(tmp_path, monkeypatch):
    import asyncio

    from textual.widgets import Input

    from codrone_tui import commands
    from codrone_tui.edu_app import EduApp

    monkeypatch.setattr(commands, "LOG_DIR", tmp_path / "logs")
    b, fw = make_backend(flying=True)

    async def go():
        app = EduApp(b, demo=False, command_log=False)
        app.adc_store = tmp_path / "adc.json"
        async with app.run_test() as pilot:
            await pilot.press("i")
            assert isinstance(app.focused, Input)
            app.console_panel.input.value = "hover 30"
            await pilot.press("enter")
            await pilot.pause(0.3)
            pressed = time.monotonic()
            await pilot.press("ctrl+l")
            for _ in range(40):
                if fw.first("Landing", after=pressed) is not None:
                    break
                await pilot.pause(0.05)
            assert fw.first("Landing", after=pressed) is not None, "ctrl+l waited for `hover 30`"
            app.executor.abort()

    asyncio.run(go())
