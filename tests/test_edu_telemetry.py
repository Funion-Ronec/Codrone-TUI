"""EDU telemetry against the link behaviour measured on a real CoDrone EDU (fw 25.2.1): a data request sent within a
few ms of the previous one gets no reply, and single requests are answered in about 7 ms (sometimes not at all).
The vendor Drone is real; only its serial write is faked (fake_edu_firmware.py)."""

import time

import pytest
from fake_edu_firmware import make_backend

import codrone_tui.backend.edu as edu_mod


@pytest.fixture
def edu():
    b, fw = make_backend()
    return b, fw


def test_telemetry_reads_live_values_on_a_link_that_drops_back_to_back_requests(edu):
    b, fw = edu
    t = b.read_telemetry()
    assert t.front_range_cm == 150.0 and t.bottom_range_cm == 2.0
    assert t.battery == 80 and t.flight_state == "Ready" and t.movement_state == "Ready"
    assert t.pos_cm == (50.0, -25.0, 100.0)
    assert t.angles_deg == (4.0, -5.0, 90.0)
    assert t.temperature_c == 38.8 and t.pressure_pa == 101640.0
    assert t.flow_cm_s == (10.0, -20.0)


def test_a_dropped_reply_is_no_reading_not_a_zero_or_an_old_value(edu):
    b, fw = edu
    first = b.read_telemetry()
    assert first.front_range_cm == 150.0
    fw.drop = {"Range"}
    fw.front_mm = 250  # something moved in front; the drone just isn't answering range requests
    t = b.read_telemetry()
    assert t.front_range_cm is None and t.bottom_range_cm is None and t.wall_detected is None
    assert t.battery == 80  # the replies that did come are still used


def test_no_reply_at_all_before_the_first_answer_reads_as_nothing(edu):
    b, fw = edu
    fw.drop = {"State", "Range", "Position", "Motion", "RawFlow", "Altitude"}
    t = b.read_telemetry()
    assert t.front_range_cm is None and t.battery is None and t.flight_state is None
    assert t.pos_cm is None and t.angles_deg is None and t.temperature_c is None


def test_telemetry_stays_fast_enough_for_the_poller(edu):
    b, fw = edu
    t0 = time.monotonic()
    for _ in range(5):
        b.read_telemetry()
    assert (time.monotonic() - t0) / 5 < 0.15


def test_takeoff_height_falls_back_when_the_range_reply_is_dropped(monkeypatch):
    monkeypatch.setattr(edu_mod, "TAKEOFF_SETTLE_S", 0.0)
    b, fw = make_backend()
    fw.drop = {"Range"}
    b.takeoff()
    assert b.pose.z == edu_mod.DEFAULT_HOVER_CM  # not the startup 0 left in the vendor's cache


def test_one_lost_reply_is_asked_again(edu):
    # on the real link about 1 request in 8 is never answered; asking once more costs ~6 ms
    b, fw = edu
    fw.drop_next = {"Range": 1, "State": 1}
    t = b.read_telemetry()
    assert t.front_range_cm == 150.0 and t.battery == 80
