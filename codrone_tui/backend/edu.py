# this is for the actual drone

from __future__ import annotations

import threading
import time

from .base import (
    Aborted,
    BackendError,
    Cap,
    Direction,
    DroneBackend,
    NotSupported,
    Telemetry,
)

CDE_CONTROLLER_VID = 1155
MIN_FLIP_BATTERY = 50
DEFAULT_HOVER_CM = 100.0
# First real explore (creep 25 cm/s): pitch 25 flew about 31-34 cm/s by the drone's own optical flow, so full stick
# is about 130 cm/s, not the 100 assumed before; after the sticks centred it kept going another 25-30 cm.
STICK_CM_S = 130.0
COAST_S = 1.0
STICK_DEG_S = 120.0
TAKEOFF_CONFIRM_S = 4.0  # re-send TakeOff this long until the drone reports TakeOff (as the vendor does)
TAKEOFF_SETTLE_S = 4.0  # then give the climb this long (the vendor sleeps 4 s)
MOVE_START_TIMEOUT_S = 3.0  # a position move the drone hasn't started by then is not going to happen
# Measured on a real EDU (fw 25.2.1): a data request within a few ms of the previous one gets no reply, a lone
# request is answered in about 6 ms, and about 1 in 8 is never answered at all (waiting longer doesn't help).
REQUEST_GAP_S = 0.006
REPLY_TIMEOUT_S = 0.03
REQUEST_RETRIES = 1
# Measured on the ground: a request 0-2 ms after a control packet got no reply 0 times in 40, 5 ms after 39 in 40. So
# any packet that follows another within a few ms is lost, a stick centre or an emergency stop as much as a request:
# the centre that ended each creep went out a fraction of a ms after a forward stick, and the drone flew on at creep
# speed until the next control packet arrived. Every packet now waits TX_GAP_S after the one before it.
TX_GAP_S = 0.006
CENTRE_REPEATS = 3  # sticks-centred is sent this many times: ~1 packet in 8 is lost even when spaced
STOP_REPEATS = 3
MEASURED_MAX_AGE_S = 0.15  # measured_xy() asks the drone again if its last position is older than this

# vendor sendControlPosition axes: x forward, y left, z up (metres)
_POSITION_AXES = {
    Direction.FORWARD: (1, 0, 0),
    Direction.BACKWARD: (-1, 0, 0),
    Direction.LEFT: (0, 1, 0),
    Direction.RIGHT: (0, -1, 0),
    Direction.UP: (0, 0, 1),
    Direction.DOWN: (0, 0, -1),
}

_SHAPES = {"square", "triangle", "circle", "spiral", "sway"}


_LIB_LOCK = threading.Lock()


def load_edu_lib():
    import asyncio
    import builtins

    with _LIB_LOCK:
        if not hasattr(builtins, "checkInterrupt"):
            builtins.checkInterrupt = lambda: None
        try:
            from codrone_edu import drone as lib
        finally:
            asyncio.sleep = asyncio.tasks.sleep
        return lib


def prewarm_edu_lib() -> None:

    def work() -> None:
        try:
            load_edu_lib()
        except BaseException:  # noqa: BLE001
            pass

    threading.Thread(target=work, name="edu-lib-prewarm", daemon=True).start()


def find_controller_ports() -> list[tuple[str, str, bool]]:
    try:
        from serial.tools.list_ports import comports
    except Exception:
        return []
    return [(p.device, p.description or "", p.vid == CDE_CONTROLLER_VID) for p in comports()]


class EduBackend(DroneBackend):
    kind = "edu"
    title = "CoDrone EDU"
    stick_cm_s = STICK_CM_S
    coast_s = COAST_S
    caps = frozenset(
        {Cap.TELEMETRY, Cap.POSITION, Cap.RANGE, Cap.VERTICAL, Cap.FLIP, Cap.SHAPES, Cap.LED,
         Cap.BUZZER, Cap.ESTOP, Cap.COLOR, Cap.TRIM}
    )

    def __init__(self) -> None:
        super().__init__()
        self._drone = None
        self._lib = None
        self._port: str | None = None
        self._firmware: dict[str, str] = {}
        self._tx_lock = threading.RLock()
        self._req_lock = threading.Lock()
        self._last_request = 0.0
        self._last_tx = 0.0
        self._pos_seen: tuple[float, float, float] | None = None  # (monotonic, x cm, y cm), the drone's own
        self._yaw_seen: tuple[float, float] | None = None  # (monotonic, yaw degrees counter-clockwise)
        prewarm_edu_lib()

    def connect(self, port: str | None = None) -> str:
        try:
            lib = load_edu_lib()
        except Exception as exc:  # noqa: BLE001
            raise BackendError(f"codrone_edu could not be imported: {exc}") from exc
        self._lib = lib

        drone = lib.Drone(flagShowDepLibraryVersion=False)
        self._wrap_transfer(drone)
        try:
            drone.pair(port)
        except SystemExit as exc:  # vendor lib just calls exit() instead of raising, fucking hell
            raise BackendError(
                "could not open the CoDrone EDU controller"
                + (f" on {port}" if port else " (is it plugged in by USB?)")
            ) from exc
        except Exception as exc:  # noqa: BLE001
            raise BackendError(f"pairing failed: {type(exc).__name__}: {exc}") from exc

        # pair() says it worked even if the drone is off, dumbass func.
        state = None
        for _ in range(10):
            state = drone.get_state_data()[2]
            if state is lib.ModeFlight.Ready:
                break
            time.sleep(0.15)
        if state is not lib.ModeFlight.Ready:
            self._safe_disconnect(drone)
            raise BackendError(
                "controller found, but the drone did not answer -- check that the drone is on "
                "and paired to the controller"
            )

        self._drone = drone
        self._port = port or self._guess_port()
        self.flying = False
        self.pose.reset()
        self._pos_seen = self._yaw_seen = None
        try:  # grab firmware strings now cuz info() run on the UI thread and that cant touch serial
            fw = drone.get_information_data()
            self._firmware = {"drone fw": str(fw[2]), "controller fw": str(fw[4])}
        except Exception:  # noqa: BLE001
            self._firmware = {}
        return self._port or "usb"

    def _guess_port(self) -> str | None:
        for device, _desc, is_cde in find_controller_ports():
            if is_cde:
                return device
        return None

    def _wrap_transfer(self, drone) -> None:
        original = drone.transfer

        def locked_transfer(header, data):
            with self._tx_lock:
                wait = TX_GAP_S - (time.monotonic() - self._last_tx)
                if wait > 0:
                    time.sleep(wait)
                try:
                    return original(header, data)
                finally:
                    self._last_tx = time.monotonic()

        drone.transfer = locked_transfer

    @staticmethod
    def _safe_disconnect(drone) -> None:
        try:
            drone.close()
        except BaseException:  # noqa: BLE001
            pass

    def disconnect(self) -> None:
        drone, self._drone = self._drone, None
        self.flying = False
        if drone is not None:
            self._safe_disconnect(drone)

    @property
    def connected(self) -> bool:
        d = self._drone
        if d is None:
            return False
        try:
            return bool(d.isOpen())
        except Exception:  # noqa: BLE001
            return False

    @property
    def _d(self):
        if self._drone is None:
            raise BackendError("not connected -- run `pair` first")
        return self._drone

    def _need_flying(self) -> None:
        if not self.flying:
            raise BackendError("drone is not flying -- `takeoff` first")

    def _battery(self) -> int | None:
        try:
            return int(self._d.get_state_data()[6])
        except Exception:  # noqa: BLE001
            return None

    def _request(self, kind_name: str, attr: str) -> list | None:
        """Ask the drone for one data type and wait for that reply. Returns a copy of the fresh vendor array, or
        None if no reply came (the vendor arrays keep their last value, or zeros before the first answer, so
        reading them blind turns a lost reply into a fake 0 cm or an old reading)."""
        d, lib = self._d, self._lib
        kind = getattr(lib.DataType, kind_name)
        with self._req_lock:  # one request in flight at a time: the link drops back-to-back requests
            for _attempt in range(1 + REQUEST_RETRIES):
                wait = REQUEST_GAP_S - (time.monotonic() - self._last_request)
                if wait > 0:
                    time.sleep(wait)
                stamp = getattr(d, attr)[0]
                d.sendRequest(lib.DeviceType.Drone, kind)
                self._last_request = time.monotonic()
                end = self._last_request + REPLY_TIMEOUT_S
                while True:
                    arr = getattr(d, attr)
                    if arr[0] != stamp:
                        return list(arr)
                    if time.monotonic() >= end:
                        break  # this one is lost (they never turn up late), ask again
                    time.sleep(0.002)
            return None

    def takeoff(self) -> None:
        # The vendor takeoff() re-sends TakeOff for up to 4 s and then sleeps 4 s, never looking at an e-stop: a
        # motor cut during spin-up got undone by the next TakeOff, and `flying` was set True afterwards anyway.
        # Same packets and timing here, but an emergency stop ends it and a stop request ends the settle wait.
        d, lib = self._d, self._lib
        estops = self.estops
        d.reset_move_values()
        end = time.monotonic() + TAKEOFF_CONFIRM_S
        while True:
            with self._tx_lock:  # check and send together, so an e-stop's Stop can never go out before a TakeOff
                if self.estops != estops:
                    raise Aborted()
                d.sendTakeOff()
            if time.monotonic() >= end or d.get_state_data()[2] is lib.ModeFlight.TakeOff:
                break
            time.sleep(0.01)
        self.flying = True
        self._pos_seen = self._yaw_seen = None  # where it is now, not a cached answer from before the takeoff
        self._mark_takeoff_origin()
        self.pose.x = self.pose.y = 0.0
        try:
            self._pause(TAKEOFF_SETTLE_S)
        finally:
            estopped = self.estops != estops
            if estopped:
                self.flying = False
            else:
                self._sync_height()
        if estopped:
            raise Aborted()

    def _sync_height(self) -> None:
        """Take the real hover height from the downward range sensor. Without this the dead reckoned
        height stays 0 and a routine asking for z=80 would climb a further 80 cm on top of the hover."""
        try:
            rng = self._request("Range", "range_data")
            mm = None if rng is None else rng[2]
            self.pose.z = float(mm) / 10.0 if mm is not None and mm >= 0 else DEFAULT_HOVER_CM
        except Exception:  # noqa: BLE001
            self.pose.z = DEFAULT_HOVER_CM

    def land(self) -> None:
        self._d.land()
        self.flying = False
        self.pose.z = 0.0

    def emergency_stop(self) -> None:
        self.estops += 1  # first, so a takeoff or move running on the flight thread stops sending
        self.flying = False
        d = self._drone
        if d is None:
            return
        try:
            d.emergency_stop()
        except BaseException:  # noqa: BLE001 - estop must never raise, no matter what thread call it
            pass
        for _ in range(STOP_REPEATS - 1):  # one Stop packet can be lost
            try:
                d.sendStop()
            except BaseException:  # noqa: BLE001
                pass

    def hover(self, seconds: float = 1.0) -> None:
        # the vendor hover() is sendControl(0, 0, 0, 0) + time.sleep(seconds); here a stop request ends the wait
        self._centre()
        self._pause(max(0.01, float(seconds)))

    def _centre(self) -> None:
        for _ in range(CENTRE_REPEATS):  # a lost centre leaves the drone flying on the last stick
            self._d.sendControl(0, 0, 0, 0)

    def move(self, direction: Direction, distance_cm: float, speed: float | None = None) -> None:
        # Our own version of the vendor move_*(): the same position command and timing. The vendor waits for the
        # drone to report Moving with no timeout (forever, if it isn't really flying any more), and none of its
        # sleeps can be stopped, so a hung move used to wedge the flight thread with `land -e` queued behind it.
        direction = Direction(direction)
        self._need_flying()
        d, lib = self._d, self._lib
        dist = abs(float(distance_cm))
        if dist == 0:
            return
        metres = dist / 100.0
        velocity = 0.5 if speed is None else min(2.0, max(0.1, float(speed)))  # vendor default 0.5 m/s, max 2
        ux, uy, uz = _POSITION_AXES[direction]
        estops = self.estops

        def send() -> None:
            with self._tx_lock:  # an e-stop's Stop must be the last thing the drone hears
                if self.estops != estops:
                    raise Aborted()
                d.sendControlPosition(ux * metres, uy * metres, uz * metres, velocity, 0, 0)

        send()
        self._pause(0.1)  # time to leave a skipped hover state, as the vendor does
        deadline = time.monotonic() + MOVE_START_TIMEOUT_S
        while d.get_movement_state() != lib.ModeMovement.Moving:
            if time.monotonic() >= deadline:
                state = getattr(d.get_state_data()[2], "name", "?")
                raise BackendError(f"the drone did not start the {direction.value} move within "
                                   f"{MOVE_START_TIMEOUT_S:g} s (flight state {state}) -- is it still flying?")
            send()
            self._pause(0.1)
        # it is on its way now; a stop request can't take the position command back, so count the whole move
        self.pose.apply_move(direction, dist)
        self._pause(metres / velocity + 1.0)

    def turn(self, degrees: float) -> None:
        self._need_flying()
        deg = float(degrees)
        if abs(deg) < 1:
            return
        # vendor is backwards from us, turn_left/right only take a positive number
        (self._d.turn_right if deg > 0 else self._d.turn_left)(abs(int(round(deg))))
        self.pose.apply_turn(deg)

    def go(self, roll: int, pitch: int, yaw: int, throttle: int, seconds: float) -> None:
        """Raw sticks in the vendor's native directions. Does not update the dead-reckoned pose."""
        d = self._d
        d.set_roll(int(roll))
        d.set_pitch(int(pitch))
        d.set_yaw(int(yaw))
        d.set_throttle(int(throttle))
        try:
            d.move(float(seconds))
        finally:
            d.reset_move_values()

    def stick(self, roll: int, pitch: int, yaw: int, throttle: int, hold_s: float) -> None:
        # vendor yaw goes positive = left (turn_left send +), ours is clockwise so flip it
        if roll == pitch == yaw == throttle == 0:
            self._centre()
        else:
            self._d.sendControl(int(roll), int(pitch), -int(yaw), int(throttle))
        self._drift(roll, pitch, yaw, throttle, hold_s, self.stick_cm_s, STICK_DEG_S)

    def flip(self, direction: str = "back") -> None:
        if direction not in ("front", "back", "left", "right"):
            raise BackendError("flip direction must be front, back, left or right")
        self._need_flying()
        battery = self._battery()
        if battery is not None and battery < MIN_FLIP_BATTERY:
            raise BackendError(f"battery is {battery}% -- the EDU refuses flips below {MIN_FLIP_BATTERY}%")
        self._d.flip(direction)

    def shape(self, name: str, **kwargs) -> None:
        if name not in _SHAPES:
            raise NotSupported(f"unknown shape '{name}' (try: {', '.join(sorted(_SHAPES))})")
        self._need_flying()
        getattr(self._d, name)(**kwargs)

    def set_led(self, r: int, g: int, b: int, brightness: int = 255) -> None:
        self._d.set_drone_LED(int(r), int(g), int(b), int(brightness))

    def led_off(self) -> None:
        self._d.drone_LED_off()

    def beep(self, hz: int = 440, ms: int = 200) -> None:
        self._d.drone_buzzer(int(hz), int(ms))

    def measured_xy(self) -> tuple[float, float] | None:
        # The drone's optical-flow position. On the first real explore it put the landing spot 137 cm out, which is
        # where it was; dead reckoning said 99. The poller and the bot's range readings refresh it all the time.
        seen = self._pos_seen
        if seen is None or time.monotonic() - seen[0] > MEASURED_MAX_AGE_S:
            pos = self._request("Position", "position_data")
            if pos is None:
                return None
            seen = self._pos_seen = (time.monotonic(), pos[1] * 100.0, pos[2] * 100.0)
        return seen[1], seen[2]

    def measured_heading(self) -> float | None:
        # The drone's own yaw (Motion data), zeroed at takeoff on every recorded flight, counter-clockwise.
        seen = self._yaw_seen
        if seen is None or time.monotonic() - seen[0] > MEASURED_MAX_AGE_S:
            mot = self._request("Motion", "motion_data")
            if mot is None:
                return None
            seen = self._yaw_seen = (time.monotonic(), float(mot[9]))
        return (-seen[1]) % 360.0

    def measured_age_s(self) -> float:
        seen = self._pos_seen
        return 0.0 if seen is None else max(0.0, time.monotonic() - seen[0])

    def read_telemetry(self) -> Telemetry:
        # One request at a time, each waiting for its own reply (about 7 ms on the real link). Sending all six and
        # then sleeping, as this used to, got almost no replies on a real EDU, so every field read as its startup
        # zero (front range 0 cm for the obstacle guard). A field whose reply doesn't come is None.
        s = self._request("State", "state_data")
        pos = self._request("Position", "position_data")
        if pos is not None:
            self._pos_seen = (time.monotonic(), pos[1] * 100.0, pos[2] * 100.0)
        rng = self._request("Range", "range_data")
        mot = self._request("Motion", "motion_data")
        if mot is not None:
            self._yaw_seen = (time.monotonic(), float(mot[9]))
        flow = self._request("RawFlow", "flow_data")
        alt = self._request("Altitude", "altitude_data")

        def mm_to_cm(v):
            return None if v is None or v < 0 else round(float(v) / 10.0, 1)

        front = None if rng is None else mm_to_cm(rng[1])
        bottom = None if rng is None else mm_to_cm(rng[2])
        return Telemetry(
            battery=None if s is None else int(s[6]),
            flight_state=None if s is None else getattr(s[2], "name", str(s[2])),
            movement_state=None if s is None else getattr(s[7], "name", str(s[7])),
            front_range_cm=front,
            bottom_range_cm=bottom,
            wall_detected=None if front is None else front < 50,
            pos_cm=None if pos is None else (round(pos[1] * 100, 1), round(pos[2] * 100, 1), round(pos[3] * 100, 1)),
            angles_deg=None if mot is None else (float(mot[7]), float(mot[8]), float(mot[9])),
            accel=None if mot is None else (mot[1] / 10.0, mot[2] / 10.0, mot[3] / 10.0),
            gyro=None if mot is None else (float(mot[4]), float(mot[5]), float(mot[6])),
            flow_cm_s=None if flow is None else (round(flow[1] * 100, 1), round(flow[2] * 100, 1)),
            temperature_c=None if alt is None else round(float(alt[1]), 1),
            pressure_pa=None if alt is None else round(float(alt[2]), 0),
            pos_is_estimate=False,
        )

    def info(self) -> dict[str, str]:
        return {"backend": self.title, "port": self._port or "-", **self._firmware}
