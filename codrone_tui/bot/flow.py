# Smooth exploring (settings.motion = "flow"): one continuous motion, the way a pilot flies. Forward speed, turning and
# climbing are blended on the sticks about ten times a second, instead of fly straight -> stop -> turn on the spot ->
# fly straight. Every tick it reads the drone's own position, heading and height (Navigator.locate) and the front
# sensor, then picks:
#   speed    as fast as the room ahead allows, up to creep_cm_s: the free distance ahead (less the margin) has to cover
#            what it takes to stop (speed x coast, plus a tick of flying before the next reading). Free distance is the
#            front sensor's, or less if the map already holds something in the path: the beam is narrow and only
#            looks straight ahead. The geofence counts the same way. It speeds up gently, slows down at once, eases off
#            in tight turns, and only creeps forward while it comes down (lower down may be something never seen).
#   heading  a new direction every few seconds, eased into at a gentle turn rate: curves, not corners. Near the
#            geofence the new direction points back inside, and it bends away from anything on the map close beside it.
#   height   a new height every few seconds between EXPLORE_LOW_CM and the top, climbed or descended while flying, and
#            never closer than BELOW_CLEAR_CM to whatever the bottom sensor sees, nor into a field.toml element
#            (Navigator.vertical_blocker picks the height, vertical_room slows the climb short of one).
#   swerve   when there is too little room ahead to fly on, it turns toward the more open side (by what the map has
#            seen) on the yaw stick, backing off a little if it is inside the margin, and flows on once it is clear.
# Turn and climb rates are closed on the drone's own yaw and height, and how much a stick gives is re-measured while it
# flies, so the starting guesses (backend stick_deg_s / stick_climb_cm_s) only need to be roughly right.

from __future__ import annotations

import math
import random

from .behaviours import (BELOW_CLEAR_CM, EXPLORE_HEIGHT_STEP_CM, EXPLORE_LOW_CM, EXPLORE_OPEN_CM,
                         MIN_HEIGHT_CHANGE_CM)
from .context import BotContext
from .navigator import MIN_STICK_CM_S, bearing, turn_delta
from .sensing import CLEAR, HIT, UNKNOWN, Reading, classify

TICK_S = 0.1
LAG_S = 0.06  # reading the sensors: the drone flies on meanwhile
TURN_DEG_S = 45.0  # cruising turn rate: a 90-degree change of direction takes about 2 s
SWERVE_DEG_S = 70.0  # turning away from something close
YAW_GAIN = 1.5  # turn rate (deg/s) per degree still to turn
WANDER_S = (2.0, 5.0)  # a new direction every this many seconds...
WANDER_DEG = (30.0, 120.0)  # ...this far from the current one, left or right
HEIGHT_S = (3.0, 7.0)  # a new height every this many seconds
CLIMB_CM_S = 15.0
CLIMB_GAIN = 1.0  # climb rate (cm/s) per cm still to go
VERTICAL_LAG_S = 0.3  # a climb or descent dies away over about this long once the throttle centres
DESCEND_FORWARD_CM_S = 12.0  # forward speed while coming down
ACCEL_CM_S2 = 20.0  # speeds up no faster than this (slowing down is immediate)
TURN_SLOW = 0.5  # at full turn rate it flies at this share of its speed
FENCE_EDGE_CM = 50.0  # within this of the geofence, new directions point back inside
FENCE_KEEP_CM = 20.0  # plan to come to a stop this far inside the geofence (drift does the rest)
SWERVE_CM = 15.0  # less free room than this ahead (past the margin) and it swerves instead of flying on
BACK_CM_S = 10.0  # backing off when something is inside the margin...
BACK_MAX_CM = 20.0  # ...this far at most per swerve (it flies backwards blind, along the way it came)
SIDE_LOOK_DEG = (50.0, 100.0)  # headings compared on the map when choosing which way to swerve
SIDE_LOOK_CM = 80.0
PATH_BAND_CM = 15.0  # map hits within the drone's radius plus this of the path ahead are in the way
NEAR_CM = 30.0  # map hits this close (past the drone's radius), ahead or beside, push it away...
PUSH_DEG_S = 25.0  # ...turning at up to this rate
GAIN_STICK = 15  # sticks (%) from which the turn / climb they give is re-measured
GAIN_SMOOTH = 0.2  # each new measurement's share of the running estimate
WRONG_SHARE = 0.3  # a steady stick moving it the other way by this share of the estimate...
WRONG_TICKS = 3  # ...this many ticks running means that stick works the other way round


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _stick(value: float, full: float) -> int:
    # the stick (%) that gives `value` when full stick gives `full`; a `full` that is no real speed gives no stick at
    # all (with 0 or less, any speed asked for would be full stick)
    if not (math.isfinite(full) and full >= MIN_STICK_CM_S):
        return 0
    return int(round(_clamp(100.0 * value / full, -100.0, 100.0)))


def explore_flow(ctx: BotContext, seconds: float, seed: int | None = None, top_cm: float | None = None) -> dict:
    nav, s, b = ctx.nav, ctx.settings, ctx.backend
    nav.require_range()
    rng = random.Random(seed)
    clock = ctx._clock
    t_end = clock() + float(seconds)
    low = max(EXPLORE_LOW_CM, s.min_alt_cm)
    top = None if top_cm is None else min(float(top_cm), s.max_alt_cm)
    if top is not None and top - low < MIN_HEIGHT_CHANGE_CM:
        top = None
    ctx.log(f"explore {seconds:g} s, smooth" + (f", heights {low:.0f}-{top:.0f} cm" if top is not None else ""))

    nav.locate()
    p = nav.pose
    target_heading = p.heading
    target_z = p.z
    next_wander = clock() + rng.uniform(*WANDER_S)
    next_height = clock() + rng.uniform(0.5, 2.0)  # the first height change comes soon
    v = 0.0  # forward speed asked for, cm/s
    free_seen: tuple[float, float, float] | None = None  # (free cm, x, y) from the last real reading
    swerve = 0  # 0 cruising, -1 / +1 turning left / right away from something
    swerve_turned = backed = 0.0
    swerve_best: tuple[float, float] = (-math.inf, p.heading)  # (free cm, heading) best seen while swerving
    flown = climbs = swerves = 0.0
    ended = "time"
    last_xy = (p.x, p.y)
    read_s = LAG_S  # how long a sensor read takes, measured as it goes
    stop_s = max(0.0, b.coast_s) + TICK_S + read_s  # flying time before it would come to rest
    deg_s, climb_cm_s = b.stick_deg_s, b.stick_climb_cm_s  # what full yaw / throttle gives, re-measured in flight
    turn_sign = climb_sign = 1  # -1 once a stick shows it works the other way round
    turn_wrong = climb_wrong = 0
    prev: tuple[float, float, float, int, int] | None = None  # (time, heading, height, yaw stick, throttle) last tick
    prev_sticks = (0, 0)
    held_for = ""  # the field element it last held its height for (said once)
    ended_well = False  # the loop ended by itself (time, battery), not by an exception

    def open_side() -> int:
        # which way the map has seen more room, ties toward the takeoff point, then either way
        hard, _ = nav._zones()
        score = {}
        for side in (-1, 1):
            total = 0.0
            for off in SIDE_LOOK_DEG:
                h = math.radians((p.heading + side * off) % 360.0)
                fx, fy = math.cos(h), -math.sin(h)
                d = 0.0
                while d <= SIDE_LOOK_CM and nav.grid.cell_of(p.x + fx * d, p.y + fy * d) not in hard:
                    d += nav.grid.cell / 2.0
                total += d
            score[side] = total
        if abs(score[-1] - score[1]) > nav.grid.cell:
            return -1 if score[-1] > score[1] else 1
        if math.hypot(p.x, p.y) > 10.0:
            return 1 if turn_delta(p.heading, bearing(p.x, p.y, 0.0, 0.0)) > 0 else -1
        return rng.choice((-1, 1))

    def from_map() -> tuple[float, float]:
        # (free cm ahead along the path by the map, turn rate pushing away from map hits close by)
        h = math.radians(p.heading)
        fx, fy, rx, ry = math.cos(h), -math.sin(h), -math.sin(h), -math.cos(h)
        reach = SIDE_LOOK_CM + s.margin_cm
        free, push, cell = math.inf, 0.0, nav.grid.cell
        for i, j in nav.grid.hits:
            dx, dy = i * cell - p.x, j * cell - p.y
            if abs(dx) > reach or abs(dy) > reach:
                continue
            ahead, right = dx * fx + dy * fy, dx * rx + dy * ry
            if ahead > 0 and abs(right) < s.drone_radius_cm + PATH_BAND_CM:
                free = min(free, ahead - s.margin_cm)
            gap = math.hypot(dx, dy) - s.drone_radius_cm
            if gap < NEAR_CM and ahead > -s.drone_radius_cm:
                push += (-1.0 if right >= 0 else 1.0) * PUSH_DEG_S * (1.0 - max(0.0, gap) / NEAR_CM)
        return free, _clamp(push, -PUSH_DEG_S, PUSH_DEG_S)

    try:
        while clock() < t_end:
            t0 = clock()
            ctx.check()
            tel = b.read_telemetry()
            read_s += 0.3 * ((clock() - t0) - read_s)
            nav.locate()
            p = nav.pose
            now = clock()
            if s.min_battery > 0 and tel.battery is not None and tel.battery < s.min_battery:
                ctx.log(f"  battery at {tel.battery}% (floor {s.min_battery}%): ending explore")
                ended = "battery"
                break
            z = tel.pos_cm[2] if tel.pos_cm is not None and tel.pos_cm[2] is not None else p.z
            p.z = z
            heading = p.heading  # as measured (sending sticks nudges the pose by dead reckoning)
            flown += math.hypot(p.x - last_xy[0], p.y - last_xy[1])
            last_xy = (p.x, p.y)

            # how much the sticks really give, and which way, from how the last steady ones turned and climbed it
            if prev is not None and now - prev[0] > 0.02:
                dt = now - prev[0]
                ys, ts = prev[3], prev[4]
                if abs(ys) >= GAIN_STICK and abs(ys - prev_sticks[0]) <= 0.25 * abs(ys):
                    seen = turn_delta(prev[1], heading) / dt / (ys / 100.0) * turn_sign
                    if seen > 0:
                        deg_s = _clamp(deg_s + GAIN_SMOOTH * (seen - deg_s), 15.0, 400.0)
                        turn_wrong = 0
                    elif seen < -WRONG_SHARE * deg_s:
                        turn_wrong += 1
                        if turn_wrong >= WRONG_TICKS:
                            turn_sign, turn_wrong = -turn_sign, 0
                            ctx.log("  the yaw stick turns this drone the other way round: flipped it")
                if abs(ts) >= GAIN_STICK and abs(ts - prev_sticks[1]) <= 0.25 * abs(ts):
                    seen = (z - prev[2]) / dt / (ts / 100.0) * climb_sign
                    if seen > 0:
                        climb_cm_s = _clamp(climb_cm_s + GAIN_SMOOTH * (seen - climb_cm_s), 15.0, 400.0)
                        climb_wrong = 0
                    elif seen < -WRONG_SHARE * climb_cm_s:
                        climb_wrong += 1
                        if climb_wrong >= WRONG_TICKS:
                            climb_sign, climb_wrong = -climb_sign, 0
                            ctx.log("  the throttle moves this drone the other way up: flipped it")
            # how long it takes to stop, counting how long reading the sensors and a tick really take
            tick_s = max(TICK_S, now - prev[0]) if prev is not None else TICK_S
            stop_s = max(0.0, b.coast_s) + tick_s + read_s

            # what's ahead: the sensor, and what the map already holds in the path
            r: Reading = classify([tel.front_range_cm], s)
            nav.grid.mark(p.x, p.y, p.heading, r.kind, r.cm or 0.0, s.sensor_max_cm, s.cone_deg)
            if r.kind == HIT:
                free = float(r.cm or 0.0) - s.margin_cm
            elif r.kind == CLEAR:
                free = s.sensor_max_cm - s.margin_cm
            elif free_seen is not None:  # a lost reply: the last one still holds, less what it has flown since
                free = free_seen[0] - math.hypot(p.x - free_seen[1], p.y - free_seen[2])
            else:
                free = min(s.unknown_step_cm, SWERVE_CM)
            if r.kind != UNKNOWN:
                free_seen = (free, p.x, p.y)
            map_free, push = from_map()
            free = min(free, map_free)

            # the geofence, counted like something ahead
            h = math.radians(p.heading)
            fx, fy = math.cos(h), -math.sin(h)
            radius = s.geofence_cm - FENCE_KEEP_CM
            dist = math.hypot(p.x, p.y)
            pf = p.x * fx + p.y * fy
            if dist < radius:
                to_fence = -pf + math.sqrt(max(0.0, pf * pf - (dist * dist - radius * radius)))
            else:
                to_fence = math.inf if pf < 0 else 0.0  # outside: only heading back in may move
            inward = bearing(p.x, p.y, 0.0, 0.0)

            # where to point
            if swerve == 0 and free < SWERVE_CM:
                swerve = open_side()
                swerve_turned = backed = 0.0
                swerve_best = (-math.inf, p.heading)
                swerves += 1
            elif swerve:
                swerve_turned += abs(turn_delta(prev[1], p.heading)) if prev is not None else 0.0
                if free > swerve_best[0]:
                    swerve_best = (free, p.heading)
                if free >= EXPLORE_OPEN_CM and swerve_turned >= 30.0:
                    swerve = 0
                    target_heading = p.heading
                    next_wander = now + rng.uniform(*WANDER_S)
                elif swerve_turned >= 360.0:  # all the way round: take the most open way it saw
                    swerve = 0
                    target_heading = swerve_best[1]
                    next_wander = now + rng.uniform(*WANDER_S)
            if swerve == 0:
                if now >= next_wander:
                    if dist > s.geofence_cm - FENCE_EDGE_CM:
                        target_heading = (inward + rng.uniform(-40.0, 40.0)) % 360.0
                    else:
                        target_heading = (p.heading + rng.choice((-1, 1)) * rng.uniform(*WANDER_DEG)) % 360.0
                    next_wander = now + rng.uniform(*WANDER_S)
                elif dist > s.geofence_cm - FENCE_EDGE_CM and abs(turn_delta(target_heading, inward)) > 75.0:
                    target_heading = (inward + rng.uniform(-30.0, 30.0)) % 360.0  # heading out: turn back in
                if push:
                    target_heading = (p.heading + push / YAW_GAIN) % 360.0  # bend away from what is close
                yaw_rate = _clamp(YAW_GAIN * turn_delta(p.heading, target_heading), -TURN_DEG_S, TURN_DEG_S)
            else:
                yaw_rate = swerve * SWERVE_DEG_S

            # how high (nothing looks up, nor down past the bottom sensor's cone: field.toml says what is there)
            if top is not None and now >= next_height:
                options = [hh for hh in (rng.uniform(low, top) for _ in range(6))
                           if abs(hh - z) >= EXPLORE_HEIGHT_STEP_CM and nav.vertical_blocker(hh) is None]
                if options:
                    target_z = options[0]
                    climbs += 1
                next_height = now + rng.uniform(*HEIGHT_S)
            vz = _clamp(CLIMB_GAIN * (target_z - z), -CLIMB_CM_S, CLIMB_CM_S)
            bottom = tel.bottom_range_cm
            close_below = bottom is not None and 0 <= bottom < BELOW_CLEAR_CM
            if close_below:
                vz = max(vz, 10.0)  # too close to whatever is underneath: up, whatever the plan
                target_z = max(target_z, z + BELOW_CLEAR_CM - float(bottom or 0.0))
            if z > s.max_alt_cm:
                vz = 0.0 if close_below else min(vz, -5.0)  # never down onto something to get under the ceiling
            elif z < s.min_alt_cm:
                vz = max(vz, 5.0)
            if vz:
                # never into a field element: climb or come down only as fast as it could still stop short of one,
                # here and where it is flying to
                reach = stop_s + VERTICAL_LAG_S
                ahead = (p.x + fx * v * reach, p.y + fy * v * reach)
                room = min(r[1] if vz > 0 else r[0] for r in (nav.vertical_room(), nav.vertical_room(ahead)))
                if abs(vz) * reach > room:
                    z_to = z + vz * reach
                    vz = math.copysign(room / reach, vz)
                    if abs(vz) < 1.0:  # as close as it goes: hold this height, and pick another one later
                        blocker = nav.vertical_blocker(z_to) or nav.vertical_blocker(z_to, ahead) or "a field element"
                        if blocker != held_for:
                            ctx.log(f"  holding {z:.0f} cm: {blocker} is {'above' if z_to > z else 'below'}")
                        held_for = blocker
                        vz, target_z = 0.0, z

            # how fast
            want = s.creep_cm_s * (1.0 - (1.0 - TURN_SLOW) * min(1.0, abs(yaw_rate) / TURN_DEG_S))
            want = min(want, max(0.0, free) / stop_s, max(0.0, to_fence) / stop_s)
            want = min(want, ACCEL_CM_S2 * max(0.0, t_end - now - TICK_S))  # ease to a stop as time runs out
            if vz < -3.0:
                want = min(want, DESCEND_FORWARD_CM_S)
            v = want if want < v else min(want, v + ACCEL_CM_S2 * TICK_S)
            if swerve and r.kind == HIT and float(r.cm or 0.0) < s.margin_cm - 5.0 and backed < BACK_MAX_CM:
                v = -BACK_CM_S  # inside the margin: back off along the way it came
                backed += BACK_CM_S * TICK_S

            sticks = (0, _stick(v, b.stick_cm_s), turn_sign * _stick(yaw_rate, deg_s),
                      climb_sign * _stick(vz, climb_cm_s))
            b.stick(*sticks, TICK_S)
            nav._record("stick", {"sticks": list(sticks)})
            if prev is not None:
                prev_sticks = (prev[3], prev[4])
            prev = (now, heading, z, sticks[2], sticks[3])
            rest = TICK_S - (clock() - t0)
            if rest > 0:
                ctx.executor.sleep(b.stick_time(rest))
        ended_well = True
    finally:
        try:
            b.stick(0, 0, 0, 0, 0.0)  # sticks centred: it brakes and holds
            wait = max(s.creep_brake_s, b.coast_s)
            if wait > 0:
                ctx.executor.sleep(b.stick_time(wait))
        except Exception:
            if ended_well:
                raise  # the last sticks may still be on: never a normal end
            # otherwise an abort or crash is already on its way up, and that is the one to report
        else:
            try:
                nav.locate()
            except Exception:  # noqa: BLE001 - where it came to rest: the pose keeps its dead reckoning
                pass
    ctx.log(f"explored {flown:.0f} cm in one smooth flight, {swerves:.0f} swerve(s)"
            + (f", {climbs:.0f} height change(s)" if top is not None else "")
            + f"; full yaw turns it {deg_s:.0f} deg/s, full throttle climbs {climb_cm_s:.0f} cm/s")
    return {"flown_cm": flown, "legs": 0.0, "turns": 0.0, "height_changes": climbs, "swerves": swerves,
            "ended": ended, "turn_deg_s": round(deg_s, 1), "climb_cm_s": round(climb_cm_s, 1),
            "turn_sign": turn_sign, "climb_sign": climb_sign}
