# Learning from a real flight: what the recorder (flightlog.py) saw, turned into observations for DroneModel.
#
#   speed      each creep's steady speed (a line fitted through the drone's own positions once it has spun up),
#              per full stick: the bot's stick_cm_s
#   coast      how far it went after the sticks centred, until it came to rest, over that speed
#   lost stop  it went on at full speed right through the brake wait: the centre never arrived (as on the second
#              real explore, into the wall). Counted, and kept out of the coast.
#   dropout    in-flight samples with no range reading
#   noise      the front reading's jitter while the drone sat still facing the same way
#   turn       the yaw the drone really turned, against what was asked
#   drift      how far it wandered while turning in place
# Only distances from the leg's start are used, so the drone's own position frame needn't line up with the bot's.

from __future__ import annotations

import math
import statistics

from .dynamics import DroneModel
from .flightlog import Flight

SPINUP_S = 0.9  # speed is fitted from this long after the sticks go forward (it has spun up by then)
MIN_FIT_POINTS = 3
MIN_FIT_SPAN_S = 0.4
LOST_RATIO = 0.93  # covered at least this share of full-speed distance during the brake wait: it never slowed
REST_CM_S = 3.0  # slower than this along the leg counts as having come to rest
MIN_TURN_DEG = 30.0
FAR_CM = 300.0  # front readings past this are "nothing in range"
WANDER_MIN_S = 1.0  # a turn shorter than this says too little about the wander


def _fit(points: list[tuple[float, float]]) -> tuple[float, float] | None:
    # least-squares line d = a + v t
    if len(points) < MIN_FIT_POINTS or points[-1][0] - points[0][0] < MIN_FIT_SPAN_S:
        return None
    ts = [t for t, _ in points]
    ds = [d for _, d in points]
    tm, dm = statistics.fmean(ts), statistics.fmean(ds)
    var = sum((t - tm) ** 2 for t in ts)
    if var <= 0:
        return None
    v = sum((t - tm) * (d - dm) for t, d in points) / var
    return dm - v * tm, v


def _pos(sample: dict) -> tuple[float, float] | None:
    p = sample.get("pos")
    return (float(p[0]), float(p[1])) if isinstance(p, list) and len(p) >= 2 and None not in p[:2] else None


def _leg_observation(leg: dict, samples: list[dict], next_t0: float) -> dict | None:
    start, t0, tc, rest = leg.get("start"), leg.get("t0"), leg.get("t_centre"), leg.get("rest")
    pitch = leg.get("pitch") or 0
    syncs = [s for s in leg.get("syncs") or [] if isinstance(s, (list, tuple)) and len(s) == 3 and None not in s]
    if not start or t0 is None or tc is None or pitch <= 0 or not syncs:
        return None
    sx, sy = float(start[0]), float(start[1])
    # distances are measured along the leg, so sideways wander doesn't count as forward travel
    lx, ly = syncs[-1][1] - sx, syncs[-1][2] - sy
    norm = math.hypot(lx, ly)
    if norm < 5.0:
        return None
    ux, uy = lx / norm, ly / norm

    def along(x: float, y: float) -> float:
        return (x - sx) * ux + (y - sy) * uy

    moving = [(t, along(x, y)) for t, x, y in syncs if t0 + SPINUP_S <= t <= tc]
    moving += [(s["t"], along(*p)) for s in samples if t0 + SPINUP_S <= s["t"] <= tc and (p := _pos(s))]
    moving.sort()
    fit = _fit(moving)
    obs: dict = {}
    if fit is None or fit[1] <= 3.0:
        return None
    a, v = fit
    obs["stick_cm_s"] = v / (pitch / 100.0)
    obs["cm_s"] = v
    d_centre = a + v * tc
    if rest:
        tr, d_rest = float(rest[0]), along(float(rest[1]), float(rest[2]))
        span = tr - tc
        if span > 0.2:
            obs["lost"] = d_rest - d_centre >= LOST_RATIO * v * span
            if not obs["lost"]:
                obs["coast_s"] = max(0.0, _rest_point(tr, d_rest, samples, tc, next_t0, along) - d_centre) / v
    return obs


def _rest_point(tr: float, d_rest: float, samples: list[dict], tc: float, until: float, along) -> float:
    # where it finally stopped: the first point after the centre from which it moves on less than REST_CM_S (a drone
    # still braking at the rest sync shows up in the samples after it; the turns in between hold it in place)
    pts = sorted([(tr, d_rest)] + [(s["t"], along(*p)) for s in samples if tc < s["t"] <= until and (p := _pos(s))])
    for (t1, d1), (t2, d2) in zip(pts, pts[1:]):
        if t2 - t1 > 0.05 and (d2 - d1) / (t2 - t1) < REST_CM_S:
            return d1
    return max(d for _, d in pts)


def _wander_spread(cm_s: float, span_s: float) -> float:
    # The model's wander is a sideways speed that drifts back toward zero over about a second, with spread d on each
    # axis (dynamics.py ModelDrone._step). Averaged over span_s its size is on average
    # d * sqrt(pi/2) * sqrt(2 (T - 1 + e^-T)) / T, so one turn's average speed gives d.
    t = span_s
    return cm_s / (math.sqrt(math.pi / 2.0) * math.sqrt(2.0 * (t - 1.0 + math.exp(-t))) / t)


def calibrate(model: DroneModel, flight: Flight) -> tuple[DroneModel, list[str]]:
    """A copy of `model` that has also learned from `flight`, and what changed, in words."""
    new = DroneModel.from_dict(model.to_dict())
    if flight.name in new.flights:
        return new, [f"{flight.name}: already learned from, nothing changed"]
    samples = sorted((s for s in flight.samples if isinstance(s.get("t"), (int, float))), key=lambda s: s["t"])
    before = {k: e.value for k, e in new.estimates.items()} | {k: r.value for k, r in new.rates.items()}
    legs = sorted((g for g in flight.legs if isinstance(g.get("t0"), (int, float))), key=lambda g: g["t0"])
    used = lost = ignored = 0
    for i, leg in enumerate(legs):
        next_t0 = legs[i + 1]["t0"] if i + 1 < len(legs) else math.inf
        obs = _leg_observation(leg, samples, next_t0)
        if obs is None:
            continue
        used += 1
        # an observation outside what any drone could do (dynamics.SANE) says more about the record than the drone
        if new.observe("stick_cm_s", obs["stick_cm_s"]):
            new.fastest_cm_s = min(200.0, max(new.fastest_cm_s, obs["cm_s"]))
        else:
            ignored += 1
        if "lost" in obs:
            new.rates["stop_loss"].add(obs["lost"])
            lost += obs["lost"]
        if "coast_s" in obs and not new.observe("coast_s", obs["coast_s"]):
            ignored += 1

    flying = [s for s in samples if s.get("state") == "Flight"]
    for s in flying:
        new.rates["range_dropout"].add(s.get("front") is None)

    diffs = []
    for a, b in zip(flying, flying[1:]):
        pa, pb = _pos(a), _pos(b)
        vals = [a.get("front"), b.get("front"), a.get("yaw"), b.get("yaw")]
        if not (pa and pb and all(isinstance(v, (int, float)) for v in vals)):
            continue
        fa, fb, ya, yb = (float(v) for v in vals)
        if math.dist(pa, pb) < 1.0 and abs(ya - yb) < 1.0 and fa < FAR_CM and fb < FAR_CM:
            diffs.append(fb - fa)
    if len(diffs) >= 8 and not new.observe("range_noise_cm", statistics.pstdev(diffs) / math.sqrt(2.0)):
        ignored += 1

    turns_used = 0
    with_yaw = [s for s in samples if isinstance(s.get("yaw"), (int, float))]
    for turn in flight.turns:
        deg, t0, t1 = turn.get("deg"), turn.get("t0"), turn.get("t1")
        if not isinstance(deg, (int, float)) or abs(deg) < MIN_TURN_DEG or t0 is None or t1 is None:
            continue
        pre = [s for s in with_yaw if s["t"] <= t0]
        post = [s for s in with_yaw if s["t"] >= t1]
        if not pre or not post:
            continue
        turned = abs(((post[0]["yaw"] - pre[-1]["yaw"] + 180.0) % 360.0) - 180.0)
        err = turned / abs(deg) - 1.0
        if abs(err) < 0.5 and new.observe("turn_error", err):
            turns_used += 1

    # how far it wandered while turning in place (the bot's dead reckoning used to miss all of it)
    wanders = []
    placed = [(s["t"], p) for s in flying if (p := _pos(s))]
    for turn in flight.turns:
        t0, t1 = turn.get("t0"), turn.get("t1")
        if not isinstance(t0, (int, float)) or not isinstance(t1, (int, float)):
            continue
        pre = [tp for tp in placed if tp[0] <= t0]
        post = [tp for tp in placed if tp[0] >= t1]
        if not pre or not post or post[0][0] - pre[-1][0] < WANDER_MIN_S:
            continue
        (ta, pa), (tb, pb) = pre[-1], post[0]
        wanders.append(math.dist(pa, pb) / (tb - ta))
        if not new.observe("drift_cm_s", _wander_spread(wanders[-1], tb - ta)):
            ignored += 1

    new.flights.append(flight.name)
    after = {k: e.value for k, e in new.estimates.items()} | {k: r.value for k, r in new.rates.items()}
    e, r = new.estimates, new.rates
    report = [f"{flight.name}: {used} of {len(legs)} legs, {len(flying)} in-flight samples, {turns_used} turns used"]
    report.append(f"  speed at full stick  {before['stick_cm_s']:.0f} -> {after['stick_cm_s']:.0f} cm/s "
                  f"(+/- {e['stick_cm_s'].se:.0f}, {e['stick_cm_s'].n} legs so far)")
    report.append(f"  coast after a stop   {before['coast_s']:.2f} -> {after['coast_s']:.2f} s "
                  f"(+/- {e['coast_s'].se:.2f}, {e['coast_s'].n} stops so far)")
    report.append(f"  stops lost           {lost} this flight; {before['stop_loss']:.1%} -> {after['stop_loss']:.1%} "
                  f"({r['stop_loss'].hits} of {r['stop_loss'].total} so far)")
    report.append(f"  range replies lost   {before['range_dropout']:.1%} -> {after['range_dropout']:.1%}")
    if diffs and len(diffs) >= 8:
        report.append(f"  front reading jitter {before['range_noise_cm']:.1f} -> {after['range_noise_cm']:.1f} cm")
    if turns_used:
        report.append(f"  turn error           {before['turn_error']:+.1%} -> {after['turn_error']:+.1%}")
    if wanders:
        report.append(f"  wander while turning {statistics.fmean(wanders):.1f} cm/s this flight; drift "
                      f"{before['drift_cm_s']:.1f} -> {after['drift_cm_s']:.1f} cm/s ({e['drift_cm_s'].n} turns so far)")
    if flight.bad_lines:
        report.append(f"  ({flight.bad_lines} unreadable line(s) skipped)")
    if ignored:
        report.append(f"  ({ignored} measurement(s) no drone could give ignored)")
    return new, report
