"use strict";
// Codrone live: polls the dashboard server (server.py) and draws what the drone, the trainer and the LLM are doing.

const $ = (id) => document.getElementById(id);
const KEYS = ["margin_cm", "creep_cm_s", "creep_brake_s", "creep_tick_cm"];
const S = {
  live: null, liveAge: null,
  liveFlight: null, from: 0, recording: false, // the newest flight file, read a few lines at a time
  pick: "", picked: null,                      // "" = follow the live flight, else a recorded flight
  view: { scale: 1, x: 0, y: 0, auto: true },  // map: px per cm, and the point (cm from takeoff) at the centre
  replay: 1, playing: false,                   // 0..1 through a recorded flight
  trainer: null, llm: null, config: null, flights: [],
  hist: [], camOn: false,
};

async function api(path, opts) {
  const r = await fetch(path, Object.assign({ credentials: "same-origin", cache: "no-store" }, opts || {}));
  let body = null;
  try { body = await r.json(); } catch (e) { body = null; }
  if (!r.ok) throw new Error((body && body.error) || `${r.status} ${r.statusText}`);
  return body;
}
const fmt = (v, d = 0, unit = "") => (v === null || v === undefined || !Number.isFinite(v)) ? "–" : `${Number(v).toFixed(d)}${unit}`;
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
// a post carries X-Codrone: the server takes posts only from this page, and a page on another site can't add it
const post = (path) => api(path, { method: "POST", headers: { "Content-Type": "application/json", "X-Codrone": "1" }, body: "{}" });
function pill(id, text, cls) { const el = $(id); el.textContent = text; el.className = "pill" + (cls ? " " + cls : ""); }
function flightLabel(name) {
  const m = /flight-(\d{4})_(\d\d)_(\d\d)_(\d\d)_(\d\d)_(\d\d)/.exec(name || "");
  return m ? `${m[1]}-${m[2]}-${m[3]} ${m[4]}:${m[5]}:${m[6]}` : (name || "");
}

// flights -----------------------------------------------------------------------------------------------

function newFlight(name) { return { name, header: null, samples: [], legs: [], turns: [], notes: [], origin: null }; }
function addLines(f, lines) {
  for (const o of lines) {
    if (!o || typeof o !== "object") continue;
    if (o.kind === "header") f.header = o;
    else if (o.kind === "sample") {
      f.samples.push(o);
      if (!f.origin && Array.isArray(o.pos)) f.origin = [o.pos[0], o.pos[1]];
    } else if (o.kind === "leg") f.legs.push(o);
    else if (o.kind === "turn") f.turns.push(o);
    else if (o.kind === "note") f.notes.push(o);
  }
}
function rel(f, x, y) { const o = f.origin || [0, 0]; return [x - o[0], y - o[1]]; }
function fence(f) {
  const h = f && f.header && f.header.settings;
  if (h && h.geofence_cm) return h.geofence_cm;
  return S.live && S.live.settings ? S.live.settings.geofence_cm : null;
}
function shown() { return S.pick ? S.picked : S.liveFlight; }
function cutoff(f) {
  // the time up to which a flight is drawn: everything when live, the scrubber's point when replaying
  if (!f || !f.samples.length) return Infinity;
  if (!S.pick) return Infinity;
  const t0 = f.samples[0].t, t1 = f.samples[f.samples.length - 1].t;
  return t0 + (t1 - t0) * S.replay;
}
function speedAt(samples, i) {
  // cm/s over about half a second before sample i
  const b = samples[i];
  if (!b || !Array.isArray(b.pos)) return null;
  for (let j = i - 1; j >= 0; j--) {
    const a = samples[j];
    if (!Array.isArray(a.pos)) continue;
    if (b.t - a.t >= 0.4) return Math.hypot(b.pos[0] - a.pos[0], b.pos[1] - a.pos[1]) / (b.t - a.t);
  }
  return null;
}

// the map ----------------------------------------------------------------------------------------------

const map = $("map");
const ctx = map.getContext("2d");
let W = 0, H = 0;
function sizeCanvas(c) {
  const dpr = window.devicePixelRatio || 1, r = c.getBoundingClientRect();
  const w = Math.max(10, Math.round(r.width * dpr)), h = Math.max(10, Math.round(r.height * dpr));
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  const g = c.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  return [r.width, r.height];
}
// the drone's frame: x forward (up on the map at takeoff), y to the left
const scr = (x, y) => [W / 2 - (y - S.view.y) * S.view.scale, H / 2 - (x - S.view.x) * S.view.scale];

function fit(f) {
  const pts = [];
  const r = fence(f) || 100;
  pts.push([r, r], [-r, -r]);
  if (f) for (const s of f.samples) if (Array.isArray(s.pos)) pts.push(rel(f, s.pos[0], s.pos[1]));
  if (f) for (const leg of f.legs) { const h = hitPoint(f, leg); if (h) pts.push([h[0] + 15, h[1] + 30], [h[0] - 15, h[1] - 30]); }
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const [x, y] of pts) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  const span = Math.max(x1 - x0, 1), spanY = Math.max(y1 - y0, 1);
  S.view.scale = Math.min((H - 60) / span, (W - 60) / spanY);
  S.view.x = (x0 + x1) / 2; S.view.y = (y0 + y1) / 2;
}

function hitPoint(f, leg) {
  // where the front sensor saw something at the end of a leg: ahead of the last measured point, along the leg
  if (leg.front_kind !== "hit" || !Number.isFinite(leg.front) || !Array.isArray(leg.start)) return null;
  const last = (leg.syncs && leg.syncs.length) ? leg.syncs[leg.syncs.length - 1] : null;
  const end = leg.rest ? [leg.rest[1], leg.rest[2]] : (last ? [last[1], last[2]] : null);
  if (!end) return null;
  const from = last ? [last[1], last[2]] : end;
  const dx = end[0] - leg.start[0], dy = end[1] - leg.start[1], n = Math.hypot(dx, dy);
  if (n < 1) return null;
  return rel(f, from[0] + dx / n * leg.front, from[1] + dy / n * leg.front);
}

function drawMap() {
  [W, H] = sizeCanvas(map);
  const f = shown();
  if (S.view.auto) fit(f);
  ctx.clearRect(0, 0, W, H);
  const sc = S.view.scale;
  // grid: 50 cm, every metre a bit brighter
  const step = sc * 50 < 18 ? 100 : 50;
  const [gx0, gy0] = [S.view.x - H / 2 / sc, S.view.y - W / 2 / sc], [gx1, gy1] = [S.view.x + H / 2 / sc, S.view.y + W / 2 / sc];
  ctx.lineWidth = 1;
  for (let x = Math.floor(gx0 / step) * step; x <= gx1; x += step) {
    ctx.strokeStyle = x % 100 === 0 ? "#1d2531" : "#151b24";
    const [, sy] = scr(x, 0); ctx.beginPath(); ctx.moveTo(0, sy); ctx.lineTo(W, sy); ctx.stroke();
  }
  for (let y = Math.floor(gy0 / step) * step; y <= gy1; y += step) {
    ctx.strokeStyle = y % 100 === 0 ? "#1d2531" : "#151b24";
    const [sx] = scr(0, y); ctx.beginPath(); ctx.moveTo(sx, 0); ctx.lineTo(sx, H); ctx.stroke();
  }
  // takeoff point and geofence
  const [ox, oy] = scr(0, 0);
  ctx.strokeStyle = "#3b4656"; ctx.beginPath(); ctx.moveTo(ox - 8, oy); ctx.lineTo(ox + 8, oy); ctx.moveTo(ox, oy - 8); ctx.lineTo(ox, oy + 8); ctx.stroke();
  ctx.fillStyle = "#5b6676"; ctx.font = "11px system-ui"; ctx.fillText("takeoff", ox + 6, oy + 14);
  const r = fence(f);
  if (r) {
    ctx.setLineDash([6, 6]); ctx.strokeStyle = "#3b4656"; ctx.beginPath(); ctx.arc(ox, oy, r * sc, 0, 2 * Math.PI); ctx.stroke(); ctx.setLineDash([]);
    ctx.textAlign = "center"; ctx.fillText(`geofence ${r} cm`, ox, oy - r * sc - 6); ctx.textAlign = "left";
  }
  // scale bar
  ctx.fillStyle = "#8592a3"; ctx.fillRect(W - 20 - 50 * sc, H - 18, 50 * sc, 2); ctx.fillText("50 cm", W - 20 - 50 * sc, H - 24);
  if (!f || !f.samples.length) {
    ctx.fillStyle = "#5b6676"; ctx.font = "14px system-ui"; ctx.textAlign = "center";
    ctx.fillText(S.pick ? "loading…" : "No flight being recorded. Real CoDrone EDU flights show up here as they fly.", W / 2, H / 2 - 40);
    ctx.textAlign = "left";
    return;
  }
  const tMax = cutoff(f);
  // the bot's legs, then the drone's own trail on top
  ctx.lineWidth = 2;
  f.legs.forEach((leg, i) => {
    if (leg.t0 > tMax || !Array.isArray(leg.start)) return;
    const a = scr(...rel(f, leg.start[0], leg.start[1]));
    const endRaw = leg.rest && leg.t <= tMax ? [leg.rest[1], leg.rest[2]] : null;
    ctx.strokeStyle = "rgba(192,132,252,.75)"; ctx.fillStyle = "#c084fc";
    ctx.beginPath(); ctx.arc(a[0], a[1], 3.5, 0, 2 * Math.PI); ctx.fill();
    ctx.fillText(String(i + 1), a[0] + 6, a[1] - 6);
    if (endRaw) {
      const b = scr(...rel(f, endRaw[0], endRaw[1]));
      ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); ctx.setLineDash([]);
      const h = hitPoint(f, leg);
      if (h) {
        const p = scr(h[0], h[1]);
        ctx.fillStyle = "#f87171"; ctx.beginPath(); ctx.arc(p[0], p[1], 5, 0, 2 * Math.PI); ctx.fill();
        ctx.fillText(`${Math.round(leg.front)} cm`, p[0] + 7, p[1] + 4);
      }
    }
  });
  ctx.strokeStyle = "#5cc8ff"; ctx.lineWidth = 2.2; ctx.beginPath();
  let last = null, lastI = -1, started = false;
  f.samples.forEach((s, i) => {
    if (s.t > tMax || !Array.isArray(s.pos)) return;
    const p = scr(...rel(f, s.pos[0], s.pos[1]));
    if (!started) { ctx.moveTo(p[0], p[1]); started = true; } else ctx.lineTo(p[0], p[1]);
    last = s; lastI = i;
  });
  ctx.stroke();
  if (last) {
    const p = scr(...rel(f, last.pos[0], last.pos[1]));
    // heading from the drone's yaw (counter-clockwise, 0 = the way it faced at takeoff)
    if (Number.isFinite(last.yaw)) {
      const yaw = last.yaw * Math.PI / 180, dx = Math.cos(yaw), dy = Math.sin(yaw);
      const front = Number.isFinite(last.front) && last.front < 150 ? last.front : null;
      if (front !== null && last.state === "Flight") {
        const q = scr(...rel(f, last.pos[0] + dx * front, last.pos[1] + dy * front));
        ctx.strokeStyle = "rgba(248,113,113,.55)"; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); ctx.stroke();
        ctx.fillStyle = "#f87171"; ctx.fillRect(q[0] - 3, q[1] - 3, 6, 6);
      }
      const q = scr(...rel(f, last.pos[0] + dx * 22, last.pos[1] + dy * 22));
      ctx.strokeStyle = "#e5f6ff"; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); ctx.stroke();
    }
    ctx.fillStyle = last.state === "Flight" ? "#5cc8ff" : "#8592a3";
    ctx.beginPath(); ctx.arc(p[0], p[1], 7, 0, 2 * Math.PI); ctx.fill();
    ctx.strokeStyle = "#0b0e13"; ctx.lineWidth = 2; ctx.stroke();
    if (S.pick) {
      const t0 = f.samples[0].t;
      $("scrub-t").textContent = `${(last.t - t0).toFixed(1)} s`;
      showSample(f, last, lastI, false);
    }
  }
}

// map interaction
let drag = null;
map.addEventListener("mousedown", (e) => { drag = [e.clientX, e.clientY, S.view.x, S.view.y]; map.style.cursor = "grabbing"; });
window.addEventListener("mouseup", () => { drag = null; map.style.cursor = "grab"; });
window.addEventListener("mousemove", (e) => {
  if (!drag) return;
  S.view.auto = false;
  S.view.y = drag[3] + (e.clientX - drag[0]) / S.view.scale;
  S.view.x = drag[2] + (e.clientY - drag[1]) / S.view.scale;
  drawMap();
});
map.addEventListener("wheel", (e) => { e.preventDefault(); zoom(e.deltaY < 0 ? 1.15 : 1 / 1.15); }, { passive: false });
function zoom(k) { S.view.auto = false; S.view.scale = Math.min(40, Math.max(0.05, S.view.scale * k)); drawMap(); }
$("zoom-in").onclick = () => zoom(1.25);
$("zoom-out").onclick = () => zoom(1 / 1.25);
$("zoom-fit").onclick = () => { S.view.auto = true; drawMap(); };

// replaying a recorded flight
$("scrub").oninput = (e) => { S.replay = e.target.value / 1000; S.playing = false; $("play").textContent = "▶"; drawMap(); };
$("play").onclick = () => {
  S.playing = !S.playing;
  $("play").textContent = S.playing ? "❚❚" : "▶";
  if (S.playing && S.replay >= 1) S.replay = 0;
  let prev = performance.now();
  const f = S.picked;
  const span = f && f.samples.length ? f.samples[f.samples.length - 1].t - f.samples[0].t : 1;
  const tick = (now) => {
    if (!S.playing) return;
    S.replay = Math.min(1, S.replay + (now - prev) / 1000 / Math.max(span, 0.1));
    prev = now;
    $("scrub").value = Math.round(S.replay * 1000);
    drawMap();
    if (S.replay >= 1) { S.playing = false; $("play").textContent = "▶"; return; }
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
};
$("flight-pick").onchange = (e) => pickFlight(e.target.value);
async function pickFlight(name) {
  S.pick = name; S.playing = false; S.view.auto = true; S.replay = 1; $("scrub").value = 1000;
  $("replay").hidden = !name;
  $("flight-pick").value = name;
  if (!name) { S.picked = null; drawMap(); return; }
  S.picked = null; drawMap();
  try {
    const r = await api(`/api/flight?name=${encodeURIComponent(name)}`);
    const f = newFlight(name); addLines(f, r.lines); S.picked = f;
  } catch (e) { S.picked = newFlight(name); }
  $("map-title").textContent = `${flightLabel(name)} (recorded)`;
  drawMap();
}

// the drone ---------------------------------------------------------------------------------------------

function showSample(f, s, i, live) {
  $("t-state").textContent = s.state || "–";
  $("t-batt").textContent = fmt(s.battery, 0, "%");
  $("t-height").textContent = fmt(s.bottom, 0, " cm");
  $("t-front").textContent = !Number.isFinite(s.front) ? "–" : (s.front > 400 ? "clear" : fmt(s.front, 0, " cm"));
  if (Array.isArray(s.pos)) { const [x, y] = rel(f, s.pos[0], s.pos[1]); $("t-dist").textContent = fmt(Math.hypot(x, y), 0, " cm"); }
  $("t-speed").textContent = fmt(speedAt(f.samples, i), 0, " cm/s");
}

function showLive() {
  const L = S.live, age = S.liveAge;
  if (!L) { pill("pill-app", "app not running", ""); pill("pill-drone", "drone –", ""); }
  else if (age < 2.5) pill("pill-app", "app live", "ok");
  else pill("pill-app", age < 60 ? `app quiet ${Math.round(age)} s` : "app not running", age < 60 ? "warn" : "");
  if (L && age < 30) {
    const t = L.telemetry || {};
    const fly = L.flying ? "busy" : (L.connected ? "ok" : "");
    pill("pill-drone", `${L.backend || "drone"}: ${t.state || "?"}${t.battery != null ? " · " + t.battery + "%" : ""}`,
         t.battery != null && t.battery < 30 ? "warn" : fly);
    $("tele-sub").textContent = `${L.backend || ""}${L.demo ? " (demo)" : ""} · updated ${fmt(age, 1)} s ago`;
    const jobs = L.jobs || [];
    const run = jobs.filter((j) => j.state === "running").pop();
    const lastJob = jobs[jobs.length - 1];
    $("t-job").innerHTML = run ? `running <b>${esc(run.label)}</b> (${fmt(run.elapsed_s, 1)} s)`
      : (lastJob ? `last job: ${esc(lastJob.label)}: ${esc(lastJob.state)}${lastJob.error ? " (" + esc(lastJob.error) + ")" : ""}` : "no job");
    if (!S.pick) {
      const f = S.liveFlight;
      const recording = S.recording && f && f.samples.length;
      if (recording) showSample(f, f.samples[f.samples.length - 1], f.samples.length - 1, true);
      else {
        $("t-state").textContent = t.state || "–"; $("t-batt").textContent = fmt(t.battery, 0, "%");
        $("t-height").textContent = fmt(t.bottom_cm, 0, " cm");
        $("t-front").textContent = !Number.isFinite(t.front_cm) ? "–" : (t.front_cm > 400 ? "clear" : fmt(t.front_cm, 0, " cm"));
        $("t-dist").textContent = "–"; $("t-speed").textContent = "–";
      }
    }
  } else if (L) {
    pill("pill-drone", "drone –", ""); $("tele-sub").textContent = "the app isn't sending (no drone connected?)";
  }
}

function pushHist() {
  const L = S.live;
  if (!L || S.liveAge > 3) return;
  const t = L.telemetry || {};
  if (S.hist.length && S.hist[S.hist.length - 1].t === L.t) return;
  const f = S.liveFlight;
  let speed = null;
  if (S.recording && f && f.samples.length) speed = speedAt(f.samples, f.samples.length - 1);
  S.hist.push({ t: L.t, height: t.bottom_cm, front: t.front_cm > 400 ? null : t.front_cm, speed, batt: t.battery });
  const cut = L.t - 120;
  while (S.hist.length && S.hist[0].t < cut) S.hist.shift();
}
function spark(id, key, color, max) {
  const c = $(id), [w, h] = sizeCanvas(c), g = c.getContext("2d");
  g.clearRect(0, 0, w, h);
  const pts = S.hist.filter((p) => Number.isFinite(p[key]));
  if (pts.length < 2) return;
  const t0 = S.hist[0].t, t1 = S.hist[S.hist.length - 1].t, top = max || Math.max(...pts.map((p) => p[key]), 1);
  g.strokeStyle = color; g.lineWidth = 1.6; g.beginPath();
  pts.forEach((p, i) => {
    const x = (p.t - t0) / Math.max(t1 - t0, 1) * (w - 4) + 2, y = h - 3 - Math.min(p[key], top) / top * (h - 8);
    i ? g.lineTo(x, y) : g.moveTo(x, y);
  });
  g.stroke();
  g.fillStyle = "#8592a3"; g.font = "10px system-ui"; g.fillText(fmt(pts[pts.length - 1][key], 0), w - 30, 11);
}
function drawSparks() {
  spark("sp-height", "height", "#5cc8ff", 200); spark("sp-front", "front", "#f87171", 200);
  spark("sp-speed", "speed", "#c084fc", 60); spark("sp-batt", "batt", "#4ade80", 100);
}

async function pollLive() {
  try {
    const f = S.liveFlight;
    const r = await api(`/api/live?flight=${encodeURIComponent(f ? f.name : "")}&from=${S.from}`);
    S.live = r.live; S.liveAge = r.live_age_s;
    if (r.flight) {
      if (!f || f.name !== r.flight.name || r.flight.from === 0) { S.liveFlight = newFlight(r.flight.name); if (!S.pick) S.view.auto = true; }
      addLines(S.liveFlight, r.flight.lines);
      S.from = r.flight.next; S.recording = r.flight.recording;
      if (!S.pick) $("map-title").textContent = `${flightLabel(r.flight.name)}${S.recording ? " · recording now" : " · last flight"}`;
    }
    pushHist(); showLive(); drawSparks();
    if (!S.pick) drawMap();
  } catch (e) { pill("pill-app", "dashboard can't reach its server", "bad"); }
  setTimeout(pollLive, S.recording ? 300 : 800);
}

// the trainer -------------------------------------------------------------------------------------------

function showTrainer() {
  const T = S.trainer;
  if (!T) return;
  if (!T.ok) {
    pill("pill-trainer", T.configured === false ? "no trainer" : "trainer down", T.configured === false ? "" : "bad");
    $("tr-sub").textContent = T.error || ""; $("tr-progress").textContent = T.error || "not reachable"; $("tr-bar").style.width = "0";
    return;
  }
  const st = T.status || {}, m = T.model || {};
  $("tr-sub").textContent = `${st.host || ""} · ${st.workers} workers · about ${Number(st.size || 0).toLocaleString()} simulated explores per training`;
  const p = st.progress || "", g = /training (\d+)\/(\d+)/.exec(p);
  if (st.training) {
    const frac = g ? Number(g[1]) / Number(g[2]) * 0.9 : (/safety/.test(p) ? 0.95 : 0.03);
    $("tr-bar").style.width = `${Math.round(frac * 100)}%`;
    $("tr-progress").textContent = `run ${st.run}: ${p || "starting…"}${st.pending ? " (one more queued)" : ""}`;
    pill("pill-trainer", `training run ${st.run}${g ? " · " + g[1] + "/" + g[2] : ""}`, "busy");
  } else {
    $("tr-bar").style.width = "0";
    $("tr-progress").textContent = `idle · ${(st.learned || []).length} real flight(s) learned, ${(st.stored || []).length} on bebian`;
    pill("pill-trainer", "trainer idle", "ok");
  }
  $("tr-stop").disabled = !st.training; $("tr-train").disabled = !!st.training;
  const lr = st.last_run || {}, box = $("tr-last");
  if (!lr.run) { box.className = "last"; box.innerHTML = "No training run yet."; }
  else if (lr.error) { box.className = "last err"; box.innerHTML = `<div class="why">run ${esc(lr.run)} failed</div><div class="vs">${esc(lr.error)}</div>`; }
  else if (lr.stopped) { box.className = "last kept"; box.innerHTML = `<div class="why">run ${esc(lr.run)} stopped: nothing changed</div>`; }
  else {
    box.className = "last " + (lr.accepted ? "used" : "kept");
    const changes = Array.isArray(lr.changes) ? lr.changes : [];
    box.innerHTML = `<div class="why">run ${esc(lr.run)}: ${lr.accepted ? "used" : "not used"} · ${esc(lr.reason)}${lr.took_s ? ` · ${fmt(lr.took_s, 0)} s` : ""}</div>
      <div class="vs">before: ${esc(lr.before)}<br>trained: ${esc(lr.after)}</div>
      ${changes.length ? `<div class="vs">changed: ${esc(changes.join(", "))}</div>` : ""}`;
  }
  const trained = st.trained || m.trained || {}, inUse = (S.live && S.liveAge < 30 && S.live.settings) || {};
  $("tr-settings").innerHTML = KEYS.map((k) => {
    const stock = T.stock[k], tr = trained[k], use = inUse[k], lim = T.limits[k] || [];
    return `<tr><td>${k}</td><td>${fmt(stock, 2)}</td><td class="${tr !== undefined && tr !== stock ? "changed" : ""}">${tr === undefined ? "–" : fmt(tr, 2)}</td>
      <td>${use === undefined ? "–" : fmt(use, 2)}</td><td class="lim">${fmt(lim[0], 0)}–${fmt(lim[1], 0)}</td></tr>`;
  }).join("");
  const e = m.estimates || {}, r = m.rates || {};
  const est = (k, d, unit, what) => e[k] ? `<tr><td>${what}</td><td>${fmt(e[k].value, d)}${unit} ± ${fmt(e[k].se, d)} <small class="no">(${esc(e[k].n)})</small></td></tr>` : "";
  const rate = (k, what) => r[k] ? `<tr><td>${what}</td><td>${fmt(r[k].value * 100, 1)}% <small class="no">(${esc(r[k].hits)} of ${esc(r[k].total)})</small></td></tr>` : "";
  $("tr-flights").textContent = m.flights ? `· ${m.flights.length} flight(s)` : "";
  $("tr-model").innerHTML = est("stick_cm_s", 0, " cm/s", "speed at full stick") + est("coast_s", 2, " s", "slide after a stop")
    + rate("stop_loss", "stops lost") + rate("range_dropout", "sensor replies lost") + est("range_noise_cm", 1, " cm", "front jitter")
    + (m.fastest_cm_s ? `<tr><td>fastest real creep</td><td>${fmt(m.fastest_cm_s, 1)} cm/s <small class="no">(training cap ${fmt(Math.min(35, 1.2 * m.fastest_cm_s), 1)})</small></td></tr>` : "");
  const icon = { flight: "✈️", training: "🧠", trained: "✅", error: "⚠️", up: "🟢", stopped: "⏹", reset: "↺" };
  $("events").innerHTML = (T.events || []).slice().reverse().map((ev) => {
    let sub = "";
    if (ev.kind === "flight" && ev.report) sub = ev.report.slice(1, 6).join("\n");
    if (ev.kind === "trained" && ev.before) sub = `before:  ${ev.before}\ntrained: ${ev.after}`;
    const ic = ev.kind === "trained" && !ev.accepted ? "➖" : (icon[ev.kind] || "•");
    return `<li>${ic} <time>${esc((ev.t || "").slice(5, 16))}</time>${esc(ev.text)}${sub ? `<div class="sub">${esc(sub)}</div>` : ""}</li>`;
  }).join("") || "<li class='no'>nothing yet</li>";
}
async function pollTrainer() {
  try { S.trainer = await api("/api/trainer"); showTrainer(); } catch (e) { pill("pill-trainer", "trainer ?", "warn"); }
  setTimeout(pollTrainer, S.trainer && S.trainer.status && S.trainer.status.training ? 1500 : 4000);
}
$("tr-train").onclick = async () => {
  if (!confirm("Train on bebian now, with the settings the app sent last?")) return;
  try { await post("/api/trainer/train"); } catch (e) { alert(e.message); }
  pollTrainerOnce();
};
$("tr-stop").onclick = async () => {
  try { await post("/api/trainer/stop"); } catch (e) { alert(e.message); }
  pollTrainerOnce();
};
async function pollTrainerOnce() { try { S.trainer = await api("/api/trainer"); showTrainer(); } catch (e) { /* next poll */ } }

// the LLM, the flights list, the camera ------------------------------------------------------------------

async function pollLlm() {
  try {
    const L = await api("/api/llm");
    if (!L.ok) pill("pill-llm", "LLM down", "bad");
    else if (!L.models.length) pill("pill-llm", "LLM up (idle)", "ok");
    else {
      const cpu = L.models.filter((m) => (m.vram || 0) < (m.size || 0));
      pill("pill-llm", cpu.length ? `LLM on CPU (${cpu[0].name})` : `LLM on GPU (${L.models[0].name})`, cpu.length ? "warn" : "ok");
    }
  } catch (e) { pill("pill-llm", "LLM ?", "warn"); }
  setTimeout(pollLlm, 5000);
}
async function pollFlights() {
  try {
    S.flights = await api("/api/flights");
    $("flights").innerHTML = S.flights.map((f) => `<tr data-name="${esc(f.name)}"><td>${esc(flightLabel(f.name))}</td><td>${fmt(f.kb, 0)} kB</td>
      <td class="${f.on_trainer ? "yes" : "no"}">${f.on_trainer ? "✓" : "not yet"}</td><td class="${f.learned ? "yes" : "no"}">${f.learned ? "✓" : "–"}</td><td>view</td></tr>`).join("")
      || "<tr><td colspan='5' class='no'>no real flights recorded yet</td></tr>";
    for (const tr of document.querySelectorAll("#flights tr[data-name]")) tr.onclick = () => { pickFlight(tr.dataset.name); window.scrollTo({ top: 0, behavior: "smooth" }); };
    const sel = $("flight-pick");
    sel.innerHTML = `<option value="">live</option>` + S.flights.map((f) => `<option value="${esc(f.name)}">${esc(flightLabel(f.name))}</option>`).join("");
    sel.value = S.pick;
  } catch (e) { /* next time */ }
  setTimeout(pollFlights, 10000);
}
async function loadConfig() {
  try { S.config = await api("/api/config"); } catch (e) { S.config = null; }
  const cam = S.config && S.config.camera;
  if (!cam) {
    pill("pill-cam", "no camera", "");
    $("cam-toggle").disabled = true; $("cam-snap").disabled = true;
    $("cam-msg").innerHTML = "No camera set up. Start the dashboard with <code>--camera /dev/video0</code> (a webcam) or a phone camera's URL.";
  } else {
    $("cam-src").textContent = cam.source; pill("pill-cam", "camera off", "");
  }
}
function camera(on) {
  S.camOn = on;
  const img = $("cam");
  $("cam-toggle").textContent = on ? "stop camera" : "start camera";
  if (on) {
    $("cam-msg").textContent = "starting the camera…"; $("cam-box").style.display = "flex";
    img.onload = () => { img.style.display = "block"; $("cam-box").style.display = "none"; pill("pill-cam", "camera live", "ok"); };
    img.onerror = async () => {
      img.style.display = "none"; $("cam-box").style.display = "flex";
      let why = "the camera gave no picture";
      try { const c = await api("/api/config"); why = (c.camera && c.camera.error) || why; } catch (e) { /* keep */ }
      $("cam-msg").textContent = why; pill("pill-cam", "camera error", "bad"); S.camOn = false; $("cam-toggle").textContent = "start camera";
    };
    img.src = `/camera.mjpg?t=${Date.now()}`;
  } else {
    img.removeAttribute("src"); img.style.display = "none";
    $("cam-box").style.display = "flex"; $("cam-msg").textContent = "Camera off."; pill("pill-cam", "camera off", "");
  }
}
$("cam-toggle").onclick = () => camera(!S.camOn);
$("cam-snap").onclick = () => window.open(`/camera.jpg?t=${Date.now()}`, "_blank");

setInterval(() => { $("clock").textContent = new Date().toLocaleTimeString(); }, 1000);
window.addEventListener("resize", () => { drawMap(); drawSparks(); });
loadConfig(); pollLive(); pollTrainer(); pollLlm(); pollFlights();
const preset = new URLSearchParams(location.search).get("flight");  // a link to one recorded flight
if (preset) pickFlight(preset);
