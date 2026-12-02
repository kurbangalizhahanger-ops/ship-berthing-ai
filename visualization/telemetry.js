// visualization/telemetry.js
// Turns a recorded sample into bridge readouts, and renders the docking-aid,
// result and conning panels. Only rigid-body kinematics of the RECORDED state are
// derived here (bow/stern position and velocity); no experimental result is computed.
import { dockingSpeed, headingTape, rotIndicator, rudderIndicator, telegraph, thrusters } from "./instruments.js";

const KN = 1 / 0.514444;
const deg = (r) => (r * 180) / Math.PI;
const wrap360 = (d) => ((d % 360) + 360) % 360;
const f = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toFixed(d));

// Kinematics of a hull point at body position (px forward, py starboard)
function pointState(s, px, py) {
  const c = Math.cos(s.psi), sn = Math.sin(s.psi);
  const east = s.y + px * sn + py * c;                       // earth East of the point
  const vEast = (s.u - s.r * py) * sn + (s.v + s.r * px) * c; // earth East velocity of the point
  return { gap: -east, vToQuay: vEast };                      // fender line is y = 0
}

export function derive(s, meta) {
  const L = meta.ship.length_m, B = meta.ship.beam_m;
  const bow = pointState(s, L / 2, B / 2), stern = pointState(s, -L / 2, B / 2);
  const sog = Math.hypot(s.u, s.v);
  return {
    hdg: wrap360(deg(s.psi)),
    cog: sog > 0.05 ? wrap360(deg(s.psi + Math.atan2(s.v, s.u))) : null,
    sog, rot: deg(s.r) * 60,                                  // deg/min
    bow, stern,
    vBowBody: s.v + s.r * (L / 2), vSternBody: s.v - s.r * (L / 2),
    alongErr: s.x - meta.berth.target.x,
  };
}

// colour class of an approach speed against the same closing-speed profile used in the reward
function spdClass(v, gap) {
  if (v <= 0.005) return "away";
  const allowed = 0.10 + 0.02 * Math.max(gap, 0);
  return v <= allowed ? "ok" : v <= 1.5 * allowed ? "caution" : "alarm";
}

export function renderDocking(el, entries) {
  el.innerHTML = entries.filter((e) => e.d).map((e) => {
    const cell = (lab, p) => {
      const pct = Math.max(0, Math.min(1, p.gap / 60)) * 100;
      return `<div class="dock-cell"><div class="lbl">${lab}</div>
        <div class="dist">${f(Math.max(p.gap, 0), 1)}<small>m</small></div>
        <div class="spd ${spdClass(p.vToQuay, p.gap)}">${p.vToQuay >= 0 ? "" : "−"}${f(Math.abs(p.vToQuay) * 100, 0)}<small>cm/s</small></div>
        <div class="dock-bar"><i style="width:${pct}%"></i></div></div>`;
    };
    return `<div class="dock-card"><div class="dock-h"><span class="name"><i class="dot ${e.cls}"></i>${e.name}</span>
      <span class="meta">along ${f(e.d.alongErr, 1)} m</span></div>
      <div class="dock-grid">${cell("Bow", e.d.bow)}${cell("Stern", e.d.stern)}</div></div>`;
  }).join("") || `<div class="result-note">No controller selected.</div>`;
}

export function renderOutcome(el, entries, finished) {
  const blocks = entries.filter((e) => e.doc).map((e) => {
    const o = e.doc.outcome;
    if (!finished[e.name]) {
      return `<div class="result"><div class="result-h"><span class="name"><i class="dot ${e.cls}"></i>${e.name}</span><span class="verdict run">In progress</span></div></div>`;
    }
    const ok = o.outcome === "success";
    const env = e.doc.metadata.berth.envelope;
    const rows = [];
    if (o.lateral_impact_speed !== undefined && o.lateral_impact_speed !== null) {
      const row = (lab, val, lim, unit, d) => `<div class="result-row"><span>${lab}</span><b class="${Math.abs(val) > lim ? "fail" : ""}">${f(val, d)} ${unit} <span class="lim">/ ${lim}</span></b></div>`;
      rows.push(row("Lateral speed", o.lateral_impact_speed, env.lateral_speed_max_ms, "m/s", 3));
      rows.push(row("Longitudinal speed", o.longitudinal_impact_speed, env.longitudinal_speed_max_ms, "m/s", 3));
      rows.push(row("Position error", Math.abs(o.position_error), env.position_tol_m, "m", 1));
      rows.push(row("Heading error", Math.abs(deg(o.heading_error)), env.heading_tol_deg, "°", 1));
      if (o.fender_energy_kJ !== undefined && o.fender_energy_kJ !== null)
        rows.push(`<div class="result-row"><span>Fender energy</span><b>${f(o.fender_energy_kJ, 0)} kJ</b></div>`);
    }
    rows.push(`<div class="result-row"><span>Time</span><b>${f(o.time, 0)} s</b></div>`);
    const label = ok ? "Berthed" : ({ hard_contact: "Collision", timeout: "Timeout", out_of_bounds: "Left area", sim_error: "Error" }[o.outcome] || o.outcome);
    return `<div class="result"><div class="result-h"><span class="name"><i class="dot ${e.cls}"></i>${e.name}</span><span class="verdict ${ok ? "ok" : "bad"}">${label}</span></div>${rows.join("")}</div>`;
  });
  el.innerHTML = blocks.join("") +
    `<p class="result-note">Value / limit of the safe-berthing envelope for this one recorded test episode. Statistics over 50 episodes per scenario are in the report.</p>`;
}

export function overallStatus(entries, finished) {
  const docs = entries.filter((e) => e.doc);
  if (!docs.length) return ["No data", ""];
  if (!docs.every((e) => finished[e.name])) return ["Approaching", "run"];
  return docs.every((e) => e.doc.outcome.outcome === "success") ? ["All berthed", "ok"] : ["See result", "bad"];
}

// ---------------------------------------------------------------- conning rows
const INSTRUMENTS = [["hdg", "Heading"], ["rot", "Rate of turn"], ["rud", "Rudder"], ["eng", "Engine"], ["thr", "Thrusters"], ["dock", "Docking speed"]];

export function buildConning(container, names) {
  container.innerHTML = names.map((n) => `
    <div class="conn-row" id="row-${n}">
      <div class="conn-id"><div class="tag ${n.toLowerCase()}">${n}</div><div class="sub">${n === "PPO" ? "Reinforcement learning" : "Cascade PID"}</div></div>
      ${INSTRUMENTS.map(([k, lab]) => `<div class="inst"><div class="inst-h">${lab}<b id="${n}-${k}-v"></b></div><canvas id="${n}-${k}"></canvas></div>`).join("")}
      <div class="inst data"><div class="inst-h">Navigation data</div><div class="data-block" id="${n}-data"></div></div>
    </div>`).join("");
}

export function updateConning(name, s, d, meta, visible) {
  const row = document.getElementById(`row-${name}`);
  if (!row) return;
  if (document.getElementById("drawer")?.hidden) return;      // nothing to draw while the drawer is closed
  row.classList.toggle("off", !visible || !s);
  if (!visible || !s) return;
  const $ = (k) => document.getElementById(`${name}-${k}`);
  const txt = (k, t) => { $(k + "-v").textContent = t; };
  headingTape($("hdg"), d.hdg, d.cog); txt("hdg", `${f(d.hdg, 1)}°`);
  rotIndicator($("rot"), d.rot); txt("rot", `${d.rot >= 0 ? "S" : "P"} ${f(Math.abs(d.rot), 1)}`);
  const rud = deg(s.rudder), rudCmd = deg(s.rudder_cmd);
  rudderIndicator($("rud"), rud, rudCmd, meta.ship.max_rudder_deg); txt("rud", `${rud >= 0 ? "S" : "P"} ${f(Math.abs(rud), 1)}°`);
  const thrFrac = s.thrust >= 0 ? s.thrust / meta.ship.max_thrust_ahead_N : s.thrust / meta.ship.max_thrust_astern_N;
  telegraph($("eng"), thrFrac, s.engine_cmd); txt("eng", `${f(s.thrust / 1000, 0)} kN`);
  thrusters($("thr"), s.bow_thrust / meta.ship.max_bow_thrust_N, s.stern_thrust / meta.ship.max_stern_thrust_N, s.bow_cmd, s.stern_cmd);
  txt("thr", `${f(s.bow_thrust / 1000, 0)} / ${f(s.stern_thrust / 1000, 0)} kN`);
  dockingSpeed($("dock"), s.u, d.vBowBody, d.vSternBody); txt("dock", `${f(d.sog * KN, 1)} kn`);
  const env = meta.environment;
  $("data").innerHTML = [
    ["POS N / E", `${f(s.x, 1)} / ${f(s.y, 1)} m`],
    ["DIST BERTH", `${f(s.distance, 1)} m`],
    ["SOG / COG", `${f(d.sog, 2)} m/s / ${d.cog === null ? "–" : f(d.cog, 0) + "°"}`],
    ["u / v", `${f(s.u, 2)} / ${f(s.v, 3)} m/s`],
    ["YAW r", `${f(deg(s.r), 3)} °/s`],
    ["WIND", `${f(s.wind_speed * KN, 1)} kn / ${f(env.wind_direction_deg, 0)}°`],
    ["CURRENT", `${f(env.current_speed_kn, 2)} kn → ${f(env.current_direction_deg, 0)}°`],
  ].map(([k, v]) => `<span>${k}</span><b>${v}</b>`).join("");
}
