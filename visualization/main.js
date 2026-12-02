// visualization/main.js
// Loads data/trajectories/manifest.json and replays recorded trajectories.
// The viewer only interpolates between recorded samples for smooth playback;
// it never simulates physics or computes experimental results.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { CSS2DObject, CSS2DRenderer } from "three/addons/renderers/CSS2DRenderer.js";
import { FOG_COLOR, SUN_DIR, buildHarbor, nedToWorld } from "./harbor.js";
import { createShip } from "./ship.js";
import { drawCharts, drawPlanView } from "./plots.js";
import { envDial } from "./instruments.js";
import { buildConning, derive, overallStatus, renderDocking, renderOutcome, updateConning } from "./telemetry.js";

const DATA_DIR = "../data/trajectories/";
const COLORS = { PPO: 0x3987e5, PID: 0xd95926 };
const $ = (id) => document.getElementById(id);

// ------------------------------------------------------------------ scene
const viewport = $("viewport");
function webglAvailable() {
  try { const c = document.createElement("canvas"); return !!(window.WebGLRenderingContext && (c.getContext("webgl2") || c.getContext("webgl"))); }
  catch (e) { return false; }
}
if (!webglAvailable()) {
  viewport.innerHTML = '<p class="nowebgl">WebGL is not available in this browser, so the 3D view cannot be shown. ' +
    'The recorded data, plan view and charts still load in the side panel. Try a current desktop Chrome, Edge or Firefox.</p>';
  throw new Error("WebGL not available");
}
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 0.62;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.domElement.className = "webgl";
viewport.prepend(renderer.domElement);
const labelRenderer = new CSS2DRenderer();
labelRenderer.domElement.className = "labels";
viewport.appendChild(labelRenderer.domElement);

const scene = new THREE.Scene();
scene.fog = new THREE.Fog(FOG_COLOR, 700, 2200);
const camera = new THREE.PerspectiveCamera(42, 1, 1, 20000);
const controls = new OrbitControls(camera, labelRenderer.domElement);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI * 0.47;
controls.minDistance = 40;
controls.maxDistance = 1600;
if (new URLSearchParams(location.search).has("debug")) window.__viewer = { camera, controls, scene, renderer, labelRenderer, seek: (t) => { simTime = t; updateFrame(0); }, setView: (v) => { view = v; } };
scene.add(new THREE.HemisphereLight(0xdbe8f5, 0x3a4a52, 1.4));
const sun = new THREE.DirectionalLight(0xfff1dc, 2.6);
sun.position.copy(SUN_DIR).multiplyScalar(800);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -400, right: 400, top: 400, bottom: -400, near: 10, far: 2500 });
sun.target.position.set(0, 0, 200);
scene.add(sun, sun.target);

let harbor = null;
const ships = {}, labels = {};
for (const c of ["PPO", "PID"]) {
  ships[c] = createShip(COLORS[c]);
  scene.add(ships[c].group, ships[c].wake.mesh);
  const div = document.createElement("div");
  div.className = `ship-label ${c.toLowerCase()}`;
  div.textContent = c;
  labels[c] = new CSS2DObject(div);
  labels[c].position.set(0, 30, 30);
  ships[c].group.add(labels[c]);
}
const tracks = { PPO: null, PID: null };
// small direction markers on the water just off the berth (the compass HUD is the primary indicator)
const windArrow3D = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), nedToWorld(110, -45, 22), 20, 0xe8e6df, 6, 4);
const currentArrow3D = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), nedToWorld(110, -45, 1.5), 20, 0x39c2d7, 6, 4);
scene.add(windArrow3D, currentArrow3D);

function resize() {
  const w = viewport.clientWidth, h = viewport.clientHeight;
  renderer.setSize(w, h, false);
  labelRenderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(viewport);

// ------------------------------------------------------------------ state
let manifest = null;
const docs = { PPO: null, PID: null };
let simTime = 0, playing = false, speed = 10, view = "follow";
const finished = { PPO: false, PID: false };

function activeControllers() {
  const v = $("controller-select").value;
  return v === "both" ? ["PPO", "PID"] : [v];
}

// ------------------------------------------------------------- data loading
async function loadJSON(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return r.json();
}

async function init() {
  try {
    manifest = await loadJSON(DATA_DIR + "manifest.json");
  } catch (e) {
    $("status-chip").textContent = "DATA NOT FOUND";
    $("docking").innerHTML = `<p class="result-note">Could not load <code>${DATA_DIR}manifest.json</code>.
      Serve the repository root over HTTP (e.g. <code>python -m http.server</code>) and open /visualization/.</p>`;
    return;
  }
  // older manifests (one episode per scenario) have no seed fields: treat them as seed index 0
  for (const t of manifest.trajectories) { t.seed_index ??= 0; t.seed ??= "–"; }
  const ids = [...new Set(manifest.trajectories.map((t) => t.scenario_id))];
  const first = {};
  await Promise.all(ids.map(async (id) => {
    const t = manifest.trajectories.find((x) => x.scenario_id === id);
    first[id] = await loadJSON(DATA_DIR + t.file);
  }));
  const windLabel = (d) => { const e = d.metadata.environment; return e.wind_speed_kn < 0.01 ? "Calm" : `${e.wind_speed_kn.toFixed(0)} kn from ${e.wind_direction_deg.toFixed(0)}°`; };
  const curLabel = (d) => { const e = d.metadata.environment; return e.current_speed_kn < 0.01 ? "None" : `${e.current_speed_kn.toFixed(1)} kn toward ${e.current_direction_deg.toFixed(0)}°`; };
  const scen = ids.map((id) => ({ id, label: manifest.trajectories.find((x) => x.scenario_id === id).scenario_label,
    wind: windLabel(first[id]), current: curLabel(first[id]) }));
  fillSelect($("wind-select"), ["Any", ...new Set(scen.map((s) => s.wind))]);
  fillSelect($("current-select"), ["Any", ...new Set(scen.map((s) => s.current))]);
  const refreshScenarios = () => {
    // cascading filters: the current list only offers values that exist for the chosen wind,
    // so every combination the user can pick has at least one recorded scenario
    const w = $("wind-select").value;
    const prevC = $("current-select").value;
    const currents = [...new Set(scen.filter((s) => w === "Any" || s.wind === w).map((s) => s.current))];
    fillSelect($("current-select"), ["Any", ...currents]);
    $("current-select").value = currents.includes(prevC) ? prevC : "Any";
    const c = $("current-select").value;
    const list = scen.filter((s) => (w === "Any" || s.wind === w) && (c === "Any" || s.current === c));
    const sel = $("scenario-select");
    const prev = sel.value;
    sel.innerHTML = list.length ? list.map((s) => `<option value="${s.id}">${s.id} · ${s.label}</option>`).join("")
      : `<option value="">No recorded scenario for this combination</option>`;
    if (list.some((s) => s.id === prev)) sel.value = prev;
    if (!sel.value) return;
    fillSeeds(sel.value);
    loadScenario(sel.value);
  };
  $("wind-select").onchange = refreshScenarios;
  $("current-select").onchange = refreshScenarios;
  $("scenario-select").onchange = () => { fillSeeds($("scenario-select").value); loadScenario($("scenario-select").value); };
  $("seed-select").onchange = () => loadScenario($("scenario-select").value);
  harbor = buildHarbor(scene, first[ids[0]].metadata.berth);
  refreshScenarios();
}

function fillSeeds(id) {
  const seeds = [...new Set(manifest.trajectories.filter((t) => t.scenario_id === id).map((t) => t.seed_index))].sort((a, b) => a - b);
  const sel = $("seed-select");
  const prev = sel.value;
  sel.innerHTML = seeds.map((k) => {
    const s = manifest.trajectories.find((t) => t.scenario_id === id && t.seed_index === k);
    const res = ["PPO", "PID"].map((c) => {
      const e = manifest.trajectories.find((t) => t.scenario_id === id && t.seed_index === k && t.controller === c);
      return e ? `${c} ${e.outcome === "success" ? "✔" : "✖"}` : "";
    }).join(" · ");
    return `<option value="${k}">seed ${s.seed} — ${res}</option>`;
  }).join("");
  if (seeds.map(String).includes(prev)) sel.value = prev;
}

function fillSelect(sel, values) {
  sel.innerHTML = values.map((v) => `<option>${v}</option>`).join("");
}

let loadToken = 0;
async function loadScenario(id) {
  const token = ++loadToken;          // a newer call supersedes this one (avoids races between selectors)
  playing = false;
  for (const c of ["PPO", "PID"]) {
    docs[c] = null;
    if (tracks[c]) { scene.remove(tracks[c].full, tracks[c].done); tracks[c] = null; }
  }
  if (!id) { updateFrame(0); return; }
  const k = Number($("seed-select").value || 0);
  const loaded = {};
  await Promise.all(["PPO", "PID"].map(async (c) => {
    const entry = manifest.trajectories.find((t) => t.scenario_id === id && t.controller === c && t.seed_index === k);
    if (entry) loaded[c] = await loadJSON(DATA_DIR + entry.file);
  }));
  if (token !== loadToken) return;
  for (const c of ["PPO", "PID"]) docs[c] = loaded[c] || null;
  if (!docs.PPO && !docs.PID) { updateFrame(0); return; }
  for (const c of ["PPO", "PID"]) if (docs[c]) tracks[c] = makeTrack(docs[c], COLORS[c], c === "PID");
  const d = docs.PPO || docs.PID;
  setDirectionIndicators(d.metadata.environment);
  $("scenario-note").textContent = `${d.metadata.scenario_id} · ${d.metadata.scenario_label} · seed ${d.metadata.random_seed}`;
  resetPlayback();
}

function makeTrack(doc, color, dashed) {
  const s = doc.samples;
  const pts = s.t.map((_, i) => nedToWorld(s.x[i], s.y[i], 1.5));
  const geo = new THREE.BufferGeometry().setFromPoints(pts);
  const mk = (opacity) => dashed
    ? new THREE.LineDashedMaterial({ color, dashSize: 6, gapSize: 4, transparent: true, opacity })
    : new THREE.LineBasicMaterial({ color, transparent: true, opacity });
  const full = new THREE.Line(geo, mk(0.3));
  full.computeLineDistances();
  const done = new THREE.Line(geo.clone(), mk(1));
  done.computeLineDistances();
  scene.add(full, done);
  return { full, done };
}

function setDirectionIndicators(env) {
  const windTo = env.wind_direction_deg + 180;        // wind is "from"; arrows show where air goes
  const curTo = env.current_direction_deg;            // current is "toward"
  envDial($("env-dial"), env.wind_direction_deg, env.wind_speed_kn, env.current_direction_deg, env.current_speed_kn);
  const deg3 = (d) => String(Math.round(d)).padStart(3, "0") + "°";
  $("env-readout").innerHTML =
    `<div>Wind <b>${env.wind_speed_kn < 0.01 ? "calm" : env.wind_speed_kn.toFixed(0) + " kn"}</b>${env.wind_speed_kn < 0.01 ? "" : " from " + deg3(env.wind_direction_deg)}</div>` +
    `<div>Current <b>${env.current_speed_kn < 0.01 ? "none" : env.current_speed_kn.toFixed(1) + " kn"}</b>${env.current_speed_kn < 0.01 ? "" : " toward " + deg3(env.current_direction_deg)}</div>`;
  const dir = (deg) => { const r = (deg * Math.PI) / 180; return nedToWorld(Math.cos(r), Math.sin(r), 0).normalize(); };
  windArrow3D.visible = env.wind_speed_kn > 0.01;
  currentArrow3D.visible = env.current_speed_kn > 0.01;
  windArrow3D.setDirection(dir(windTo));
  currentArrow3D.setDirection(dir(curTo));
  windArrow3D.setLength(12 + 1.2 * env.wind_speed_kn, 6, 4);
  currentArrow3D.setLength(12 + 12 * env.current_speed_kn, 6, 4);
}

// ------------------------------------------------------------- interpolation
function sampleAt(doc, t) {
  const s = doc.samples, T = s.t, n = T.length;
  if (t >= T[n - 1]) return rowAt(s, n - 1);
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (T[mid] <= t) lo = mid; else hi = mid; }
  const a = (t - T[lo]) / (T[hi] - T[lo] || 1);
  const out = {};
  for (const k of Object.keys(s)) {
    const v0 = s[k][lo], v1 = s[k][hi];
    if (v0 === null || v1 === null) { out[k] = v0; continue; }
    if (k === "psi") { let d = v1 - v0; d = Math.atan2(Math.sin(d), Math.cos(d)); out[k] = v0 + a * d; }
    else out[k] = v0 + a * (v1 - v0);
  }
  return out;
}
function rowAt(s, i) { const o = {}; for (const k of Object.keys(s)) o[k] = s[k][i]; return o; }
function duration() {
  const ends = activeControllers().filter((c) => docs[c]).map((c) => docs[c].samples.t.at(-1));
  return ends.length ? Math.max(...ends) : 1;
}

// ------------------------------------------------------------- playback UI
function resetPlayback() {
  simTime = 0; playing = false;
  for (const c of ["PPO", "PID"]) ships[c].wake.reset();
  updateFrame(0);
  setView(view);
}
$("btn-start").onclick = () => { if (simTime >= duration()) resetPlayback(); playing = true; };
$("btn-pause").onclick = () => { playing = false; };
$("btn-reset").onclick = resetPlayback;
$("speed-select").onchange = (e) => { speed = Number(e.target.value); };
$("controller-select").onchange = () => updateFrame(0);
$("show-ppo-track").onchange = () => updateFrame(0);
$("show-pid-track").onchange = () => updateFrame(0);
$("scrub").oninput = (e) => {
  playing = false;
  simTime = (Number(e.target.value) / 1000) * duration();
  for (const c of ["PPO", "PID"]) ships[c].wake.reset();
  updateFrame(0);
};
document.querySelectorAll(".view-buttons button").forEach((b) => {
  b.onclick = () => {
    document.querySelectorAll(".view-buttons button").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    setView(b.dataset.view);
  };
});
window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") return;
  if (e.code === "Space") { e.preventDefault(); playing ? (playing = false) : $("btn-start").click(); }
  if (e.key === "r") resetPlayback();
});

function setView(v) {
  view = v;
  if (v === "overview") { camera.position.set(-330, 250, 470); controls.target.set(-30, 0, 220); }
  if (v === "berth") { camera.position.set(-150, 85, 70); controls.target.set(-8, 0, 0); }
  if (v === "follow") {
    const c = activeControllers().find((x) => docs[x]);
    if (c) { const p = ships[c].group.position; controls.target.copy(p); camera.position.set(p.x - 150, 95, p.z + 160); }
  }
  controls.update();
}

const current = {};
function updateFrame(frameDt) {
  const act = activeControllers();
  const entries = [];
  for (const c of ["PPO", "PID"]) {
    const on = act.includes(c) && docs[c];
    ships[c].group.visible = !!on;
    ships[c].wake.mesh.visible = !!on;
    labels[c].visible = !!on;
    if (tracks[c]) {
      const show = !!on && $(c === "PPO" ? "show-ppo-track" : "show-pid-track").checked;
      tracks[c].full.visible = show; tracks[c].done.visible = show;
    }
    current[c] = null;
    if (!on) { finished[c] = false; continue; }
    const s = sampleAt(docs[c], simTime);
    current[c] = s;
    ships[c].setState(s, docs[c].metadata.ship, frameDt, playing);
    const T = docs[c].samples.t;
    finished[c] = simTime >= T.at(-1);
    let idx = T.findIndex((t) => t > simTime); if (idx < 0) idx = T.length;
    tracks[c].done.geometry.setDrawRange(0, Math.max(idx, 1));
    const d = derive(s, docs[c].metadata);
    entries.push({ name: c, cls: c.toLowerCase(), d, doc: docs[c] });
  }
  for (const c of ["PPO", "PID"]) {
    const e = entries.find((x) => x.name === c);
    updateConning(c, current[c], e ? e.d : null, docs[c] ? docs[c].metadata : null, !!e);
  }
  renderDocking($("docking"), entries);
  renderOutcome($("outcome"), entries, finished);
  const [txt, cls] = overallStatus(entries, finished);
  const chip = $("status-chip");
  chip.textContent = txt; chip.className = "status " + cls;
  $("scrub").value = String(Math.round((simTime / duration()) * 1000));
  $("clock").textContent = `${simTime.toFixed(0).padStart(3, "0")} s`;
  const showTrack = { PPO: $("show-ppo-track").checked, PID: $("show-pid-track").checked };
  const active = Object.fromEntries(["PPO", "PID"].map((c) => [c, act.includes(c) ? docs[c] : null]));
  drawPlanView($("planview"), active, current, simTime, showTrack);
  drawCharts($("chart-dist"), $("chart-speed"), active, simTime);
}

// ------------------------------------------------------------- render loop
const clock = new THREE.Clock();
let sceneClock = 0;
let uiTimer = 0;
function loop() {
  const dt = Math.min(clock.getDelta(), 0.1);
  sceneClock += dt * (playing ? speed : 1);      // port traffic follows the playback speed
  if (playing) {
    simTime += dt * speed;
    if (simTime >= duration()) { simTime = duration(); playing = false; }
  }
  uiTimer += dt;
  if (playing || uiTimer > 0.3) { updateFrame(dt); uiTimer = 0; }
  if (view === "follow") {
    const c = activeControllers().find((x) => docs[x]);
    if (c) {
      const p = ships[c].group.position;
      const delta = p.clone().sub(controls.target);
      controls.target.add(delta.multiplyScalar(0.08));
      camera.position.add(delta);
    }
  }
  if (harbor) harbor.update(clock.elapsedTime, sceneClock);
  controls.update();
  renderer.render(scene, camera);
  labelRenderer.render(scene, camera);
  requestAnimationFrame(loop);
}
// segmented controls drive the (hidden) selects that the rest of the code listens to
document.querySelectorAll(".seg[data-target]").forEach((seg) => {
  const target = $(seg.dataset.target);
  seg.querySelectorAll("button").forEach((b) => {
    b.addEventListener("click", () => {
      seg.querySelectorAll("button").forEach((x) => x.setAttribute("aria-checked", String(x === b)));
      target.value = b.dataset.value;
      target.dispatchEvent(new Event("change"));
    });
  });
});
$("drawer-toggle").addEventListener("click", () => {
  const open = $("drawer").hidden;
  $("drawer").hidden = !open;
  $("drawer-toggle").setAttribute("aria-expanded", String(open));
  updateFrame(0);
});

resize();
buildConning($("conning"), ["PPO", "PID"]);
init();
loop();
