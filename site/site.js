// site/site.js
// Fills the landing page from the result files in data/results (no numbers are hard-coded)
// and animates a recorded test episode in the hero plan view.

const RES = "data/results/";
const TRAJ = "data/trajectories/";
const COL = { PPO: "#2a78d6", PID: "#eb6834" };

const pct = (x) => (x == null || Number.isNaN(x) ? "–" : `${Math.round(100 * x)}%`);
const ms = (x) => (x == null || Number.isNaN(x) ? "–" : `${x.toFixed(3)} m/s`);
const m1 = (x) => (x == null || Number.isNaN(x) ? "–" : `${x.toFixed(1)} m`);

async function getJSON(p) { try { const r = await fetch(p); return r.ok ? r.json() : null; } catch { return null; } }
async function getCSV(p) {
  try {
    const r = await fetch(p); if (!r.ok) return null;
    const [head, ...rows] = (await r.text()).trim().split(/\r?\n/);
    const keys = splitCSV(head);
    return rows.map((line) => Object.fromEntries(splitCSV(line).map((v, i) => [keys[i], isNaN(+v) || v === "" ? v : +v])));
  } catch { return null; }
}

// RFC-4180-style split: commas inside double quotes do not separate fields (some labels contain commas)
function splitCSV(line) {
  const out = []; let cur = "", q = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (q) { if (ch === '"' && line[i + 1] === '"') { cur += '"'; i++; } else if (ch === '"') q = false; else cur += ch; }
    else if (ch === '"') q = true; else if (ch === ",") { out.push(cur); cur = ""; } else cur += ch;
  }
  out.push(cur);
  return out;
}

function setK(key, text) { document.querySelectorAll(`[data-k="${key}"]`).forEach((el) => { el.textContent = text; }); }

function bars(target, rows, max, fmt) {
  const el = document.querySelector(`[data-bars="${target}"]`);
  if (!el) return;
  el.innerHTML = rows.map((r) => r.group ? `<div class="bar-group">${r.group}</div>` : `
    <div class="bar-row"><span class="who"><i class="dot ${r.cls === "pid" ? "pid" : "ppo"}"></i>${r.name}</span>
      <div class="bar-track"><div class="bar-fill ${r.cls}" data-w="${Math.max(2, Math.min(100, 100 * r.v / max))}"></div></div>
      <span class="bar-val">${fmt(r.v)}</span></div>`).join("");
  requestAnimationFrame(() => el.querySelectorAll(".bar-fill").forEach((b) => { b.style.width = `${b.dataset.w}%`; }));
}

async function fillNumbers() {
  const [head, summ, seeds, abl, man, conf] = await Promise.all([
    getJSON(RES + "headline.json"), getCSV(RES + "summary.csv"), getJSON(RES + "seed_variance.json"),
    getJSON(RES + "reward_ablation.json"), getJSON(RES + "milestone2/manoeuvre_summary.json"), getJSON(RES + "confirmatory.json")]);
  if (!head || !summ) return;
  const ind = head.in_distribution, uns = head.unseen, rob = head.robustness;
  const nScen = new Set(summ.map((r) => r.scenario)).size;
  setK("n_scenarios", String(nScen));
  setK("n_episodes", String(nScen * head.episodes_per_scenario));   // pairs: each seed run once by each controller
  setK("steps", head.model_timesteps ? `${(head.model_timesteps / 1e6).toFixed(2)} M` : "several million");
  if (man) setK("imo", `${man.imo_within_count} of ${man.imo_total_count} criteria met`);
  const sr = (sid, c) => summ.find((r) => r.scenario === sid && r.controller === c)?.success_rate;
  for (const sid of ["S8", "R2", "R3"]) for (const c of ["PPO", "PID"]) setK(`${sid}.${c}`, pct(sr(sid, c)));

  const ablRun = abl?.ablation_runs?.[0];
  const pidMed = ind.PID.impact_speed_median_iqr?.[0];
  bars("success_in", [
    { name: "PPO", cls: "ppo", v: ind.PPO.success_rate },
    ...(ablRun ? [{ name: "PPO*", cls: "abl", v: ablRun.test_success_rate }] : []),
    { name: "PID", cls: "pid", v: ind.PID.success_rate }], 1, pct);
  bars("impact_median", [
    { name: "PPO", cls: "ppo", v: ind.PPO.impact_speed_median_iqr?.[0] },
    ...(ablRun ? [{ name: "PPO*", cls: "abl", v: ablRun.test_median_impact_speed }] : []),
    { name: "PID", cls: "pid", v: pidMed }], 0.15, ms);
  bars("pos_err", [
    { name: "PPO", cls: "ppo", v: ind.PPO.position_error_successful[0] },
    ...(ablRun ? [{ name: "PPO*", cls: "abl", v: ablRun.test_mean_position_error_success }] : []),
    { name: "PID", cls: "pid", v: ind.PID.position_error_successful[0] }], 10, m1);
  const ablG = ablRun?.groups || {};
  bars("ood", [
    { group: "Unseen conditions" },
    { name: "PPO", cls: "ppo", v: uns.PPO.success_rate },
    ...(ablG.unseen ? [{ name: "PPO*", cls: "abl", v: ablG.unseen.success_rate }] : []),
    { name: "PID", cls: "pid", v: uns.PID.success_rate },
    { group: "Robustness tests" },
    { name: "PPO", cls: "ppo", v: rob.PPO.success_rate },
    ...(ablG.robustness ? [{ name: "PPO*", cls: "abl", v: ablG.robustness.success_rate }] : []),
    { name: "PID", cls: "pid", v: rob.PID.success_rate }], 1, pct);

  if (ablRun) {
    setK("abl.success", pct(ablRun.test_success_rate));
    setK("abl.impact", ms(ablRun.test_median_impact_speed));
    setK("abl.base_impact", ms(abl.baseline_run.test_median_impact_speed));
    setK("abl.ratio", pidMed ? `${(ablRun.test_median_impact_speed / pidMed).toFixed(1)}×` : "–");
  }
  setK("pid.impact", ms(pidMed));
  if (seeds) { setK("seed.min", pct(seeds.success_min)); setK("seed.max", pct(seeds.success_max)); }

  const pidWins = ind.PID.success_rate >= ind.PPO.success_rate;
  document.getElementById("answer").innerHTML =
    `<b>Short answer: ${pidWins ? "not with the default reward" : "yes, in success rate"}.</b> Inside the training range the tuned PID succeeded in ${pct(ind.PID.success_rate)} of episodes and PPO in ${pct(ind.PPO.success_rate)}. ` +
    `The PID also touched the quay more gently and stopped closer to the target. ` +
    (seeds ? `Retraining PPO with other random seeds gave ${pct(seeds.success_min)}–${pct(seeds.success_max)} success, so one run is not the whole story. ` : "") +
    (ablRun ? `A reward that pays for precision brought PPO* level with the PID on success (${pct(ablRun.test_success_rate)} in range` +
      (ablG.unseen ? `, ${pct(ablG.unseen.success_rate)} vs ${pct(uns.PID.success_rate)} in unseen conditions, ${pct(ablG.robustness.success_rate)} vs ${pct(rob.PID.success_rate)} in robustness tests` : "") +
      `), but the PID still touched about ${pidMed ? (ablRun.test_median_impact_speed / pidMed).toFixed(0) : "two"} times more gently and stopped closer to the target.` : "") +
    (conf ? (() => { const g = conf.PPOstar_vs_PID.groups; return ` Because that reward was designed after looking at test failures, both were re-tested on ${conf.episodes_per_scenario} brand-new seeds per scenario: PPO* ${pct(g.in_distribution.PPO.success_rate)} vs PID ${pct(g.in_distribution.PID.success_rate)} in range, ${pct(g.unseen.PPO.success_rate)} vs ${pct(g.unseen.PID.success_rate)} unseen, ${pct(g.robustness.PPO.success_rate)} vs ${pct(g.robustness.PID.success_rate)} robustness.`; })() : "");
}

// --------------------------------------------------------------- hero animation
async function hero() {
  const canvas = document.getElementById("hero-canvas");
  const [ppo, pid] = await Promise.all([getJSON(TRAJ + "S1_PPO_s0.json"), getJSON(TRAJ + "S1_PID_s0.json")]);
  if (!ppo || !pid) return;
  document.getElementById("hero-caption").textContent = `${ppo.metadata.scenario_label} · test seed ${ppo.metadata.random_seed} · ×40 speed`;
  const docs = { PPO: ppo, PID: pid };
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const tEnd = Math.max(ppo.samples.t.at(-1), pid.samples.t.at(-1));
  let t0 = performance.now();

  function frame(now) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    // map: North up, extent x -520..60, y -110..40 (rotated so the approach runs left->right reads better: North -> right)
    const xMin = -500, xMax = 70, yMin = -95, yMax = 14;
    const sc = Math.min(w / (xMax - xMin), h / (yMax - yMin));
    const ox = (w - sc * (xMax - xMin)) / 2, oy = (h - sc * (yMax - yMin)) / 2;
    const P = (x, y) => [ox + (x - xMin) * sc, oy + (y - yMin) * sc];   // North -> right, East -> down
    ctx.clearRect(0, 0, w, h);
    const g = ctx.createLinearGradient(0, 0, 0, h); g.addColorStop(0, "#e3eff4"); g.addColorStop(1, "#d5e7ee");
    ctx.fillStyle = g; ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = "rgba(15,23,42,0.06)"; ctx.lineWidth = 1;
    for (let x = -500; x <= 50; x += 50) { const [a] = P(x, 0); ctx.beginPath(); ctx.moveTo(a, 0); ctx.lineTo(a, h); ctx.stroke(); }
    // quay (East side = bottom)
    const [, qy] = P(0, 0);
    ctx.fillStyle = "#cfd6dd"; ctx.fillRect(0, qy, w, h - qy);
    ctx.fillStyle = "#b7c0c9"; ctx.fillRect(0, qy, w, 3);
    for (let x = -480; x <= 60; x += 15) { const [a] = P(x, 0); ctx.fillStyle = "#334155"; ctx.fillRect(a - 1.5, qy - 2, 3, 3); }
    // berth box
    const [bx0, by0] = P(-60, -16), [bx1, by1] = P(60, 0);
    ctx.fillStyle = "rgba(22,163,74,0.12)"; ctx.fillRect(bx0, by0, bx1 - bx0, by1 - by0);
    ctx.setLineDash([4, 3]); ctx.strokeStyle = "#16a34a"; ctx.strokeRect(bx0, by0, bx1 - bx0, by1 - by0); ctx.setLineDash([]);

    const simT = reduce ? tEnd : (((now - t0) / 1000) * 40) % (tEnd + 60);
    for (const c of ["PID", "PPO"]) {
      const s = docs[c].samples;
      let n = s.t.findIndex((t) => t > simT); if (n < 0) n = s.t.length;
      ctx.strokeStyle = COL[c]; ctx.lineWidth = 2; ctx.setLineDash(c === "PID" ? [6, 4] : []);
      ctx.globalAlpha = 0.25; ctx.beginPath();
      s.t.forEach((_, i) => { const [a, b] = P(s.x[i], s.y[i]); i ? ctx.lineTo(a, b) : ctx.moveTo(a, b); }); ctx.stroke();
      ctx.globalAlpha = 1; ctx.beginPath();
      for (let i = 0; i < n; i++) { const [a, b] = P(s.x[i], s.y[i]); i ? ctx.lineTo(a, b) : ctx.moveTo(a, b); }
      ctx.stroke(); ctx.setLineDash([]);
      const i = Math.max(0, n - 1);
      const [cx, cy] = P(s.x[i], s.y[i]);
      ctx.save(); ctx.translate(cx, cy); ctx.rotate(s.psi[i]);   // North is to the right, East down: heading rotates clockwise like the compass
      const L = 100 * sc, B = Math.max(16 * sc, 5);
      ctx.beginPath(); ctx.moveTo(L / 2, 0); ctx.lineTo(L / 2 - L * 0.18, B / 2); ctx.lineTo(-L / 2, B / 2); ctx.lineTo(-L / 2, -B / 2); ctx.lineTo(L / 2 - L * 0.18, -B / 2); ctx.closePath();
      ctx.fillStyle = COL[c]; ctx.shadowColor = "rgba(15,23,42,0.25)"; ctx.shadowBlur = 6; ctx.fill(); ctx.restore();
    }
    ctx.fillStyle = "#475569"; ctx.font = '11px "Geist Mono", monospace';
    ctx.fillText(`t = ${Math.min(simT, tEnd).toFixed(0)} s`, 12, 20);
    ctx.fillText("QUAY", 12, h - 10);
    ctx.fillText("N →", w - 40, 20);
    if (!reduce) requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

fillNumbers();
hero();
