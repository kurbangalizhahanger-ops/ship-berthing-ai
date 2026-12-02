// visualization/instruments.js
// Canvas bridge instruments in the style of conning displays: heading tape,
// rudder angle indicator, rate-of-turn indicator, engine order telegraph,
// thruster indicators, docking speed display and an environment dial.
// They only DISPLAY recorded (or kinematically derived) values.

const C = {
  face: null, tick: "#94a3b8", tickHi: "#64748b", ink: "#0f172a", amber: "#d97706",
  port: "#dc2626", stbd: "#16a34a", needle: "#0f172a", dim: "#e2e8f0", wind: "#334155", current: "#0e9fb5",
};
const LABEL = '500 10px "Geist", system-ui, sans-serif';
const NUM = '500 10px "Geist Mono", ui-monospace, monospace';
const rad = (d) => (d * Math.PI) / 180;

function prep(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return null;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  if (C.face) { ctx.fillStyle = C.face; ctx.fillRect(0, 0, w, h); }
  return [ctx, w, h];
}

// ---------------------------------------------------------------- heading tape
export function headingTape(canvas, hdg, cog) {
  const p = prep(canvas); if (!p) return;
  const [ctx, w, h] = p;
  const span = 60, pxPerDeg = w / span, cx = w / 2;
  ctx.font = NUM; ctx.textAlign = "center";
  const base = h * 0.62;
  for (let d = Math.floor(hdg - span / 2); d <= hdg + span / 2; d++) {
    const x = cx + (d - hdg) * pxPerDeg;
    const dd = ((d % 360) + 360) % 360;
    const major = dd % 10 === 0;
    if (dd % 5 !== 0) continue;
    ctx.strokeStyle = major ? C.tickHi : C.tick; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x, base); ctx.lineTo(x, base - (major ? 12 : 6)); ctx.stroke();
    if (major) {
      ctx.fillStyle = C.ink;
      const lab = { 0: "N", 90: "E", 180: "S", 270: "W" }[dd] ?? String(dd).padStart(3, "0");
      ctx.fillText(lab, x, base - 16);
    }
  }
  // course over ground marker
  if (cog !== null && Number.isFinite(cog)) {
    let d = ((cog - hdg + 540) % 360) - 180;
    d = Math.max(-span / 2, Math.min(span / 2, d));
    const x = cx + d * pxPerDeg;
    ctx.fillStyle = "#4fb3c8";
    ctx.beginPath(); ctx.moveTo(x, base + 2); ctx.lineTo(x - 5, base + 10); ctx.lineTo(x + 5, base + 10); ctx.closePath(); ctx.fill();
    ctx.font = LABEL; ctx.fillText("COG", x, base + 20);
  }
  // lubber line
  ctx.strokeStyle = C.amber; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(cx, 2); ctx.lineTo(cx, base + 2); ctx.stroke();
}

// ---------------------------------------------------------------- rudder angle
export function rudderIndicator(canvas, actualDeg, cmdDeg, maxDeg = 35) {
  const p = prep(canvas); if (!p) return;
  const [ctx, w, h] = p;
  const cx = w / 2, cy = h * 0.18, R = Math.min(w * 0.46, h * 0.78);
  const toA = (deg) => Math.PI / 2 + rad(-deg * (60 / maxDeg));   // 0 deg -> straight down, +stbd -> right
  // sectors: port (left, red) and starboard (right, green)
  ctx.lineWidth = 6;
  ctx.strokeStyle = C.port; ctx.beginPath(); ctx.arc(cx, cy, R, toA(0), toA(-maxDeg)); ctx.stroke();
  ctx.strokeStyle = C.stbd; ctx.beginPath(); ctx.arc(cx, cy, R, toA(maxDeg), toA(0)); ctx.stroke();
  ctx.lineWidth = 1; ctx.strokeStyle = C.tickHi; ctx.fillStyle = C.ink; ctx.font = NUM; ctx.textAlign = "center";
  for (let d = -maxDeg; d <= maxDeg; d += 5) {
    const a = toA(d), r0 = R - 9, r1 = d % 10 === 0 || Math.abs(d) === maxDeg ? R - 15 : R - 11;
    ctx.beginPath(); ctx.moveTo(cx + r0 * Math.cos(a), cy + r0 * Math.sin(a)); ctx.lineTo(cx + r1 * Math.cos(a), cy + r1 * Math.sin(a)); ctx.stroke();
    if (Math.abs(d) % 10 === 0) {                     // label 0/10/20/30 only (35 is the stop: tick only)
      const rl = R - 23;
      ctx.fillText(String(Math.abs(d)), cx + rl * Math.cos(a), cy + rl * Math.sin(a) + 3);
    }
  }
  // command marker (triangle on the rim)
  const ac = toA(Math.max(-maxDeg, Math.min(maxDeg, cmdDeg)));
  ctx.fillStyle = C.amber;
  ctx.beginPath();
  ctx.moveTo(cx + (R + 1) * Math.cos(ac), cy + (R + 1) * Math.sin(ac));
  ctx.lineTo(cx + (R + 8) * Math.cos(ac + 0.06), cy + (R + 8) * Math.sin(ac + 0.06));
  ctx.lineTo(cx + (R + 8) * Math.cos(ac - 0.06), cy + (R + 8) * Math.sin(ac - 0.06));
  ctx.closePath(); ctx.fill();
  // needle (actual)
  const a = toA(actualDeg);
  ctx.strokeStyle = C.needle; ctx.lineWidth = 2.5;
  ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + (R - 4) * Math.cos(a), cy + (R - 4) * Math.sin(a)); ctx.stroke();
  ctx.fillStyle = C.needle; ctx.beginPath(); ctx.arc(cx, cy, 3.5, 0, 2 * Math.PI); ctx.fill();
  ctx.font = LABEL; ctx.fillStyle = C.port; ctx.textAlign = "left"; ctx.fillText("PORT", 4, h - 4);
  ctx.fillStyle = C.stbd; ctx.textAlign = "right"; ctx.fillText("STBD", w - 4, h - 4);
}

// ---------------------------------------------------------------- rate of turn
export function rotIndicator(canvas, rotDegMin, range = 30) {
  const p = prep(canvas); if (!p) return;
  const [ctx, w, h] = p;
  const cx = w / 2, cy = h * 0.92, R = Math.min(w * 0.44, h * 0.82);
  const toA = (v) => -Math.PI / 2 + rad(Math.max(-range, Math.min(range, v)) * (70 / range));
  ctx.lineWidth = 5;
  ctx.strokeStyle = C.port; ctx.beginPath(); ctx.arc(cx, cy, R, toA(-range), toA(0)); ctx.stroke();
  ctx.strokeStyle = C.stbd; ctx.beginPath(); ctx.arc(cx, cy, R, toA(0), toA(range)); ctx.stroke();
  ctx.lineWidth = 1; ctx.strokeStyle = C.tickHi; ctx.fillStyle = C.ink; ctx.font = NUM; ctx.textAlign = "center";
  for (let v = -range; v <= range; v += 10) {
    const a = toA(v);
    ctx.beginPath(); ctx.moveTo(cx + (R - 8) * Math.cos(a), cy + (R - 8) * Math.sin(a)); ctx.lineTo(cx + (R - 14) * Math.cos(a), cy + (R - 14) * Math.sin(a)); ctx.stroke();
    ctx.fillText(String(Math.abs(v)), cx + (R - 22) * Math.cos(a), cy + (R - 22) * Math.sin(a) + 3);
  }
  const a = toA(rotDegMin);
  ctx.strokeStyle = C.needle; ctx.lineWidth = 2.5;
  ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + (R - 4) * Math.cos(a), cy + (R - 4) * Math.sin(a)); ctx.stroke();
  ctx.font = LABEL; ctx.fillStyle = C.tick; ctx.textAlign = "left"; ctx.fillText("°/min", 4, 12);
}

// ---------------------------------------------------------------- engine telegraph
// engine orders as fractions of maximum thrust; only some are labelled so the text never collides
const ORDERS = [[1.0, "FULL"], [0.66, "HALF"], [0.4, ""], [0.2, ""], [0, "STOP"], [-0.2, ""], [-0.4, ""], [-0.66, "HALF"], [-1.0, "FULL"]];
export function telegraph(canvas, actualFrac, cmdFrac) {
  const p = prep(canvas); if (!p) return;
  const [ctx, w, h] = p;
  const top = 6, bot = h - 6, bx = w * 0.5, bw = 12;
  const Y = (f) => top + (1 - (Math.max(-1, Math.min(1, f)) + 1) / 2) * (bot - top);
  ctx.fillStyle = C.dim; ctx.fillRect(bx - bw / 2, top, bw, bot - top);
  // fill from STOP to actual
  ctx.fillStyle = actualFrac >= 0 ? C.stbd : C.port;
  const y0 = Y(0), y1 = Y(actualFrac);
  ctx.fillRect(bx - bw / 2 + 2, Math.min(y0, y1), bw - 4, Math.abs(y1 - y0));
  ctx.font = LABEL; ctx.textAlign = "right";
  for (const [f, lab] of ORDERS) {
    const y = Y(f);
    ctx.strokeStyle = f === 0 ? C.tickHi : C.tick; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(bx - bw / 2 - 4, y); ctx.lineTo(bx - bw / 2, y); ctx.stroke();
    if (lab) { ctx.fillStyle = f === 0 ? C.ink : C.tick; ctx.fillText(lab, bx - bw / 2 - 6, y + 3); }
  }
  ctx.textAlign = "left"; ctx.fillStyle = C.tick;
  ctx.fillText("AHEAD", bx + bw / 2 + 6, top + 8); ctx.fillText("ASTERN", bx + bw / 2 + 6, bot - 2);
  // command pointer
  const yc = Y(cmdFrac);
  ctx.fillStyle = C.amber;
  ctx.beginPath(); ctx.moveTo(bx + bw / 2 + 1, yc); ctx.lineTo(bx + bw / 2 + 8, yc - 4); ctx.lineTo(bx + bw / 2 + 8, yc + 4); ctx.closePath(); ctx.fill();
}

// ---------------------------------------------------------------- thrusters
export function thrusters(canvas, bowFrac, sternFrac, bowCmd, sternCmd) {
  const p = prep(canvas); if (!p) return;
  const [ctx, w, h] = p;
  const rows = [["BOW", bowFrac, bowCmd, h * 0.32], ["STERN", sternFrac, sternCmd, h * 0.76]];
  const cx = w / 2 + 10, half = w / 2 - 22;
  for (const [lab, f, cmd, y] of rows) {
    ctx.fillStyle = C.dim; ctx.fillRect(cx - half, y - 5, 2 * half, 10);
    const len = Math.max(-1, Math.min(1, f)) * half;
    ctx.fillStyle = f >= 0 ? C.stbd : C.port;
    ctx.fillRect(Math.min(cx, cx + len), y - 3, Math.abs(len), 6);
    ctx.strokeStyle = C.tickHi; ctx.beginPath(); ctx.moveTo(cx, y - 8); ctx.lineTo(cx, y + 8); ctx.stroke();
    const xc = cx + Math.max(-1, Math.min(1, cmd)) * half;
    ctx.fillStyle = C.amber; ctx.beginPath(); ctx.moveTo(xc, y - 6); ctx.lineTo(xc - 4, y - 12); ctx.lineTo(xc + 4, y - 12); ctx.closePath(); ctx.fill();
    ctx.font = LABEL; ctx.fillStyle = C.ink; ctx.textAlign = "left"; ctx.fillText(lab, 3, y + 3);
    ctx.font = NUM; ctx.fillStyle = C.ink; ctx.textAlign = "right";
    ctx.fillText(`${f < -0.01 ? "◂ " : ""}${Math.round(Math.abs(f) * 100)}%${f > 0.01 ? " ▸" : ""}`, cx + half, y - 9);
  }
  ctx.font = LABEL; ctx.fillStyle = C.port; ctx.textAlign = "left"; ctx.fillText("◂ PORT", cx - half, h - 2);
  ctx.fillStyle = C.stbd; ctx.textAlign = "right"; ctx.fillText("STBD ▸", cx + half, h - 2);
}

// ---------------------------------------------------------------- docking speed (vectors)
// Ship outline with longitudinal speed at the centre and transverse speeds at bow and stern.
export function dockingSpeed(canvas, u, vBow, vStern) {
  const p = prep(canvas); if (!p) return;
  const [ctx, w, h] = p;
  const cx = w * 0.42, top = 10, bot = h - 10, hw = 8;
  ctx.strokeStyle = C.tickHi; ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(cx, top); ctx.lineTo(cx + hw, top + 14); ctx.lineTo(cx + hw, bot); ctx.lineTo(cx - hw, bot); ctx.lineTo(cx - hw, top + 14); ctx.closePath(); ctx.stroke();
  const arrow = (x0, y0, dx, dy, col) => {
    const L = Math.hypot(dx, dy); if (L < 1) return;
    ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x0 + dx, y0 + dy); ctx.stroke();
    const ux = dx / L, uy = dy / L;
    ctx.beginPath(); ctx.moveTo(x0 + dx, y0 + dy); ctx.lineTo(x0 + dx - 6 * ux + 3.5 * uy, y0 + dy - 6 * uy - 3.5 * ux);
    ctx.lineTo(x0 + dx - 6 * ux - 3.5 * uy, y0 + dy - 6 * uy + 3.5 * ux); ctx.closePath(); ctx.fill();
  };
  const sc = (v, max, px) => Math.max(-1, Math.min(1, v / max)) * px;
  arrow(cx, (top + bot) / 2, 0, -sc(u, 2.0, (bot - top) / 2 - 6), C.amber);           // longitudinal (ahead up)
  arrow(cx + hw, top + 16, sc(vBow, 0.3, w * 0.36), 0, vBow > 0 ? C.stbd : C.port);  // transverse at bow
  arrow(cx + hw, bot - 6, sc(vStern, 0.3, w * 0.36), 0, vStern > 0 ? C.stbd : C.port);
  ctx.font = NUM; ctx.fillStyle = C.ink; ctx.textAlign = "left";
  ctx.fillText(`${(vBow * 100).toFixed(0)}`, w - 34, top + 20);
  ctx.fillText(`${(vStern * 100).toFixed(0)}`, w - 34, bot - 2);
  ctx.font = LABEL; ctx.fillStyle = C.tick; ctx.fillText("cm/s", w - 34, (top + bot) / 2 + 3);
  ctx.textAlign = "left"; ctx.fillStyle = C.amber; ctx.font = NUM; ctx.fillText(`${u.toFixed(2)}`, 3, (top + bot) / 2 + 3);
}

// ---------------------------------------------------------------- environment dial
export function envDial(canvas, windFromDeg, windKn, curToDeg, curKn) {
  const p = prep(canvas); if (!p) return;
  const [ctx, w, h] = p;
  const cx = w / 2, cy = h / 2, R = Math.min(w, h) / 2 - 10;
  ctx.strokeStyle = C.tick; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.arc(cx, cy, R, 0, 2 * Math.PI); ctx.stroke();
  for (let d = 0; d < 360; d += 30) {
    const a = rad(d - 90);
    ctx.beginPath(); ctx.moveTo(cx + R * Math.cos(a), cy + R * Math.sin(a)); ctx.lineTo(cx + (R - (d % 90 ? 4 : 8)) * Math.cos(a), cy + (R - (d % 90 ? 4 : 8)) * Math.sin(a)); ctx.stroke();
  }
  ctx.font = LABEL; ctx.fillStyle = C.tickHi; ctx.textAlign = "center";
  ctx.fillText("N", cx, cy - R + 18);
  const arrowTo = (bearing, len, col, dashed) => {           // bearing = direction the arrow points (toward)
    const a = rad(bearing - 90);
    const x0 = cx - Math.cos(a) * len / 2, y0 = cy - Math.sin(a) * len / 2;
    const x1 = cx + Math.cos(a) * len / 2, y1 = cy + Math.sin(a) * len / 2;
    ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = 2.5; ctx.setLineDash(dashed ? [4, 3] : []);
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke(); ctx.setLineDash([]);
    ctx.beginPath(); ctx.moveTo(x1, y1);
    ctx.lineTo(x1 - 8 * Math.cos(a) + 4 * Math.sin(a), y1 - 8 * Math.sin(a) - 4 * Math.cos(a));
    ctx.lineTo(x1 - 8 * Math.cos(a) - 4 * Math.sin(a), y1 - 8 * Math.sin(a) + 4 * Math.cos(a)); ctx.closePath(); ctx.fill();
  };
  if (windKn > 0.01) arrowTo(windFromDeg + 180, R * 1.5, C.wind, false);
  if (curKn > 0.01) arrowTo(curToDeg, R * 1.1, C.current, true);
  if (windKn <= 0.01 && curKn <= 0.01) { ctx.font = LABEL; ctx.fillStyle = C.tick; ctx.fillText("CALM", cx, cy + 4); }
}
