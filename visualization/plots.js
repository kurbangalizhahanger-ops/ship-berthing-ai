// visualization/plots.js
// 2-D canvas instruments: radar-style plan view and two time-series charts.
// Everything drawn here is recorded data (positions, distance, speed); the
// charts only re-plot the samples, they do not compute results.

const COL = { PPO: "#2a78d6", PID: "#eb6834" };
const INK = "#0f172a", MUTED = "#64748b", GRID = "rgba(15,23,42,0.07)", QUAY = "#cbd5e1", ZONE = "#16a34a";

function setup(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return [ctx, w, h];
}

function idxAt(T, t) { let i = T.findIndex((x) => x > t); return i < 0 ? T.length : i; }

// ---------------------------------------------------------------- plan view
// x North up, y East right. Extent chosen to cover all start positions and the berth.
export function drawPlanView(canvas, docs, current, t, showTrack) {
  if (!canvas || !canvas.clientWidth) return;
  const [ctx, w, h] = setup(canvas);
  const yMin = -150, yMax = 25, xMin = -580, xMax = 70;
  const sc = Math.min((w - 16) / (yMax - yMin), (h - 26) / (xMax - xMin));
  const ox = 8 + ((w - 16) - sc * (yMax - yMin)) / 2, oy = 18;
  const P = (x, y) => [ox + (y - yMin) * sc, oy + (xMax - x) * sc];

  ctx.fillStyle = "#f8fafc";
  ctx.fillRect(0, 0, w, h);
  // 50 m grid
  ctx.strokeStyle = GRID; ctx.lineWidth = 1;
  for (let x = -550; x <= 50; x += 50) { const [a, b] = P(x, yMin), [c, d] = P(x, yMax); ctx.beginPath(); ctx.moveTo(a, b); ctx.lineTo(c, d); ctx.stroke(); }
  for (let y = -150; y <= 0; y += 50) { const [a, b] = P(xMin, y), [c, d] = P(xMax, y); ctx.beginPath(); ctx.moveTo(a, b); ctx.lineTo(c, d); ctx.stroke(); }
  // quay
  const [qx0, qy0] = P(xMax, 0), [, qy1] = P(xMin, 0);
  ctx.fillStyle = QUAY; ctx.fillRect(qx0, qy0, w - qx0, qy1 - qy0);
  // berth zone (ship-sized box +/- 10 m)
  const [zx, zy] = P(60, -16), [zx2, zy2] = P(-60, 0);
  ctx.strokeStyle = ZONE; ctx.setLineDash([3, 2]); ctx.strokeRect(zx, zy, zx2 - zx, zy2 - zy); ctx.setLineDash([]);

  for (const c of ["PID", "PPO"]) {
    const d = docs[c];
    if (!d) continue;
    const s = d.samples, n = idxAt(s.t, t);
    if (showTrack[c]) {
      ctx.strokeStyle = COL[c]; ctx.lineWidth = 1.5; ctx.setLineDash(c === "PID" ? [4, 3] : []);
      ctx.globalAlpha = 0.3; trace(ctx, s, s.t.length, P); ctx.globalAlpha = 1; trace(ctx, s, n, P);
      ctx.setLineDash([]);
    }
    const cur = current[c];
    if (cur) drawHull(ctx, cur, P, sc, COL[c]);
  }
  // north arrow + scale bar
  ctx.fillStyle = INK; ctx.font = "600 10px Geist, system-ui, sans-serif"; ctx.textAlign = "center";
  ctx.fillText("N", 14, 12);
  ctx.beginPath(); ctx.moveTo(14, 14); ctx.lineTo(10, 24); ctx.lineTo(18, 24); ctx.closePath(); ctx.fill();
  const [s0x, s0y] = P(xMin + 10, yMin + 10), len = 100 * sc;
  ctx.strokeStyle = INK; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(s0x, s0y); ctx.lineTo(s0x + len, s0y); ctx.stroke();
  ctx.textAlign = "left"; ctx.fillStyle = MUTED; ctx.fillText("100 m", s0x, s0y - 4);

}

function trace(ctx, s, n, P) {
  if (n < 2) return;
  ctx.beginPath();
  for (let i = 0; i < n; i++) { const [a, b] = P(s.x[i], s.y[i]); i ? ctx.lineTo(a, b) : ctx.moveTo(a, b); }
  ctx.stroke();
}

function drawHull(ctx, st, P, sc, color) {
  const [cx, cy] = P(st.x, st.y);
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(st.psi);                     // canvas: +rotation is clockwise, like heading
  const l = 100 * sc, b = Math.max(16 * sc, 3);
  ctx.beginPath();
  ctx.moveTo(0, -l / 2); ctx.lineTo(b / 2, -l / 2 + l * 0.18); ctx.lineTo(b / 2, l / 2); ctx.lineTo(-b / 2, l / 2); ctx.lineTo(-b / 2, -l / 2 + l * 0.18);
  ctx.closePath();
  ctx.fillStyle = color; ctx.globalAlpha = 0.9; ctx.fill(); ctx.globalAlpha = 1;
  ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1; ctx.stroke();
  ctx.restore();
}

// ---------------------------------------------------------------- charts
export function drawCharts(distCanvas, speedCanvas, docs, t) {
  chart(distCanvas, docs, t, (s, i) => s.distance[i], "Distance to berth [m]", 0);
  chart(speedCanvas, docs, t, (s, i) => Math.hypot(s.u[i], s.v[i]), "Speed over ground [m/s]", 0);
}

function chart(canvas, docs, t, f, title, yFloor) {
  if (!canvas || !canvas.clientWidth) return;
  const [ctx, w, h] = setup(canvas);
  const list = ["PPO", "PID"].filter((c) => docs[c]);
  if (!list.length) return;
  const tMax = Math.max(...list.map((c) => docs[c].samples.t.at(-1)));
  let yMax = 0;
  for (const c of list) { const s = docs[c].samples; for (let i = 0; i < s.t.length; i++) yMax = Math.max(yMax, f(s, i)); }
  yMax = niceCeil(yMax);
  const L = 34, R = 6, T = 16, B = 16;
  const X = (v) => L + (v / tMax) * (w - L - R), Y = (v) => T + (1 - (v - yFloor) / (yMax - yFloor)) * (h - T - B);
  ctx.font = "10px \"Geist Mono\", ui-monospace, monospace";
  ctx.fillStyle = MUTED; ctx.textAlign = "left"; ctx.fillText(title, 2, 10);
  ctx.strokeStyle = GRID; ctx.lineWidth = 1;
  for (let k = 0; k <= 2; k++) {
    const v = yFloor + (k / 2) * (yMax - yFloor);
    ctx.beginPath(); ctx.moveTo(L, Y(v)); ctx.lineTo(w - R, Y(v)); ctx.stroke();
    ctx.fillStyle = MUTED; ctx.textAlign = "right"; ctx.fillText(fmt(v), L - 4, Y(v) + 3);
  }
  ctx.textAlign = "center"; ctx.fillText(`${Math.round(tMax)} s`, w - R - 12, h - 3); ctx.fillText("0", L, h - 3);
  for (const c of list) {
    const s = docs[c].samples;
    ctx.strokeStyle = COL[c]; ctx.lineWidth = 2; ctx.setLineDash(c === "PID" ? [5, 3] : []);
    ctx.beginPath();
    for (let i = 0; i < s.t.length; i++) { const a = X(s.t[i]), b = Y(f(s, i)); i ? ctx.lineTo(a, b) : ctx.moveTo(a, b); }
    ctx.stroke();
  }
  ctx.setLineDash([]);
  // time cursor
  ctx.strokeStyle = INK; ctx.globalAlpha = 0.6; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(X(Math.min(t, tMax)), T); ctx.lineTo(X(Math.min(t, tMax)), h - B); ctx.stroke();
  ctx.globalAlpha = 1;
}

function niceCeil(v) {
  if (v <= 0) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= v) return m * p;
  return 10 * p;
}
function fmt(v) { return v >= 10 ? v.toFixed(0) : v.toFixed(1); }
