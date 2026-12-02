// visualization/textures.js
// Small procedural canvas textures (no image files needed): building windows,
// corrugated containers, painted text, concrete noise and soft cloud puffs.
import * as THREE from "three";

function canvasTex(w, h, draw, { repeat = [1, 1], srgb = true } = {}) {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  draw(c.getContext("2d"), w, h);
  const t = new THREE.CanvasTexture(c);
  if (srgb) t.colorSpace = THREE.SRGBColorSpace;
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.repeat.set(...repeat);
  t.anisotropy = 4;
  return t;
}

let seed = 7;
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);

/** Facade with a regular window grid. Returns {map, emissive}: emissive lights some windows. */
export function windowsTexture({ cols = 8, rows = 4, wall = "#e6e8ea", glass = "#3b5566", lit = 0.25, frame = "#c3c8cd" } = {}) {
  const W = 256, H = 256;
  const cw = W / cols, rh = H / rows;
  const litCells = [];
  const map = canvasTex(W, H, (g) => {
    g.fillStyle = wall; g.fillRect(0, 0, W, H);
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
      const x = c * cw + cw * 0.18, y = r * rh + rh * 0.25, w = cw * 0.64, h = rh * 0.5;
      g.fillStyle = frame; g.fillRect(x - 2, y - 2, w + 4, h + 4);
      const on = rnd() < lit;
      if (on) litCells.push([x, y, w, h]);
      const grad = g.createLinearGradient(x, y, x, y + h);
      grad.addColorStop(0, on ? "#f6e7b5" : "#6f8a9a"); grad.addColorStop(1, on ? "#e0c97f" : glass);
      g.fillStyle = grad; g.fillRect(x, y, w, h);
    }
  });
  const emissive = canvasTex(W, H, (g) => {
    g.fillStyle = "#000"; g.fillRect(0, 0, W, H);
    g.fillStyle = "#ffd98a";
    for (const [x, y, w, h] of litCells) g.fillRect(x, y, w, h);
  });
  return { map, emissive };
}

/** Corrugated container side in a given colour. */
export function containerTexture(color) {
  return canvasTex(128, 64, (g, W, H) => {
    g.fillStyle = color; g.fillRect(0, 0, W, H);
    for (let x = 0; x < W; x += 6) { g.fillStyle = "rgba(0,0,0,0.13)"; g.fillRect(x, 0, 2, H); g.fillStyle = "rgba(255,255,255,0.08)"; g.fillRect(x + 3, 0, 1, H); }
    g.strokeStyle = "rgba(0,0,0,0.35)"; g.lineWidth = 3; g.strokeRect(1.5, 1.5, W - 3, H - 3);
  });
}

/** Painted text on a transparent background (ship name, draft marks). */
export function textTexture(text, { font = "bold 64px Geist, Arial, sans-serif", color = "#ffffff", w = 512, h = 128, align = "center" } = {}) {
  return canvasTex(w, h, (g) => {
    g.clearRect(0, 0, w, h);
    g.font = font; g.fillStyle = color; g.textAlign = align; g.textBaseline = "middle";
    g.fillText(text, align === "center" ? w / 2 : 8, h / 2);
  });
}

/** Draft marks (Roman-style numbers every 0.2 m are simplified to whole metres here). */
export function draftMarksTexture(maxM = 7) {
  return canvasTex(64, 512, (g, W, H) => {
    g.clearRect(0, 0, W, H);
    g.fillStyle = "#ffffff"; g.font = "bold 40px Geist, Arial, sans-serif"; g.textAlign = "center";
    for (let m = 0; m <= maxM; m++) { const y = H - (m / maxM) * (H - 40) - 10; g.fillText(`${m}M`, W / 2, y); }
  });
}

/** Subtle concrete / asphalt noise. */
export function noiseTexture(base = "#b9bcbf", amount = 18, repeat = [8, 8]) {
  return canvasTex(256, 256, (g, W, H) => {
    g.fillStyle = base; g.fillRect(0, 0, W, H);
    const img = g.getImageData(0, 0, W, H);
    for (let i = 0; i < img.data.length; i += 4) {
      const n = (rnd() - 0.5) * amount;
      img.data[i] += n; img.data[i + 1] += n; img.data[i + 2] += n;
    }
    g.putImageData(img, 0, 0);
    g.strokeStyle = "rgba(0,0,0,0.08)"; g.lineWidth = 2;
    for (let x = 0; x <= W; x += 64) { g.beginPath(); g.moveTo(x, 0); g.lineTo(x, H); g.stroke(); }
  }, { repeat });
}

/** Natural ground: large soft colour blotches (no grid lines), for grass / urban land. */
export function groundTexture(base = "#a9b59c", repeat = [1, 1]) {
  return canvasTex(512, 512, (g, W, H) => {
    g.fillStyle = base; g.fillRect(0, 0, W, H);
    const tones = ["rgba(120,140,95,0.18)", "rgba(170,165,130,0.16)", "rgba(95,115,80,0.14)", "rgba(190,190,170,0.12)"];
    for (let i = 0; i < 260; i++) {
      const x = rnd() * W, y = rnd() * H, r = 10 + 60 * rnd();
      const grad = g.createRadialGradient(x, y, 0, x, y, r);
      grad.addColorStop(0, tones[i % tones.length]); grad.addColorStop(1, "rgba(0,0,0,0)");
      g.fillStyle = grad;
      // draw wrapped copies so the texture tiles seamlessly
      for (const dx of [-W, 0, W]) for (const dy of [-H, 0, H]) { g.beginPath(); g.arc(x + dx, y + dy, r, 0, Math.PI * 2); g.fill(); }
    }
    const img = g.getImageData(0, 0, W, H);
    for (let i = 0; i < img.data.length; i += 4) { const n = (rnd() - 0.5) * 10; img.data[i] += n; img.data[i + 1] += n; img.data[i + 2] += n; }
    g.putImageData(img, 0, 0);
  }, { repeat });
}

/** Soft cloud puff for billboard sprites. Puffs stay inside the canvas, so no hard edges. */
export function cloudTexture() {
  return canvasTex(256, 128, (g, W, H) => {
    g.clearRect(0, 0, W, H);
    for (let i = 0; i < 16; i++) {
      const r = 14 + 22 * rnd();
      const x = r + 8 + (W - 2 * r - 16) * (0.15 + 0.7 * rnd()), y = r + 4 + (H - 2 * r - 8) * (0.35 + 0.4 * rnd());
      const grad = g.createRadialGradient(x, y, 0, x, y, r);
      grad.addColorStop(0, "rgba(255,255,255,0.9)"); grad.addColorStop(1, "rgba(255,255,255,0)");
      g.fillStyle = grad; g.beginPath(); g.arc(x, y, r, 0, Math.PI * 2); g.fill();
    }
  });
}
