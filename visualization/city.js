// visualization/city.js
// Decorative port city around the terminal. It is laid out like a real port town:
//   - a road hierarchy that connects: the port gate opens onto "Port Avenue" (a dual
//     carriageway) that runs inland to the motorway and the countryside; a ring boulevard,
//     two more arterials and two coast roads link every district; local streets connect
//     to them, so no road ends in empty land;
//   - districts with a purpose: the old town next to the port, a business centre with
//     towers, apartment blocks along the coast, suburbs with houses and gardens, a
//     logistics park (warehouses with trucks) next to the terminal, and farmland beyond
//     an elevated motorway;
//   - moving traffic on the main roads (it follows the replay speed), parked cars,
//     street lights, street trees, parks and a rail line with a container train.
// Presentation only: nothing here takes part in the simulation.
import * as THREE from "three";
import { containerTexture, windowsTexture } from "./textures.js";

const GROUND = 3.5;                       // land / apron surface height [m]
const TILE_W = 12, TILE_H = 10.5;         // one facade texture tile = 12 m wide x 3 floors
// layered ground surfaces (heights + polygon offset keep them from flickering far away)
const H_PAD = GROUND + 0.08, H_LAWN = GROUND + 0.14, H_ROAD = GROUND + 0.2, H_MARK = GROUND + 0.26;
const VIADUCT = 8;                        // motorway deck height above ground [m]

let seed = 11;
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
const pick = (arr) => arr[Math.floor(rnd() * arr.length)];

// Box whose UVs are scaled to its real size, so windows keep the same size on every building.
function facadeBox(w, h, d) {
  const g = new THREE.BoxGeometry(w, h, d);
  const uv = g.attributes.uv;
  const dims = [[d, h], [d, h], [w, d], [w, d], [w, h], [w, h]];      // +x, -x, +y, -y, +z, -z
  for (let f = 0; f < 6; f++) for (let v = 0; v < 4; v++) {
    const i = f * 4 + v;
    uv.setXY(i, uv.getX(i) * dims[f][0] / TILE_W, uv.getY(i) * dims[f][1] / TILE_H);
  }
  return g;
}

function facadeMaterial(wall, lit) {
  const t = windowsTexture({ cols: 4, rows: 3, wall, lit });
  return new THREE.MeshStandardMaterial({ map: t.map, emissiveMap: t.emissive, emissive: 0xffe2a0, emissiveIntensity: 0.22, roughness: 0.75 });
}

function flatMat(color, layer, opts = {}) {
  return new THREE.MeshStandardMaterial({ color, roughness: 1, polygonOffset: true, polygonOffsetFactor: -layer, polygonOffsetUnits: -layer * 2, ...opts });
}

// piecewise-linear y(x) along a polyline given as [[x, y], ...]
function interp(line, x) {
  for (let i = 1; i < line.length; i++) {
    const [x0, y0] = line[i - 1], [x1, y1] = line[i];
    if ((x - x0) * (x - x1) <= 0 && x0 !== x1) return y0 + (y1 - y0) * (x - x0) / (x1 - x0);
  }
  return Math.abs(x - line[0][0]) < Math.abs(x - line.at(-1)[0]) ? line[0][1] : line.at(-1)[1];
}

export function buildCity(group, nedToWorld) {
  const P = nedToWorld;
  const updates = [];
  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), sv = new THREE.Vector3(), col = new THREE.Color();
  const UP = new THREE.Vector3(0, 1, 0);

  // ------------------------------------------------------------- instanced batches
  function batch(geo, mat, { shadow = false, receive = true, colors = false } = {}) {
    const items = [];
    return {
      items,
      add(x, y, h, sx = 1, sy = 1, sz = 1, rot = 0, color = 0xffffff) { items.push([x, y, h, sx, sy, sz, rot, color]); },
      build() {
        if (!items.length) return null;
        const im = new THREE.InstancedMesh(geo, mat, items.length);
        items.forEach(([x, y, h, sx, sy, sz, rot, c], i) => {
          m4.compose(P(x, y, h), q.setFromAxisAngle(UP, rot), sv.set(sx, sy, sz));
          im.setMatrixAt(i, m4);
          if (colors) im.setColorAt(i, col.setHex(c));
        });
        im.castShadow = shadow; im.receiveShadow = receive;
        group.add(im);
        return im;
      },
    };
  }
  const plane = new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2);
  const unitBox = new THREE.BoxGeometry(1, 1, 1).translate(0, 0.5, 0);
  const B = {
    pad: batch(plane, flatMat(0xffffff, 1), { colors: true }),            // sidewalks / paved plots
    lawn: batch(plane, flatMat(0xffffff, 2), { colors: true }),           // gardens, parks, fields
    road: batch(plane, flatMat(0xffffff, 3), { colors: true }),
    mark: batch(plane, new THREE.MeshBasicMaterial({ color: 0xf2f2ee, polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -8 })),
    median: batch(plane, flatMat(0x7f9d68, 4)),
    deck: batch(unitBox, new THREE.MeshStandardMaterial({ color: 0xa7a9a8, roughness: 0.9 })),
    pier: batch(new THREE.CylinderGeometry(1, 1, 1, 10).translate(0, 0.5, 0), new THREE.MeshStandardMaterial({ color: 0xb1b2ae, roughness: 0.9 })),
    barrier: batch(unitBox, new THREE.MeshStandardMaterial({ color: 0xd6d6d2, roughness: 0.8 })),
    pole: batch(new THREE.CylinderGeometry(0.09, 0.14, 1, 6).translate(0, 0.5, 0), new THREE.MeshStandardMaterial({ color: 0x8e959b, metalness: 0.5, roughness: 0.4 })),
    lamp: batch(new THREE.BoxGeometry(0.5, 0.18, 1.6), new THREE.MeshStandardMaterial({ color: 0x5b6167, emissive: 0xfff0c8, emissiveIntensity: 0.25 })),
  };

  // ------------------------------------------------------------- roads
  const segs = [];            // all road segments [x0, y0, x1, y1, halfWidth], to keep trees off roads
  const routes = [];          // polylines with moving traffic
  // kinds: local (no markings), street (centre line), coastal (centre + edge lines),
  //        arterial (dual carriageway with planted median), motorway (elevated, 3 + 3 lanes)
  function road(pts, w, kind = "local", h = 0) {
    const base = (kind === "motorway" ? VIADUCT : 0) + h;
    for (let i = 1; i < pts.length; i++) {
      const [x0, y0] = pts[i - 1], [x1, y1] = pts[i];
      const dx = x1 - x0, dy = y1 - y0, L = Math.hypot(dx, dy);
      const ux = dx / L, uy = dy / L, rx = -uy, ry = ux;           // r = right-hand normal (NED)
      const th = Math.atan2(dy, -dx);
      const mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
      segs.push([x0, y0, x1, y1, w / 2]);
      const tone = kind === "local" ? 0x6c7075 : kind === "motorway" ? 0x55595e : 0x5e6267;
      B.road.add(mx, my, H_ROAD + base, w, 1, L + (kind === "motorway" ? 0 : w), th, tone);
      const dashes = (off, every = 12, len = 4) => { for (let s = every / 2; s < L; s += every) B.mark.add(x0 + ux * s + rx * off, y0 + uy * s + ry * off, H_MARK + base, 0.2, 1, len, th); };
      const line = (off) => B.mark.add(mx + rx * off, my + ry * off, H_MARK + base, 0.2, 1, L, th);
      const lights = (off, every) => {
        for (let s = every / 2; s < L; s += every) for (const sgn of [1, -1]) {
          const px = x0 + ux * s + rx * off * sgn, py = y0 + uy * s + ry * off * sgn;
          B.pole.add(px, py, GROUND + base, 1, 9, 1);
          B.lamp.add(px - rx * sgn * 0.8, py - ry * sgn * 0.8, GROUND + base + 9, 1, 1, 1, th + Math.PI / 2);
        }
      };
      if (kind === "street") dashes(0);
      if (kind === "coastal") { dashes(0, 10, 3); line(w / 2 - 0.6); line(-(w / 2 - 0.6)); lights(w / 2 + 1.2, 45); }
      if (kind === "arterial") {
        B.median.add(mx, my, H_MARK + 0.02, 2.6, 1, L, th);
        for (const o of [w / 4 + 0.65, -(w / 4 + 0.65)]) dashes(o);
        line(w / 2 - 0.6); line(-(w / 2 - 0.6));
        lights(w / 2 + 1.2, 40);
      }
      if (kind === "motorway") {
        B.deck.add(mx, my, GROUND + base - 1.4, w, 1.4, L, th);
        B.barrier.add(mx, my, GROUND + base, 0.8, 1.1, L, th);
        for (const sgn of [1, -1]) B.barrier.add(mx + rx * sgn * (w / 2 - 0.3), my + ry * sgn * (w / 2 - 0.3), GROUND + base, 0.5, 1.1, L, th);
        for (const o of [5.6, 10.1, -5.6, -10.1]) dashes(o, 14, 5);
        for (const o of [1.2, 14.8, -1.2, -14.8]) line(o);
        for (let s = 18; s < L; s += 36) for (const sgn of [1, -1]) B.pier.add(x0 + ux * s + rx * sgn * 7, y0 + uy * s + ry * sgn * 7, GROUND, 1.1, base - 1.4, 1.1);
        lights(w / 2 - 0.6, 60);
      }
    }
  }

  // main network (NED: x North, y East). The port fence is at East 166, the gate at North 40.
  const coastN = [[470, 345], [900, 355], [1500, 372], [2250, 392]];
  const coastS = [[-730, 345], [-760, 430], [-1300, 440], [-1900, 460], [-2450, 482]];
  const FAR = 3800;
  const arterials = [
    { pts: [[40, 168], [40, FAR]], w: 24, kind: "arterial" },               // Port Avenue from the gate
    { pts: [[470, 345], [470, FAR]], w: 20, kind: "arterial" },            // North Avenue
    { pts: [[-730, 345], [-730, FAR]], w: 20, kind: "arterial" },          // South Avenue
    { pts: [[-2450, 760], [2250, 760]], w: 20, kind: "arterial" },         // ring boulevard
    { pts: [[-2450, 2650], [2250, 2650]], w: 32, kind: "motorway" },       // elevated motorway
    { pts: coastN, w: 14, kind: "coastal" },
    { pts: coastS, w: 14, kind: "coastal" },
  ];
  for (const a of arterials) road(a.pts, a.w, a.kind);
  // motorway junction with Port Avenue: slip roads down to street level on both sides
  for (const sgn of [1, -1]) {
    const yA = 2650 - sgn * 20.5, ramp = [];
    for (let k = 0; k <= 10; k++) ramp.push([40 + sgn * (14 + 28 * k), yA, (VIADUCT * k) / 10]);
    for (let k = 1; k < ramp.length; k++) {
      const [x0, y0, h0] = ramp[k - 1], [x1, , h1] = ramp[k];
      const L = Math.abs(x1 - x0);
      B.road.add((x0 + x1) / 2, y0, H_ROAD + (h0 + h1) / 2, 9, 1, L + 0.5, 0, 0x55595e);
      B.deck.add((x0 + x1) / 2, y0, GROUND + (h0 + h1) / 2 - 1.1, 9, 1.1, L + 0.5, 0);
      B.barrier.add((x0 + x1) / 2, y0 - sgn * 4.4, GROUND + (h0 + h1) / 2, 0.4, 1, L + 0.5, 0);
    }
    segs.push([40, yA, 40 + sgn * 300, yA, 6]);
  }

  // ------------------------------------------------------------- building types (instanced)
  const walls = [0xf2efe9, 0xe9e1d3, 0xdde5ea, 0xeee5dc, 0xd7dde2, 0xf3ede2, 0xcfd7de, 0xe3d6c6];
  const tint = facadeMaterial("#ffffff", 0.22);
  const roofMat = new THREE.MeshStandardMaterial({ color: 0x8b9298, roughness: 0.9 });
  const darkRoof = new THREE.MeshStandardMaterial({ color: 0x5a6168, roughness: 0.9 });
  const glass = new THREE.MeshStandardMaterial({ map: windowsTexture({ cols: 6, rows: 6, wall: "#9fb3c2", glass: "#2f4a5c", lit: 0.3, frame: "#c9d3db" }).map, roughness: 0.25, metalness: 0.4 });
  const typeBox = (w, h, d, side, roof) => facadeBox(w, h, d).translate(0, h / 2, 0);
  // [E width, height, N depth]
  const APT = [[26, 15, 16], [34, 24, 18], [22, 33, 20]].map(([w, h, d]) => ({ w, h, d, b: batch(typeBox(w, h, d), [tint, tint, roofMat, roofMat, tint, tint], { colors: true }) }));
  const TOWER = [[28, 64, 28], [24, 96, 24], [32, 128, 32]].map(([w, h, d]) => ({ w, h, d, b: batch(typeBox(w, h, d), [glass, glass, darkRoof, darkRoof, glass, glass], { colors: true }) }));
  const houseBody = batch(unitBox, new THREE.MeshStandardMaterial({ map: windowsTexture({ cols: 3, rows: 2, wall: "#ffffff", lit: 0.12, glass: "#40576a" }).map, roughness: 0.9 }), { colors: true });
  const triangle = new THREE.Shape([new THREE.Vector2(-0.5, 0), new THREE.Vector2(0.5, 0), new THREE.Vector2(0, 1)]);
  const roofGeo = new THREE.ExtrudeGeometry(triangle, { depth: 1, bevelEnabled: false }).translate(0, 0, -0.5).rotateY(Math.PI / 2);
  const houseRoof = batch(roofGeo, new THREE.MeshStandardMaterial({ roughness: 0.85, flatShading: true }), { colors: true });
  const shed = batch(unitBox, new THREE.MeshStandardMaterial({ map: containerTexture("#ffffff"), roughness: 0.6, metalness: 0.2 }), { colors: true });
  const trailer = batch(unitBox, new THREE.MeshStandardMaterial({ map: containerTexture("#ffffff"), roughness: 0.7 }), { colors: true });
  const parked = batch(new THREE.BoxGeometry(1.8, 1.3, 4.4).translate(0, 0.65, 0), new THREE.MeshStandardMaterial({ roughness: 0.35, metalness: 0.4 }), { colors: true });
  const roofColors = [0xa65a3c, 0x8c4a32, 0x4d5359, 0x6b6f73, 0x7a3b2e, 0x9b6a4f];
  const houseColors = [0xf1e9dc, 0xe8dcc7, 0xdfe3e6, 0xf3efe6, 0xd9c7ae, 0xc9d3d9, 0xe6d3c3, 0xf0e2c8];
  const lawnColors = [0x8fae73, 0x86a86c, 0x97b37c, 0x8aa96f];
  const carColors = [0xe8e8e8, 0x1d1f22, 0x8a9199, 0x8b1e1e, 0x2a4f8a, 0xd8d8d0, 0x4b5b3c, 0xb0b6bb];
  const boxColors = [0x2d5f9b, 0x9b2d2d, 0x3c7d4a, 0xc58a2b, 0x6b6f74, 0xe8e8e8, 0x7a3f8f, 0xd0d4d8];
  const treeNear = [], treeFar = [];            // [x, y, scale]

  // ------------------------------------------------------------- district fills
  function park(b, trees = 26) {
    B.lawn.add(b.cx, b.cy, H_LAWN, b.y1 - b.y0, 1, b.x1 - b.x0, 0, pick(lawnColors));
    // footpaths across the park
    B.pad.add(b.cx, b.cy, H_LAWN + 0.03, b.y1 - b.y0, 1, 2.5, 0, 0xd9d2c3);
    B.pad.add(b.cx, b.cy, H_LAWN + 0.03, 2.5, 1, b.x1 - b.x0, 0, 0xd9d2c3);
    for (let k = 0; k < trees; k++) treeFar.push([b.x0 + 4 + rnd() * (b.x1 - b.x0 - 8), b.y0 + 4 + rnd() * (b.y1 - b.y0 - 8), 0.9 + 0.7 * rnd()]);
  }
  function houses(b) {
    B.lawn.add(b.cx, b.cy, H_LAWN, b.y1 - b.y0, 1, b.x1 - b.x0, 0, pick(lawnColors));
    for (const side of [-1, 1]) {                       // -1: row facing the street on the South edge
      const front = side < 0 ? b.x0 : b.x1;
      for (let y = b.y0 + 2; y + 12 <= b.y1 - 1; y += 13 + rnd() * 3) {
        if (rnd() < 0.05) continue;                     // empty plot
        const lenE = 8.5 + rnd() * 3, lenN = 8 + rnd() * 3, h = rnd() < 0.3 ? 3.2 : 5.8 + rnd();
        const cx = front - side * (5 + lenN / 2), cy = y + lenE / 2 + 0.5;
        if (Math.abs(cx - b.cx) < lenN / 2 && side > 0) continue;   // very shallow block
        houseBody.add(cx, cy, GROUND, lenE, h, lenN, 0, pick(houseColors));
        houseRoof.add(cx, cy, GROUND + h, lenE + 0.8, 2.0 + rnd() * 1.6, lenN + 0.9, 0, pick(roofColors));
        if (rnd() < 0.55) parked.add(front - side * 2.6, cy + lenE / 2 + 1.6, GROUND, 1, 1, 1, 0, pick(carColors));   // car on the driveway
        if (rnd() < 0.4) treeFar.push([cx - side * (lenN / 2 + 5 + rnd() * 6), cy + (rnd() - 0.5) * 8, 0.8 + 0.6 * rnd()]);
      }
    }
  }
  function apartments(b) {
    B.lawn.add(b.cx, b.cy, H_LAWN, b.y1 - b.y0 - 6, 1, b.x1 - b.x0 - 6, 0, pick(lawnColors));
    for (const side of [-1, 1]) {
      const front = side < 0 ? b.x0 : b.x1;
      let y = b.y0 + 2;
      while (true) {
        const t = APT[Math.floor(rnd() * (b.cy < 1000 ? 3 : 2))];
        if (y + t.w > b.y1 - 2) break;
        if (2 * (t.d + 3) <= b.x1 - b.x0 + 1) t.b.add(front - side * (3 + t.d / 2), y + t.w / 2, GROUND, 1, 0.92 + 0.16 * rnd(), 1, 0, pick(walls));
        y += t.w + 5 + rnd() * 8;
      }
    }
    for (let k = 0; k < 6; k++) treeFar.push([b.cx + (rnd() - 0.5) * 10, b.y0 + 6 + rnd() * (b.y1 - b.y0 - 12), 1 + 0.5 * rnd()]);
    for (let k = 0; k < 4; k++) parked.add(b.x0 - 1.5, b.y0 + 4 + rnd() * (b.y1 - b.y0 - 8), GROUND, 1, 1, 1, Math.PI / 2, pick(carColors));
  }
  function towers(b) {
    B.pad.add(b.cx, b.cy, H_LAWN, b.y1 - b.y0, 1, b.x1 - b.x0, 0, 0xd8d4cc);      // plaza
    const n = b.y1 - b.y0 > 80 ? 2 : 1;
    for (let k = 0; k < n; k++) {
      const t = TOWER[Math.floor(rnd() * 3)];
      const y = n === 1 ? b.cy : k === 0 ? b.y0 + 4 + t.w / 2 : b.y1 - 4 - t.w / 2;
      t.b.add(b.cx, y, GROUND, 1, 0.75 + 0.45 * rnd(), 1, 0, pick([0xffffff, 0xe6eef4, 0xdfe8e2, 0xf1ece4]));
    }
    for (let k = 0; k < 8; k++) treeNear.push([b.x0 + 2 + rnd() * (b.x1 - b.x0 - 4), b.y0 + 2 + rnd() * 4, 0.9]);
  }
  function logistics(b) {
    B.pad.add(b.cx, b.cy, H_LAWN, b.y1 - b.y0, 1, b.x1 - b.x0, 0, 0x9a9ea2);      // truck yard
    const W = 44, D = Math.min(110, b.x1 - b.x0 - 24);
    for (let y = b.y0 + 34; y + W <= b.y1 - 4; y += W + 40) {
      shed.add(b.cx, y + W / 2, GROUND, W, 11 + rnd() * 3, D, 0, pick([0xd9dde0, 0xc7ccd1, 0xb8c4cc, 0xe3e0d8]));
      // trailers backed onto the loading docks on the West side
      for (let x = b.cx - D / 2 + 3; x < b.cx + D / 2 - 3; x += 3.6) if (rnd() < 0.6)
        trailer.add(x, y - 8, GROUND + 1.0, 2.5, 2.7, 13.5, Math.PI / 2, pick(boxColors));
    }
  }
  function school(b) {
    B.lawn.add(b.cx, b.cy, H_LAWN, b.y1 - b.y0, 1, b.x1 - b.x0, 0, 0x8cab70);
    APT[0].b.add(b.x0 + 3 + APT[0].d / 2, b.y0 + 4 + APT[0].w / 2, GROUND, 1, 0.55, 1, 0, 0xe9d7b9);
    // sports pitch with white lines
    const pw = Math.min(64, b.y1 - b.y0 - 40), pl = Math.min(40, b.x1 - b.x0 - 8);
    const px = b.cx, py = b.y1 - 4 - pw / 2;
    B.pad.add(px, py, H_LAWN + 0.03, pw, 1, pl, 0, 0x5f9a4c);
    for (const o of [-pl / 2, pl / 2]) B.mark.add(px + o, py, H_MARK, pw, 1, 0.25, 0);
    for (const o of [-pw / 2, 0, pw / 2]) B.mark.add(px, py + o, H_MARK, 0.25, 1, pl, 0);
  }

  // A district is a grid between road lines. xs: [[north, halfWidth, draw]], ys: [[east, halfWidth, draw]];
  // ys[0][0] may be "coast" (the coast road, y = yWest(x)). Blocks are filled by fill(block).
  function district(xs, ys, fill, yWest = null) {
    const yStart = (x) => (ys[0][0] === "coast" ? yWest(x) : ys[0][0]);
    for (const [x, hw, draw] of xs) if (draw) road([[x, yStart(x)], [x, ys.at(-1)[0]]], 2 * hw, hw >= 6 ? "street" : "local");
    for (const [y, hw, draw] of ys) if (draw && y !== "coast") road([[xs[0][0], y], [xs.at(-1)[0], y]], 2 * hw, hw >= 6 ? "street" : "local");
    for (let i = 1; i < xs.length; i++) for (let j = 1; j < ys.length; j++) {
      const x0 = xs[i - 1][0] + xs[i - 1][1] + 2.5, x1 = xs[i][0] - xs[i][1] - 2.5, cx = (x0 + x1) / 2;
      const [yl, hl] = ys[j - 1];
      const y0 = (yl === "coast" ? Math.max(yWest(xs[i - 1][0]), yWest(xs[i][0])) : yl) + hl + 2.5;
      const y1 = ys[j][0] - ys[j][1] - 2.5;
      if (x1 - x0 < 14 || y1 - y0 < 14) continue;
      const b = { x0, x1, y0, y1, cx, cy: (y0 + y1) / 2 };
      B.pad.add(b.cx, b.cy, H_PAD, y1 - y0 + 5, 1, x1 - x0 + 5, 0, 0xc8c5be);     // sidewalk
      fill(b);
    }
  }
  const lines = (a, b, step, hw = 4.5) => { const r = []; for (let v = a + step; v < b - step * 0.45; v += step) r.push([v, hw, true]); return r; };

  // North: apartments along the coast road, suburbs further inland
  const nX = [[470, 10, false], ...lines(470, 2250, 70), [2250, 4.5, true]];
  district(nX, [["coast", 7], [560, 4.5, true], [760, 10, false]], (b) => (rnd() < 0.1 ? park(b) : apartments(b)), (x) => interp(coastN, x));
  district(nX, [[760, 10, false], ...lines(760, 2650, 110), [2650, 22, false]], (b) => (rnd() < 0.06 ? park(b) : rnd() < 0.03 ? school(b) : houses(b)));
  // Business centre east of the old town (towers near Port Avenue), then apartments and suburbs
  const mX = [[-730, 10, false]];
  for (let x = -660; x <= 400; x += 70) mX.push(x === 40 ? [40, 12, false] : [x, 4.5, true]);
  mX.push([470, 10, false]);
  district(mX, [[760, 10, false], [875, 6, true], [990, 6, true], [1105, 6, true], [1220, 6, true], [1335, 6, true], [1450, 6, true]], (b) => {
    const central = Math.abs(b.cx - 40) < 260 && b.cy < 1300;
    if (rnd() < 0.08) return park(b, 18);
    return central && rnd() < 0.75 ? towers(b) : apartments(b);
  });
  district(mX, [[1450, 6, false], ...lines(1450, 2650, 100), [2650, 22, false]], (b) => (rnd() < 0.06 ? park(b) : rnd() < 0.03 ? school(b) : b.cy < 1750 && rnd() < 0.5 ? apartments(b) : houses(b)));
  // South: logistics park next to the terminal, suburbs beyond
  const sX = [[-1530, 6, true], [-1370, 6, true], [-1210, 6, true], [-1050, 6, true], [-890, 6, true], [-730, 10, false]];
  district(sX, [["coast", 7], [760, 10, false], [1080, 6, true], [1400, 6, true]], logistics, (x) => interp(coastS, x));
  district([[-2450, 4.5, true], ...lines(-2450, -1530, 70), [-1530, 6, false]], [["coast", 7], [620, 4.5, true], [760, 10, false], ...lines(760, 2650, 110), [2650, 22, false]],
    (b) => (rnd() < 0.06 ? park(b) : rnd() < 0.03 ? school(b) : houses(b)), (x) => interp(coastS, x));
  district([[-1530, 6, true], ...lines(-1530, -730, 70), [-730, 10, false]], [[1400, 6, false], ...lines(1400, 2650, 110), [2650, 22, false]],
    (b) => (rnd() < 0.06 ? park(b) : houses(b)));

  // ------------------------------------------------------------- farmland and woods beyond the motorway
  const fieldColors = [0xc9b46a, 0x9db35f, 0x7e9e4f, 0xa58a5f, 0xb9c27a, 0x6f8f45, 0xd2c27e, 0x8b7a55];
  for (let x = -2450; x < 2250; x += 560) road([[x, 2666], [x, FAR]], 6, "local");
  for (let x = -2450; x < 2250; x += 140) for (let y = 2685; y < FAR; y += 110) {
    if (Math.abs(x + 70 - 40) < 80 || Math.abs(x + 70 - 470) < 75 || Math.abs(x + 70 + 730) < 75) continue;   // keep the avenues clear
    const r = rnd();
    if (r < 0.1) {                                       // woodland
      for (let k = 0; k < 28; k++) treeFar.push([x + 6 + rnd() * 128, y + 6 + rnd() * 98, 1.5 + 1.0 * rnd()]);
      B.lawn.add(x + 70, y + 55, H_LAWN, 106, 1, 136, 0, 0x6f8a55);
      continue;
    }
    B.lawn.add(x + 70, y + 55, H_LAWN, 104 + rnd() * 4, 1, 134 + rnd() * 4, (rnd() - 0.5) * 0.04, pick(fieldColors));
    if (rnd() < 0.3) for (let k = 0; k < 7; k++) treeFar.push([x + 2, y + k * 15 + rnd() * 4, 0.9 + 0.5 * rnd()]);  // hedgerow
    if (r > 0.96) {                                      // farmstead: house + barn
      houseBody.add(x + 20, y + 20, GROUND, 11, 6, 9, 0, 0xf0e6d6);
      houseRoof.add(x + 20, y + 20, GROUND + 6, 11.8, 3, 9.8, 0, 0x8c4a32);
      shed.add(x + 45, y + 22, GROUND, 18, 8, 30, 0, 0xa3483a);
    }
  }

  // ------------------------------------------------------------- old town between the port and the ring boulevard
  // (kept from the original layout: individually modelled blocks with rooftop plant)
  const facades = walls.map((w) => facadeMaterial("#" + w.toString(16).padStart(6, "0"), 0.22));
  const coreRoof = new THREE.MeshStandardMaterial({ color: 0x8b9298, roughness: 0.9 });
  const plantMat = new THREE.MeshStandardMaterial({ color: 0xb5bcc2, roughness: 0.6, metalness: 0.3 });
  const coreTrees = [], coreCars = [];
  const coreX = [[-730, 10], ...mX.slice(1, -1).map(([x, hw]) => [x, hw]), [470, 10]];
  const coreY = [[205, 6]];
  for (let y = 275; y <= 695; y += 70) coreY.push([y, 6]);
  coreY.push([760, 10]);
  for (const [y] of coreY.slice(0, -1)) road([[-730, y], [y < 300 ? 400 : 470, y]], 12, "street");
  for (const [x, hw] of coreX.slice(1, -1)) if (x !== 40) road([[x, 199], [x, 760]], 2 * hw, "street");
  for (let i = 1; i < coreX.length; i++) for (let j = 1; j < coreY.length; j++) {
    const bx0 = coreX[i - 1][0] + coreX[i - 1][1] + 2.5, bx1 = coreX[i][0] - coreX[i][1] - 2.5;
    const by0 = coreY[j - 1][0] + coreY[j - 1][1] + 2.5, by1 = coreY[j][0] - coreY[j][1] - 2.5;
    if (bx0 > 400 && by0 < 345) continue;               // shoreline north of the old town
    B.pad.add((bx0 + bx1) / 2, (by0 + by1) / 2, H_PAD, by1 - by0 + 5, 1, bx1 - bx0 + 5, 0, 0xc8c5be);
    const cx = (bx0 + bx1) / 2, cy = (by0 + by1) / 2;
    const distToPort = cy - 185;                        // closer to the port: lower, more industrial
    if (rnd() < 0.09) { park({ x0: bx0, x1: bx1, y0: by0, y1: by1, cx, cy }, 14); continue; }
    const n = 2 + Math.floor(rnd() * 3);
    const plotLen = (bx1 - bx0) / n;
    for (let p = 0; p < n; p++) {
      const px0 = bx0 + p * plotLen + 1.5, px1 = bx0 + (p + 1) * plotLen - 1.5;
      const d = (by1 - by0) * (0.55 + 0.4 * rnd());
      const tall = distToPort > 200 && rnd() < 0.18;
      const h = tall ? 40 + 50 * rnd() : distToPort < 90 ? 8 + 10 * rnd() : 12 + 24 * rnd();
      const w = px1 - px0;
      const mat = pick(facades);
      const bld = new THREE.Mesh(facadeBox(d, h, w), [mat, mat, tall ? darkRoof : coreRoof, coreRoof, mat, mat]);
      const yy = rnd() < 0.5 ? by0 + d / 2 : by1 - d / 2;
      bld.position.copy(P((px0 + px1) / 2, yy, GROUND + h / 2));
      bld.castShadow = true; bld.receiveShadow = true;
      group.add(bld);
      for (let k = 0; k < 1 + Math.floor(rnd() * 3); k++) {
        const s = 1.5 + 2.5 * rnd();
        const u = new THREE.Mesh(new THREE.BoxGeometry(s, 1.2 + rnd(), s), plantMat);
        u.position.copy(P((px0 + px1) / 2 + (rnd() - 0.5) * w * 0.6, yy + (rnd() - 0.5) * d * 0.6, GROUND + h + 0.7));
        group.add(u);
      }
      if (tall) {
        const ant = new THREE.Mesh(new THREE.CylinderGeometry(0.15, 0.25, 8), plantMat);
        ant.position.copy(P((px0 + px1) / 2, yy, GROUND + h + 4));
        group.add(ant);
      }
      if (rnd() < 0.8) coreTrees.push([(px0 + px1) / 2, by0 - 3.5, 0.8 + 0.6 * rnd()]);
      if (rnd() < 0.7) coreCars.push([px0 + 3 + rnd() * (w - 6), by0 - 1.5]);
      if (rnd() < 0.5) coreCars.push([px0 + 3 + rnd() * (w - 6), by1 + 1.5]);
    }
  }
  for (const [x, y] of coreCars) parked.add(x, y, GROUND, 1, 1, 1, 0, pick(carColors));

  // ------------------------------------------------------------- street trees along the main roads
  for (const a of arterials) {
    if (a.kind === "motorway") continue;
    for (let i = 1; i < a.pts.length; i++) {
      const [x0, y0] = a.pts[i - 1], [x1, y1] = a.pts[i];
      const L = Math.hypot(x1 - x0, y1 - y0), ux = (x1 - x0) / L, uy = (y1 - y0) / L;
      for (let s = 8; s < L; s += 15) for (const sgn of [1, -1]) {
        const off = a.w / 2 + 3.5;
        treeNear.push([x0 + ux * s - uy * off * sgn, y0 + uy * s + ux * off * sgn, 0.9 + 0.3 * rnd()]);
      }
    }
  }
  // keep trees off every road surface
  const onRoad = (x, y) => segs.some(([x0, y0, x1, y1, hw]) => {
    const dx = x1 - x0, dy = y1 - y0, L2 = dx * dx + dy * dy;
    const t = Math.max(0, Math.min(1, ((x - x0) * dx + (y - y0) * dy) / L2));
    return Math.hypot(x - x0 - t * dx, y - y0 - t * dy) < hw + 2;
  });

  // ------------------------------------------------------------- build all instanced batches
  for (const b of Object.values(B)) b.build();
  for (const t of [...APT, ...TOWER]) t.b.build();
  for (const b of [houseBody, houseRoof, shed, trailer, parked]) b.build();
  function forest(spots, shadow) {
    const trunks = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.25, 0.35, 3, 5), new THREE.MeshStandardMaterial({ color: 0x6b4f3a }), spots.length);
    const crowns = new THREE.InstancedMesh(new THREE.IcosahedronGeometry(2.6, 0), new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 1, flatShading: true }), spots.length);
    spots.forEach(([x, y, s], i) => {
      m4.compose(P(x, y, GROUND + 1.5 * s), q.identity(), sv.set(s, s, s)); trunks.setMatrixAt(i, m4);
      m4.compose(P(x, y, GROUND + 4.3 * s), q.setFromAxisAngle(UP, rnd() * 6), sv.set(s, s * 1.15, s)); crowns.setMatrixAt(i, m4);
      crowns.setColorAt(i, col.setHSL(0.24 + 0.08 * rnd(), 0.32, 0.3 + 0.1 * rnd()));
    });
    trunks.castShadow = crowns.castShadow = shadow;
    group.add(trunks, crowns);
  }
  // only the old-town trees (inside the sun's shadow map) cast shadows; the rest would cost frame rate for nothing
  forest(coreTrees, true);
  forest(treeNear.filter(([x, y]) => !onRoad(x, y) && Math.abs(y - 2650) > 20).concat(treeFar.filter(([x, y]) => y > 2680 ? !onRoad(x, y) : true)), false);

  // ------------------------------------------------------------- moving traffic (right-hand)
  const lanes = { arterial: [3.4, 7.2], coastal: [3.5], motorway: [3.4, 7.9, 12.4] };
  const speeds = { arterial: 13, coastal: 11, motorway: 24 };
  const vehicles = [];
  for (const a of arterials) {
    for (const dir of [1, -1]) {
      const pts = dir > 0 ? a.pts : [...a.pts].reverse();
      const cum = [0];
      for (let i = 1; i < pts.length; i++) cum.push(cum[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]));
      const total = cum.at(-1);
      for (const lane of lanes[a.kind]) {
        const n = Math.floor(total / (a.kind === "motorway" ? 140 : 110));
        for (let k = 0; k < n; k++) vehicles.push({ pts, cum, total, lane, s0: (k + rnd() * 0.6) * total / n, v: speeds[a.kind] * (0.85 + 0.3 * rnd()) * (lane > 7 && a.kind === "motorway" ? 1.15 : 1), truck: rnd() < (a.pts[0][1] === 168 ? 0.45 : 0.18), h: a.kind === "motorway" ? VIADUCT : 0 });
      }
    }
  }
  const cars = vehicles.filter((v) => !v.truck), trucks = vehicles.filter((v) => v.truck);
  const carBody = new THREE.InstancedMesh(new THREE.BoxGeometry(1.8, 0.9, 4.4).translate(0, 0.75, 0), new THREE.MeshStandardMaterial({ roughness: 0.35, metalness: 0.4 }), cars.length);
  const carTop = new THREE.InstancedMesh(new THREE.BoxGeometry(1.6, 0.6, 2.3).translate(0, 1.5, -0.3), new THREE.MeshStandardMaterial({ color: 0x1f2a33, roughness: 0.2 }), cars.length);
  const cab = new THREE.InstancedMesh(new THREE.BoxGeometry(2.5, 3.0, 2.4).translate(0, 1.9, -6.4), new THREE.MeshStandardMaterial({ color: 0xe4e6e8, roughness: 0.4 }), trucks.length);
  const box = new THREE.InstancedMesh(new THREE.BoxGeometry(2.5, 2.6, 12.2).translate(0, 2.6, 1.2), new THREE.MeshStandardMaterial({ map: containerTexture("#ffffff"), roughness: 0.7 }), trucks.length);
  cars.forEach((v, i) => carBody.setColorAt(i, col.setHex(pick(carColors))));
  trucks.forEach((v, i) => box.setColorAt(i, col.setHex(pick(boxColors))));
  for (const im of [carBody, carTop, cab, box]) im.frustumCulled = false;
  group.add(carBody, carTop, cab, box);
  const place = (v, t) => {
    const s = (((v.s0 + v.v * t) % v.total) + v.total) % v.total;
    let i = 1;
    while (i < v.cum.length - 1 && v.cum[i] < s) i++;
    const [x0, y0] = v.pts[i - 1], [x1, y1] = v.pts[i];
    const L = v.cum[i] - v.cum[i - 1], f = (s - v.cum[i - 1]) / L;
    const ux = (x1 - x0) / L, uy = (y1 - y0) / L;
    // local -Z is the front of the vehicle: rotate so it points along the direction of travel
    m4.compose(P(x0 + (x1 - x0) * f - uy * v.lane, y0 + (y1 - y0) * f + ux * v.lane, H_ROAD + v.h), q.setFromAxisAngle(UP, Math.atan2(-uy, ux)), sv.set(1, 1, 1));
  };
  updates.push((time) => {
    cars.forEach((v, i) => { place(v, time); carBody.setMatrixAt(i, m4); carTop.setMatrixAt(i, m4); });
    trucks.forEach((v, i) => { place(v, time); cab.setMatrixAt(i, m4); box.setMatrixAt(i, m4); });
    for (const im of [carBody, carTop, cab, box]) im.instanceMatrix.needsUpdate = true;
  });

  // ------------------------------------------------------------- port fence and gate
  const fencePosts = [];
  for (let x = -700; x <= 300; x += 4) if (Math.abs(x - 40) > 14) fencePosts.push(x);
  const posts = new THREE.InstancedMesh(new THREE.BoxGeometry(0.1, 2.4, 0.1), new THREE.MeshStandardMaterial({ color: 0x9aa1a8 }), fencePosts.length);
  fencePosts.forEach((x, i) => { m4.makeTranslation(...P(x, 166, GROUND + 1.2).toArray()); posts.setMatrixAt(i, m4); });
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(1000, 2.2), new THREE.MeshStandardMaterial({ color: 0xb8bec4, transparent: true, opacity: 0.35, side: THREE.DoubleSide }));
  mesh.position.copy(P(-200, 166, GROUND + 1.2));
  mesh.rotation.y = Math.PI / 2;
  group.add(posts, mesh);
  const gate = new THREE.Mesh(facadeBox(8, 4, 6), [facades[0], facades[0], coreRoof, coreRoof, facades[0], facades[0]]);
  gate.position.copy(P(40, 172, GROUND + 2));
  const canopy = new THREE.Mesh(new THREE.BoxGeometry(20, 0.5, 26), new THREE.MeshStandardMaterial({ color: 0xe5e7ea }));
  canopy.position.copy(P(40, 166, GROUND + 5.5));
  gate.castShadow = canopy.castShadow = true;
  group.add(gate, canopy);

  // ------------------------------------------------------------- rail line + moving container train
  const railY = 176;
  const nSleep = Math.floor(1100 / 0.9);
  const sleepers = new THREE.InstancedMesh(new THREE.BoxGeometry(2.8, 0.15, 0.25), new THREE.MeshStandardMaterial({ color: 0x5a4a3c }), nSleep);
  for (let i = 0; i < nSleep; i++) { m4.makeTranslation(...P(-750 + i * 0.9, railY, GROUND + 0.1).toArray()); sleepers.setMatrixAt(i, m4); }
  group.add(sleepers);
  const railMat = new THREE.MeshStandardMaterial({ color: 0x8c949b, metalness: 0.8, roughness: 0.3 });
  for (const off of [-0.72, 0.72]) {
    const rail = new THREE.Mesh(new THREE.BoxGeometry(0.12, 0.16, 1100), railMat);
    rail.position.copy(P(-200, railY + off, GROUND + 0.25));
    group.add(rail);
  }
  const train = new THREE.Group();
  const loco = new THREE.Mesh(new THREE.BoxGeometry(3, 4, 18), new THREE.MeshStandardMaterial({ color: 0xc8102e, roughness: 0.5 }));
  loco.position.set(0, 2.6, -9);
  train.add(loco);
  const flat = new THREE.MeshStandardMaterial({ color: 0x3a3f45 });
  const ctex = ["#2d5f9b", "#9b2d2d", "#3c7d4a", "#c58a2b", "#6b6f74", "#7a3f8f"].map((c) => new THREE.MeshStandardMaterial({ map: containerTexture(c), roughness: 0.7 }));
  for (let k = 0; k < 10; k++) {
    const z = 3 + k * 15;
    const car = new THREE.Mesh(new THREE.BoxGeometry(2.8, 0.8, 14), flat);
    car.position.set(0, 1.2, z);
    const cbox = new THREE.Mesh(new THREE.BoxGeometry(2.44, 2.59, 12.2), ctex[(k * 5) % ctex.length]);
    cbox.position.set(0, 2.9, z);
    train.add(car, cbox);
  }
  train.traverse((o) => { o.castShadow = true; });
  group.add(train);
  updates.push((time) => {
    const span = 1500, x = -850 + ((time * 6) % span);   // northbound, wraps around
    train.position.copy(P(x, railY, GROUND + 0.3));
  });

  return (time) => { for (const f of updates) f(time); };
}
