// visualization/ship.js
// 3D model of HV-100, a hypothetical 100 m geared feeder container ship (L = 100 m, B = 16 m).
// The hull is lofted from sections like a real lines plan: a flat bottom with a bilge radius,
// a parallel midbody, a fine entrance with a bulbous bow and a raked, flared stem, a transom
// stern with a skeg, sheer and a raised forecastle with a bulwark. Smooth normals and a painted
// plate texture (antifouling, boot-top, topsides, weld seams) avoid the "toy" look of boxes.
// On deck: hatch coamings, container stacks with lashing bridges, two pedestal cranes, an aft
// deckhouse with bridge wings, a streamlined funnel, a radar mast and mooring gear.
// Built with the bow toward -Z (North), origin at midship, waterline at y = 0, +X = starboard.
// Presentation only; the simulator uses the 3-DOF model, not this geometry.
import * as THREE from "three";
import { nedToWorld } from "./harbor.js";
import { containerTexture, draftMarksTexture, textTexture, windowsTexture } from "./textures.js";

const L = 100, B = 16;
const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

// ---------------------------------------------------------------- painted hull plating
function hullTexture({ topside = "#22344a", stripe = null, T, H }) {
  const c = document.createElement("canvas");
  c.width = 256; c.height = 512;
  const g = c.getContext("2d");
  const zToY = (z) => c.height * (1 - (z + T) / H);       // texture v covers z = -T .. H - T
  const band = (z0, z1, col) => { g.fillStyle = col; g.fillRect(0, zToY(z1), c.width, zToY(z0) - zToY(z1)); };
  band(-T, -0.15, "#7b2b23");                               // antifouling
  band(-0.15, 0.45, "#1e2226");                             // boot-top
  band(0.45, H - T, topside);                                // topsides
  if (stripe) band(H - T - 3.3, H - T - 2.95, stripe);       // thin company stripe (controller colour)
  // plate seams: vertical butts every 10 m (= texture width) and horizontal strakes every ~2.4 m
  g.fillStyle = "rgba(0,0,0,0.16)";
  g.fillRect(0, 0, 2, c.height);
  for (let z = -T + 2.4; z < H - T; z += 2.4) g.fillRect(0, zToY(z), c.width, 1.5);
  // faint streaks and weathering
  for (let i = 0; i < 70; i++) {
    const x = Math.random() * c.width, y = zToY(0.6 + Math.random() * (H - T - 1)), h = 10 + Math.random() * 60;
    const grad = g.createLinearGradient(0, y, 0, y + h);
    grad.addColorStop(0, `rgba(${Math.random() < 0.3 ? "120,70,40" : "0,0,0"},0.10)`); grad.addColorStop(1, "rgba(0,0,0,0)");
    g.fillStyle = grad; g.fillRect(x, y, 1.5 + Math.random() * 2, h);
  }
  const img = g.getImageData(0, 0, c.width, c.height);
  for (let i = 0; i < img.data.length; i += 4) { const n = (Math.random() - 0.5) * 8; img.data[i] += n; img.data[i + 1] += n; img.data[i + 2] += n; }
  g.putImageData(img, 0, 0);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.wrapS = THREE.RepeatWrapping; t.wrapT = THREE.ClampToEdgeWrapping;
  t.anisotropy = 8;
  return t;
}

/**
 * Lofted hull. s = longitudinal position (+ forward), z = height above the waterline.
 * Returns meshes plus hb(s, z) (half-breadth) and deckAt(s) so fittings can be placed on it.
 */
export function loftHull({ L, B, T, D0, sheer = 0.8, fc = 2.2, fcStart = 0.33, bowStart = 0.15, sternStart = -0.28,
  rake = 3.5, bulb = 2.2, bilgeR = 2.0, entryPow = 1.4, topside = "#22344a", stripe = null, deckColor = 0x56665a, bulwark = 1.1 }) {
  const half = L / 2;
  const deckAt = (s) => D0 + sheer * (s > 0 ? 1 : 0.55) * (s / half) ** 2 + fc * smooth(fcStart * half - 2, fcStart * half + 1, s);
  const wallAt = (s) => deckAt(s) + bulwark * smooth(fcStart * half - 6, fcStart * half - 2, s);
  // stem (forward end) and stern (aft end) positions at height z
  const sFore = (z) => {
    if (bulb > 0 && z < -1.2) return half + bulb * Math.sin(Math.PI * (z + T) / (T - 1.2)) ** 0.7;
    const h = Math.max(0, (z + 1.2) / (D0 + fc + 1.2));
    return half + rake * h ** 1.3;
  };
  const sAft = (z) => -half + (L * 0.025) * (1 - smooth(-1.6, 0.4, z));        // transom above water, stern post below
  const taper = (s, z) => {
    const hN = smooth(-T, D0, z);                                                  // 0 at keel, 1 at deck
    const sb = bowStart * half, st = sternStart * half;
    if (s > sb) {
      const t = Math.min(1, (s - sb) / (sFore(z) - sb));
      const p = bulb > 0 && z < -1.2 ? 2.6 : entryPow + 1.6 * hN;                 // fine entrance low, flared high
      return Math.sqrt(Math.max(0, 1 - t ** p));
    }
    if (s < st) {
      const t = Math.min(1, (st - s) / (st - sAft(z)));
      const above = 1 - 0.2 * t * t, below = 1 - 0.93 * t ** 1.5;                  // wide transom, skeg below
      const w = smooth(-2.2, 0.6, z);
      return below + (above - below) * w;
    }
    return 1;
  };
  const base = (z) => (z >= -T + bilgeR ? B / 2 : B / 2 - bilgeR + Math.sqrt(Math.max(0, bilgeR ** 2 - (z - (-T + bilgeR)) ** 2)));
  const hb = (s, z) => base(z) * taper(s, z);

  // section rows (midship y, z); the last two rows follow the deck / bulwark height
  const rows = [[0, -T], [(B / 2 - bilgeR) * 0.5, -T], [B / 2 - bilgeR, -T]];
  for (let k = 1; k <= 6; k++) { const a = (k / 6) * Math.PI / 2; rows.push([B / 2 - bilgeR + bilgeR * Math.sin(a), -T + bilgeR - bilgeR * Math.cos(a)]); }
  for (const z of [-T + bilgeR + 0.8, -1.2, -0.15, 0.45, 1.6, 2.8]) if (z > -T + bilgeR) rows.push([B / 2, z]);
  rows.push([B / 2, "deck"], [B / 2, "wall"]);
  const NU = 90, NV = rows.length, H = D0 + fc + bulwark + T + 1;
  const tex = hullTexture({ topside, stripe, T, H });
  const hullMat = new THREE.MeshStandardMaterial({ map: tex, roughness: 0.55, metalness: 0.15, side: THREE.DoubleSide });

  const deckEdge = [];   // [s, half-breadth at deck]
  const meshes = [];
  for (const side of [1, -1]) {
    const pos = [], uv = [], idx = [];
    for (let i = 0; i <= NU; i++) {
      const u = i / NU;
      for (let j = 0; j < NV; j++) {
        let [y0, z] = rows[j];
        // each row has its own length (raked stem, bulb, stern post)
        const zEff = z === "deck" || z === "wall" ? D0 : z;
        const s = sAft(zEff) + u * (sFore(zEff) - sAft(zEff));
        if (z === "deck") z = deckAt(s) - 0.02;
        if (z === "wall") z = wallAt(s);
        const y = (y0 / (B / 2)) * base(Math.min(z, D0)) * taper(s, Math.min(z, D0 + 2)) * (y0 === B / 2 ? 1 : 1);
        pos.push(side * y, z, -s);
        uv.push(s / 10, (z + T) / H);
        if (side === 1 && rows[j][1] === "deck") deckEdge.push([s, y]);
      }
    }
    for (let i = 0; i < NU; i++) for (let j = 0; j < NV - 1; j++) {
      const a = i * NV + j, b = (i + 1) * NV + j;
      if (side > 0) idx.push(a, b, b + 1, a, b + 1, a + 1); else idx.push(a, b + 1, b, a, a + 1, b + 1);
    }
    // transom: close the aft end between the centreline and this side
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
    geo.setIndex(idx);
    geo.computeVertexNormals();
    const m = new THREE.Mesh(geo, hullMat);
    m.castShadow = true; m.receiveShadow = true;
    meshes.push(m);
    // transom plate (flat) from the waterline up, aft end of the rows
    const tp = [], ti = [];
    for (let j = 0; j < NV; j++) {
      const [y0, z0] = rows[j];
      const zEff = z0 === "deck" || z0 === "wall" ? D0 : z0;
      const s = sAft(zEff);
      const z = z0 === "deck" ? deckAt(s) : z0 === "wall" ? wallAt(s) : z0;
      tp.push(0, z, -s + 0.01, side * (y0 / (B / 2)) * base(Math.min(z, D0)) * taper(s, Math.min(z, D0)), z, -s + 0.01);
      if (j) { const k = 2 * (j - 1); ti.push(k, k + 1, k + 3, k, k + 3, k + 2); }
    }
    const tg = new THREE.BufferGeometry();
    tg.setAttribute("position", new THREE.Float32BufferAttribute(tp, 3));
    tg.setIndex(ti);
    tg.computeVertexNormals();
    meshes.push(new THREE.Mesh(tg, new THREE.MeshStandardMaterial({ color: new THREE.Color(topside), roughness: 0.6, side: THREE.DoubleSide })));
  }
  // deck plating: strip between the deck edges
  const dp = [], di = [];
  deckEdge.forEach(([s, y], i) => {
    dp.push(-y * 0.995, deckAt(s), -s, y * 0.995, deckAt(s), -s);
    if (i) { const k = 2 * (i - 1); di.push(k, k + 2, k + 1, k + 1, k + 2, k + 3); }
  });
  const dg = new THREE.BufferGeometry();
  dg.setAttribute("position", new THREE.Float32BufferAttribute(dp, 3));
  dg.setIndex(di);
  dg.computeVertexNormals();
  const deck = new THREE.Mesh(dg, new THREE.MeshStandardMaterial({ color: deckColor, roughness: 0.85, side: THREE.DoubleSide }));
  deck.receiveShadow = true;
  meshes.push(deck);
  return { meshes, hb, deckAt, sFore, sAft };
}

// ---------------------------------------------------------------- superstructure, cargo, cranes, fittings
function buildTopside(H, seriesColor, name) {
  const g = new THREE.Group();
  const steel = new THREE.MeshStandardMaterial({ color: 0xd9dcdf, roughness: 0.5, metalness: 0.4 });
  const dark = new THREE.MeshStandardMaterial({ color: 0x2b2f34, roughness: 0.6, metalness: 0.4 });
  const white = new THREE.MeshStandardMaterial({ color: 0xeeeeea, roughness: 0.65 });
  const grey = new THREE.MeshStandardMaterial({ color: 0x8d949a, roughness: 0.6, metalness: 0.3 });
  const machinery = new THREE.MeshStandardMaterial({ color: 0x4f6d3a, roughness: 0.7 });
  const radars = [];
  const at = (s) => -s;                                     // s (+fwd) -> local z

  // ---- hatch coamings and containers (4 x 40 ft bays + 1 x 20 ft bay)
  const bays = [[24.5, 12.2], [10.8, 12.2], [-2.9, 12.2], [-16.6, 12.2], [-27.0, 6.1]];
  const coamMat = new THREE.MeshStandardMaterial({ color: 0x3c4f63, roughness: 0.6, metalness: 0.2 });
  const slots = [];
  const crossRows = [-6.25, -3.75, -1.25, 1.25, 3.75, 6.25];
  let seed = 5;
  const r = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  for (const [s, len] of bays) {
    const d = H.deckAt(s);
    const coam = new THREE.Mesh(new THREE.BoxGeometry(15.2, 1.3, len + 0.7), coamMat);
    coam.position.set(0, d + 0.65, at(s));
    coam.castShadow = true; coam.receiveShadow = true;
    g.add(coam);
    const maxHalf = H.hb(s, d) - 0.9;
    for (const x of crossRows) {
      if (Math.abs(x) + 1.22 > maxHalf) continue;
      const tiers = len < 10 ? 2 : Math.abs(x) > 5 ? 2 + (r() < 0.5 ? 1 : 0) : 3 + (r() < 0.5 ? 1 : 0);
      const n = r() < 0.08 ? 0 : tiers;
      for (let t = 0; t < n; t++) slots.push([x, d + 1.3 + 1.295 + t * 2.6, at(s), len]);
    }
    // lashing bridge aft of the bay
    if (len > 10) {
      const lb = new THREE.Mesh(new THREE.BoxGeometry(15.4, 2.4, 0.35), grey);
      lb.position.set(0, d + 1.3 + 1.2, at(s - len / 2 - 0.55));
      g.add(lb);
    }
  }
  const boxColors = [0x2b5d8c, 0x9a3a33, 0x4b6f4e, 0xb98a3e, 0x6e747a, 0xd6d3cc, 0x1f3f63, 0x8c5a2b, 0x546b7a, 0xa9473b];
  for (const len of [12.19, 6.06]) {
    const list = slots.filter((q) => (len > 10 ? q[3] > 10 : q[3] < 10));
    const inst = new THREE.InstancedMesh(new THREE.BoxGeometry(2.44, 2.59, len), new THREE.MeshStandardMaterial({ map: containerTexture("#ffffff"), roughness: 0.7 }), list.length);
    const m4 = new THREE.Matrix4(), col = new THREE.Color();
    list.forEach(([x, y, z], i) => { m4.makeTranslation(x, y, z); inst.setMatrixAt(i, m4); inst.setColorAt(i, col.setHex(boxColors[Math.floor(r() * boxColors.length)])); });
    inst.castShadow = true; inst.receiveShadow = true;
    g.add(inst);
  }

  // ---- two pedestal cranes on the port side, jibs stowed fore-and-aft
  const craneMat = new THREE.MeshStandardMaterial({ color: 0xd8b13a, roughness: 0.5, metalness: 0.2 });
  for (const s of [17.6, -9.75]) {
    const d = H.deckAt(s), x = -6.6;
    const ped = new THREE.Mesh(new THREE.CylinderGeometry(0.85, 1.05, 9, 16), craneMat);
    ped.position.set(x, d + 4.5, at(s));
    const house = new THREE.Mesh(new THREE.BoxGeometry(2.6, 2.4, 3.4), craneMat);
    house.position.set(x, d + 10.2, at(s));
    const cab = new THREE.Mesh(new THREE.BoxGeometry(1.3, 1.5, 1.5), new THREE.MeshStandardMaterial({ color: 0x2f3c46, roughness: 0.2, metalness: 0.5 }));
    cab.position.set(x + 1.6, d + 10.4, at(s) - 0.9);
    const pivot = new THREE.Group();
    pivot.position.set(x, d + 10.6, at(s));
    pivot.rotation.x = 0.16;                                // jib slightly raised, resting on its crutch
    const jibLen = 24;
    for (const dx of [-0.45, 0.45]) {
      const chord = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.5, jibLen).translate(0, 0, -jibLen / 2), craneMat);
      chord.position.x = dx;
      chord.scale.set(1, 1, 1);
      pivot.add(chord);
    }
    for (let k = 1; k < 12; k++) {                       // lattice cross members
      const m = new THREE.Mesh(new THREE.BoxGeometry(0.9, 0.12, 0.12), craneMat);
      m.position.set(0, 0, -k * 2);
      pivot.add(m);
    }
    const hook = new THREE.Mesh(new THREE.BoxGeometry(0.5, 0.8, 0.5), dark);
    hook.position.set(0, -2.6, -jibLen + 0.6);
    pivot.add(hook);
    const wire = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0, -jibLen + 0.6), new THREE.Vector3(0, -2.2, -jibLen + 0.6)]);
    pivot.add(new THREE.Line(wire, new THREE.LineBasicMaterial({ color: 0x222222 })));
    const crutch = new THREE.Mesh(new THREE.BoxGeometry(0.4, 6, 0.4), grey);
    crutch.position.set(x, d + 3, at(s + 20));
    g.add(ped, house, cab, pivot, crutch);
  }

  // ---- aft deckhouse: 4 tiers + bridge deck with wings
  const sFront = -31.5;
  const dHouse = H.deckAt(-38);
  const tierH = 2.75;
  const winMat = (cols) => {
    const t = windowsTexture({ cols, rows: 1, wall: "#efefeb", glass: "#24333d", frame: "#cfd3d6", lit: 0.04 });
    return new THREE.MeshStandardMaterial({ map: t.map, emissiveMap: t.emissive, emissive: 0xffe2a0, emissiveIntensity: 0.12, roughness: 0.55 });
  };
  for (let k = 0; k < 4; k++) {
    const w = 13.4 - k * 0.5, len = 12.5 - k * 0.6;
    const side = winMat(5), front = winMat(6);
    const blk = new THREE.Mesh(new THREE.BoxGeometry(w, tierH, len), [side, side, white, white, front, front]);
    blk.position.set(0, dHouse + tierH / 2 + k * tierH, at(sFront - len / 2));
    blk.castShadow = true; blk.receiveShadow = true;
    const lip = new THREE.Mesh(new THREE.BoxGeometry(w + 0.7, 0.16, len + 0.7), steel);
    lip.position.set(0, dHouse + (k + 1) * tierH, at(sFront - len / 2));
    g.add(blk, lip);
  }
  const yB = dHouse + 4 * tierH;
  const bridgeMat = winMat(12);
  const bridge = new THREE.Mesh(new THREE.BoxGeometry(12, 2.7, 6.5), [winMat(3), winMat(3), white, white, bridgeMat, bridgeMat]);
  bridge.position.set(0, yB + 1.35, at(sFront - 3.6));
  bridge.castShadow = true;
  // bridge wings reach the ship's side (needed to see the quay when berthing)
  for (const sgn of [1, -1]) {
    const wing = new THREE.Mesh(new THREE.BoxGeometry(2.4, 0.25, 3.2), white);
    wing.position.set(sgn * 7.3, yB + 0.1, at(sFront - 2.2));
    const wingCab = new THREE.Mesh(new THREE.BoxGeometry(1.2, 1.2, 1.6), new THREE.MeshStandardMaterial({ color: 0x2a3944, roughness: 0.2, metalness: 0.5 }));
    wingCab.position.set(sgn * 8.0, yB + 0.85, at(sFront - 2.0));
    const rail = new THREE.Mesh(new THREE.BoxGeometry(2.4, 0.9, 0.05), steel);
    rail.position.set(sgn * 7.3, yB + 0.6, at(sFront - 0.65));
    g.add(wing, wingCab, rail);
  }
  const roof = new THREE.Mesh(new THREE.BoxGeometry(12.8, 0.25, 7.3), steel);
  roof.position.set(0, yB + 2.8, at(sFront - 3.6));
  g.add(bridge, roof);

  // ---- streamlined funnel with exhaust pipes and a band in the controller colour
  const fz = at(-44.5);
  const funnel = new THREE.Mesh(new THREE.CylinderGeometry(1, 1.12, 7.5, 28).scale(1.5, 1, 2.6), new THREE.MeshStandardMaterial({ color: 0xe8e8e4, roughness: 0.55 }));
  funnel.position.set(0, dHouse + 4 * tierH - 1.2, fz);
  const fBand = new THREE.Mesh(new THREE.CylinderGeometry(1.02, 1.04, 1.4, 28).scale(1.5, 1, 2.6), new THREE.MeshStandardMaterial({ color: seriesColor, roughness: 0.5 }));
  fBand.position.set(0, dHouse + 4 * tierH + 0.9, fz);
  const fTop = new THREE.Mesh(new THREE.CylinderGeometry(1.0, 1.0, 0.6, 28).scale(1.5, 1, 2.6), new THREE.MeshStandardMaterial({ color: 0x1b1d20 }));
  fTop.position.set(0, dHouse + 4 * tierH + 2.8, fz);
  g.add(funnel, fBand, fTop);
  for (const [dx, dz, r0] of [[-0.5, -0.6, 0.32], [0.5, -0.6, 0.32], [0, 0.9, 0.24]]) {
    const pipe = new THREE.Mesh(new THREE.CylinderGeometry(r0, r0, 1.6, 12), dark);
    pipe.position.set(dx, dHouse + 4 * tierH + 3.6, fz + dz);
    g.add(pipe);
  }

  // ---- radar mast on the wheelhouse roof
  const mastZ = at(sFront - 4.5);
  const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.22, 6, 8), steel);
  mast.position.set(0, yB + 5.8, mastZ);
  const tree = new THREE.Mesh(new THREE.BoxGeometry(5.5, 0.18, 0.3), steel);
  tree.position.set(0, yB + 7.2, mastZ);
  g.add(mast, tree);
  for (const [x, y, len] of [[-1.9, 7.6, 4.2], [1.9, 7.5, 3.0]]) {
    const pivot = new THREE.Group();
    pivot.position.set(x, yB + y, mastZ);
    pivot.add(new THREE.Mesh(new THREE.BoxGeometry(len, 0.16, 0.3), new THREE.MeshStandardMaterial({ color: 0xf2f3f4 })));
    g.add(pivot);
    radars.push(pivot);
  }
  for (const [x, h] of [[-0.8, 2.4], [0.9, 1.8]]) {      // VHF / GPS antennas
    const ant = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.04, h, 5), steel);
    ant.position.set(x, yB + 3 + h / 2, at(sFront - 6.5));
    g.add(ant);
  }

  // ---- forecastle: windlass, bitts, foremast, anchors
  const sFc = 42;
  const dFc = H.deckAt(sFc);
  for (const sgn of [1, -1]) {
    const drum = new THREE.Mesh(new THREE.CylinderGeometry(0.6, 0.6, 1.4, 16).rotateZ(Math.PI / 2), machinery);
    drum.position.set(sgn * 2.3, dFc + 0.8, at(sFc));
    const gypsy = new THREE.Mesh(new THREE.CylinderGeometry(0.75, 0.75, 0.5, 12).rotateZ(Math.PI / 2), dark);
    gypsy.position.set(sgn * 1.2, dFc + 0.8, at(sFc));
    const pipe = new THREE.Mesh(new THREE.CylinderGeometry(0.3, 0.3, 1.2, 10), dark);   // hawse pipe deck end
    pipe.position.set(sgn * 1.9, dFc + 0.2, at(sFc + 3));
    g.add(drum, gypsy, pipe);
    // stockless anchor in the hawse pocket
    const hbA = H.hb(45.5, 3.0);
    const shank = new THREE.Mesh(new THREE.BoxGeometry(0.25, 2.2, 0.35), dark);
    shank.position.set(sgn * (hbA + 0.12), 3.0, at(45.5));
    const flukes = new THREE.Mesh(new THREE.BoxGeometry(0.3, 0.6, 1.6), dark);
    flukes.position.set(sgn * (hbA + 0.15), 1.9, at(45.5));
    for (const m of [shank, flukes]) m.rotation.y = sgn * 0.5;
    g.add(shank, flukes);
  }
  const foremast = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.24, 8, 8), steel);
  foremast.position.set(0, dFc + 4, at(44));
  g.add(foremast);
  // bitts along the main deck and on the poop
  for (const [s, x] of [[37, 5.5], [-30.5, 7.0], [-47, 4.5], [-47, -4.5], [5, 7.3], [-21, 7.3]]) for (const sx of x > 0 ? [x, -x] : [x]) for (const dz of [-0.45, 0.45]) {
    const b = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.26, 0.7, 10), dark);
    b.position.set(sx, H.deckAt(s) + 0.35, at(s) + dz);
    g.add(b);
  }
  // railings on the main deck (posts + 2 rails), between the forecastle and the stern
  const posts = [], rails = [];
  for (const sgn of [1, -1]) {
    let prev = null;
    for (let s = -48; s <= 30; s += 2.5) {
      const d = H.deckAt(s), x = sgn * (H.hb(s, Math.min(d, 4.6)) - 0.15);
      posts.push([x, d, at(s)]);
      if (prev) for (const h of [0.55, 1.1]) rails.push(prev[0], prev[1] + h, prev[2], x, d + h, at(s));
      prev = [x, d, at(s)];
    }
  }
  const postMesh = new THREE.InstancedMesh(new THREE.BoxGeometry(0.06, 1.1, 0.06), steel, posts.length);
  const m4 = new THREE.Matrix4();
  posts.forEach(([x, d, z], i) => { m4.makeTranslation(x, d + 0.55, z); postMesh.setMatrixAt(i, m4); });
  const railGeo = new THREE.BufferGeometry();
  railGeo.setAttribute("position", new THREE.Float32BufferAttribute(rails, 3));
  g.add(postMesh, new THREE.LineSegments(railGeo, new THREE.LineBasicMaterial({ color: 0xe5e7ea })));

  // ---- free-fall lifeboat on its stern ramp, ensign
  const dP = H.deckAt(-48);
  const ramp = new THREE.Mesh(new THREE.BoxGeometry(3.0, 0.25, 7), steel);
  ramp.position.set(0, dP + 3.4, at(-46.3));
  ramp.rotation.x = -0.5;
  const boat = new THREE.Mesh(new THREE.CapsuleGeometry(1.05, 4.6, 6, 14).rotateX(Math.PI / 2), new THREE.MeshStandardMaterial({ color: 0xdd6a2a, roughness: 0.55 }));
  boat.scale.set(1, 0.85, 1);
  boat.position.set(0, dP + 4.6, at(-46.2));
  boat.rotation.x = -0.5;
  const staff = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, 4), steel);
  staff.position.set(0, dP + 2, at(-49.6));
  const flag = new THREE.Mesh(new THREE.PlaneGeometry(1.5, 0.95), new THREE.MeshStandardMaterial({ color: 0xb3172c, side: THREE.DoubleSide }));
  flag.position.set(0, dP + 3.5, at(-50.3));
  flag.rotation.y = Math.PI / 2;
  g.add(ramp, boat, staff, flag);

  // ---- navigation lights (small, as on a real ship)
  const light = (hex, x, y, z) => { const m = new THREE.Mesh(new THREE.SphereGeometry(0.18, 8, 8), new THREE.MeshBasicMaterial({ color: hex })); m.position.set(x, y, z); g.add(m); };
  light(0xffffff, 0, yB + 8.9, mastZ);
  light(0xffffff, 0, dFc + 8.1, at(44));
  light(0xff3b30, -8.6, yB + 1.4, at(sFront - 2.0));
  light(0x34c759, 8.6, yB + 1.4, at(sFront - 2.0));
  light(0xffffff, 0, dP + 1.2, at(-50.2));

  // ---- hull markings: name at the bow and on the transom, draft marks fore and aft
  const nameMat = new THREE.MeshBasicMaterial({ map: textTexture(name, { color: "#f2f2f2" }), transparent: true, depthWrite: false });
  for (const sgn of [1, -1]) {
    const plate = new THREE.Mesh(new THREE.PlaneGeometry(7, 1.75), nameMat);
    const zN = H.deckAt(36) - 1.2;
    plate.position.set(sgn * (H.hb(36, zN) + 0.05), zN, at(36));
    plate.rotation.y = sgn * Math.PI / 2;
    g.add(plate);
    for (const s of [43.5, -45]) {
      const marks = new THREE.Mesh(new THREE.PlaneGeometry(0.55, 4.2), new THREE.MeshBasicMaterial({ map: draftMarksTexture(7), transparent: true, depthWrite: false }));
      marks.position.set(sgn * (H.hb(s, -0.2) + 0.05), -0.4, at(s));
      marks.rotation.y = sgn * Math.PI / 2;
      g.add(marks);
    }
  }
  const sternName = new THREE.Mesh(new THREE.PlaneGeometry(11, 1.4), new THREE.MeshBasicMaterial({ map: textTexture(`${name}  ·  ROTTERDAM`, { font: "bold 64px Geist, Arial, sans-serif", color: "#f2f2f2", w: 1024, h: 128 }), transparent: true, depthWrite: false }));
  sternName.position.set(0, H.deckAt(-50) - 1.4, at(H.sAft(3)) + 0.06);
  g.add(sternName);
  g.traverse((o) => { if (o.isMesh && !o.material.transparent) o.castShadow = true; });
  return { group: g, radars };
}

// ---------------------------------------------------------------- wake
// A ribbon behind the stern built from recent positions; width grows and opacity
// fades with age. Opacity also scales with the recorded speed (visual only).
export function createWake(maxPoints = 140) {
  const positions = new Float32Array(maxPoints * 2 * 3);
  const alphas = new Float32Array(maxPoints * 2);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geo.setAttribute("alpha", new THREE.BufferAttribute(alphas, 1));
  const idx = [];
  for (let i = 0; i < maxPoints - 1; i++) { const a = 2 * i; idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2); }
  geo.setIndex(idx);
  const mat = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false,
    vertexShader: "attribute float alpha; varying float vA; void main(){ vA = alpha; gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }",
    fragmentShader: "varying float vA; void main(){ gl_FragColor = vec4(0.86, 0.92, 0.95, vA); }",
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.frustumCulled = false;
  const pts = [];  // {p: Vector3 (stern, world), dir: Vector3 (side), speed}

  function reset() { pts.length = 0; geo.setDrawRange(0, 0); }
  function add(stern, side, speed) {
    const last = pts[0];
    if (last && last.p.distanceTo(stern) < 2.0) return;
    pts.unshift({ p: stern.clone(), dir: side.clone(), speed });
    if (pts.length > maxPoints) pts.pop();
    const n = pts.length;
    for (let i = 0; i < n; i++) {
      const age = i / maxPoints;
      const w = 4 + 26 * age;
      const q = pts[i];
      const a = Math.min(1, q.speed / 1.5) * 0.55 * (1 - age);
      positions.set([q.p.x + q.dir.x * w, 0.35, q.p.z + q.dir.z * w, q.p.x - q.dir.x * w, 0.35, q.p.z - q.dir.z * w], i * 6);
      alphas[2 * i] = a; alphas[2 * i + 1] = a;
    }
    geo.attributes.position.needsUpdate = true;
    geo.attributes.alpha.needsUpdate = true;
    geo.setDrawRange(0, Math.max(0, (n - 1) * 6));
  }
  return { mesh, add, reset };
}

// ---------------------------------------------------------------- ship
/** Static model only (used for the moored ship at the neighbouring berth). */
export function createShipModel(seriesColor, { name = "HV-100", topside = "#22344a" } = {}) {
  const group = new THREE.Group();
  const stripe = "#" + new THREE.Color(seriesColor).getHexString();
  const H = loftHull({ L, B, T: 5.2, D0: 4.6, topside, stripe });
  group.add(...H.meshes);
  const top = buildTopside(H, seriesColor, name);
  group.add(top.group);
  return { group, H, radars: top.radars };
}

export function createShip(seriesColor) {
  const { group, radars } = createShipModel(seriesColor);

  // spade rudder behind the propeller, under the transom
  const rudderPivot = new THREE.Group();
  rudderPivot.position.set(0, -2.6, L / 2 - 2.4);
  const rudderShape = new THREE.Shape([new THREE.Vector2(0, 2.2), new THREE.Vector2(3.0, 2.0), new THREE.Vector2(3.2, -2.3), new THREE.Vector2(0.2, -2.4)]);
  const rudderGeo = new THREE.ExtrudeGeometry(rudderShape, { depth: 0.45, bevelEnabled: true, bevelThickness: 0.08, bevelSize: 0.08, bevelSegments: 2 }).translate(0, 0, -0.22).rotateY(-Math.PI / 2);
  const rudder = new THREE.Mesh(rudderGeo, new THREE.MeshStandardMaterial({ color: 0x7b2b23, roughness: 0.6 }));
  rudderPivot.add(rudder);
  group.add(rudderPivot);

  // 4-blade fixed-pitch propeller with skewed elliptical blades
  const prop = new THREE.Group();
  prop.position.set(0, -2.9, L / 2 - 5.0);
  const bladeMat = new THREE.MeshStandardMaterial({ color: 0xc9a35f, metalness: 0.9, roughness: 0.25 });
  const hub = new THREE.Mesh(new THREE.SphereGeometry(0.45, 12, 10).scale(1, 1, 1.6), bladeMat);
  prop.add(hub);
  for (let i = 0; i < 4; i++) {
    const holder = new THREE.Group();
    holder.rotation.z = (i * Math.PI) / 2;
    const blade = new THREE.Mesh(new THREE.SphereGeometry(1, 14, 8).scale(0.55, 1.0, 0.09), bladeMat);
    blade.position.y = 1.05;
    blade.rotation.set(0.0, 0.55, 0.18);
    holder.add(blade);
    prop.add(holder);
  }
  group.add(prop);

  // thruster jets (cones whose length ~ actual force), prop-wash cone
  const jetMat = new THREE.MeshBasicMaterial({ color: 0x8be9ff, transparent: true, opacity: 0.55, depthWrite: false });
  const makeJet = (z) => {
    const j = new THREE.Mesh(new THREE.ConeGeometry(1.2, 1, 16, 1, true).translate(0, -0.5, 0).rotateZ(Math.PI / 2), jetMat.clone());
    j.position.set(0, -0.3, z);
    group.add(j);
    return j;
  };
  const bowJet = makeJet(-42), sternJet = makeJet(42);
  const wash = new THREE.Mesh(new THREE.ConeGeometry(2.2, 1, 16, 1, true).translate(0, -0.5, 0).rotateX(-Math.PI / 2), jetMat.clone());
  wash.position.set(0, -0.6, L / 2 + 1);
  group.add(wash);

  const wake = createWake();
  const tmpStern = new THREE.Vector3(), tmpSide = new THREE.Vector3();

  function setJet(jet, frac) {
    // positive force pushes the hull to starboard (+X), so the water jet exits to port (-X)
    jet.visible = Math.abs(frac) > 0.03;
    if (!jet.visible) return;
    const len = 3 + 14 * Math.abs(frac);
    jet.scale.set(len, 1, 1);
    jet.position.x = frac > 0 ? -B / 2 : B / 2;
    jet.rotation.y = frac > 0 ? Math.PI : 0;          // cone opens toward +X by default
    jet.material.opacity = 0.25 + 0.45 * Math.abs(frac);
  }

  function setState(s, ship, frameDt, playing) {
    group.position.copy(nedToWorld(s.x, s.y, 0));
    group.rotation.y = -s.psi;                         // heading clockwise from North
    rudderPivot.rotation.y = s.rudder;                 // +delta: trailing edge swings to starboard
    for (const [i, r] of radars.entries()) r.rotation.y += frameDt * (i ? 2.4 : 1.6);   // radar scanners
    prop.rotation.z += (s.thrust / ship.max_thrust_ahead_N) * frameDt * 14;
    setJet(bowJet, s.bow_thrust / ship.max_bow_thrust_N);
    setJet(sternJet, s.stern_thrust / ship.max_stern_thrust_N);
    const t = s.thrust / ship.max_thrust_ahead_N;
    wash.visible = Math.abs(t) > 0.03;
    if (wash.visible) {
      wash.scale.set(1, 1, 4 + 22 * Math.abs(t));
      wash.rotation.y = t > 0 ? 0 : Math.PI;          // ahead: wash goes aft (+Z)
      wash.position.z = t > 0 ? L / 2 + 1 : L / 2 - 6;
    }
    if (playing) {
      tmpStern.set(0, 0, L / 2).applyEuler(group.rotation).add(group.position);
      tmpSide.set(1, 0, 0).applyEuler(group.rotation);
      wake.add(tmpStern, tmpSide, Math.hypot(s.u, s.v));
    }
  }
  return { group, setState, wake };
}
