// visualization/coast.js
// Natural coastline around the port: an irregular (fractal) shoreline that turns back
// from the ends of the straight quay wall, sloping sand beaches, rock-armour revetments
// where reclaimed port land meets the sea, and a curved rubble-mound breakwater.
// Coordinates are NED (x North, y East) like the simulator; presentation only.
import * as THREE from "three";
import { groundTexture } from "./textures.js";

const LAND = 3.45;          // land surface height [m]

let seed = 101;
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);

// smooth 1-D fractal noise from a few sines with random phases
function fractal(amp, scales) {
  const ph = scales.map(() => rnd() * Math.PI * 2);
  return (t) => scales.reduce((s, sc, i) => s + (amp / (i + 1)) * Math.sin(t / sc + ph[i]), 0);
}

/** Coast polyline (list of [north, east]) from the quay end outwards. */
function coastLine(fromX, toX, step, baseEast, noise, start) {
  const pts = [start];
  const dir = Math.sign(toX - fromX);
  for (let x = fromX; dir > 0 ? x <= toX : x >= toX; x += step * dir) {
    const t = Math.min(1, Math.abs(x - fromX) / 160);            // blend away from the corner
    pts.push([x, start[1] + (baseEast + noise(x) - start[1]) * (t * t * (3 - 2 * t))]);
  }
  return pts;
}

export function buildCoast(group, nedToWorld) {
  const P = (x, y, h) => nedToWorld(x, y, h);
  // natural shorelines are smooth at small scales and irregular at large ones
  const nNorth = fractal(38, [180, 75, 31]);
  const nSouth = fractal(34, [210, 70, 29]);
  // north of the port: from the quay corner (300, 160) out to x = 2200
  const north = coastLine(330, 2300, 12, 210, nNorth, [300, 160]);
  // south of the port: from the corner (-700, 160) down to x = -2400
  const south = coastLine(-730, -2500, 12, 240, nSouth, [-700, 160]);

  // ---------------------------------------------------------------- land polygon
  // shape coordinates: X = East, Y = North (rotateX(-pi/2) maps them to world X, -Z)
  const shape = new THREE.Shape();
  const far = 3800;
  shape.moveTo(far, -2500);
  for (const [x, y] of [...south].reverse()) shape.lineTo(y, x);
  shape.lineTo(160, -700); shape.lineTo(160, 300);                 // back of the port apron
  for (const [x, y] of north) shape.lineTo(y, x);
  shape.lineTo(far, 2300);
  shape.closePath();
  const landGeo = new THREE.ShapeGeometry(shape, 1);
  landGeo.rotateX(-Math.PI / 2);
  const land = new THREE.Mesh(landGeo, new THREE.MeshStandardMaterial({ map: groundTexture("#a9b59c"), roughness: 1 }));
  // world-space UVs: the soft ground texture repeats every 220 m (no visible grid)
  const pos = landGeo.attributes.position, uv = landGeo.attributes.uv;
  for (let i = 0; i < pos.count; i++) uv.setXY(i, pos.getX(i) / 220, pos.getZ(i) / 220);
  land.position.y = LAND;
  land.receiveShadow = true;
  group.add(land);

  // ---------------------------------------------------------------- beaches
  // a sloping strip from the land edge down under the water line, width varies 14-30 m
  const beachW = fractal(7, [120, 45]);
  // a beach profile from the dune edge (grass) through dry and wet sand to below the water
  const PROFILE = [[0.0, LAND + 0.03, 0xaeb38e], [0.12, LAND - 0.25, 0xd8cba6], [0.45, 1.7, 0xe2d4ad], [0.75, 0.35, 0xc2ae84], [1.0, -1.4, 0x8f8063]];
  function beach(line, seawardSign, fadeIn = 0) {
    const v = [], c = [], idx = [];
    const n = PROFILE.length, cc = new THREE.Color();
    line.forEach(([x, y], i) => {
      const ramp = fadeIn ? Math.min(1, i / fadeIn) : 1;        // beach width grows from zero next to the revetment
      const w = (10 + 18 * ramp) + beachW(x) * ramp;
      for (const [f, h, hex] of PROFILE) {
        v.push(...P(x, y - seawardSign * w * f, h).toArray());
        c.push(...cc.setHex(hex).toArray());
      }
      if (i) for (let s = 0; s < n - 1; s++) { const k = n * (i - 1) + s, k2 = n * i + s; idx.push(k, k2, k + 1, k + 1, k2, k2 + 1); }
    });
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(v, 3));
    g.setAttribute("color", new THREE.Float32BufferAttribute(c, 3));
    g.setIndex(idx);
    g.computeVertexNormals();
    const mesh = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 1, side: THREE.DoubleSide }));
    mesh.receiveShadow = true;
    group.add(mesh);
  }
  // the first ~200 m next to the port are armoured (revetment) instead of beach
  beach(north.filter(([x]) => x > 500), 1, 6);
  beach(south.filter(([x]) => x < -900), 1, 6);

  // ---------------------------------------------------------------- rock armour (instanced)
  const rockGeo = new THREE.IcosahedronGeometry(1, 0);
  const rockMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 1, flatShading: true });
  const rocks = [];
  // revetment along a polyline: rocks between the land edge and below the water line
  function armour(line, density = 1.0, size = [1.6, 3.4], width = 14) {
    for (let i = 1; i < line.length; i++) {
      const [x0, y0] = line[i - 1], [x1, y1] = line[i];
      const len = Math.hypot(x1 - x0, y1 - y0);
      const n = Math.ceil(len * density);
      for (let k = 0; k < n; k++) {
        const t = rnd(), across = rnd();
        const x = x0 + (x1 - x0) * t, y = y0 + (y1 - y0) * t;
        // normal pointing seaward (to the west for a mostly North-South line)
        const nx = -(y1 - y0) / len, ny = (x1 - x0) / len;
        const sgn = ny < 0 ? 1 : -1;
        const off = across * width;
        const h = LAND - 0.2 - across * (LAND + 1.5);
        rocks.push([x + sgn * nx * off, y + sgn * ny * off, h, size[0] + rnd() * (size[1] - size[0])]);
      }
    }
  }
  // revetments overlap the start of the beaches so the transition is gradual
  armour(north.filter(([x]) => x <= 560), 1.6);
  armour(south.filter(([x]) => x >= -960), 1.6);
  armour([[300, 0], [300, 160]], 1.4, [1.4, 3.0], 12);              // north end of the quay apron
  armour([[-700, 160], [-700, 0]], 1.4, [1.4, 3.0], 12);            // south end of the quay apron

  // ---------------------------------------------------------------- rubble-mound breakwater
  // curved alignment west of the approach channel, head (with the lighthouse) to the north
  const bwLine = [];
  for (let k = 0; k <= 40; k++) {
    const t = k / 40;
    bwLine.push([-560 + 590 * t, -470 + 70 * Math.sin(t * Math.PI * 0.9) + 25 * t]);
  }
  // core: trapezoid strip with a concrete crest
  const core = [], coreIdx = [];
  bwLine.forEach(([x, y], i) => {
    const crestW = 5, baseW = 26;
    for (const [off, h] of [[-baseW, -3], [-crestW, 4.5], [crestW, 4.5], [baseW, -3]]) core.push(...P(x, y + off, h).toArray());
    if (i) for (let s = 0; s < 3; s++) { const a = 4 * (i - 1) + s, b = 4 * i + s; coreIdx.push(a, b, a + 1, a + 1, b, b + 1); }
  });
  const coreGeo = new THREE.BufferGeometry();
  coreGeo.setAttribute("position", new THREE.Float32BufferAttribute(core, 3));
  coreGeo.setIndex(coreIdx);
  coreGeo.computeVertexNormals();
  group.add(new THREE.Mesh(coreGeo, new THREE.MeshStandardMaterial({ color: 0x7c8084, roughness: 1, side: THREE.DoubleSide })));
  const crest = [], crestIdx = [];
  bwLine.forEach(([x, y], i) => {
    crest.push(...P(x, y - 3, 4.6).toArray(), ...P(x, y + 3, 4.6).toArray());
    if (i) { const a = 2 * (i - 1); crestIdx.push(a, a + 2, a + 1, a + 1, a + 2, a + 3); }
  });
  const crestGeo = new THREE.BufferGeometry();
  crestGeo.setAttribute("position", new THREE.Float32BufferAttribute(crest, 3));
  crestGeo.setIndex(crestIdx);
  crestGeo.computeVertexNormals();
  group.add(new THREE.Mesh(crestGeo, new THREE.MeshStandardMaterial({ color: 0xc9c6bf, roughness: 0.9, side: THREE.DoubleSide })));
  // armour units on both flanks
  for (let i = 1; i < bwLine.length; i++) {
    const [x0, y0] = bwLine[i - 1], [x1, y1] = bwLine[i];
    for (let k = 0; k < 26; k++) {
      const t = rnd(), side = rnd() < 0.5 ? -1 : 1, a = 4 + rnd() * 20;
      rocks.push([x0 + (x1 - x0) * t, y0 + (y1 - y0) * t + side * a, 4.2 - (a - 4) * 0.36, 1.8 + rnd() * 2.2]);
    }
  }

  const inst = new THREE.InstancedMesh(rockGeo, rockMat, rocks.length);
  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), e = new THREE.Euler(), col = new THREE.Color();
  rocks.forEach(([x, y, h, s], i) => {
    e.set(rnd() * 6, rnd() * 6, rnd() * 6);
    m4.compose(P(x, y, h), q.setFromEuler(e), new THREE.Vector3(s, s * (0.6 + 0.4 * rnd()), s * (0.8 + 0.4 * rnd())));
    inst.setMatrixAt(i, m4);
    // natural grey-brown granite, some lighter (weathered), some darker (wet, near the water)
    const wetDark = h < 0.8 ? 0.12 : 0;
    inst.setColorAt(i, col.setHSL(0.07 + 0.04 * rnd(), 0.06 + 0.08 * rnd(), 0.5 + 0.2 * rnd() - wetDark));
  });
  inst.castShadow = true; inst.receiveShadow = true;
  group.add(inst);

  const head = bwLine.at(-1);
  return { breakwaterHead: head };
}
