// visualization/harbor.js
// Static harbour scene: sky, shader water, quay with fenders/bollards, container
// terminal, cranes, berth zone, navigation buoys, breakwater, operating-area
// boundary and a decorative tug. Everything here is presentation only.
//
// COORDINATES: simulator NED (x North, y East) -> Three.js (X = East, Z = -North, Y = up).
import * as THREE from "three";
import { loftHull } from "./ship.js";
import { Sky } from "three/addons/objects/Sky.js";
import { buildCity } from "./city.js";
import { buildCoast } from "./coast.js";
import { buildPortFill } from "./port.js";
import { cloudTexture, containerTexture, noiseTexture, windowsTexture } from "./textures.js";

export function nedToWorld(xNorth, yEast, height = 0) {
  return new THREE.Vector3(yEast, height, -xNorth);
}

// late-morning daylight: sun 32 deg above the horizon, from the south-west
export const SUN_DIR = new THREE.Vector3().setFromSphericalCoords(1, THREE.MathUtils.degToRad(58), THREE.MathUtils.degToRad(215));
export const FOG_COLOR = new THREE.Color(0xc9d7e3);

// ---------------------------------------------------------------- water
const waterVertex = /* glsl */`
  uniform float uTime;
  varying vec3 vWorld;
  varying vec3 vNormal;
  // sum of directional sine waves (presentation only, ~0.3 m amplitude)
  const int N = 4;
  vec3 waves(vec2 p) {
    vec2 dirs[N]; float amp[N]; float k[N]; float w[N];
    dirs[0] = normalize(vec2(1.0, 0.3));  amp[0] = 0.22; k[0] = 0.045; w[0] = 0.9;
    dirs[1] = normalize(vec2(0.6, -1.0)); amp[1] = 0.14; k[1] = 0.08;  w[1] = 1.3;
    dirs[2] = normalize(vec2(-0.8, 0.5)); amp[2] = 0.08; k[2] = 0.16;  w[2] = 1.9;
    dirs[3] = normalize(vec2(0.2, 1.0));  amp[3] = 0.05; k[3] = 0.27;  w[3] = 2.6;
    float h = 0.0; float dx = 0.0; float dz = 0.0;
    for (int i = 0; i < N; i++) {
      float ph = dot(dirs[i], p) * k[i] + uTime * w[i];
      h  += amp[i] * sin(ph);
      dx += amp[i] * k[i] * dirs[i].x * cos(ph);
      dz += amp[i] * k[i] * dirs[i].y * cos(ph);
    }
    return vec3(h, dx, dz);
  }
  void main() {
    vec4 world = modelMatrix * vec4(position, 1.0);
    vec3 w = waves(world.xz);
    world.y += w.x;
    vWorld = world.xyz;
    vNormal = normalize(vec3(-w.y, 1.0, -w.z));
    gl_Position = projectionMatrix * viewMatrix * world;
  }`;

const waterFragment = /* glsl */`
  uniform float uTime;
  uniform vec3 uSunDir;
  uniform vec3 uDeep;
  uniform vec3 uShallow;
  uniform vec3 uSky;
  uniform vec3 uFog;
  uniform float uFogNear;
  uniform float uFogFar;
  varying vec3 vWorld;
  varying vec3 vNormal;
  float ripple(vec2 p, float t) {
    return sin(p.x * 0.9 + t * 2.1) * sin(p.y * 1.1 - t * 1.7) + 0.5 * sin((p.x + p.y) * 2.3 + t * 3.1);
  }
  void main() {
    vec2 p = vWorld.xz;
    float e = 0.15;
    float dist = length(cameraPosition - vWorld);
    float near = 1.0 - smoothstep(120.0, 450.0, dist);   // fade fine ripples with distance (prevents aliasing)
    vec3 n = normalize(vNormal + near * 0.06 * vec3(ripple(p + vec2(e, 0.0), uTime) - ripple(p, uTime), 0.0,
                                             ripple(p + vec2(0.0, e), uTime) - ripple(p, uTime)) / e);
    vec3 V = normalize(cameraPosition - vWorld);
    float fres = pow(1.0 - max(dot(n, V), 0.0), 4.0);
    vec3 R = reflect(-V, n);
    float spec = pow(max(dot(R, uSunDir), 0.0), 220.0) * 2.5 * (0.3 + 0.7 * near);
    vec3 col = mix(uDeep, uShallow, 0.35 + 0.35 * n.y);
    col = mix(col, uSky, clamp(fres * 0.9, 0.0, 0.8));
    col += vec3(1.0, 0.82, 0.6) * spec;
    // foam band along the quay wall (world x = 0 is the fender line)
    float foam = smoothstep(4.0, 0.0, -vWorld.x) * step(vWorld.x, 0.5) * (0.55 + 0.45 * ripple(p * 2.0, uTime));
    col = mix(col, vec3(0.75, 0.82, 0.86), clamp(foam, 0.0, 1.0) * 0.6);
    col = mix(col, uFog, smoothstep(uFogNear, uFogFar, dist));
    gl_FragColor = vec4(col, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }`;

function makeWater() {
  const geo = new THREE.PlaneGeometry(2400, 2400, 300, 300);
  geo.rotateX(-Math.PI / 2);
  const mat = new THREE.ShaderMaterial({
    vertexShader: waterVertex,
    fragmentShader: waterFragment,
    uniforms: {
      uTime: { value: 0 },
      uSunDir: { value: SUN_DIR.clone() },
      uDeep: { value: new THREE.Color(0x0b4a5e) },
      uShallow: { value: new THREE.Color(0x1d7f91) },
      uSky: { value: new THREE.Color(0xbcd3e6) },
      uFog: { value: FOG_COLOR.clone() },
      uFogNear: { value: 700 },
      uFogFar: { value: 2400 },
    },
  });
  const water = new THREE.Mesh(geo, mat);
  water.position.set(-300, 0, 150);
  return water;
}

// ---------------------------------------------------------------- scene
export function buildHarbor(scene, berth) {
  const group = new THREE.Group();
  scene.add(group);

  // sky (physically based scattering model from three.js examples)
  const sky = new Sky();
  sky.scale.setScalar(10000);
  const u = sky.material.uniforms;
  u.turbidity.value = 3.5;
  u.rayleigh.value = 1.1;
  u.mieCoefficient.value = 0.004;
  u.mieDirectionalG.value = 0.8;
  u.sunPosition.value.copy(SUN_DIR);
  scene.add(sky);

  const water = makeWater();
  group.add(water);

  // ---- quay apron along the fender line y = 0 ----
  const quayLen = 1000;
  const concrete = new THREE.MeshStandardMaterial({ map: noiseTexture("#bfc2c5", 16, [6, 36]), roughness: 0.95 });
  const quay = new THREE.Mesh(new THREE.BoxGeometry(160, 6, quayLen), concrete);
  quay.position.copy(nedToWorld(-200, 80, 0.5));
  quay.receiveShadow = true;
  group.add(quay);
  const wall = new THREE.Mesh(new THREE.BoxGeometry(1.2, 9, quayLen), new THREE.MeshStandardMaterial({ color: 0x8e9398, roughness: 1 }));
  wall.position.copy(nedToWorld(-200, 0.6, -1));
  group.add(wall);
  const edge = new THREE.Mesh(new THREE.BoxGeometry(0.5, 0.25, quayLen),
    new THREE.MeshStandardMaterial({ color: 0xd8b12b, emissive: 0x3a2e05 }));
  edge.position.copy(nedToWorld(-200, 0.4, 3.6));
  group.add(edge);

  // fenders (cell fenders with panels) every 15 m, bollards every 25 m
  const fenderMat = new THREE.MeshStandardMaterial({ color: 0x151515, roughness: 1 });
  const panelMat = new THREE.MeshStandardMaterial({ color: 0x2a2a2a, roughness: 0.6 });
  for (let x = -250; x <= 160; x += 15) {
    const f = new THREE.Mesh(new THREE.CylinderGeometry(1.0, 1.0, 1.6, 14).rotateZ(Math.PI / 2), fenderMat);
    f.position.copy(nedToWorld(x, -0.9, 1.5));
    const panel = new THREE.Mesh(new THREE.BoxGeometry(0.4, 3, 3), panelMat);
    panel.position.copy(nedToWorld(x, -1.8, 1.5));
    group.add(f, panel);
  }
  const bollardMat = new THREE.MeshStandardMaterial({ color: 0x23272c, roughness: 0.5, metalness: 0.4 });
  for (let x = -225; x <= 150; x += 25) {
    const b = new THREE.Mesh(new THREE.CylinderGeometry(0.45, 0.6, 1.2, 12), bollardMat);
    b.position.copy(nedToWorld(x, 3, 4.1));
    group.add(b);
  }
  // berth markings painted on the apron
  const markMat = new THREE.MeshBasicMaterial({ color: 0xe6e4de });
  for (const x of [berth.target.x - 50, berth.target.x + 50]) {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(6, 0.6).rotateX(-Math.PI / 2), markMat);
    m.position.copy(nedToWorld(x, 6, 3.56));
    group.add(m);
  }

  // container stacks (instanced for performance)
  const boxGeo = new THREE.BoxGeometry(2.44, 2.59, 12.19);
  const palette = [0x9b2d2d, 0x2d5f9b, 0x3c7d4a, 0xc58a2b, 0x6b6f74, 0x7a3f8f, 0xd9d6cf, 0x2b2f36];
  const count = 900;
  const inst = new THREE.InstancedMesh(boxGeo, new THREE.MeshStandardMaterial({ roughness: 0.7 }), count);
  const m4 = new THREE.Matrix4();
  const color = new THREE.Color();
  let rng = 12345;
  const rand = () => ((rng = (rng * 1103515245 + 12345) % 2147483648) / 2147483648);
  let i = 0;
  for (let block = 0; block < 6 && i < count; block++) {
    const x0 = -260 + block * 62;
    for (let row = 0; row < 8 && i < count; row++) {
      for (let bay = 0; bay < 4 && i < count; bay++) {
        const tiers = 1 + Math.floor(rand() * 4);
        for (let t = 0; t < tiers && i < count; t++) {
          m4.makeTranslation(30 + row * 2.9, 4.8 + t * 2.6, -(x0 + bay * 12.8));
          inst.setMatrixAt(i, m4);
          inst.setColorAt(i, color.setHex(palette[Math.floor(rand() * palette.length)]));
          i++;
        }
      }
    }
  }
  inst.count = i;
  inst.castShadow = true;
  inst.receiveShadow = true;
  group.add(inst);

  // warehouse and quay cranes
  const shedTex = windowsTexture({ cols: 12, rows: 2, wall: "#dfe3e7", lit: 0.08 });
  shedTex.map.repeat.set(1, 1);
  const shed = new THREE.Mesh(new THREE.BoxGeometry(40, 16, 120), new THREE.MeshStandardMaterial({ map: shedTex.map, roughness: 0.8 }));
  shed.position.copy(nedToWorld(100, 90, 11));
  shed.castShadow = true;
  group.add(shed);
  group.add(makeCrane(nedToWorld(-35, 10, 3.5)), makeCrane(nedToWorld(45, 10, 3.5)));

  // lamp posts with glowing heads
  const poleMat = new THREE.MeshStandardMaterial({ color: 0x30353b });
  const lampMat = new THREE.MeshBasicMaterial({ color: 0xffe2a8 });
  for (let x = -240; x <= 150; x += 40) {
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.2, 0.3, 18, 6), poleMat);
    pole.position.copy(nedToWorld(x, 18, 12.5));
    const head = new THREE.Mesh(new THREE.SphereGeometry(0.9, 10, 8), lampMat);
    head.position.copy(nedToWorld(x, 18, 21.8));
    group.add(pole, head);
  }

  // ---- terminal details ------------------------------------------------
  const animated = [];
  // port office tower and extra warehouses with window facades
  const facade = (cols, rows, lit, wall) => {
    const t = windowsTexture({ cols, rows, wall, lit });
    return new THREE.MeshStandardMaterial({ map: t.map, emissiveMap: t.emissive, emissive: 0xffe2a0, emissiveIntensity: 0.25, roughness: 0.7 });
  };
  const roof = new THREE.MeshStandardMaterial({ color: 0x8d949b, roughness: 0.9 });
  const office = new THREE.Mesh(new THREE.BoxGeometry(22, 34, 22), [facade(5, 8, 0.3, "#eef0f1"), facade(5, 8, 0.3, "#eef0f1"), roof, roof, facade(5, 8, 0.3, "#eef0f1"), facade(5, 8, 0.3, "#eef0f1")]);
  office.position.copy(nedToWorld(185, 70, 3.5 + 17));
  office.castShadow = true;
  group.add(office);
  for (const [x, y, w, l, h, wall] of [[-150, 115, 34, 90, 13, "#d7dde3"], [-20, 125, 30, 70, 11, "#e4dccf"], [210, 120, 30, 60, 14, "#d5dde6"]]) {
    const f = facade(10, 2, 0.06, wall);
    const b = new THREE.Mesh(new THREE.BoxGeometry(w, h, l), [f, f, roof, roof, f, f]);
    b.position.copy(nedToWorld(x, y, 3.5 + h / 2));
    b.castShadow = true; b.receiveShadow = true;
    group.add(b);
  }

  // high-mast light towers along the back of the apron
  const towerMat = new THREE.MeshStandardMaterial({ color: 0x9aa1a8, metalness: 0.5, roughness: 0.4 });
  const lampMat2 = new THREE.MeshStandardMaterial({ color: 0xfff3d6, emissive: 0xffe2a8, emissiveIntensity: 0.6 });
  for (let x = -260; x <= 160; x += 70) {
    const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.35, 0.6, 32, 8), towerMat);
    mast.position.copy(nedToWorld(x, 52, 3.5 + 16));
    const head = new THREE.Mesh(new THREE.BoxGeometry(4, 1.2, 4), lampMat2);
    head.position.copy(nedToWorld(x, 52, 3.5 + 32.4));
    mast.castShadow = true;
    group.add(mast, head);
  }

  // terminal road with dashed centre line
  const road = new THREE.Mesh(new THREE.PlaneGeometry(10, 900).rotateX(-Math.PI / 2), new THREE.MeshStandardMaterial({ color: 0x5c6166, roughness: 1 }));
  road.position.copy(nedToWorld(-150, 24, 3.56));
  road.receiveShadow = true;
  group.add(road);
  const dashMat = new THREE.MeshBasicMaterial({ color: 0xf2f2f2 });
  for (let x = -590; x <= 290; x += 12) {
    const d = new THREE.Mesh(new THREE.PlaneGeometry(0.25, 5).rotateX(-Math.PI / 2), dashMat);
    d.position.copy(nedToWorld(x, 24, 3.57));
    group.add(d);
  }

  // container trucks driving along the road (decorative, not part of the simulation)
  const truckColors = ["#9b2d2d", "#2d5f9b", "#3c7d4a", "#c58a2b"];
  for (let i = 0; i < 4; i++) {
    const t = makeTruck(truckColors[i]);
    const lane = i % 2 ? 21.7 : 26.3;    // keep right: northbound (dir > 0) on the East lane
    const dir = i % 2 ? -1 : 1;
    t.rotation.y = dir > 0 ? 0 : Math.PI;    // the cab is modelled at -Z (North); northbound trucks need no turn
    group.add(t);
    animated.push((time) => {
      const span = 760, x = -560 + (((time * 9 * dir + i * 190) % span) + span) % span;
      t.position.copy(nedToWorld(x, lane, 3.6));
    });
  }
  // reach stackers working the container blocks
  for (const [x, y, ang] of [[-110, 60, 0.4], [10, 61, -0.6]]) {
    const r = makeReachStacker();
    r.position.copy(nedToWorld(x, y, 3.6));
    r.rotation.y = ang;
    group.add(r);
  }

  // natural coastline, beaches, rock revetments and the rubble-mound breakwater
  const coast = buildCoast(group, nedToWorld);

  // the busy rest of the terminal (yards, RTGs, extra cranes, bulk, tanks, ro-ro, moored ship)
  animated.push(buildPortFill(group, nedToWorld, { makeCrane }));

  // urban district between the port fence and the skyline (streets, blocks, parks, rail line)
  animated.push(buildCity(group, nedToWorld));

  // drifting clouds
  let sseed = 3;
  const sr = () => ((sseed = (sseed * 9301 + 49297) % 233280) / 233280);
  const cloudMat = new THREE.SpriteMaterial({ map: cloudTexture(), transparent: true, depthWrite: false, opacity: 0.85, fog: false });
  for (let i = 0; i < 12; i++) {
    const c = new THREE.Sprite(cloudMat);
    const sc = 220 + 200 * sr();
    c.scale.set(sc, sc / 2, 1);
    const x0 = -1400 + 2800 * sr(), z0 = -1400 + 2600 * sr(), y0 = 420 + 220 * sr();
    c.position.set(x0, y0, z0);
    group.add(c);
    animated.push((time) => { c.position.x = ((x0 + time * 3 + 1200) % 2400) - 1200; });
  }

  // ---- berth zone: target box for the ship (± position tolerance) ----
  const tol = berth.envelope.position_tol_m;
  const L = 100, B = 16;
  const zoneGeo = new THREE.PlaneGeometry(B, L + 2 * tol).rotateX(-Math.PI / 2);
  const zoneFill = new THREE.Mesh(zoneGeo, new THREE.MeshBasicMaterial({ color: 0x0ca30c, transparent: true, opacity: 0.12, depthWrite: false }));
  zoneFill.position.copy(nedToWorld(berth.target.x, berth.target.y, 0.6));
  const zoneEdge = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(B, 0.01, L + 2 * tol)),
    new THREE.LineBasicMaterial({ color: 0x3ad13a }));
  zoneEdge.position.copy(nedToWorld(berth.target.x, berth.target.y, 0.7));
  group.add(zoneFill, zoneEdge);

  // ---- navigation buoys (IALA region A, entering harbour: red to port, green to starboard) ----
  const blinkers = [];
  for (let x = -650; x <= -150; x += 100) {
    for (const [y, c] of [[-150, 0xd23a32], [-12, 0x1fae45]]) {
      const b = makeBuoy(nedToWorld(x, y, 0), c);
      blinkers.push(b.userData.light);
      group.add(b);
    }
  }

  // ---- breakwater: built in coast.js (rubble mound); lighthouse on its head ----
  const lighthouse = new THREE.Group();
  const tower = new THREE.Mesh(new THREE.CylinderGeometry(2.2, 3.2, 20, 16), new THREE.MeshStandardMaterial({ color: 0xf4f4f4 }));
  tower.position.y = 10;
  const stripe = new THREE.Mesh(new THREE.CylinderGeometry(2.55, 2.85, 4, 16), new THREE.MeshStandardMaterial({ color: 0xc8102e }));
  stripe.position.y = 10;
  const lantern = new THREE.Mesh(new THREE.CylinderGeometry(1.6, 1.6, 2.4, 12), new THREE.MeshStandardMaterial({ color: 0xfff6d5, emissive: 0xffe39a, emissiveIntensity: 1.2 }));
  lantern.position.y = 21.4;
  const cap = new THREE.Mesh(new THREE.ConeGeometry(2.2, 2.2, 12), new THREE.MeshStandardMaterial({ color: 0x30353b }));
  cap.position.y = 23.7;
  lighthouse.add(tower, stripe, lantern, cap);
  lighthouse.position.copy(nedToWorld(coast.breakwaterHead[0], coast.breakwaterHead[1], 4.5));
  lighthouse.traverse((o) => { o.castShadow = true; });
  group.add(lighthouse);

  // ---- operating-area boundary (dashed) ----
  const a = berth.operating_area;
  const pts = [[a.x_min, a.y_min], [a.x_max, a.y_min], [a.x_max, 0], [a.x_min, 0], [a.x_min, a.y_min]]
    .map(([x, y]) => nedToWorld(x, y, 0.8));
  const boundary = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts),
    new THREE.LineDashedMaterial({ color: 0x8a94a0, dashSize: 10, gapSize: 8 }));
  boundary.computeLineDistances();
  group.add(boundary);

  // ---- decorative tug on standby (NOT part of the simulation) ----
  const tug = makeTug();
  tug.position.copy(nedToWorld(70, -55, 0));
  tug.rotation.y = Math.PI * 0.85;
  group.add(tug);

  // time: wall-clock seconds (water, lights); traffic: scene time that runs faster at 5x-50x playback
  function update(time, traffic = time) {
    water.material.uniforms.uTime.value = time;
    tug.position.y = 0.25 * Math.sin(time * 1.3);
    tug.rotation.z = 0.02 * Math.sin(time * 0.9);
    const on = Math.sin(time * 2.5) > 0.2;
    for (const l of blinkers) l.visible = on;
    lantern.material.emissiveIntensity = Math.sin(time * 1.6) > 0.6 ? 2.4 : 0.4;   // lighthouse flash
    for (const f of animated) f(traffic);
  }
  return { group, update };
}

function makeBuoy(pos, color) {
  const g = new THREE.Group();
  const mat = new THREE.MeshStandardMaterial({ color, roughness: 0.5 });
  const body = new THREE.Mesh(new THREE.CylinderGeometry(0.7, 1.3, 3.2, 12), mat);
  body.position.y = 1.4;
  const top = new THREE.Mesh(new THREE.ConeGeometry(0.7, 1.2, 12), mat);
  top.position.y = 3.6;
  const light = new THREE.Mesh(new THREE.SphereGeometry(0.45, 8, 8), new THREE.MeshBasicMaterial({ color }));
  light.position.y = 4.5;
  g.add(body, top, light);
  g.userData.light = light;
  g.position.copy(pos);
  return g;
}

function makeCrane(pos, { boomUp = false } = {}) {
  const g = new THREE.Group();
  const mat = new THREE.MeshStandardMaterial({ color: 0xc4902c, roughness: 0.6, metalness: 0.2 });
  for (const dz of [-8, 8]) for (const dx of [6, 22]) {
    const leg = new THREE.Mesh(new THREE.BoxGeometry(1.2, 34, 1.2), mat);
    leg.position.set(dx, 17, dz);
    g.add(leg);
  }
  const portal = new THREE.Mesh(new THREE.BoxGeometry(18, 3, 18), mat);
  portal.position.set(14, 35, 0);
  const boom = new THREE.Mesh(new THREE.BoxGeometry(80, 2.2, 3), mat);
  boom.position.set(-12, 38, 0);
  if (boomUp) {                      // idle STS cranes raise the waterside boom (it hinges at the legs)
    boom.geometry = new THREE.BoxGeometry(46, 2.2, 3);
    boom.position.set(20, 38, 0);
    const raised = new THREE.Mesh(new THREE.BoxGeometry(2.2, 40, 3), mat);
    raised.position.set(4, 58, 0);
    raised.rotation.z = 0.12;
    g.add(raised);
  }
  const cab = new THREE.Mesh(new THREE.BoxGeometry(4, 3, 4), new THREE.MeshStandardMaterial({ color: 0xe6e4de }));
  cab.position.set(-4, 35.5, 0);
  g.add(portal, boom, cab);
  g.position.copy(pos);
  g.traverse((o) => { o.castShadow = true; });
  return g;
}

function makeTruck(color) {
  const g = new THREE.Group();
  const cab = new THREE.Mesh(new THREE.BoxGeometry(2.5, 3, 2.6), new THREE.MeshStandardMaterial({ color: 0xf0f0f0 }));
  cab.position.set(0, 2.0, -6.3);
  const win = new THREE.Mesh(new THREE.BoxGeometry(2.3, 1.0, 0.05), new THREE.MeshStandardMaterial({ color: 0x2e4b5e }));
  win.position.set(0, 2.7, -7.62);
  const chassis = new THREE.Mesh(new THREE.BoxGeometry(2.4, 0.5, 15), new THREE.MeshStandardMaterial({ color: 0x2b2f34 }));
  chassis.position.set(0, 0.9, 0.4);
  const box = new THREE.Mesh(new THREE.BoxGeometry(2.44, 2.59, 12.2), new THREE.MeshStandardMaterial({ map: containerTexture(color), roughness: 0.7 }));
  box.position.set(0, 2.5, 1.4);
  const wheelMat = new THREE.MeshStandardMaterial({ color: 0x111111 });
  for (const z of [-6.3, -1.0, 5.0, 6.6]) for (const x of [-1.15, 1.15]) {
    const w = new THREE.Mesh(new THREE.CylinderGeometry(0.5, 0.5, 0.35, 12).rotateZ(Math.PI / 2), wheelMat);
    w.position.set(x, 0.5, z);
    g.add(w);
  }
  g.add(cab, win, chassis, box);
  g.traverse((o) => { o.castShadow = true; });
  return g;
}

function makeReachStacker() {
  const g = new THREE.Group();
  const body = new THREE.Mesh(new THREE.BoxGeometry(4, 2.4, 9), new THREE.MeshStandardMaterial({ color: 0xe8b21c }));
  body.position.set(0, 1.8, 0);
  const cab = new THREE.Mesh(new THREE.BoxGeometry(2.2, 2.4, 2.2), new THREE.MeshStandardMaterial({ color: 0x30353b }));
  cab.position.set(-0.6, 4.2, 0.5);
  const boom = new THREE.Mesh(new THREE.BoxGeometry(0.9, 0.9, 13), new THREE.MeshStandardMaterial({ color: 0xe8b21c }));
  boom.position.set(0, 6.2, -3.5);
  boom.rotation.x = 0.35;
  const spreader = new THREE.Mesh(new THREE.BoxGeometry(2.6, 0.5, 6.1), new THREE.MeshStandardMaterial({ color: 0x30353b }));
  spreader.position.set(0, 7.6, -9.8);
  g.add(body, cab, boom, spreader);
  g.traverse((o) => { o.castShadow = true; });
  return g;
}

export function makeTug() {
  // 28 m harbour tug: full, beamy hull with a heavy bow fender, two-tier wheelhouse with
  // all-round windows, twin exhaust stacks and an aft towing winch (decorative only)
  const g = new THREE.Group();
  const H = loftHull({ L: 28, B: 10.5, T: 3.2, D0: 2.3, sheer: 0.7, fc: 0.9, fcStart: 0.05, bowStart: -0.05, sternStart: -0.35,
    rake: 1.2, bulb: 0, bilgeR: 1.7, entryPow: 1.05, topside: "#7d1d1d", deckColor: 0x5a5f63, bulwark: 0.8 });
  g.add(...H.meshes);
  const black = new THREE.MeshStandardMaterial({ color: 0x151719, roughness: 0.9 });
  // rubber fendering: a thick bow fender and a belt along the sheer
  const bowFender = new THREE.Mesh(new THREE.TorusGeometry(2.6, 0.75, 10, 24, Math.PI).rotateX(Math.PI / 2).rotateY(Math.PI / 2), black);
  bowFender.position.set(0, 2.0, -12.6);
  bowFender.scale.set(1.4, 1, 1);
  g.add(bowFender);
  for (const sgn of [1, -1]) {
    const belt = new THREE.Mesh(new THREE.BoxGeometry(0.5, 0.55, 20), black);
    belt.position.set(sgn * (H.hb(0, 2.0) + 0.15), 2.0, 0);
    g.add(belt);
  }
  const white = new THREE.MeshStandardMaterial({ color: 0xeeeeea, roughness: 0.6 });
  const glass = new THREE.MeshStandardMaterial({ color: 0x22303a, roughness: 0.15, metalness: 0.5 });
  const d = H.deckAt(-1);
  const lower = new THREE.Mesh(new THREE.BoxGeometry(6.4, 2.4, 8), white);
  lower.position.set(0, d + 1.2, 1.5);
  const upper = new THREE.Mesh(new THREE.BoxGeometry(5.6, 2.2, 4.6), white);
  upper.position.set(0, d + 3.5, 0.3);
  const band = new THREE.Mesh(new THREE.BoxGeometry(5.7, 0.9, 4.7), glass);      // all-round wheelhouse windows
  band.position.set(0, d + 3.7, 0.3);
  const roof = new THREE.Mesh(new THREE.BoxGeometry(6.2, 0.2, 5.2), white);
  roof.position.set(0, d + 4.7, 0.3);
  const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.1, 0.14, 3.6, 8), white);
  mast.position.set(0, d + 6.5, 0.8);
  g.add(lower, upper, band, roof, mast);
  for (const sgn of [1, -1]) {
    const stack = new THREE.Mesh(new THREE.CylinderGeometry(0.45, 0.5, 3.2, 12), new THREE.MeshStandardMaterial({ color: 0xe6e6e2 }));
    stack.position.set(sgn * 2.3, d + 3.6, 4.6);
    const top = new THREE.Mesh(new THREE.CylinderGeometry(0.46, 0.46, 0.5, 12), black);
    top.position.set(sgn * 2.3, d + 5.4, 4.6);
    g.add(stack, top);
  }
  const winch = new THREE.Mesh(new THREE.CylinderGeometry(0.8, 0.8, 2.4, 16).rotateZ(Math.PI / 2), new THREE.MeshStandardMaterial({ color: 0x3f5f37 }));
  winch.position.set(0, H.deckAt(-8) + 0.9, 8);
  const staple = new THREE.Mesh(new THREE.TorusGeometry(1.4, 0.15, 6, 16, Math.PI), new THREE.MeshStandardMaterial({ color: 0xd6b23a }));
  staple.position.set(0, H.deckAt(-10) + 0.2, 10.5);
  g.add(winch, staple);
  g.traverse((o) => { if (o.isMesh) o.castShadow = true; });
  return g;
}
