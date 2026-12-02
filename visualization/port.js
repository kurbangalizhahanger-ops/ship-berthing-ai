// visualization/port.js
// Fills the rest of the terminal so it looks like a working port: container yard blocks
// with RTG cranes, more ship-to-shore cranes (idle ones with raised booms), a dry-bulk
// terminal (silos, conveyor, stockpiles, ship loader), a tank farm, a ro-ro car park and a
// container ship moored at the neighbouring berth. Presentation only.
//
// Layout along the quay (North coordinate x, the berth used in the simulation is x = -60..60):
//   x -690..-560  dry bulk          x -540..-280  container yard + RTGs
//   x  -260..120  existing yard     x  130..290   moored ship (waterside) + ro-ro park (landside)
import * as THREE from "three";
import { createShipModel } from "./ship.js";
import { containerTexture } from "./textures.js";

const APRON = 3.5;
let seed = 2024;
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);

export function buildPortFill(group, nedToWorld, { makeCrane }) {
  const P = (x, y, h) => nedToWorld(x, y, h);
  const m4 = new THREE.Matrix4(), col = new THREE.Color(), q = new THREE.Quaternion(), one = new THREE.Vector3(1, 1, 1);
  const updates = [];

  // ---------------------------------------------------------------- container yard (instanced)
  const palette = [0x9b2d2d, 0x2d5f9b, 0x3c7d4a, 0xc58a2b, 0x6b6f74, 0x7a3f8f, 0xd9d6cf, 0x2b2f36, 0x1f6e7a, 0xb04a1f];
  const slots = [];
  for (let block = 0; block < 4; block++) {
    const x0 = -540 + block * 66;
    for (let row = 0; row < 7; row++) for (let bay = 0; bay < 4; bay++) {
      const tiers = 1 + Math.floor(rnd() * 4);
      for (let t = 0; t < tiers; t++) slots.push([x0 + bay * 12.8 + 6, 32 + row * 2.9, APRON + 1.3 + t * 2.6]);
    }
  }
  // back-of-terminal yard blocks (East 62-102 m), so the apron is used like a real terminal
  for (let block = 0; block < 9; block++) {
    const x0 = -540 + block * 66;
    if (x0 > 60) break;
    for (let row = 0; row < 12; row++) for (let bay = 0; bay < 4; bay++) {
      if (x0 + bay * 12.8 > -170 && x0 + bay * 12.8 < -128) continue;   // keep clear of the warehouse at x = -150
      const tiers = 1 + Math.floor(rnd() * 4);
      for (let t = 0; t < tiers; t++) slots.push([x0 + bay * 12.8 + 6, 64 + row * 2.9, APRON + 1.3 + t * 2.6]);
    }
  }
  // empty-container depot stacks near the gate (tall, mostly one colour)
  for (let r = 0; r < 6; r++) for (let b = 0; b < 5; b++) for (let t = 0; t < 5; t++) slots.push([-230 + b * 12.8, 120 + r * 2.9, APRON + 1.3 + t * 2.6]);
  const yard = new THREE.InstancedMesh(new THREE.BoxGeometry(2.44, 2.59, 12.19), new THREE.MeshStandardMaterial({ roughness: 0.7 }), slots.length);
  slots.forEach(([x, y, h], i) => {
    m4.makeTranslation(...P(x, y, h).toArray());
    yard.setMatrixAt(i, m4);
    yard.setColorAt(i, col.setHex(y > 110 ? (rnd() < 0.8 ? 0x8a3a2a : 0x2d5f9b) : palette[Math.floor(rnd() * palette.length)]));
  });
  yard.castShadow = yard.receiveShadow = true;
  group.add(yard);

  // RTG cranes straddling the yard rows, some moving slowly along the blocks
  const rtgMat = new THREE.MeshStandardMaterial({ color: 0xf1f2f3, roughness: 0.5 });
  const blueMat = new THREE.MeshStandardMaterial({ color: 0x1f4e8c, roughness: 0.5 });
  function makeRTG() {
    const g = new THREE.Group();
    for (const dx of [-11.5, 11.5]) for (const dz of [-3.5, 3.5]) {
      const leg = new THREE.Mesh(new THREE.BoxGeometry(0.9, 18, 0.9), rtgMat);
      leg.position.set(dx, 9, dz);
      g.add(leg);
    }
    const beam = new THREE.Mesh(new THREE.BoxGeometry(25, 1.6, 8), blueMat);
    beam.position.set(0, 18.5, 0);
    const cab = new THREE.Mesh(new THREE.BoxGeometry(2, 2, 2), rtgMat);
    cab.position.set(4, 16.8, 0);
    g.add(beam, cab);
    g.traverse((o) => { o.castShadow = true; });
    return g;
  }
  for (let k = 0; k < 14; k++) {
    const r = makeRTG();
    const base = -530 + (k % 7) * 80;
    const rowY = k < 7 ? 40.7 : 80.5;
    group.add(r);
    updates.push((time) => {
      const x = base + 10 * Math.sin(time * 0.05 + k * 1.7);
      r.position.copy(P(x, rowY, APRON));
    });
  }

  // ---------------------------------------------------------------- more STS cranes
  for (const [x, up] of [[-210, true], [-330, true], [-450, true], [175, false], [235, false]]) {
    group.add(makeCrane(P(x, 10, APRON), { boomUp: up }));
  }

  // ---------------------------------------------------------------- dry bulk terminal
  const silo = new THREE.MeshStandardMaterial({ color: 0xd8d9d6, roughness: 0.8 });
  for (let i = 0; i < 4; i++) {
    const s = new THREE.Mesh(new THREE.CylinderGeometry(6, 6, 30, 24), silo);
    s.position.copy(P(-680 + i * 13.5, 120, APRON + 15));
    const cap = new THREE.Mesh(new THREE.ConeGeometry(6.2, 3, 24), silo);
    cap.position.copy(P(-680 + i * 13.5, 120, APRON + 31.5));
    s.castShadow = true;
    group.add(s, cap);
  }
  // stockpiles at the material's angle of repose (~35 deg): radius ~ 1.4 x height, elongated windrows
  const piles = [[-650, 72, 0x3a3a38, 12], [-605, 78, 0xcdb88f, 11], [-660, 100, 0x8b8f93, 9]];
  for (const [x, y, c, h] of piles) {
    const pile = new THREE.Mesh(new THREE.ConeGeometry(h * 1.4, h, 20, 4), new THREE.MeshStandardMaterial({ color: c, roughness: 1, flatShading: true }));
    pile.scale.set(1, 1, 1.5);
    pile.position.copy(P(x, y, APRON + h / 2));
    pile.castShadow = true; pile.receiveShadow = true;
    group.add(pile);
  }
  // conveyor gallery from the stockyard to the ship loader at the quay edge
  const conv = new THREE.Mesh(new THREE.BoxGeometry(110, 2.4, 2.6), new THREE.MeshStandardMaterial({ color: 0xa8acaf }));
  conv.position.copy(P(-620, 60, APRON + 14));
  conv.rotation.y = Math.PI / 2;
  conv.rotation.z = 0.12;
  group.add(conv);
  for (let k = 0; k < 6; k++) {
    const post = new THREE.Mesh(new THREE.BoxGeometry(0.8, 14 + k * 1.2, 0.8), new THREE.MeshStandardMaterial({ color: 0x7d8186 }));
    post.position.copy(P(-620, 10 + k * 18, APRON + (14 + k * 1.2) / 2 - 3));
    group.add(post);
  }
  const loader = new THREE.Group();
  const lmat = new THREE.MeshStandardMaterial({ color: 0x2b6e48 });
  for (const dz of [-6, 6]) for (const dx of [4, 14]) {
    const leg = new THREE.Mesh(new THREE.BoxGeometry(1, 20, 1), lmat);
    leg.position.set(dx, 10, dz);
    loader.add(leg);
  }
  const lboom = new THREE.Mesh(new THREE.BoxGeometry(40, 2, 3), lmat);
  lboom.position.set(-6, 21, 0);
  const chute = new THREE.Mesh(new THREE.CylinderGeometry(0.7, 0.7, 10), lmat);
  chute.position.set(-24, 15, 0);
  loader.add(lboom, chute);
  loader.position.copy(P(-620, 0, APRON));
  group.add(loader);

  // ---------------------------------------------------------------- tank farm (on land south of the port)
  const tankMat = new THREE.MeshStandardMaterial({ color: 0xf3f4f2, roughness: 0.6 });
  const bund = new THREE.MeshStandardMaterial({ color: 0xa3a6a8, roughness: 1 });
  for (let r = 0; r < 2; r++) for (let c = 0; c < 4; c++) {
    const x = -930 + c * 44, y = 330 + r * 46;
    const t = new THREE.Mesh(new THREE.CylinderGeometry(15, 15, 17, 32), tankMat);
    t.position.copy(P(x, y, APRON + 8.5));
    const roof = new THREE.Mesh(new THREE.CylinderGeometry(14.2, 15, 1.2, 32), new THREE.MeshStandardMaterial({ color: 0xc9cccf }));
    roof.position.copy(P(x, y, APRON + 17.6));
    t.castShadow = true;
    group.add(t, roof);
  }
  for (const [x, y, w, d] of [[-864, 330 - 25, 4 * 44 + 10, 1.2], [-864, 376 + 25, 4 * 44 + 10, 1.2]]) {
    const wall = new THREE.Mesh(new THREE.BoxGeometry(d, 2, w), bund);
    wall.position.copy(P(x, y, APRON + 1));
    group.add(wall);
  }
  // pipeline on a pipe rack (supports every 12 m) from the tank farm towards the bulk berth
  const pipeMat = new THREE.MeshStandardMaterial({ color: 0xb8892c, metalness: 0.4 });
  const pipe = new THREE.Mesh(new THREE.CylinderGeometry(0.5, 0.5, 250, 8).rotateX(Math.PI / 2), pipeMat);
  pipe.position.copy(P(-820, 300, APRON + 2.4));
  const pipe2 = pipe.clone();
  pipe2.position.copy(P(-820, 301.4, APRON + 2.4));
  group.add(pipe, pipe2);
  const rackMat = new THREE.MeshStandardMaterial({ color: 0x6f757b });
  for (let x = -944; x <= -696; x += 12) {
    for (const dy of [-1.2, 2.6]) {
      const post = new THREE.Mesh(new THREE.BoxGeometry(0.3, 2.4, 0.3), rackMat);
      post.position.copy(P(x, 300 + dy, APRON + 1.2));
      group.add(post);
    }
    const beam = new THREE.Mesh(new THREE.BoxGeometry(4.2, 0.25, 0.3), rackMat);
    beam.position.copy(P(x, 300.7, APRON + 1.85));
    group.add(beam);
  }

  // truck marshalling area and a maintenance & repair workshop behind the yard
  const lane = new THREE.MeshBasicMaterial({ color: 0xf0f0f0 });
  for (let k = 0; k < 18; k++) {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(0.3, 22).rotateX(-Math.PI / 2), lane);
    m.position.copy(P(-560 + k * 6, 140, APRON + 0.03));
    group.add(m);
  }
  const workshop = new THREE.Mesh(new THREE.BoxGeometry(30, 12, 50), new THREE.MeshStandardMaterial({ color: 0x5d7f99, roughness: 0.7 }));
  workshop.position.copy(P(-380, 135, APRON + 6));
  workshop.castShadow = true;
  group.add(workshop);
  // reefer stack with power towers (refrigerated containers are white)
  const reefer = [];
  for (let r = 0; r < 6; r++) for (let b = 0; b < 6; b++) for (let t = 0; t < 3; t++) reefer.push([-300 + b * 12.8, 128 + r * 2.9, APRON + 1.3 + t * 2.6]);
  const reef = new THREE.InstancedMesh(new THREE.BoxGeometry(2.44, 2.59, 12.19), new THREE.MeshStandardMaterial({ color: 0xeeeeee, roughness: 0.5 }), reefer.length);
  reefer.forEach(([x, y, h], i) => { m4.makeTranslation(...P(x, y, h).toArray()); reef.setMatrixAt(i, m4); });
  reef.castShadow = true;
  group.add(reef);
  for (let b = 0; b <= 6; b++) {
    const tower = new THREE.Mesh(new THREE.BoxGeometry(1.2, 9, 1.2), new THREE.MeshStandardMaterial({ color: 0x3f6b8c }));
    tower.position.copy(P(-306 + b * 12.8, 146, APRON + 4.5));
    group.add(tower);
  }

  // ---------------------------------------------------------------- ro-ro car park (new cars waiting for export)
  const cars = [];
  for (let r = 0; r < 14; r++) for (let c = 0; c < 36; c++) cars.push([140 + c * 4.2, 40 + r * 5.5]);
  const body = new THREE.InstancedMesh(new THREE.BoxGeometry(1.8, 1.4, 4.2), new THREE.MeshStandardMaterial({ roughness: 0.3, metalness: 0.5 }), cars.length);
  const carColors = [0xf2f2f2, 0x1d1f22, 0x9aa0a6, 0xf2f2f2, 0x8b1e1e, 0x2a4f8a, 0xf2f2f2];
  cars.forEach(([x, y], i) => {
    m4.compose(P(x, y, APRON + 0.7), q.setFromAxisAngle(new THREE.Vector3(0, 1, 0), Math.PI / 2), one);
    body.setMatrixAt(i, m4);
    body.setColorAt(i, col.setHex(carColors[i % carColors.length]));
  });
  group.add(body);
  const lot = new THREE.Mesh(new THREE.PlaneGeometry(80, 160).rotateX(-Math.PI / 2), new THREE.MeshStandardMaterial({ color: 0x6d7277, roughness: 1 }));
  lot.position.copy(P(213, 76, APRON + 0.02));
  lot.receiveShadow = true;
  group.add(lot);

  // ---------------------------------------------------------------- container ship at the next berth
  group.add(makeMooredShip(P(212, -12.5, 0)));

  return (time) => { for (const f of updates) f(time); };
}

function makeMooredShip(pos) {
  // ~140 m feeder container ship (the HV-100 hull scaled x1.4), bow North, starboard side to the quay
  const g = new THREE.Group();
  const model = createShipModel(0x2f6f9f, { name: "NORDIC STAR", topside: "#3b4f63" }).group;
  model.scale.setScalar(1.4);
  g.add(model);
  // mooring lines (head, breast, spring, stern) from the ship's fairleads to the quay bollards
  const lineMat = new THREE.LineBasicMaterial({ color: 0x2b2b2b });
  for (const [z, zq] of [[-64, -84], [-50, -38], [56, 40], [64, 84]]) {
    const geo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(10.6, 7.0, z), new THREE.Vector3(12.5 + 1.5, 3.7, zq)]);
    g.add(new THREE.Line(geo, lineMat));
  }
  g.position.copy(pos);
  return g;
}
