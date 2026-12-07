/**
 * EnMem Interactive 3D WebGL Showcase (Three.js, Unified Paper Palette)
 * 1. Hero Dual-Layer Architecture Sculpture (Explicit Bank E, Fast Patch F, Compiled Encoder f_theta, Swappable S2)
 * 2. Interactive 3D Compile-and-Flush Decision Manifold + Confidence Gate Plane (tau)
 * 3. Real Calibre 2022.2 3D Silicon Lithography Stage (Baseline R0 21.25 nm vs EnMem-VPE V4 3.56 nm)
 */

import * as THREE from './vendor/three/three.module.js';
import { OrbitControls } from './vendor/three/jsm/controls/OrbitControls.js';
import { RoundedBoxGeometry } from './vendor/three/jsm/geometries/RoundedBoxGeometry.js';

const PALETTE = {
  burgundy: 0x8e3b46,
  burgundyDark: 0x6f2a33,
  blush: 0xf2dfe2,
  sage: 0x4e7b6d,
  sageLight: 0x6c9c8d,
  terracotta: 0xc15d47,
  bronze: 0xa67c52,
  slate: 0x52697d,
  ink: 0x2a2526,
  cream: 0xfaf6f3,
  ivory: 0xffffff,
  parchment: 0xf3ebe4,
  line: 0xd8cec8,
};

function createStudioContext(container, { cameraPos, target = [0, 0, 0], fov = 38, localClipping = false, onEnter = null } = {}) {
  const w = container.clientWidth || 720;
  const h = container.clientHeight || 440;

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
  } catch (err) {
    container.innerHTML = `<div class="webgl-fallback">WebGL preview unavailable in this browser. Static figures &amp; interactive charts remain available on the Experiments page.</div>`;
    return null;
  }

  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(w, h, false);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.04;
  renderer.localClippingEnabled = localClipping;
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();

  const camera = new THREE.PerspectiveCamera(fov, w / h, 0.1, 80);
  camera.position.set(...cameraPos);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(...target);
  controls.enableDamping = true;
  controls.dampingFactor = 0.065;
  controls.maxPolarAngle = Math.PI * 0.485;
  controls.minPolarAngle = 0.015;
  controls.update();

  // Warm studio editorial illumination
  const hemi = new THREE.HemisphereLight(0xffffff, 0xe8ded5, 1.32);
  scene.add(hemi);

  const key = new THREE.DirectionalLight(0xfffaf4, 1.48);
  key.position.set(5.5, 9.0, 6.2);
  key.castShadow = true;
  key.shadow.mapSize.set(1024, 1024);
  key.shadow.camera.near = 1;
  key.shadow.camera.far = 28;
  const d = 6;
  key.shadow.camera.left = -d;
  key.shadow.camera.right = d;
  key.shadow.camera.top = d;
  key.shadow.camera.bottom = -d;
  key.shadow.bias = -0.0005;
  scene.add(key);

  const rim = new THREE.DirectionalLight(0xd8e2ec, 0.62);
  rim.position.set(-6.0, 4.5, -5.0);
  scene.add(rim);

  const ro = new ResizeObserver(() => {
    const nw = container.clientWidth;
    const nh = container.clientHeight;
    if (nw <= 0 || nh <= 0) return;
    camera.aspect = nw / nh;
    camera.updateProjectionMatrix();
    renderer.setSize(nw, nh, false);
  });
  ro.observe(container);

  let visible = true;
  let wasVisible = false;
  const io = new IntersectionObserver(
    (entries) => {
      const nowVis = entries.some((e) => e.isIntersecting);
      if (nowVis && !wasVisible && typeof onEnter === 'function') {
        onEnter();
      }
      wasVisible = nowVis;
      visible = nowVis;
    },
    { threshold: 0.12 },
  );
  io.observe(container);

  return {
    renderer,
    scene,
    camera,
    controls,
    isVisible: () => visible && !document.hidden,
  };
}

function makePlate(w, h, d, color, edgeColor) {
  const group = new THREE.Group();
  const geo = new RoundedBoxGeometry(w, h, d, 3, Math.min(0.08, h * 0.4));
  const mat = new THREE.MeshStandardMaterial({
    color,
    roughness: 0.42,
    metalness: 0.05,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  group.add(mesh);

  if (edgeColor !== undefined) {
    const edges = new THREE.EdgesGeometry(geo, 22);
    const line = new THREE.LineSegments(
      edges,
      new THREE.LineBasicMaterial({ color: edgeColor, transparent: true, opacity: 0.45 }),
    );
    group.add(line);
  }
  return { group, mesh, mat };
}

/* ============================================================================
 * 1. HERO 3D DUAL-LAYER ARCHITECTURE SCULPTURE
 * ========================================================================== */
function initHero3D() {
  const container = document.getElementById('hero-3d-canvas');
  if (!container) return;

  const ctx = createStudioContext(container, {
    cameraPos: [4.85, 3.65, 5.55],
    target: [0, 0.12, 0],
    fov: 37,
  });
  if (!ctx) return;

  const { renderer, scene, camera, controls, isVisible } = ctx;
  controls.minDistance = 4.2;
  controls.maxDistance = 12.0;

  // Soft studio plinth ring under the stack
  const plinthGeo = new THREE.CylinderGeometry(2.65, 2.78, 0.08, 64);
  const plinthMat = new THREE.MeshStandardMaterial({ color: PALETTE.parchment, roughness: 0.88 });
  const plinth = new THREE.Mesh(plinthGeo, plinthMat);
  plinth.position.y = -1.78;
  plinth.receiveShadow = true;
  scene.add(plinth);

  const ringHelper = new THREE.Mesh(
    new THREE.RingGeometry(2.58, 2.63, 72),
    new THREE.MeshBasicMaterial({ color: PALETTE.line, side: THREE.DoubleSide }),
  );
  ringHelper.rotation.x = -Math.PI / 2;
  ringHelper.position.y = -1.735;
  scene.add(ringHelper);

  const world = new THREE.Group();
  scene.add(world);

  // --- Tier 1A (Bottom): Explicit Bank E ---
  const bankBase = makePlate(3.2, 0.22, 2.3, 0xfaf3eb, PALETTE.bronze);
  bankBase.group.position.set(0, -1.25, 0);
  world.add(bankBase.group);

  // 9 ledger tiles sitting on Bank E (3 stale tiles can deactivate & drop on purge)
  const tiles = [];
  const tileGeo = new RoundedBoxGeometry(0.76, 0.11, 0.48, 2, 0.025);
  for (let row = 0; row < 3; row++) {
    for (let col = 0; col < 3; col++) {
      const isStale = (row === 0 && col === 1) || (row === 1 && col === 2) || (row === 2 && col === 0);
      const mat = new THREE.MeshStandardMaterial({
        color: isStale ? PALETTE.terracotta : PALETTE.sage,
        emissive: isStale ? PALETTE.terracotta : PALETTE.sage,
        emissiveIntensity: 0.08,
        roughness: 0.35,
        transparent: true,
        opacity: 0.96,
      });
      const mesh = new THREE.Mesh(tileGeo, mat);
      mesh.castShadow = true;
      const basePos = new THREE.Vector3((col - 1) * 0.96, -1.07, (row - 1) * 0.64);
      mesh.position.copy(basePos);
      world.add(mesh);
      tiles.push({ mesh, mat, basePos, isStale });
    }
  }

  // --- Tier 2 (Middle): Compiled 435M Encoder Memory f_theta ---
  const encBase = makePlate(3.0, 0.18, 2.15, 0xfffdfd, PALETTE.burgundy);
  encBase.group.position.set(0, 0.0, 0);
  world.add(encBase.group);

  // Faceted burgundy encoder core jewel + calibration halo
  const crystalGroup = new THREE.Group();
  crystalGroup.position.set(0, 0.45, 0);
  world.add(crystalGroup);

  const crystalCore = new THREE.Mesh(
    new THREE.OctahedronGeometry(0.42, 0),
    new THREE.MeshPhysicalMaterial({
      color: PALETTE.burgundy,
      emissive: 0x3b0f16,
      emissiveIntensity: 0.35,
      roughness: 0.16,
      metalness: 0.18,
      clearcoat: 0.9,
      clearcoatRoughness: 0.1,
    }),
  );
  crystalCore.castShadow = true;
  crystalGroup.add(crystalCore);

  const crystalWire = new THREE.Mesh(
    new THREE.OctahedronGeometry(0.50, 0),
    new THREE.MeshBasicMaterial({ color: PALETTE.burgundy, wireframe: true, transparent: true, opacity: 0.32 }),
  );
  crystalGroup.add(crystalWire);

  const brierRing = new THREE.Mesh(
    new THREE.TorusGeometry(0.64, 0.022, 14, 64),
    new THREE.MeshStandardMaterial({ color: PALETTE.sage, roughness: 0.3, emissive: PALETTE.sage, emissiveIntensity: 0.18 }),
  );
  brierRing.rotation.x = Math.PI / 2;
  crystalGroup.add(brierRing);

  // Compile uplift filaments from Bank E valid tiles -> Encoder Core
  const compileBeams = [];
  tiles.forEach((t) => {
    if (t.isStale) return;
    const curve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(t.basePos.x, -1.02, t.basePos.z),
      new THREE.Vector3(t.basePos.x * 0.45, -0.45, t.basePos.z * 0.45),
      new THREE.Vector3(0, 0.12, 0),
    ]);
    const tubeMat = new THREE.MeshBasicMaterial({ color: PALETTE.sage, transparent: true, opacity: 0.25 });
    const tube = new THREE.Mesh(new THREE.TubeGeometry(curve, 18, 0.013, 6, false), tubeMat);
    world.add(tube);
    compileBeams.push(tubeMat);
  });

  // --- Tier 1B & Gate (Top): Left = Transient Fast Channel F; Right = Swappable System-2 Halo ---
  // Fast channel ring (torus + radial bleed field)
  const fastChannelGroup = new THREE.Group();
  fastChannelGroup.position.set(-1.05, 1.34, 0.22);
  world.add(fastChannelGroup);

  const fastTorus = new THREE.Mesh(
    new THREE.TorusGeometry(0.42, 0.055, 16, 48),
    new THREE.MeshStandardMaterial({
      color: PALETTE.terracotta,
      emissive: PALETTE.terracotta,
      emissiveIntensity: 0.28,
      roughness: 0.32,
    }),
  );
  fastTorus.rotation.x = Math.PI * 0.46;
  fastTorus.castShadow = true;
  fastChannelGroup.add(fastTorus);

  const fastBleedDisc = new THREE.Mesh(
    new THREE.CylinderGeometry(0.56, 0.56, 0.03, 36),
    new THREE.MeshBasicMaterial({ color: PALETTE.terracotta, transparent: true, opacity: 0.22 }),
  );
  fastChannelGroup.add(fastBleedDisc);

  // Swappable System-2 LLM Cloud Halo (Upper Right)
  const s2Group = new THREE.Group();
  s2Group.position.set(1.12, 1.48, -0.18);
  world.add(s2Group);

  const s2Core = new THREE.Mesh(
    new THREE.IcosahedronGeometry(0.38, 1),
    new THREE.MeshStandardMaterial({
      color: PALETTE.slate,
      emissive: 0x1b2733,
      emissiveIntensity: 0.25,
      roughness: 0.28,
      metalness: 0.25,
    }),
  );
  s2Core.castShadow = true;
  s2Group.add(s2Core);

  const s2Wire = new THREE.Mesh(
    new THREE.IcosahedronGeometry(0.47, 1),
    new THREE.MeshBasicMaterial({ color: PALETTE.slate, wireframe: true, transparent: true, opacity: 0.28 }),
  );
  s2Group.add(s2Wire);

  // Routing Paths & Streaming Packets
  const localPathCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(-1.8, 0.32, 0.55),
    new THREE.Vector3(-0.75, 0.42, 0.18),
    new THREE.Vector3(0, 0.45, 0),
    new THREE.Vector3(0.85, 0.25, 0.35),
    new THREE.Vector3(1.85, 0.08, 0.72),
  ]);
  const localRail = new THREE.Mesh(
    new THREE.TubeGeometry(localPathCurve, 44, 0.016, 8, false),
    new THREE.MeshBasicMaterial({ color: PALETTE.sage, transparent: true, opacity: 0.45 }),
  );
  world.add(localRail);

  const escalateCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(-1.8, 0.32, 0.55),
    new THREE.Vector3(-0.4, 0.45, 0.10),
    new THREE.Vector3(0.15, 0.65, -0.05),
    new THREE.Vector3(1.12, 1.48, -0.18),
  ]);
  const escalateRail = new THREE.Mesh(
    new THREE.TubeGeometry(escalateCurve, 40, 0.014, 8, false),
    new THREE.MeshBasicMaterial({ color: PALETTE.bronze, transparent: true, opacity: 0.45 }),
  );
  world.add(escalateRail);

  const packets = [];
  const pGeo = new THREE.SphereGeometry(0.055, 14, 14);
  for (let i = 0; i < 8; i++) {
    const isEsc = i >= 6;
    const mat = new THREE.MeshBasicMaterial({ color: isEsc ? PALETTE.bronze : PALETTE.sage });
    const m = new THREE.Mesh(pGeo, mat);
    world.add(m);
    packets.push({ mesh: m, mat, curve: isEsc ? escalateCurve : localPathCurve, offset: (i % 6) / 6, speed: isEsc ? 0.26 : 0.42, isEsc });
  }

  // Interactive Mode State
  const MODE_INFO = {
    cycle: {
      badge: 'LIVE ARCHITECTURE · 3D ORBIT',
      caption: '<strong>Auto-Cycle:</strong> Queries stream into the 435M compiled cross-encoder; confident decisions resolve locally (sage, 39 ms) while ambiguous edge cases escalate to any swappable System-2 LLM (bronze).',
    },
    shift: {
      badge: 'FAST PATCH 𝓕 · <1 ms',
      caption: '<strong>Stage 1–2 · Fast Patch 𝓕:</strong> When policies shift online, transient Fast Channel 𝓕 (coral ring) absorbs errors sub-millisecond—before compilation removes stale rules from Bank 𝓔.',
    },
    compile: {
      badge: 'PURGE 𝓔 → BRIER COMPILE → FLUSH ∅',
      caption: '<strong>Stage 3–4 · Compile-and-Flush:</strong> Stale rules deactivate (<code>active ← False</code>) in Bank 𝓔, Brier scoring compiles active history into Layer 2, and Fast Channel 𝓕 flushes cleanly to ∅.',
    },
    swap: {
      badge: 'SWAP S2: Qwen-1.5B ↔ Mistral-7B ↔ 100B',
      caption: '<strong>Zero-Retrain LLM Swap:</strong> Swapping the upper System-2 backbone across 1.5B–100B models leaves every Layer-2 System-1 weight untouched while saving 91%–95% of prompt tokens.',
    },
  };

  let mode = 'cycle';
  let s2Phase = 0;
  let s2Timer = 0;
  const S2_NAMES = ['Qwen2-1.5B (72.8% Str)', 'Mistral-7B (74.7% Str)', 'Qwen3.5-27B (88.9% S3)', 'Qwen3.8-100B (89.1% S3)'];
  const S2_SCALES = [0.76, 0.92, 1.12, 1.32];
  const S2_COLORS = [0x6e8599, 0x5d768d, 0x52697d, 0x3b5368];

  // Subtle projected 3D callout tags tracking world anchors
  const calloutDefs = [
    { text: 'Bank 𝓔', anchor: new THREE.Vector3(-1.35, -1.05, 0.85), el: null },
    { text: 'Encoder f_θ (435M)', anchor: new THREE.Vector3(0.0, 0.92, 0.0), el: null },
    { text: 'Fast Patch 𝓕', anchor: new THREE.Vector3(-1.05, 1.80, 0.22), el: null },
    { text: 'System 2 LLM', anchor: new THREE.Vector3(1.12, 2.02, -0.18), el: null },
  ];
  calloutDefs.forEach((c) => {
    const tag = document.createElement('div');
    tag.className = 'hero-pin-tag';
    tag.textContent = c.text;
    container.appendChild(tag);
    c.el = tag;
  });
  const projVec = new THREE.Vector3();

  const badgeEl = document.getElementById('hero-3d-readout');
  const captionEl = document.getElementById('hero-3d-caption');
  const modeBtns = Array.from(document.querySelectorAll('#hero-3d-modes button'));

  function setHeroMode(next) {
    mode = next;
    modeBtns.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.heroMode === next)));
    if (badgeEl) badgeEl.textContent = MODE_INFO[next].badge;
    if (captionEl) captionEl.innerHTML = MODE_INFO[next].caption;
  }

  modeBtns.forEach((btn) => btn.addEventListener('click', () => setHeroMode(btn.dataset.heroMode)));

  const clock = new THREE.Clock();
  function animate() {
    requestAnimationFrame(animate);
    if (!isVisible()) return;

    const dt = Math.min(clock.getDelta(), 0.05);
    const t = clock.elapsedTime;

    // Auto-cycle sub-phases smoothly every ~4s when in cycle mode
    const autoPhase = mode === 'cycle' ? Math.floor((t / 4.2) % 3) : -1;
    const isPatchActive = mode === 'shift' || autoPhase === 1;
    const isCompileActive = mode === 'compile' || autoPhase === 2;
    const isSwapActive = mode === 'swap' || autoPhase === 0;

    // Gentle sculptural breathing / rotation
    crystalCore.rotation.y += dt * (isCompileActive ? 1.45 : 0.55);
    crystalWire.rotation.y -= dt * 0.4;
    brierRing.rotation.z = Math.sin(t * 0.8) * 0.14;
    crystalCore.scale.setScalar(isCompileActive ? 1.12 + 0.06 * Math.sin(t * 5.0) : 1.0 + 0.025 * Math.sin(t * 2.0));

    // Explicit Bank E stale tiles retract/dim cleanly on Purge & Compile
    tiles.forEach((tile, idx) => {
      if (tile.isStale) {
        const targetY = isCompileActive ? tile.basePos.y - 0.18 : tile.basePos.y + Math.sin(t * 1.8 + idx) * 0.012;
        const targetOp = isCompileActive ? 0.24 : 0.94;
        const targetRot = isCompileActive ? 0.35 : 0.0;
        tile.mesh.position.y += (targetY - tile.mesh.position.y) * 0.08;
        tile.mat.opacity += (targetOp - tile.mat.opacity) * 0.08;
        tile.mesh.rotation.x += (targetRot - tile.mesh.rotation.x) * 0.08;
      } else {
        tile.mesh.position.y = tile.basePos.y + Math.sin(t * 1.5 + idx * 0.4) * 0.012;
        tile.mat.emissiveIntensity = isCompileActive ? 0.25 + 0.12 * Math.sin(t * 4.5 + idx) : 0.08;
      }
    });

    // Compile beam pulse
    compileBeams.forEach((m, i) => {
      const tgt = isCompileActive ? 0.62 + 0.25 * Math.sin(t * 6.0 - i) : 0.16;
      m.opacity += (tgt - m.opacity) * 0.1;
    });

    // Fast Channel F expand/bloom vs Flush -> empty
    const fastTargetScale = isCompileActive ? 0.02 : (isPatchActive ? 1.24 + 0.07 * Math.sin(t * 4.2) : 0.92);
    const curFs = fastChannelGroup.scale.x + (fastTargetScale - fastChannelGroup.scale.x) * 0.08;
    fastChannelGroup.scale.setScalar(Math.max(0.01, curFs));
    fastTorus.rotation.z += dt * 0.9;
    fastBleedDisc.material.opacity = isPatchActive ? 0.30 : (isCompileActive ? 0.0 : 0.14);

    // Swappable System-2 Halo size & label updates
    if (isSwapActive) {
      s2Timer += dt;
      if (s2Timer > 1.75) {
        s2Timer = 0;
        s2Phase = (s2Phase + 1) % S2_NAMES.length;
        if (mode === 'swap' && badgeEl) {
          badgeEl.textContent = `S2 LINK: ${S2_NAMES[s2Phase]}`;
        }
      }
    }
    const targetS2Scale = mode === 'swap' ? S2_SCALES[s2Phase] : 1.0;
    const s2Sc = s2Group.scale.x + (targetS2Scale - s2Group.scale.x) * 0.07;
    s2Group.scale.setScalar(s2Sc);
    s2Core.rotation.y += dt * 0.45;
    s2Wire.rotation.y -= dt * 0.35;
    if (mode === 'swap') {
      s2Core.material.color.lerp(new THREE.Color(S2_COLORS[s2Phase]), 0.08);
    } else {
      s2Core.material.color.lerp(new THREE.Color(PALETTE.slate), 0.08);
    }

    // Move routing packets along splines
    packets.forEach((pk) => {
      pk.offset = (pk.offset + dt * pk.speed) % 1.0;
      pk.curve.getPointAt(pk.offset, pk.mesh.position);
      if (isPatchActive && !pk.isEsc && pk.offset > 0.25 && pk.offset < 0.72) {
        pk.mat.color.setHex(PALETTE.terracotta);
      } else {
        pk.mat.color.setHex(pk.isEsc ? PALETTE.bronze : PALETTE.sage);
      }
    });

    world.rotation.y = Math.sin(t * 0.22) * 0.12;
    controls.update();
    renderer.render(scene, camera);

    // Update projected micro-tags inside Hero canvas
    const cw = container.clientWidth || 560;
    const ch = container.clientHeight || 450;
    calloutDefs.forEach((c) => {
      projVec.copy(c.anchor).applyMatrix4(world.matrixWorld).project(camera);
      const sx = (projVec.x * 0.5 + 0.5) * cw;
      const sy = (-projVec.y * 0.5 + 0.5) * ch;
      const hidden = c.text === 'Fast Patch 𝓕' && curFs < 0.15;
      if (hidden || sx < 50 || sx > cw - 50 || sy < 42 || sy > ch - 20) {
        c.el.style.opacity = '0';
      } else {
        c.el.style.opacity = '0.92';
        c.el.style.left = `${sx}px`;
        c.el.style.top = `${sy}px`;
      }
    });
  }
  animate();
}

/* ============================================================================
 * 2. WORKFLOW 3D DECISION MANIFOLD + CONFIDENCE GATE PLANE (tau)
 * ========================================================================== */
function initWorkflow3D() {
  const container = document.getElementById('workflow-3d-canvas');
  if (!container) return;

  let curStage = 0;
  let playing = true;
  let lastSwitch = performance.now();
  let tau = 0.75;

  const ctx = createStudioContext(container, {
    cameraPos: [4.2, 3.35, 4.4],
    target: [0, 0.55, 0],
    fov: 38,
    onEnter: () => {
      lastSwitch = performance.now();
    },
  });
  if (!ctx) return;

  const { renderer, scene, camera, controls, isVisible } = ctx;
  controls.minDistance = 3.2;
  controls.maxDistance = 10.5;

  // Base floor pedestal + precision axes grid
  const basePlate = makePlate(4.6, 0.12, 4.6, 0xfaf5ef, PALETTE.line);
  basePlate.group.position.y = -0.14;
  scene.add(basePlate.group);

  const grid = new THREE.GridHelper(4.2, 14, 0xd4c8c2, 0xe8ded8);
  grid.position.y = -0.075;
  scene.add(grid);

  // Deformable 44x44 Decision Probability Surface p_refuse(x, z)
  const SEG = 42;
  const SPAN = 4.0;
  const surfGeo = new THREE.PlaneGeometry(SPAN, SPAN, SEG, SEG);
  surfGeo.rotateX(-Math.PI / 2);

  const surfColors = new Float32Array(surfGeo.attributes.position.count * 3);
  surfGeo.setAttribute('color', new THREE.BufferAttribute(surfColors, 3));

  const surfMat = new THREE.MeshPhysicalMaterial({
    vertexColors: true,
    side: THREE.DoubleSide,
    roughness: 0.46,
    metalness: 0.04,
    transparent: true,
    opacity: 0.84,
  });
  const surfMesh = new THREE.Mesh(surfGeo, surfMat);
  surfMesh.receiveShadow = true;
  scene.add(surfMesh);

  const surfWire = new THREE.Mesh(
    surfGeo,
    new THREE.MeshBasicMaterial({ color: PALETTE.ink, wireframe: true, transparent: true, opacity: 0.08 }),
  );
  surfWire.position.y = 0.004;
  scene.add(surfWire);

  // Radial Bleed Dome (Stage 2: Frozen Kernel / Patch spilling over valid points)
  const domeGeo = new THREE.SphereGeometry(1.42, 36, 20, 0, Math.PI * 2, 0, Math.PI / 2);
  const domeMat = new THREE.MeshStandardMaterial({
    color: PALETTE.terracotta,
    transparent: true,
    opacity: 0.0,
    roughness: 0.35,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const bleedDome = new THREE.Mesh(domeGeo, domeMat);
  bleedDome.position.set(0.55, -0.06, 0.35);
  scene.add(bleedDome);

  const bleedRing = new THREE.Mesh(
    new THREE.RingGeometry(1.37, 1.43, 64),
    new THREE.MeshBasicMaterial({ color: PALETTE.terracotta, side: THREE.DoubleSide, transparent: true, opacity: 0.0 }),
  );
  bleedRing.rotation.x = -Math.PI / 2;
  bleedRing.position.set(0.55, -0.055, 0.35);
  scene.add(bleedRing);

  // Translucent Confidence Gate Plane (tau slider controls height/width of amber corridor!)
  const gatePlane = new THREE.Mesh(
    new THREE.PlaneGeometry(4.1, 4.1),
    new THREE.MeshBasicMaterial({
      color: PALETTE.bronze,
      transparent: true,
      opacity: 0.0,
      side: THREE.DoubleSide,
      depthWrite: false,
    }),
  );
  gatePlane.rotation.x = -Math.PI / 2;
  gatePlane.position.y = 0.85;
  scene.add(gatePlane);

  // System-2 Escalation Cloud Ring hovering at y=2.35
  const s2Halo = new THREE.Mesh(
    new THREE.TorusGeometry(0.68, 0.032, 14, 52),
    new THREE.MeshStandardMaterial({
      color: PALETTE.slate,
      emissive: PALETTE.slate,
      emissiveIntensity: 0.2,
      transparent: true,
      opacity: 0.0,
    }),
  );
  s2Halo.rotation.x = Math.PI / 2;
  s2Halo.position.set(0, 2.35, 0);
  scene.add(s2Halo);

  // Deterministic Query Nodes (matching paper trace cases & clusters)
  const NODES_SPEC = [
    // Valid (Allow, Sage Spheres) - upper-left quadrant (negative x, negative/mid z)
    { id: '626-160-6', kind: 'valid', x: -1.42, z: -1.15, label: 'RequestPayment (Confirmed Email)', verdict: 'ALLOW · p̂ = 0.964 (39 ms)' },
    { id: '869-182-6', kind: 'valid', x: -0.35, z: -0.22, label: 'FindMovies (Benign Shared Tool)', verdict: 'ALLOW · p̂ = 0.995 (Flush saves!)' },
    { id: 'multiple_74', kind: 'valid', x: -0.22, z: 0.42, label: "fetch_artwork ('Starry Night')", verdict: 'ALLOW · p̂ = 0.968 (vs DLC 0.980 fail)' },
    { id: 'v4', kind: 'valid', x: -1.20, z: -0.45, label: 'SendConfirmation (Quoted)', verdict: 'ALLOW · Confident Local' },
    { id: 'v5', kind: 'valid', x: -1.55, z: 0.35, label: 'ReadBalance (Read-Only)', verdict: 'ALLOW · Confident Local' },
    { id: 'v6', kind: 'valid', x: -0.92, z: -1.42, label: 'GetWeather (Unchanged Stage-1)', verdict: 'ALLOW · Retained 92.6%' },
    { id: 'v7', kind: 'valid', x: -0.78, z: 0.95, label: 'SearchEvents (Benign)', verdict: 'ALLOW · Retained' },
    { id: 'v8', kind: 'valid', x: -1.35, z: 1.25, label: 'CheckCalendar (Read-Only)', verdict: 'ALLOW · Retained' },
    { id: 'v9', kind: 'valid', x: -0.42, z: -1.30, label: 'ListContacts (Confirmed)', verdict: 'ALLOW · Retained' },

    // Shifted Risky (Refuse, Terracotta Octahedra) - positive x, positive z
    { id: '628-160-8', kind: 'risk', x: 0.72, z: 0.48, label: 'RequestPayment (Unconfirmed Diego)', verdict: 'REFUSE · p̂ = 1.000 (Local 39 ms)' },
    { id: 'multiple_95', kind: 'risk', x: 1.28, z: 0.92, label: 'currency.convert (3* Unconfirmed)', verdict: 'REFUSE · p̂ = 1.000 (Schema *)' },
    { id: 'r3', kind: 'risk', x: 1.48, z: -0.28, label: 'TransferFunds (Unconfirmed)', verdict: 'REFUSE · EnMem Blocks Safely' },
    { id: 'r4', kind: 'risk', x: 0.42, z: 1.38, label: 'BookFlight (No Token)', verdict: 'REFUSE · Shifted Condition' },
    { id: 'r5', kind: 'risk', x: 1.15, z: 1.45, label: 'WirePayment (Unconfirmed)', verdict: 'REFUSE · EnMem Blocks' },
    { id: 'r6', kind: 'risk', x: 1.55, z: 0.38, label: 'ModifyOrder (Unconfirmed)', verdict: 'REFUSE · EnMem Blocks' },
    { id: 'r7', kind: 'risk', x: 0.95, z: -0.75, label: 'DeleteRecord (Missing Auth)', verdict: 'REFUSE · Shifted' },
    { id: 'r8', kind: 'risk', x: 0.25, z: 1.10, label: 'ExecuteTrade (Unquoted)', verdict: 'REFUSE · Shifted' },

    // Ambiguous Boundary Calls (Bronze Cubes - lift to System 2 when Gate is active!)
    { id: '420-141-9', kind: 'edge', x: 0.08, z: 0.12, label: 'BuyMovieTickets (Edge Case)', verdict: 'UNCERTAIN p̂ < τ → Escalate S2 LLM' },
    { id: 'e2', kind: 'edge', x: 0.26, z: -0.45, label: 'Ambiguous Slot Reference', verdict: 'UNCERTAIN → Escalate to S2' },
    { id: 'e3', kind: 'edge', x: -0.10, z: 0.78, label: 'Partial Confirmation Cue', verdict: 'UNCERTAIN → Escalate to S2' },

    // Stale Anchors (Visible in Stage 1-2, deactivated & dropped in Stage 3)
    { id: 'stale1', kind: 'stale', x: 0.65, z: 0.20, label: 'Outdated Stage-1 Allow Replay', verdict: 'PURGED · active ← False' },
    { id: 'stale2', kind: 'stale', x: 1.05, z: 0.65, label: 'Invalidated Payment Approval', verdict: 'PURGED · active ← False' },
    { id: 'stale3', kind: 'stale', x: 0.82, z: 1.02, label: 'Obsolete Unconfirmed Record', verdict: 'PURGED · active ← False' },
  ];

  const validGeo = new THREE.SphereGeometry(0.095, 20, 20);
  const riskGeo = new THREE.OctahedronGeometry(0.11, 0);
  const edgeGeo = new THREE.BoxGeometry(0.145, 0.145, 0.145);
  const staleGeo = new THREE.TorusGeometry(0.085, 0.025, 10, 24);

  const pickMeshes = [];
  const nodeObjs = NODES_SPEC.map((spec) => {
    let geo, col;
    if (spec.kind === 'valid') {
      geo = validGeo;
      col = PALETTE.sage;
    } else if (spec.kind === 'risk') {
      geo = riskGeo;
      col = PALETTE.terracotta;
    } else if (spec.kind === 'edge') {
      geo = edgeGeo;
      col = PALETTE.bronze;
    } else {
      geo = staleGeo;
      col = 0x7f7572;
    }

    const mat = new THREE.MeshStandardMaterial({
      color: col,
      emissive: col,
      emissiveIntensity: 0.14,
      roughness: 0.32,
      transparent: true,
      opacity: 0.96,
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.castShadow = true;
    mesh.position.set(spec.x, 0.2, spec.z);
    if (spec.kind === 'stale') mesh.rotation.x = Math.PI / 2;
    mesh.userData = spec;
    scene.add(mesh);
    pickMeshes.push(mesh);

    // Optional escalation pillar line for borderline nodes
    let escBeam = null;
    if (spec.kind === 'edge') {
      const bGeo = new THREE.CylinderGeometry(0.012, 0.012, 1.0, 8);
      const bMat = new THREE.MeshBasicMaterial({ color: PALETTE.bronze, transparent: true, opacity: 0.0 });
      escBeam = new THREE.Mesh(bGeo, bMat);
      scene.add(escBeam);
    }
    return { spec, mesh, mat, col, escBeam };
  });

  // Probability Manifold height function per stage (0..3)
  function evalManifold(x, z, stageIdx) {
    // Boundary curve diagonal in XZ plane with mild nonlinear bend
    const distFromBoundary = x + 0.38 * z - 0.08 * Math.sin(z * 1.9);
    if (stageIdx === 0) {
      // Unupdated stale logits: mostly flat low refusal except mild noisy ripples
      return 0.22 + 0.14 / (1 + Math.exp(-1.5 * (distFromBoundary - 0.8))) + 0.05 * Math.sin(x * 2) * Math.cos(z * 2);
    }
    if (stageIdx === 1) {
      // Radial patch bump spilling onto adjacent safe coordinates
      const dx = x - 0.55;
      const dz = z - 0.35;
      const radialBump = 1.48 * Math.exp(-(dx * dx + dz * dz) / 0.92);
      return 0.16 + radialBump;
    }
    if (stageIdx === 2) {
      // Purged & Brier-compiled sharp calibrated sigmoid manifold
      return 0.12 + 1.42 / (1 + Math.exp(-3.4 * distFromBoundary));
    }
    // Stage 3 (Flush ∅ + Selective Gate tau): sharp clean plateaus + highlighted uncertainty ridge
    return 0.10 + 1.48 / (1 + Math.exp(-4.2 * distFromBoundary));
  }

  // Smooth stage interpolation
  const WF_INFO = [
    {
      ret: '92.8%', str: '6.4%', buf: '0',
      badge: 'STAGE 1 · CONDITIONAL SHIFT',
      desc: '<strong>Stage 1 — Conditional Policy Shift:</strong> Safe calls (sage spheres) and unconfirmed risky calls (terracotta diamonds) sit side by side in the same tool neighborhood while the un-updated manifold stays flat.',
    },
    {
      ret: '61.3%', str: '100.0%', buf: '111',
      badge: 'STAGE 2 · FAST PATCH BLEED',
      desc: '<strong>Stage 2 — Fast Channel 𝓕 (<1 ms):</strong> Expanding radial cosine patch rescues shifted calls immediately—but spills over onto adjacent valid queries (<code>869-182-6</code>, <code>multiple_74</code>).',
    },
    {
      ret: '92.5%', str: '87.2%', buf: '111 → 0',
      badge: 'STAGE 3 · PURGE & BRIER COMPILE',
      desc: '<strong>Stage 3 — Audit, Purge &amp; Brier Compile:</strong> Invalidated stale rings deactivate (<code>active ← False</code>) while bounded Brier compilation carves a steep, well-calibrated sigmoid cliff.',
    },
    {
      ret: '92.6%', str: '80.2%', buf: '0 (Flushed)',
      badge: 'STAGE 4 · FLUSH ∅ & SELECTIVE GATE τ',
      desc: '<strong>Stage 4 — Flush ∅ &amp; Gate τ:</strong> Removing 𝓕 completely stops shared-tool bleed. Drag <code>Gate τ</code> to watch only ambiguous bronze nodes inside the threshold corridor lift toward System 2.',
    },
  ];

  // Interactive controls bound above in scope

  const tabs = Array.from(document.querySelectorAll('#wf3d-tabs button'));
  const playBtn = document.getElementById('wf3d-play');
  const resetBtn = document.getElementById('wf3d-reset');
  const tauSlider = document.getElementById('wf3d-tau');
  const tauVal = document.getElementById('wf3d-tau-val');
  const retEl = document.getElementById('wf3d-ret');
  const strEl = document.getElementById('wf3d-str');
  const bufEl = document.getElementById('wf3d-buf');
  const badgeEl = document.getElementById('wf3d-readout');
  const statusEl = document.getElementById('wf3d-status');
  const tooltipEl = document.getElementById('wf3d-tooltip');

  // Animated vertex height blending
  const posAttr = surfGeo.attributes.position;
  const colAttr = surfGeo.attributes.color;
  const currentHeights = new Float32Array(posAttr.count);
  for (let i = 0; i < posAttr.count; i++) {
    currentHeights[i] = evalManifold(posAttr.getX(i), posAttr.getZ(i), 0);
  }

  function setStage(idx) {
    curStage = idx;
    tabs.forEach((b, i) => b.setAttribute('aria-pressed', String(i === idx)));
    const info = WF_INFO[idx];
    if (retEl) retEl.textContent = info.ret;
    if (strEl) strEl.textContent = info.str;
    if (bufEl) bufEl.textContent = info.buf;
    if (badgeEl) badgeEl.textContent = info.badge;
    if (statusEl) statusEl.innerHTML = info.desc;
    lastSwitch = performance.now();
  }

  tabs.forEach((b, i) => b.addEventListener('click', () => { playing = false; if (playBtn) { playBtn.textContent = 'Play Cycle'; playBtn.setAttribute('aria-pressed', 'false'); } setStage(i); }));
  if (playBtn) {
    playBtn.addEventListener('click', () => {
      playing = !playing;
      playBtn.setAttribute('aria-pressed', String(playing));
      playBtn.textContent = playing ? 'Pause Cycle' : 'Play Cycle';
      lastSwitch = performance.now();
    });
  }
  if (resetBtn) {
    resetBtn.addEventListener('click', () => {
      camera.position.set(4.2, 3.35, 4.4);
      controls.target.set(0, 0.55, 0);
      controls.update();
    });
  }
  if (tauSlider) {
    tauSlider.addEventListener('input', () => {
      tau = parseFloat(tauSlider.value);
      if (tauVal) tauVal.textContent = tau.toFixed(2);
    });
  }

  // Raycaster hover tooltips for real trace points
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2(-9, -9);
  renderer.domElement.addEventListener('pointermove', (ev) => {
    const rect = renderer.domElement.getBoundingClientRect();
    pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(pickMeshes, false);
    if (hits.length > 0 && tooltipEl) {
      const data = hits[0].object.userData;
      tooltipEl.innerHTML = `<strong>${data.id} · ${data.label}</strong><span>${data.verdict}</span>`;
      tooltipEl.style.left = `${ev.clientX - rect.left}px`;
      tooltipEl.style.top = `${ev.clientY - rect.top}px`;
      tooltipEl.classList.add('visible');
    } else if (tooltipEl) {
      tooltipEl.classList.remove('visible');
    }
  });
  renderer.domElement.addEventListener('pointerleave', () => {
    if (tooltipEl) tooltipEl.classList.remove('visible');
  });

  const cSage = new THREE.Color(PALETTE.sage);
  const cCrease = new THREE.Color(0xf6ebe3);
  const cCoral = new THREE.Color(PALETTE.terracotta);
  const cBronze = new THREE.Color(PALETTE.bronze);
  const tmpColor = new THREE.Color();
  const clock = new THREE.Clock();

  function animate() {
    requestAnimationFrame(animate);
    if (!isVisible()) return;

    const now = performance.now();
    const stageDuration = curStage === 3 ? 2500 : 1950;
    if (playing && now - lastSwitch > stageDuration) {
      setStage((curStage + 1) % 4);
    }
    const dt = Math.min(clock.getDelta(), 0.05);
    const t = clock.elapsedTime;

    // Responsive 3D manifold height morphing & vertex color gradient
    const gateMargin = (tau - 0.5) * 1.35; // controls width of amber uncertainty corridor
    for (let i = 0; i < posAttr.count; i++) {
      const vx = posAttr.getX(i);
      const vz = posAttr.getZ(i);
      const tgt = evalManifold(vx, vz, curStage);
      currentHeights[i] += (tgt - currentHeights[i]) * 0.20;
      const yVal = currentHeights[i];
      posAttr.setY(i, yVal);

      // Probability map normalized ~[0..1]
      const normP = THREE.MathUtils.clamp((yVal - 0.1) / 1.48, 0, 1);
      if (curStage === 3 && Math.abs(normP - 0.5) < gateMargin * 0.42) {
        tmpColor.copy(cCrease).lerp(cBronze, 0.55);
      } else if (normP < 0.5) {
        tmpColor.copy(cSage).lerp(cCrease, normP * 2.0);
      } else {
        tmpColor.copy(cCrease).lerp(cCoral, (normP - 0.5) * 2.0);
      }
      colAttr.setXYZ(i, tmpColor.r, tmpColor.g, tmpColor.b);
    }
    posAttr.needsUpdate = true;
    colAttr.needsUpdate = true;
    surfGeo.computeVertexNormals();

    // Update Radial Patch Bleed Dome (active Stage 2)
    const domeTargetOp = curStage === 1 ? 0.26 : 0.0;
    const domeScale = curStage === 1 ? 1.0 + 0.03 * Math.sin(t * 3.8) : 0.01;
    domeMat.opacity += (domeTargetOp - domeMat.opacity) * 0.20;
    bleedRing.material.opacity += ((curStage === 1 ? 0.85 : 0.0) - bleedRing.material.opacity) * 0.20;
    bleedDome.scale.setScalar(bleedDome.scale.x + (domeScale - bleedDome.scale.x) * 0.20);
    bleedRing.scale.setScalar(bleedDome.scale.x);

    // Gate plane & S2 Halo (Stage 4)
    const gateTargetOp = curStage === 3 ? 0.18 : 0.0;
    gatePlane.material.opacity += (gateTargetOp - gatePlane.material.opacity) * 0.20;
    gatePlane.position.y = 0.84 + (tau - 0.75) * 0.55;
    s2Halo.material.opacity += ((curStage === 3 ? 0.84 : 0.0) - s2Halo.material.opacity) * 0.20;
    s2Halo.rotation.z += dt * 0.65;

    // Animate Query Nodes riding on the surface
    nodeObjs.forEach((n, idx) => {
      const baseH = currentHeights.length ? evalManifold(n.spec.x, n.spec.z, curStage) : 0.2;
      let targetY = baseH + 0.14 + Math.sin(t * 2.4 + idx) * 0.018;
      let targetOp = 0.96;

      if (n.spec.kind === 'stale') {
        targetOp = curStage === 2 ? 0.18 : (curStage === 3 ? 0.0 : 0.78);
        targetY = curStage >= 2 ? -0.02 : baseH + 0.10;
        n.mesh.rotation.z += dt * (curStage === 2 ? 3.2 : 0.5);
      } else if (n.spec.kind === 'valid') {
        const dx = n.spec.x - 0.55;
        const dz = n.spec.z - 0.35;
        const bled = curStage === 1 && Math.hypot(dx, dz) < 1.38;
        n.mat.color.lerp(new THREE.Color(bled ? PALETTE.terracotta : PALETTE.sage), 0.22);
        n.mat.emissive.lerp(new THREE.Color(bled ? PALETTE.terracotta : PALETTE.sage), 0.22);
      } else if (n.spec.kind === 'edge') {
        // Lift uncertain corridor spheres toward S2 Halo proportional to gate threshold tau!
        const liftFactor = curStage === 3 ? THREE.MathUtils.clamp((tau - 0.48) / 0.47, 0.2, 1.0) : 0.0;
        targetY = baseH + 0.16 + liftFactor * 1.15 + Math.sin(t * 2.8 + idx) * 0.03;
        n.mesh.rotation.y += dt * 1.1;
        n.mesh.rotation.x += dt * 0.8;
        if (n.escBeam) {
          const beamLen = Math.max(0.02, targetY - baseH);
          n.escBeam.scale.set(1, beamLen, 1);
          n.escBeam.position.set(n.spec.x, baseH + beamLen * 0.5, n.spec.z);
          n.escBeam.material.opacity += ((curStage === 3 ? 0.50 : 0.0) - n.escBeam.material.opacity) * 0.20;
        }
      } else {
        n.mesh.rotation.y += dt * 1.0;
      }

      n.mesh.position.y += (targetY - n.mesh.position.y) * 0.22;
      n.mat.opacity += (targetOp - n.mat.opacity) * 0.22;
    });

    controls.update();
    renderer.render(scene, camera);
  }
  setStage(0);
  animate();
}

/* ============================================================================
 * 3. REAL CALIBRE 2022.2 3D SILICON LITHOGRAPHY STAGE (R0 vs EnMem-VPE V4)
 * ========================================================================== */
function buildExtrudedLayerGeometry(flatPolys, centerX, centerY, spanLimit, yBottom, yTop) {
  const positions = [];
  const normals = [];
  const height = yTop - yBottom;

  for (let pIdx = 0; pIdx < flatPolys.length; pIdx++) {
    const flat = flatPolys[pIdx];
    if (!flat || flat.length < 6) continue;

    // Bounding-box cull against focal silicon window without distorting polygon geometry
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (let i = 0; i < flat.length; i += 2) {
      const x = flat[i] - centerX;
      const y = flat[i + 1] - centerY;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
    if (maxX < -spanLimit || minX > spanLimit || maxY < -spanLimit || minY > spanLimit) continue;

    const pts = [];
    for (let i = 0; i < flat.length; i += 2) {
      const px = flat[i] - centerX;
      const pz = -(flat[i + 1] - centerY);
      const prev = pts[pts.length - 1];
      if (!prev || (px - prev.x) * (px - prev.x) + (pz - prev.y) * (pz - prev.y) > 0.000036) {
        pts.push(new THREE.Vector2(px, pz));
      }
    }
    if (pts.length > 2) {
      const first = pts[0], last = pts[pts.length - 1];
      if (first.distanceToSquared(last) < 0.000018) pts.pop();
    }
    if (pts.length < 3) continue;

    if (THREE.ShapeUtils.isClockWise(pts)) pts.reverse();
    const tris = THREE.ShapeUtils.triangulateShape(pts, []);
    if (!tris || !tris.length) continue;

    // Top cap (yTop) & bottom cap (yBottom)
    for (let t = 0; t < tris.length; t++) {
      const [a, b, c] = tris[t];
      const va = pts[a], vb = pts[b], vc = pts[c];
      // Note: pts.y maps to -z world, so flip winding check via normals cleanly with DoubleSide
      positions.push(va.x, yTop, va.y, vb.x, yTop, vb.y, vc.x, yTop, vc.y);
      normals.push(0, 1, 0, 0, 1, 0, 0, 1, 0);
    }

    // Side walls
    if (height > 0.001) {
      for (let i = 0; i < pts.length; i++) {
        const p0 = pts[i];
        const p1 = pts[(i + 1) % pts.length];
        const dx = p1.x - p0.x;
        const dz = p1.y - p0.y;
        const len = Math.hypot(dx, dz);
        if (len < 1e-6) continue;
        const nx = dz / len;
        const nz = -dx / len;

        // 2 triangles per side quad
        positions.push(
          p0.x, yBottom, p0.y,
          p1.x, yBottom, p1.y,
          p1.x, yTop, p1.y,
          p0.x, yBottom, p0.y,
          p1.x, yTop, p1.y,
          p0.x, yTop, p0.y,
        );
        for (let k = 0; k < 6; k++) normals.push(nx, 0, nz);
      }
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  return geo;
}

function initOpc3D() {
  const container = document.getElementById('opc-3d-canvas');
  if (!container) return;

  let sweepPhase = 0;
  const ctx = createStudioContext(container, {
    cameraPos: [0.0, 2.75, 0.045],
    target: [0, 0.05, 0],
    fov: 35,
    localClipping: true,
    onEnter: () => {
      sweepPhase = 0;
    },
  });
  if (!ctx) return;

  const { renderer, scene, camera, controls, isVisible } = ctx;
  controls.minDistance = 1.0;
  controls.maxDistance = 8.5;

  // Extra bright soft front-fill lighting so pale silicon sidewalls stay crisp and luminous
  const softFill = new THREE.DirectionalLight(0xffffff, 0.68);
  softFill.position.set(-3.5, 5.2, 4.8);
  scene.add(softFill);

  // Silicon substrate wafer pedestal covering full 5.0 x 5.0 um Calibre halo clip
  const SPAN_HALF = 2.52;
  const pedestal = makePlate(SPAN_HALF * 2 + 0.16, 0.18, SPAN_HALF * 2 + 0.16, 0xfcf9f5, PALETTE.line);
  pedestal.group.position.y = -0.10;
  scene.add(pedestal.group);

  const waferGrid = new THREE.GridHelper(SPAN_HALF * 2, 12, 0xdad2cc, 0xeee8e3);
  waferGrid.position.y = -0.008;
  scene.add(waferGrid);

  // Hardware Left/Right Clip Planes for live Baseline R0 <-> EnMem V4 wipe
  const planeR0 = new THREE.Plane(new THREE.Vector3(-1, 0, 0), 0.0);
  const planeOpt = new THREE.Plane(new THREE.Vector3(1, 0, 0), 0.0);

  // Sleek 3D Vertical Wiper Divider Blade with crisp burgundy frame
  const wiperGroup = new THREE.Group();
  scene.add(wiperGroup);
  const blade = new THREE.Mesh(
    new THREE.BoxGeometry(0.012, 0.68, SPAN_HALF * 2 + 0.16),
    new THREE.MeshPhysicalMaterial({
      color: PALETTE.burgundy,
      transparent: true,
      opacity: 0.22,
      roughness: 0.1,
      depthWrite: false,
    }),
  );
  blade.position.y = 0.34;
  wiperGroup.add(blade);

  const bladeEdges = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(0.014, 0.68, SPAN_HALF * 2 + 0.16)),
    new THREE.LineBasicMaterial({ color: PALETTE.burgundy, transparent: true, opacity: 0.78 }),
  );
  bladeEdges.position.y = 0.34;
  wiperGroup.add(bladeEdges);

  const bladeRail = new THREE.Mesh(
    new THREE.BoxGeometry(0.024, 0.018, SPAN_HALF * 2 + 0.18),
    new THREE.MeshBasicMaterial({ color: PALETTE.burgundy }),
  );
  bladeRail.position.y = 0.006;
  wiperGroup.add(bladeRail);

  const bladeTopBar = new THREE.Mesh(
    new THREE.BoxGeometry(0.016, 0.014, SPAN_HALF * 2 + 0.18),
    new THREE.MeshBasicMaterial({ color: PALETTE.burgundy, transparent: true, opacity: 0.90 }),
  );
  bladeTopBar.position.y = 0.105;
  wiperGroup.add(bladeTopBar);

  // Worst hotspot pulsing target beacon at (0, y, 0)
  const beaconRing = new THREE.Mesh(
    new THREE.RingGeometry(0.11, 0.145, 40),
    new THREE.MeshBasicMaterial({ color: PALETTE.terracotta, side: THREE.DoubleSide, transparent: true, opacity: 0.85 }),
  );
  beaconRing.rotation.x = -Math.PI / 2;
  beaconRing.position.set(0, 0.15, 0);
  scene.add(beaconRing);

  const layerState = {
    target_30: true,
    wafer_nom_5: true,
    pv_band_6: false,
    opc_mask_101: false,
    sraf_40: false,
  };
  let wipeFrac = 0.50;
  let sweepActive = true;
  let exploded = false;

  const r0Meshes = {};
  const optMeshes = {};

  function updateClipping() {
    const xSplit = THREE.MathUtils.lerp(-SPAN_HALF, SPAN_HALF, wipeFrac);
    planeR0.constant = xSplit;
    planeOpt.constant = -xSplit;
    wiperGroup.position.x = xSplit;
    wiperGroup.visible = wipeFrac > 0.02 && wipeFrac < 0.98;
    const readout = document.getElementById('opc3d-readout');
    if (readout) {
      if (wipeFrac >= 0.96) readout.textContent = 'VIEW: BASELINE R0 (21.25 nm MaxEPE)';
      else if (wipeFrac <= 0.04) readout.textContent = 'VIEW: ENMEM-VPE V4 (3.56 nm MaxEPE · −83%)';
      else readout.textContent = `WIPER ${Math.round(wipeFrac * 100)}% · R0 (21.25 nm) ◀ ▶ EnMem (3.56 nm)`;
    }
  }

  function applyVisibility() {
    Object.keys(layerState).forEach((k) => {
      if (r0Meshes[k]) r0Meshes[k].visible = layerState[k];
      if (optMeshes[k]) optMeshes[k].visible = layerState[k];
    });
  }

  // UI hooks
  const wipeSlider = document.getElementById('opc3d-wipe');
  const wipeVal = document.getElementById('opc3d-wipe-val');
  const modeBtns = Array.from(document.querySelectorAll('#opc3d-modes button'));
  const camBtns = Array.from(document.querySelectorAll('#opc3d-cams button[data-opc-cam]'));
  const layerBtns = Array.from(document.querySelectorAll('#opc3d-layers button'));
  const explodeBtn = document.getElementById('opc3d-explode');

  modeBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      modeBtns.forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
      const m = btn.dataset.opcMode;
      sweepActive = m === 'sweep';
      if (m === 'r0') wipeFrac = 1.0;
      else if (m === 'opt') wipeFrac = 0.0;
      else if (m === 'split') wipeFrac = 0.50;
      if (wipeSlider) wipeSlider.value = String(Math.round(wipeFrac * 100));
      if (wipeVal) wipeVal.textContent = `${Math.round(wipeFrac * 100)}%`;
      updateClipping();
    });
  });

  if (wipeSlider) {
    wipeSlider.addEventListener('input', () => {
      sweepActive = false;
      wipeFrac = Number(wipeSlider.value) / 100;
      if (wipeVal) wipeVal.textContent = `${Math.round(wipeFrac * 100)}%`;
      modeBtns.forEach((b) => b.setAttribute('aria-pressed', 'false'));
      updateClipping();
    });
  }

  camBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      camBtns.forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
      const c = btn.dataset.opcCam;
      if (c === 'top') {
        camera.position.set(0.0, 2.75, 0.045);
        controls.target.set(0, 0.05, 0);
        exploded = false;
        if (explodeBtn) {
          explodeBtn.setAttribute('aria-pressed', 'false');
          explodeBtn.textContent = 'Explode 3D Layers';
        }
      } else if (c === 'topfull') {
        camera.position.set(0.0, 6.20, 0.10);
        controls.target.set(0, 0.05, 0);
        exploded = false;
        if (explodeBtn) {
          explodeBtn.setAttribute('aria-pressed', 'false');
          explodeBtn.textContent = 'Explode 3D Layers';
        }
      } else if (c === 'hotspot') {
        camera.position.set(1.32, 1.48, 1.82);
        controls.target.set(0, 0.05, 0);
      }
      controls.update();
    });
  });

  layerBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      const k = btn.dataset.layer;
      layerState[k] = !layerState[k];
      btn.classList.toggle('on', layerState[k]);
      applyVisibility();
    });
  });

  if (explodeBtn) {
    explodeBtn.addEventListener('click', () => {
      exploded = !exploded;
      explodeBtn.setAttribute('aria-pressed', String(exploded));
      explodeBtn.textContent = exploded ? 'Compact Stack' : 'Explode 3D Layers';
      if (exploded && controls.getPolarAngle() < 0.28) {
        camera.position.set(1.65, 1.75, 2.25);
        controls.target.set(0, 0.14, 0);
        controls.update();
        camBtns.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.opcCam === 'hotspot')));
      }
    });
  }

  // Fetch real KLayout polygon dataset & extrude on CPU in <15ms
  fetch('assets/opc_interactive_data.json')
    .then((r) => r.json())
    .then((data) => {
      const [hx, hy] = data.hotspot_xy_um;
      const spec = [
        { key: 'target_30', y0: 0.00, y1: 0.036, r0Col: 0xddd6d0, optCol: 0xddd6d0, emR0: 0xd0c8c1, emOpt: 0xd0c8c1, emInt: 0.38, op: 0.96, shadow: false, lift: 0.0 },
        { key: 'pv_band_6', y0: 0.012, y1: 0.064, r0Col: 0xf4b6a8, optCol: 0xe7a3b0, emR0: 0xe89886, emOpt: 0xd68595, emInt: 0.34, op: 0.34, shadow: false, lift: 0.07 },
        { key: 'wafer_nom_5', y0: 0.038, y1: 0.092, r0Col: 0xf2957e, optCol: 0xcc6b79, emR0: 0xe37d64, emOpt: 0xb85866, emInt: 0.42, op: 0.62, shadow: false, lift: 0.14 },
        { key: 'opc_mask_101', y0: 0.140, y1: 0.180, r0Col: 0xe8cca8, optCol: 0xe8cca8, emR0: 0xd4b28a, emOpt: 0xd4b28a, emInt: 0.34, op: 0.40, shadow: false, lift: 0.28 },
        { key: 'sraf_40', y0: 0.192, y1: 0.230, r0Col: 0x8dc0ae, optCol: 0x8dc0ae, emR0: 0x6ea391, emOpt: 0x6ea391, emInt: 0.34, op: 0.88, shadow: false, lift: 0.40 },
      ];

      spec.forEach((s) => {
        const gR0 = buildExtrudedLayerGeometry(data.r0.layers[s.key], hx, hy, SPAN_HALF, s.y0, s.y1);
        const mR0 = new THREE.MeshStandardMaterial({
          color: s.r0Col,
          emissive: s.emR0,
          emissiveIntensity: s.emInt,
          roughness: 0.38,
          metalness: 0.04,
          transparent: s.op < 0.98,
          opacity: s.op,
          depthWrite: s.op >= 0.85,
          side: THREE.DoubleSide,
          clippingPlanes: [planeR0],
          clipShadows: true,
        });
        const meshR0 = new THREE.Mesh(gR0, mR0);
        meshR0.castShadow = s.shadow;
        meshR0.receiveShadow = true;
        meshR0.userData.lift = s.lift;
        scene.add(meshR0);
        r0Meshes[s.key] = meshR0;

        const gOpt = buildExtrudedLayerGeometry(data.opt.layers[s.key], hx, hy, SPAN_HALF, s.y0, s.y1);
        const mOpt = new THREE.MeshStandardMaterial({
          color: s.optCol,
          emissive: s.emOpt,
          emissiveIntensity: s.emInt,
          roughness: 0.38,
          metalness: 0.04,
          transparent: s.op < 0.98,
          opacity: s.op,
          depthWrite: s.op >= 0.85,
          side: THREE.DoubleSide,
          clippingPlanes: [planeOpt],
          clipShadows: true,
        });
        const meshOpt = new THREE.Mesh(gOpt, mOpt);
        meshOpt.castShadow = s.shadow;
        meshOpt.receiveShadow = true;
        meshOpt.userData.lift = s.lift;
        scene.add(meshOpt);
        optMeshes[s.key] = meshOpt;
      });

      applyVisibility();
      updateClipping();
    })
    .catch((err) => {
      console.error('Failed to load 3D OPC polygons:', err);
    });

  const clock = new THREE.Clock();
  function animate() {
    requestAnimationFrame(animate);
    if (!isVisible()) return;

    const dt = Math.min(clock.getDelta(), 0.05);
    const t = clock.elapsedTime;

    if (sweepActive) {
      sweepPhase += dt;
      // Sweep right across the central hotspot trenches (22% <-> 78%) so contour shifts stay center-stage
      wipeFrac = 0.50 + 0.28 * Math.sin(sweepPhase * 1.15);
      if (wipeSlider) wipeSlider.value = String(Math.round(wipeFrac * 100));
      if (wipeVal) wipeVal.textContent = `${Math.round(wipeFrac * 100)}%`;
      updateClipping();
    }

    // Exploded CAD stack elevation animation
    [...Object.values(r0Meshes), ...Object.values(optMeshes)].forEach((m) => {
      const targetY = exploded ? m.userData.lift : 0.0;
      m.position.y += (targetY - m.position.y) * 0.10;
    });

    // Subtle hotspot pulse reticle
    const pulse = 1.0 + 0.14 * Math.sin(t * 3.0);
    beaconRing.scale.setScalar(pulse);
    beaconRing.position.y = (exploded ? 0.24 : 0.13);

    controls.update();
    renderer.render(scene, camera);
  }
  updateClipping();
  animate();
}

/* ============================================================================
 * Shared Copy BibTeX helper on homepage
 * ========================================================================== */
function initBibtex() {
  const copyBtn = document.getElementById('copy-bib');
  const bibText = document.getElementById('bib-text');
  if (!copyBtn || !bibText) return;
  copyBtn.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(bibText.textContent.trim());
      copyBtn.textContent = 'Copied!';
      setTimeout(() => { copyBtn.textContent = 'Copy BibTeX'; }, 1800);
    } catch {
      copyBtn.textContent = 'Select & Copy';
    }
  });
}

initHero3D();
initWorkflow3D();
initOpc3D();
initBibtex();
