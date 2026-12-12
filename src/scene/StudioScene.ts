import * as T from 'three/webgpu';
import { color, mix, uv, sin, fract, dot, vec2, float, faceDirection } from 'three/tsl';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { PaperEngine, clamp, type Panel, type V3 } from '../engine/PaperEngine';
import {
  exportFoldedGeometryHandoff,
  type FoldedGeometryHandoff,
} from '../engine/nedo/foldedMesh';
import {
  SoftSheetSolver,
  type FlexBackendKind,
  type FlexTelemetry,
  type FlexWeightPreset,
} from '../engine/nedo/SoftSheetSolver';

type Grab = { index: number; path: (fraction: number) => V3 };
type Drag = { id: number; x: number; y: number; progress: number; point: [number, number] | null; grab: Grab | null; fraction: number };
type FlexDrag = { id: number; plane: T.Plane; vertexIndex: number };

export class StudioScene {
  readonly scene = new T.Scene();
  readonly camera = new T.PerspectiveCamera(36, 1, .1, 80);
  readonly renderer = new T.WebGPURenderer({ antialias: true, alpha: true, forceWebGL: new URLSearchParams(location.search).get('renderer') === 'webgl' });
  readonly group = new T.Group();
  readonly controls: OrbitControls;
  private readonly geometry = new T.BufferGeometry();
  private readonly edgesGeometry = new T.BufferGeometry();
  private readonly material = new T.MeshPhysicalNodeMaterial({ side: T.DoubleSide, roughness: .88, metalness: 0 });
  private readonly mesh = new T.Mesh(this.geometry, this.material);
  private readonly edges = new T.LineSegments(this.edgesGeometry, new T.LineBasicMaterial({ color: 0x776b51, transparent: true, opacity: .32 }));
  private readonly guide = new T.Line(new T.BufferGeometry(), new T.LineDashedMaterial({ color: 0xe66d42, dashSize: .07, gapSize: .045, depthTest: false }));
  private readonly raycaster = new T.Raycaster();
  private readonly smokeCount = 1100;
  /** Two line sets because the WebGPU line material dropped per-vertex colour: cool undisturbed smoke, warm smoke that touched paper. */
  private readonly smokeGeometry = [new T.BufferGeometry(), new T.BufferGeometry()];
  private readonly smoke: T.LineSegments[];
  private readonly smokeLines = [new Float32Array(this.smokeCount * 6), new Float32Array(this.smokeCount * 6)];
  /** Per particle: x y z, vx vy vz, age, wake. */
  private readonly smokeState = new Float32Array(this.smokeCount * 8).fill(-1);
  private readonly smokeSphere = new T.Sphere();
  private readonly inverse = new T.Matrix4();
  private contactDistance = 0;
  /** 0–1: how fast the pointer is moving across paper, smoothed. Drives the rustle sound. */
  contact = 0;
  private lastProgress = -1;
  private lastExploded = -1;
  private lastRevision = -1;
  exploded = 0;
  tunnel = false;
  windSpeed = 5;
  /** Degrees nose-up relative to the tunnel stream. */
  pitch = 8;
  /** Quarter turns of roll the user has asked for, on top of the recipe pose. */
  roll = 0;
  wireframe = false;
  creaseMode = false;
  flexMode = false;
  readonly flex = new SoftSheetSolver();
  onFold: (value: number) => void = () => {};
  onRelease: (value: number) => void = () => {};
  onCrease: (a: [number, number], b: [number, number]) => void = () => {};
  onInteract: () => void = () => {};
  backend = 'Initializing';
  private dragging: Drag | null = null;
  private flexDragging: FlexDrag | null = null;
  private pointerIds = new Set<number>();
  private flexEdgePositions: Float32Array | null = null;
  private flexPinnedSet = new Set<number>();

  constructor(private host: HTMLElement, readonly engine: PaperEngine) {
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.setClearColor(0xedf0ed, 0);
    this.renderer.toneMapping = T.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = .94;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = T.PCFShadowMap;
    host.append(this.renderer.domElement);
    this.renderer.domElement.setAttribute('aria-label', 'Interactive 3D paper. Grab a flap to fold it; drag the background to orbit; scroll to zoom.');
    this.camera.position.set(3.1, 4.1, 5.6);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(0, .6, 0);
    this.controls.enableDamping = true;
    this.controls.enablePan = false;
    this.controls.minDistance = 3.2;
    this.controls.maxDistance = 11;
    this.controls.maxPolarAngle = Math.PI * .83;
    this.controls.mouseButtons = { LEFT: T.MOUSE.ROTATE, MIDDLE: T.MOUSE.DOLLY, RIGHT: T.MOUSE.ROTATE };
    this.group.position.y = .62;
    this.group.rotation.y = -.4;
    this.group.add(this.mesh, this.edges, this.guide);
    this.scene.add(this.group);
    this.mesh.castShadow = true;
    this.mesh.receiveShadow = true;
    this.guide.renderOrder = 10;
    this.scene.add(new T.HemisphereLight(0xffffff, 0xa3ac9a, 1.6));
    const key = new T.DirectionalLight(0xfff6e8, 2.5);
    key.position.set(-3, 7, 2);
    key.castShadow = true;
    key.shadow.mapSize.set(1024, 1024);
    key.shadow.radius = 4;
    Object.assign(key.shadow.camera, { left: -4, right: 4, top: 4, bottom: -4, near: .5, far: 20 });
    key.shadow.bias = -.0003;
    key.shadow.normalBias = .012;
    this.scene.add(key);
    const fill = new T.DirectionalLight(0xc4dcff, 1.3); fill.position.set(4, 2, -4); this.scene.add(fill);
    const floor = new T.Mesh(new T.PlaneGeometry(200, 200), new T.ShadowMaterial({ opacity: .12 }));
    floor.rotation.x = -Math.PI / 2; floor.position.y = -.05; floor.receiveShadow = true; this.scene.add(floor);
    const grid = new T.GridHelper(12, 48, 0xbac5ba, 0xcbd4cc);
    (grid.material as T.Material).transparent = true; (grid.material as T.Material).opacity = .22;
    grid.position.y = -.055; this.scene.add(grid);
    this.smoke = [0x5f8d8d, 0xc4643c].map((hex, i) => {
      this.smokeGeometry[i].setAttribute('position', new T.BufferAttribute(this.smokeLines[i], 3));
      const lines = new T.LineSegments(this.smokeGeometry[i], new T.LineBasicMaterial({ color: hex, transparent: true, opacity: i ? .7 : .55 }));
      lines.frustumCulled = false; this.scene.add(lines); return lines;
    });
    this.setPaper('ivory');
    new ResizeObserver(() => this.resize()).observe(host);
    this.setupPointer();
    this.resize();
  }
  async init() {
    await this.renderer.init();
    this.backend = this.renderer.backend.constructor.name.includes('WebGPU') ? 'WebGPU' : 'WebGL 2';
  }
  setPaper(paper: string) {
    const colors: Record<string, string> = { ivory: '#f3e6c9', blue: '#aac9de', coral: '#e8ac91', sage: '#b9c6a2' };
    const grain = fract(sin(dot(uv().mul(1000), vec2(12.9898, 78.233))).mul(43758.5453));
    const fibers = sin(uv().y.mul(2800).add(sin(uv().x.mul(540)))).mul(.006);
    this.material.colorNode = color(colors[paper] ?? colors.ivory).mul(mix(float(.97), float(1.02), grain).add(fibers)).mul(mix(float(.78), float(1), faceDirection.mul(.5).add(.5)));
    this.material.roughnessNode = mix(float(.78), float(.98), grain);
    this.material.needsUpdate = true;
  }
  setWireframe(value: boolean) { this.wireframe = value; this.material.wireframe = value; }
  view(top = false) { this.camera.position.set(...(top ? [0, 7.8, .001] : [3.1, 4.1, 5.6]) as [number, number, number]); this.controls.target.set(0, .6, 0); this.controls.update(); this.camera.updateMatrixWorld(); }
  private resize() {
    const w = this.host.clientWidth, h = this.host.clientHeight;
    // A collapsed layout pass reports zero; WebGPU refuses zero-sized swapchain textures, so wait for real dimensions.
    if (w < 2 || h < 2) return;
    this.camera.aspect = w / h; this.camera.fov = w < 600 ? 46 : 36; this.camera.updateProjectionMatrix(); this.renderer.setSize(w, h);
  }
  private rebuild(panels: Panel[]) {
    const positions: number[] = [], uvs: number[] = [], edges: number[] = [];
    const depth = Math.max(1, ...panels.map(p => p.layer + 1));
    // Stack layers get a hair of vertical spacing so coplanar paper does not z-fight; exploded view widens that gap.
    const spacing = .0025 + this.exploded * Math.min(.14, 1.6 / depth);
    for (const panel of panels) {
      const offset = panel.layer * spacing, v = panel.verts;
      for (let j = 1; j < v.length - 1; j++) {
        for (const vertex of [v[0], v[j], v[j + 1]]) {
          positions.push(vertex.p[0], vertex.p[1] + offset, vertex.p[2]); uvs.push((vertex.uv[0] + 1) / 2, (vertex.uv[1] + 1.414) / 2.828);
        }
      }
      v.forEach((vertex, i) => { const next = v[(i + 1) % v.length]; edges.push(vertex.p[0], vertex.p[1] + offset + .001, vertex.p[2], next.p[0], next.p[1] + offset + .001, next.p[2]); });
    }
    if (this.geometry.getAttribute('position')?.array.length === positions.length) {
      this.geometry.getAttribute('position').array.set(positions); this.geometry.getAttribute('position').needsUpdate = true;
      this.geometry.getAttribute('uv').array.set(uvs); this.geometry.getAttribute('uv').needsUpdate = true;
    } else {
      this.geometry.dispose();
      this.geometry.deleteAttribute('normal');
      this.geometry.setAttribute('position', new T.Float32BufferAttribute(positions, 3));
      this.geometry.setAttribute('uv', new T.Float32BufferAttribute(uvs, 2));
    }
    this.geometry.computeVertexNormals(); this.geometry.computeBoundingSphere();
    if (this.edgesGeometry.getAttribute('position')?.array.length === edges.length) {
      this.edgesGeometry.getAttribute('position').array.set(edges); this.edgesGeometry.getAttribute('position').needsUpdate = true;
    } else { this.edgesGeometry.dispose(); this.edgesGeometry.setAttribute('position', new T.Float32BufferAttribute(edges, 3)); }
    this.edgesGeometry.computeBoundingSphere();
    const f = this.engine.folds[Math.min(Math.floor(this.engine.progress), this.engine.folds.length - 1)];
    if (f) this.setGuide(f.a, f.b);
  }
  private setGuide(a: [number, number], b: [number, number]) {
    this.guide.geometry.dispose();
    this.guide.geometry = new T.BufferGeometry().setFromPoints([new T.Vector3(a[0], .06, a[1]), new T.Vector3(b[0], .06, b[1])]);
    this.guide.computeLineDistances();
  }
  currentRollTarget(): number {
    const upright = this.engine.folds.findIndex(f => f.pose === 'upright');
    const pose = upright < 0 ? 0 : -Math.PI / 2 * clamp(this.engine.progress - upright, 0, 1);
    return this.creaseMode ? 0 : pose + this.roll * Math.PI / 2;
  }
  async enterFlex(options: {
    gsm: number;
    stiffness: number;
    weightPreset?: FlexWeightPreset;
    preferredBackend?: FlexBackendKind;
    subdivisions?: number;
  }): Promise<FlexTelemetry> {
    this.flexDragging = null;
    this.dragging = null;
    this.controls.enabled = true;
    const rollTarget = this.currentRollTarget();
    const preferred =
      options.preferredBackend ??
      (this.backend.includes('WebGPU') ? 'webgpu' : 'cpu-ref');
    const telemetry = await this.flex.init({
      panels: this.engine.panels(),
      gsm: options.gsm,
      stiffness: options.stiffness,
      rollRad: rollTarget,
      weightPreset: options.weightPreset ?? 'trained',
      preferredBackend: preferred,
      subdivisions: options.subdivisions ?? 2,
    });
    const mesh = this.flex.mesh;
    const posWorld = this.flex.currentPositionsWorld;
    if (!mesh || !posWorld) {
      this.flexMode = false;
      return telemetry;
    }
    this.flexMode = true;
    this.flexPinnedSet = new Set(mesh.pinnedVertices);
    this.geometry.dispose();
    this.geometry.deleteAttribute('normal');
    this.geometry.setAttribute('position', new T.BufferAttribute(new Float32Array(posWorld), 3));
    this.geometry.setAttribute('uv', new T.BufferAttribute(new Float32Array(mesh.renderUvs), 2));
    this.geometry.setIndex(new T.BufferAttribute(new Uint32Array(mesh.triangles), 1));
    this.geometry.computeVertexNormals();
    this.geometry.computeBoundingSphere();

    this.flexEdgePositions = new Float32Array(mesh.creaseEdges.length * 3);
    this.syncFlexEdges(posWorld, mesh.creaseEdges);
    this.edgesGeometry.dispose();
    this.edgesGeometry.setAttribute('position', new T.BufferAttribute(this.flexEdgePositions, 3));
    this.edgesGeometry.computeBoundingSphere();
    return telemetry;
  }
  exitFlex() {
    this.flexDragging = null;
    this.flex.dispose();
    this.flexEdgePositions = null;
    this.flexPinnedSet.clear();
    if (!this.flexMode) return;
    this.flexMode = false;
    this.geometry.setIndex(null);
    this.lastRevision = -1;
    this.rebuild(this.engine.panels());
    this.lastProgress = this.engine.progress;
    this.lastExploded = this.exploded;
    this.lastRevision = this.engine.revision;
  }
  exportHandoff(gsm: number, paper: string): FoldedGeometryHandoff {
    return exportFoldedGeometryHandoff(this.engine.panels(), {
      design: this.engine.design,
      progress: this.engine.progress,
      gsm,
      paper,
      uprightRollRad: this.currentRollTarget(),
      groupPositionWorld: [this.group.position.x, this.group.position.y, this.group.position.z],
      groupYawRad: this.group.rotation.y,
    });
  }
  private syncFlexEdges(positionsWorld: Float32Array, creaseEdges: Uint32Array) {
    if (!this.flexEdgePositions) return;
    const out = this.flexEdgePositions;
    for (let i = 0; i < creaseEdges.length; i++) {
      const v = creaseEdges[i];
      out[i * 3] = positionsWorld[v * 3];
      out[i * 3 + 1] = positionsWorld[v * 3 + 1];
      out[i * 3 + 2] = positionsWorld[v * 3 + 2];
    }
  }
  private syncFlexGeometry() {
    const mesh = this.flex.mesh;
    const posWorld = this.flex.currentPositionsWorld;
    if (!mesh || !posWorld) return;
    const posAttr = this.geometry.getAttribute('position') as T.BufferAttribute | undefined;
    if (posAttr && posAttr.array.length === posWorld.length) {
      (posAttr.array as Float32Array).set(posWorld);
      posAttr.needsUpdate = true;
      this.geometry.computeVertexNormals();
      this.geometry.computeBoundingSphere();
    }
    if (this.flexEdgePositions) {
      this.syncFlexEdges(posWorld, mesh.creaseEdges);
      const edgeAttr = this.edgesGeometry.getAttribute('position') as T.BufferAttribute | undefined;
      if (edgeAttr) {
        edgeAttr.needsUpdate = true;
        this.edgesGeometry.computeBoundingSphere();
      }
    }
  }
  render(dt: number, elapsed: number) {
    if (this.flexMode && this.flex.active) {
      void this.flex.stepAndSync(2);
      this.syncFlexGeometry();
    } else {
      const changed = Math.abs(this.lastProgress - this.engine.progress) > .000001 || this.exploded !== this.lastExploded || this.lastRevision !== this.engine.revision;
      if (changed) {
        this.rebuild(this.engine.panels()); this.lastProgress = this.engine.progress; this.lastExploded = this.exploded; this.lastRevision = this.engine.revision;
      }
    }
    const rollTarget = this.currentRollTarget();
    this.group.rotation.z += (rollTarget - this.group.rotation.z) * (1 - Math.exp(-dt * 12));
    // The wind tunnel meets the model head-on; the studio keeps a slight presentation yaw.
    this.group.rotation.y += ((this.tunnel ? 0 : -.4) - this.group.rotation.y) * (1 - Math.exp(-dt * 6));
    // Pitch is the outermost rotation, so it tilts the posed model nose-up against the stream.
    this.group.rotation.x += ((this.tunnel ? this.pitch * Math.PI / 180 : 0) - this.group.rotation.x) * (1 - Math.exp(-dt * 6));
    this.smoke.forEach(l => { l.visible = this.tunnel; });
    this.guide.visible = !this.flexMode && (!this.tunnel && !!this.engine.folds.length && this.engine.progress < this.engine.folds.length - .01 && !this.exploded || (this.creaseMode && !!this.dragging?.point));
    if (this.tunnel) this.updateSmoke(dt); else this.smokeState.fill(-1);
    void elapsed;
    // Pointer travel across paper this frame becomes a 0–1 contact intensity for the rustle.
    const speed = dt > 0 ? this.contactDistance / dt : 0;
    this.contactDistance = 0;
    this.contact += (Math.min(1, speed / 900) - this.contact) * (1 - Math.exp(-dt / .08));
    this.controls.update(dt);
    this.renderer.render(this.scene, this.camera);
  }
  /**
   * Smoke rake. Each streak rides a uniform stream and, when it is about to meet the folded surface,
   * has its velocity turned along that surface and nudged away from it, then drifts back to the free
   * stream with a little wake jitter. This is a kinematic illustration of flow attachment over the real
   * geometry. It computes no pressure, lift, or turbulence and must not be read as a fluid solver.
   */
  private updateSmoke(dt: number) {
    const st = this.smokeState, U = this.windSpeed * .34, lookahead = Math.max(.22, U * .22), step = Math.min(dt, .05);
    const sphere = this.smokeSphere.copy(this.geometry.boundingSphere ?? new T.Sphere()).applyMatrix4(this.mesh.matrixWorld);
    const p = new T.Vector3(), v = new T.Vector3(), n = new T.Vector3(), tangent = new T.Vector3();
    const columns = 7, rows = 4;
    for (let i = 0; i < this.smokeCount; i++) {
      const o = i * 8;
      if (st[o + 6] < 0) {
        // Particles are born at the rake upstream, staggered so streaks fill in evenly.
        const lane = i % (columns * rows), column = lane % columns, row = Math.floor(lane / columns);
        st[o] = (column - (columns - 1) / 2) * .42 + (Math.random() - .5) * .03;
        st[o + 1] = .22 + row * .19 + (Math.random() - .5) * .03;
        st[o + 2] = -3.9 + Math.random() * .3;
        // The first fill scatters streaks along the whole tunnel; recycled ones always start at the rake.
        if (st[o + 6] === -1) st[o + 2] = -3.9 + Math.random() * 7.6;
        st[o + 3] = 0; st[o + 4] = 0; st[o + 5] = U; st[o + 6] = 0; st[o + 7] = 0;
      }
      p.set(st[o], st[o + 1], st[o + 2]); v.set(st[o + 3], st[o + 4], st[o + 5]);
      const speed = v.length() || U;
      if (p.distanceTo(sphere.center) < sphere.radius + lookahead) {
        this.raycaster.set(p, tangent.copy(v).normalize()); this.raycaster.far = lookahead;
        const hit = this.raycaster.intersectObject(this.mesh)[0];
        if (hit?.face) {
          n.copy(hit.face.normal).transformDirection(this.mesh.matrixWorld);
          if (n.dot(v) > 0) n.negate();
          const closeness = 1 - hit.distance / lookahead;
          tangent.copy(v).addScaledVector(n, -v.dot(n));
          if (tangent.lengthSq() < 1e-6) tangent.set(Math.random() - .5, Math.random() - .5, 0);
          v.copy(tangent).addScaledVector(n, .7 * closeness * speed).normalize().multiplyScalar(speed);
          st[o + 7] = 1;
        }
        this.raycaster.far = Infinity;
      }
      const wake = st[o + 7];
      if (wake > .02) { v.x += (Math.random() - .5) * wake * speed * .6 * step * 8; v.y += (Math.random() - .5) * wake * speed * .6 * step * 8; }
      // Relax toward the free stream once the surface is behind.
      const k = 1 - Math.exp(-step * (1.2 + wake));
      v.x -= v.x * k; v.y -= v.y * k; v.z += (U - v.z) * k;
      p.addScaledVector(v, step);
      st[o] = p.x; st[o + 1] = p.y; st[o + 2] = p.z; st[o + 3] = v.x; st[o + 4] = v.y; st[o + 5] = v.z;
      st[o + 6] += step; st[o + 7] = wake * Math.exp(-step / .8);
      if (p.z > 3.9 || p.y < -.04) st[o + 6] = -2;
      const tail = .12 + speed * .08, warm = st[o + 7] > .25 ? 1 : 0;
      // Undisturbed smoke is cool grey-teal; streaks that touched the paper warm up so attachment is readable.
      this.smokeLines[warm].set([p.x - v.x / speed * tail, p.y - v.y / speed * tail, p.z - v.z / speed * tail, p.x, p.y, p.z], i * 6);
      this.smokeLines[1 - warm].set([0, -50, 0, 0, -50, 0], i * 6);
    }
    this.smokeGeometry.forEach(g => { g.attributes.position.needsUpdate = true; });
  }
  private cast(event: PointerEvent) {
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.raycaster.setFromCamera(new T.Vector2((event.clientX - rect.left) / rect.width * 2 - 1, -(event.clientY - rect.top) / rect.height * 2 + 1), this.camera);
  }
  private flatPoint(event: PointerEvent): [number, number] | null {
    this.cast(event);
    const p = this.raycaster.ray.intersectPlane(new T.Plane(new T.Vector3(0, 1, 0), -this.group.position.y), new T.Vector3());
    if (!p) return null;
    this.group.worldToLocal(p); return [p.x, p.z];
  }
  /** Which flap, if any, a pointer is touching: the engine decides whether that paper can be lifted or laid back. */
  private grabAt(event: PointerEvent): Grab | null {
    this.cast(event);
    const hit = this.raycaster.intersectObject(this.mesh)[0];
    if (!hit?.uv) return null;
    return this.engine.grab([hit.uv.x * 2 - 1, hit.uv.y * 2.828 - 1.414]);
  }
  /** Finds the hinge angle that brings the grabbed material point closest to the pointer's ray. */
  private followRay(event: PointerEvent, grab: Grab): number {
    this.cast(event);
    const ray = this.raycaster.ray.clone().applyMatrix4(this.inverse.copy(this.group.matrixWorld).invert());
    const point = new T.Vector3();
    const gap = (f: number) => ray.distanceToPoint(point.set(...grab.path(f)));
    let best = 0, bestGap = Infinity;
    for (let i = 0; i <= 48; i++) { const f = i / 48, d = gap(f); if (d < bestGap) { bestGap = d; best = f; } }
    let lo = Math.max(0, best - 1 / 48), hi = Math.min(1, best + 1 / 48);
    for (let i = 0; i < 24; i++) { const m1 = lo + (hi - lo) / 3, m2 = hi - (hi - lo) / 3; if (gap(m1) < gap(m2)) hi = m2; else lo = m1; }
    return (lo + hi) / 2;
  }
  private nearestFreeFlexVertex(hit: T.Intersection): number {
    const pos = this.flex.currentPositionsWorld;
    if (!pos) return -1;
    const localHit = this.group.worldToLocal(hit.point.clone());
    const candidates: number[] = hit.face ? [hit.face.a, hit.face.b, hit.face.c] : [];
    let best = -1;
    let bestDist = Infinity;
    for (const v of candidates) {
      if (this.flexPinnedSet.has(v)) continue;
      const d = Math.hypot(pos[v * 3] - localHit.x, pos[v * 3 + 1] - localHit.y, pos[v * 3 + 2] - localHit.z);
      if (d < bestDist) { bestDist = d; best = v; }
    }
    if (best >= 0) return best;
    const count = pos.length / 3;
    for (let v = 0; v < count; v++) {
      if (this.flexPinnedSet.has(v)) continue;
      const d = Math.hypot(pos[v * 3] - localHit.x, pos[v * 3 + 1] - localHit.y, pos[v * 3 + 2] - localHit.z);
      if (d < bestDist) { bestDist = d; best = v; }
    }
    return best;
  }
  private setupPointer() {
    const canvas = this.renderer.domElement;
    canvas.addEventListener('pointerdown', event => {
      this.pointerIds.add(event.pointerId);
      if (this.pointerIds.size > 1) {
        this.dragging = null;
        if (this.flexDragging) { this.flex.endGrab(); this.flexDragging = null; }
        this.controls.enabled = true;
        return;
      }
      if (event.button !== 0 || this.tunnel || this.exploded) return;
      this.cast(event);
      const hit = this.raycaster.intersectObject(this.mesh)[0];
      if (this.flexMode && this.flex.active) {
        if (!hit) return;
        const vid = this.nearestFreeFlexVertex(hit);
        if (vid < 0) return;
        const normal = this.camera.getWorldDirection(new T.Vector3()).negate();
        const plane = new T.Plane().setFromNormalAndCoplanarPoint(normal, hit.point);
        const localPt = this.group.worldToLocal(hit.point.clone());
        this.onInteract();
        this.controls.enabled = false;
        this.flex.beginGrab(vid, [localPt.x, localPt.y, localPt.z]);
        this.flexDragging = { id: event.pointerId, plane, vertexIndex: vid };
        canvas.setPointerCapture(event.pointerId);
        canvas.style.cursor = 'grabbing';
        return;
      }
      if (!hit && !this.creaseMode) return;
      const grab = this.creaseMode ? null : this.grabAt(event);
      this.onInteract(); this.controls.enabled = false;
      this.dragging = { id: event.pointerId, x: event.clientX, y: event.clientY, progress: this.engine.target, point: this.creaseMode ? this.flatPoint(event) : null, grab, fraction: grab ? clamp(this.engine.target - grab.index, 0, 1) : 0 };
      canvas.setPointerCapture(event.pointerId); canvas.style.cursor = 'grabbing';
    }, { capture: true });
    canvas.addEventListener('pointermove', event => {
      if (this.flexDragging) {
        if (this.flexDragging.id !== event.pointerId) return;
        this.contactDistance += Math.hypot(event.movementX, event.movementY);
        this.cast(event);
        const worldPt = new T.Vector3();
        if (this.raycaster.ray.intersectPlane(this.flexDragging.plane, worldPt)) {
          const localPt = this.group.worldToLocal(worldPt);
          this.flex.moveGrab([localPt.x, localPt.y, localPt.z]);
        }
        return;
      }
      if (!this.dragging) {
        if (this.tunnel || this.exploded || this.pointerIds.size) return;
        this.cast(event);
        const hit = this.raycaster.intersectObject(this.mesh)[0];
        if (hit) this.contactDistance += Math.hypot(event.movementX, event.movementY);
        if (this.flexMode && this.flex.active) {
          canvas.style.cursor = hit ? 'grab' : '';
          return;
        }
        canvas.style.cursor = this.creaseMode ? 'crosshair' : hit?.uv && this.engine.grab([hit.uv.x * 2 - 1, hit.uv.y * 2.828 - 1.414]) ? 'grab' : '';
        return;
      }
      if (this.dragging.id !== event.pointerId) return;
      if (this.dragging.grab || this.creaseMode) this.contactDistance += Math.hypot(event.movementX, event.movementY);
      if (this.creaseMode) {
        const end = this.flatPoint(event), start = this.dragging.point;
        if (end && start) { this.guide.visible = true; this.setGuide(start, end); }
      } else if (this.dragging.grab) {
        this.dragging.fraction = this.followRay(event, this.dragging.grab);
        this.onFold(this.dragging.grab.index + this.dragging.fraction);
      } else this.onFold(this.dragging.progress + (this.dragging.y - event.clientY + (event.clientX - this.dragging.x) * .3) / 180);
    });
    const finish = (event: PointerEvent) => {
      this.pointerIds.delete(event.pointerId);
      if (this.flexDragging?.id === event.pointerId) {
        this.flex.endGrab();
        this.flexDragging = null;
        this.controls.enabled = true;
        canvas.style.cursor = '';
        if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
        return;
      }
      if (this.dragging?.id === event.pointerId) {
        const { grab, fraction, point } = this.dragging;
        if (event.type !== 'pointercancel' && this.creaseMode && point) { const end = this.flatPoint(event); if (end) this.onCrease(point, end); }
        // A flap released near either end of its travel settles there, like a crease being pressed home.
        if (event.type !== 'pointercancel' && grab && (fraction > .86 || fraction < .14)) this.onRelease(grab.index + (fraction > .5 ? 1 : 0));
        if (event.type === 'pointercancel') this.onRelease(this.dragging.progress);
        this.dragging = null; this.controls.enabled = true; canvas.style.cursor = '';
        if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
      }
    };
    canvas.addEventListener('pointerup', finish); canvas.addEventListener('pointercancel', finish);
    canvas.addEventListener('pointerleave', () => { if (!this.dragging && !this.flexDragging) canvas.style.cursor = ''; });
  }
}
