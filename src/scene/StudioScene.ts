import * as T from 'three/webgpu';
import { color, mix, uv, sin, fract, dot, vec2, float, faceDirection } from 'three/tsl';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { PaperEngine, clamp, type Panel, type V3 } from '../engine/PaperEngine';

type Grab = { index: number; path: (fraction: number) => V3 };
type Drag = { id: number; x: number; y: number; progress: number; point: [number, number] | null; grab: Grab | null; fraction: number };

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
  private readonly windGeometry = new T.BufferGeometry();
  private readonly wind: T.LineSegments;
  private readonly winds = new Float32Array(360 * 6);
  private readonly inverse = new T.Matrix4();
  private lastProgress = -1;
  private lastExploded = -1;
  private lastRevision = -1;
  exploded = 0;
  tunnel = false;
  windSpeed = 5;
  wireframe = false;
  creaseMode = false;
  onFold: (value: number) => void = () => {};
  onRelease: (value: number) => void = () => {};
  onCrease: (a: [number, number], b: [number, number]) => void = () => {};
  onInteract: () => void = () => {};
  backend = 'Initializing';
  private dragging: Drag | null = null;
  private pointerIds = new Set<number>();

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
    this.wind = new T.LineSegments(this.windGeometry, new T.LineBasicMaterial({ color: 0x6e9c9c, transparent: true, opacity: .42 }));
    this.windGeometry.setAttribute('position', new T.BufferAttribute(this.winds, 3));
    this.scene.add(this.wind);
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
  view(top = false) { this.camera.position.set(...(top ? [0, 7.8, .001] : [3.1, 4.1, 5.6]) as [number, number, number]); this.controls.target.set(0, .6, 0); this.controls.update(); }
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
  render(dt: number, elapsed: number) {
    const changed = Math.abs(this.lastProgress - this.engine.progress) > .000001 || this.exploded !== this.lastExploded || this.lastRevision !== this.engine.revision;
    if (changed) {
      this.rebuild(this.engine.panels()); this.lastProgress = this.engine.progress; this.lastExploded = this.exploded; this.lastRevision = this.engine.revision;
    }
    // The recipe marks the fold at which the model should stand on its spine. Creases are drawn on a flat table.
    const upright = this.engine.folds.findIndex(f => f.pose === 'upright');
    this.group.rotation.z = this.creaseMode || upright < 0 ? 0 : Math.PI / 2 * clamp(this.engine.progress - upright, 0, 1);
    this.wind.visible = this.tunnel;
    this.guide.visible = !this.tunnel && !!this.engine.folds.length && this.engine.progress < this.engine.folds.length - .01 && !this.exploded || (this.creaseMode && !!this.dragging?.point);
    if (this.tunnel) {
      // Analytic airflow illustration. Deliberately not labeled CFD or measured lift.
      for (let i = 0; i < 360; i++) {
        const lane = i % 24, z = ((i / 24 + elapsed * this.windSpeed * .42) % 8) - 4;
        const x = (lane % 8 - 3.5) * .42, height = Math.floor(lane / 8) * .35 + .35;
        const bend = Math.exp(-z * z * 1.8) * Math.exp(-x * x) * .45;
        const behind = z - .10 - this.windSpeed * .008;
        const bendBehind = Math.exp(-behind * behind * 1.8) * Math.exp(-x * x) * .45;
        this.winds.set([x, height + bend, z, x, height + bendBehind, behind], i * 6);
      }
      this.windGeometry.attributes.position.needsUpdate = true;
      this.wind.frustumCulled = false;
    }
    this.controls.update(dt);
    this.renderer.render(this.scene, this.camera);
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
  private setupPointer() {
    const canvas = this.renderer.domElement;
    canvas.addEventListener('pointerdown', event => {
      this.pointerIds.add(event.pointerId);
      if (this.pointerIds.size > 1) { this.dragging = null; this.controls.enabled = true; return; }
      if (event.button !== 0 || this.tunnel || this.exploded) return;
      this.cast(event);
      const hit = this.raycaster.intersectObject(this.mesh)[0];
      if (!hit && !this.creaseMode) return;
      const grab = this.creaseMode ? null : this.grabAt(event);
      this.onInteract(); this.controls.enabled = false;
      this.dragging = { id: event.pointerId, x: event.clientX, y: event.clientY, progress: this.engine.target, point: this.creaseMode ? this.flatPoint(event) : null, grab, fraction: grab ? clamp(this.engine.target - grab.index, 0, 1) : 0 };
      canvas.setPointerCapture(event.pointerId); canvas.style.cursor = 'grabbing';
    }, { capture: true });
    canvas.addEventListener('pointermove', event => {
      if (!this.dragging) {
        if (this.tunnel || this.exploded || this.pointerIds.size) return;
        canvas.style.cursor = this.creaseMode ? 'crosshair' : this.grabAt(event) ? 'grab' : '';
        return;
      }
      if (this.dragging.id !== event.pointerId) return;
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
    canvas.addEventListener('pointerleave', () => { if (!this.dragging) canvas.style.cursor = ''; });
  }
}
