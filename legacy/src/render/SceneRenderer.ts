import * as THREE from 'three';
import { InteractionTuning } from '../config/interaction-tuning';

export class SceneRenderer {
  readonly canvas: HTMLCanvasElement;

  private readonly scene = new THREE.Scene();
  private readonly camera = new THREE.PerspectiveCamera(42, 1, 0.1, 100);
  private readonly renderer: THREE.WebGLRenderer;
  private readonly raycaster = new THREE.Raycaster();
  private readonly pointer = new THREE.Vector2();
  private readonly cameraTarget = new THREE.Vector3(0, 0, 0);
  private readonly table = new THREE.Mesh(
    new THREE.PlaneGeometry(12, 12),
    new THREE.MeshStandardMaterial({
      color: 0x8b6a45,
      map: createCuttingMatTexture(),
      roughness: 0.78,
      metalness: 0.02,
    }),
  );
  private animationFrame = 0;
  private cameraDistance = 4.9;
  private cameraYaw = 0.44;
  private cameraPitch = 1.03;
  private lockedOrientation: 'top' | null = null;
  private tuning: InteractionTuning | null = null;

  constructor() {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(0x5d4934, 1);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.04;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.canvas = this.renderer.domElement;
    this.canvas.className = 'scene-canvas';

    this.scene.fog = new THREE.Fog(0x5d4934, 7.5, 16);
    this.table.rotation.x = -Math.PI / 2;
    this.table.position.y = -0.045;
    this.table.receiveShadow = true;
    this.scene.add(this.table);

    const hemi = new THREE.HemisphereLight(0xfff7e8, 0x382717, 1.22);
    this.scene.add(hemi);

    const key = new THREE.DirectionalLight(0xffffff, 2.8);
    key.position.set(3.8, 5.6, 3.4);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    key.shadow.camera.near = 0.5;
    key.shadow.camera.far = 13;
    key.shadow.bias = -0.00016;
    key.shadow.normalBias = 0.018;
    key.shadow.radius = 3;
    this.scene.add(key);

    const fill = new THREE.DirectionalLight(0x9fdcff, 0.46);
    fill.position.set(-3.4, 2.7, -2.4);
    this.scene.add(fill);

    const rim = new THREE.DirectionalLight(0xffc27a, 0.48);
    rim.position.set(-2.6, 3.2, 3.8);
    this.scene.add(rim);

    this.setOrbitView();
    this.resize();
    window.addEventListener('resize', () => this.resize());
  }

  add(object: THREE.Object3D): void {
    this.scene.add(object);
  }

  setTuning(tuning: InteractionTuning): void {
    this.tuning = tuning;
    this.cameraDistance = THREE.MathUtils.clamp(this.cameraDistance, tuning.cameraMinDistance, tuning.cameraMaxDistance);
    this.cameraPitch = THREE.MathUtils.clamp(this.cameraPitch, tuning.cameraMinPitch, tuning.cameraMaxPitch);
    if (!this.isOrientationLocked) {
      this.updateCamera();
    }
  }

  start(): void {
    const render = () => {
      this.animationFrame = requestAnimationFrame(render);
      this.renderer.render(this.scene, this.camera);
    };
    render();
  }

  stop(): void {
    cancelAnimationFrame(this.animationFrame);
  }

  setTopView(): void {
    this.lockedOrientation = 'top';
    this.cameraTarget.set(0, 0, 0);
    this.camera.position.set(0, 6.8, 0.001);
    this.camera.lookAt(this.cameraTarget);
  }

  setOrbitView(): void {
    this.lockedOrientation = null;
    this.cameraTarget.set(0, 0.04, 0);
    this.cameraDistance = 4.9;
    this.cameraYaw = 0.44;
    this.cameraPitch = 1.03;
    this.updateCamera();
  }

  get isOrientationLocked(): boolean {
    return this.lockedOrientation !== null;
  }

  orbitBy(deltaYaw: number, deltaPitch: number): void {
    if (this.isOrientationLocked) {
      return;
    }
    this.cameraYaw += deltaYaw;
    this.cameraPitch = THREE.MathUtils.clamp(
      this.cameraPitch + deltaPitch,
      this.tuning?.cameraMinPitch ?? 0.18,
      this.tuning?.cameraMaxPitch ?? 1.42,
    );
    this.updateCamera();
  }

  zoomBy(scale: number): void {
    if (this.isOrientationLocked) {
      return;
    }
    this.cameraDistance = THREE.MathUtils.clamp(
      this.cameraDistance * scale,
      this.tuning?.cameraMinDistance ?? 2.25,
      this.tuning?.cameraMaxDistance ?? 10,
    );
    this.updateCamera();
  }

  panBy(deltaX: number, deltaY: number): void {
    if (this.isOrientationLocked) {
      return;
    }
    const right = new THREE.Vector3().setFromMatrixColumn(this.camera.matrixWorld, 0);
    const forward = new THREE.Vector3();
    this.camera.getWorldDirection(forward);
    forward.y = 0;
    if (forward.lengthSq() > 0) {
      forward.normalize();
    }

    const scale = this.cameraDistance * (this.tuning?.cameraPanScale ?? 0.00115);
    this.cameraTarget.addScaledVector(right, -deltaX * scale);
    this.cameraTarget.addScaledVector(forward, deltaY * scale);
    this.cameraTarget.x = THREE.MathUtils.clamp(this.cameraTarget.x, -(this.tuning?.cameraPanLimitX ?? 1.8), this.tuning?.cameraPanLimitX ?? 1.8);
    this.cameraTarget.z = THREE.MathUtils.clamp(this.cameraTarget.z, -(this.tuning?.cameraPanLimitZ ?? 2.2), this.tuning?.cameraPanLimitZ ?? 2.2);
    this.updateCamera();
  }

  hitTest(clientX: number, clientY: number, object: THREE.Object3D): THREE.Intersection | null {
    this.setPointer(clientX, clientY);
    this.raycaster.setFromCamera(this.pointer, this.camera);
    return this.raycaster.intersectObject(object, true)[0] ?? null;
  }

  pointOnTable(clientX: number, clientY: number): THREE.Vector3 | null {
    this.setPointer(clientX, clientY);
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hit = this.raycaster.intersectObject(this.table, false)[0];
    return hit?.point ?? null;
  }

  private setPointer(clientX: number, clientY: number): void {
    const rect = this.canvas.getBoundingClientRect();
    this.pointer.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    this.pointer.y = -((clientY - rect.top) / rect.height) * 2 + 1;
  }

  private resize(): void {
    const parent = this.canvas.parentElement;
    const width = parent?.clientWidth || window.innerWidth;
    const height = parent?.clientHeight || window.innerHeight;
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height, false);
  }

  private updateCamera(): void {
    const horizontalDistance = Math.cos(this.cameraPitch) * this.cameraDistance;
    this.camera.position.set(
      this.cameraTarget.x + Math.sin(this.cameraYaw) * horizontalDistance,
      this.cameraTarget.y + Math.sin(this.cameraPitch) * this.cameraDistance,
      this.cameraTarget.z + Math.cos(this.cameraYaw) * horizontalDistance,
    );
    this.camera.lookAt(this.cameraTarget);
  }
}

function createCuttingMatTexture(): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 1024;
  canvas.height = 1024;
  const context = canvas.getContext('2d');
  if (!context) {
    throw new Error('Could not create table texture context.');
  }

  context.fillStyle = '#8a6640';
  context.fillRect(0, 0, canvas.width, canvas.height);

  const gradient = context.createLinearGradient(0, 0, canvas.width, canvas.height);
  gradient.addColorStop(0, 'rgba(255, 230, 188, 0.18)');
  gradient.addColorStop(0.55, 'rgba(77, 44, 20, 0.05)');
  gradient.addColorStop(1, 'rgba(44, 25, 13, 0.22)');
  context.fillStyle = gradient;
  context.fillRect(0, 0, canvas.width, canvas.height);

  for (let y = 0; y < canvas.height; y += 11) {
    context.strokeStyle = y % 88 === 0 ? 'rgba(58, 34, 17, 0.18)' : 'rgba(255, 229, 186, 0.075)';
    context.lineWidth = y % 88 === 0 ? 1.6 : 0.8;
    context.beginPath();
    context.moveTo(0, y + Math.sin(y * 0.04) * 2);
    for (let x = 0; x <= canvas.width; x += 96) {
      context.lineTo(x, y + Math.sin((x + y) * 0.018) * 3);
    }
    context.stroke();
  }

  for (let index = 0; index < 1200; index += 1) {
    const x = (index * 73) % canvas.width;
    const y = (index * 131) % canvas.height;
    context.fillStyle = index % 3 === 0 ? 'rgba(43, 24, 12, 0.055)' : 'rgba(255, 238, 204, 0.045)';
    context.fillRect(x, y, 1 + (index % 5), 0.8);
  }

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.RepeatWrapping;
  texture.repeat.set(1.5, 1.5);
  texture.anisotropy = 8;
  return texture;
}
