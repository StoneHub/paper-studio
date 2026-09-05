import * as THREE from 'three';
import { InteractionTuning } from '../config/interaction-tuning';
import { CreaseState } from './FoldModel';
import { MaterialSheet, createRectangularSheetTopology } from './MaterialTopology';
import { PaperSurface } from './PaperSurface';
import { PaperSolver } from './PaperSolver';

export class PaperMesh implements PaperSurface {
  readonly group = new THREE.Group();
  readonly hitMesh: THREE.Mesh;

  private readonly width = 2.1;
  private readonly height = 3;
  private readonly columns = 34;
  private readonly rows = 48;
  private tuning: InteractionTuning;
  private readonly materialSheet: MaterialSheet;
  private readonly topGeometry: THREE.BufferGeometry;
  private readonly bottomGeometry: THREE.BufferGeometry;
  private readonly rimGeometry = new THREE.BufferGeometry();
  private readonly basePositions: Float32Array;
  private readonly creaseGeometry = new THREE.BufferGeometry();
  private readonly creaseLine: THREE.Line;
  private readonly creases: CreaseState[] = [];
  private readonly boundaryEdges: Array<[number, number]>;
  private readonly solver = new PaperSolver(this.columns, this.rows);
  private activeFoldSourcePositions: Float32Array | null = null;

  constructor(tuning: InteractionTuning) {
    this.tuning = tuning;
    this.materialSheet = createRectangularSheetTopology(this.columns, this.rows, this.width, this.height);
    this.topGeometry = this.createGeometry();
    this.bottomGeometry = this.topGeometry.clone();
    this.basePositions = new Float32Array(this.createFlatPositions());
    this.boundaryEdges = this.materialSheet.edges
      .filter((edge) => edge.kind === 'boundary')
      .map((edge) => [edge.a, edge.b]);

    const front = new THREE.MeshStandardMaterial({
      color: 0xfffcf0,
      map: createPaperTexture('front'),
      roughness: 0.66,
      metalness: 0,
      side: THREE.DoubleSide,
    });
    const back = new THREE.MeshStandardMaterial({
      color: 0x79c8da,
      map: createPaperTexture('back'),
      roughness: 0.76,
      metalness: 0,
      side: THREE.DoubleSide,
    });
    const rim = new THREE.MeshStandardMaterial({
      color: 0xd6e5e1,
      roughness: 0.74,
      metalness: 0,
      side: THREE.DoubleSide,
    });

    const frontMesh = new THREE.Mesh(this.topGeometry, front);
    const backMesh = new THREE.Mesh(this.bottomGeometry, back);
    const rimMesh = new THREE.Mesh(this.rimGeometry, rim);
    frontMesh.castShadow = true;
    backMesh.castShadow = true;
    rimMesh.castShadow = true;
    frontMesh.receiveShadow = true;
    backMesh.receiveShadow = true;
    rimMesh.receiveShadow = true;

    this.hitMesh = frontMesh;
    this.group.add(frontMesh, backMesh, rimMesh);

    this.creaseLine = new THREE.Line(
      this.creaseGeometry,
      new THREE.LineBasicMaterial({ color: 0x10d7ff, linewidth: 2 }),
    );
    this.creaseLine.visible = false;
    this.group.add(this.creaseLine);
    this.writePositions(this.basePositions);
  }

  setTuning(tuning: InteractionTuning): void {
    this.tuning = tuning;
    this.writePositions(this.basePositions);
  }

  canStartFold(): boolean {
    return true;
  }

  previewFold(originalGrab: THREE.Vector3, target: THREE.Vector3, pressAngle: number): CreaseState {
    this.activeFoldSourcePositions ??= new Float32Array(this.basePositions);
    const pin = this.defaultPinFor(originalGrab);
    const preview = this.solver.solveFold({
      sourcePositions: this.basePositions,
      originalGrab,
      target,
      pin,
      width: this.width,
      height: this.height,
      pressAngle,
      tuning: this.tuning,
      mode: 'preview',
    });

    this.writePositions(preview.positions);
    this.showCrease(preview.crease);
    return preview.crease;
  }

  commitFold(crease: CreaseState | null, originalGrab?: THREE.Vector3, target?: THREE.Vector3): void {
    if (crease && originalGrab && target) {
      const pin = this.defaultPinFor(originalGrab);
      const settled = this.solver.solveFold({
        sourcePositions: this.activeFoldSourcePositions ?? this.basePositions,
        originalGrab,
        target,
        pin,
        width: this.width,
        height: this.height,
        pressAngle: crease.angle,
        tuning: this.tuning,
        mode: 'settled',
      });
      this.writePositions(settled.positions);
      this.basePositions.set(settled.positions);
      crease = settled.crease;
    } else {
      const position = this.midPositions();
      this.basePositions.set(position);
    }
    if (crease) {
      this.creases.push({
        point: crease.point.clone(),
        direction: crease.direction.clone(),
        angle: crease.angle,
        restAngle: crease.restAngle,
        movingSideSign: crease.movingSideSign,
        foldSign: crease.foldSign,
        sourcePositions: this.activeFoldSourcePositions ? new Float32Array(this.activeFoldSourcePositions) : undefined,
      });
    }
    this.activeFoldSourcePositions = null;
    this.creaseLine.visible = false;
  }

  pressLastCrease(): number | null {
    const crease = this.creases[this.creases.length - 1];
    if (!crease) {
      return null;
    }

    const hardAngle = THREE.MathUtils.degToRad(this.tuning.pressHardAngleDeg);
    const source = crease.sourcePositions ?? this.basePositions;
    if (Math.abs(hardAngle - crease.angle) < THREE.MathUtils.degToRad(1)) {
      return THREE.MathUtils.radToDeg(crease.angle);
    }

    const pressed = this.solver.solvePress({
      sourcePositions: source,
      crease,
      width: this.width,
      tuning: this.tuning,
    });
    crease.angle = pressed.crease.angle;
    crease.restAngle = pressed.crease.restAngle;
    this.basePositions.set(pressed.positions);
    this.writePositions(pressed.positions);
    this.showCrease(crease);
    window.setTimeout(() => {
      this.creaseLine.visible = false;
    }, 450);
    return THREE.MathUtils.radToDeg(hardAngle);
  }

  cancelPreview(): void {
    this.writePositions(this.basePositions);
    this.activeFoldSourcePositions = null;
    this.creaseLine.visible = false;
  }

  reset(): void {
    this.creases.length = 0;
    this.activeFoldSourcePositions = null;
    const fresh = this.createFlatPositions();
    this.basePositions.set(fresh);
    this.writePositions(fresh);
    this.creaseLine.visible = false;
  }

  undo(): void {
    this.reset();
  }

  defaultPinFor(grab: THREE.Vector3): THREE.Vector3 {
    return new THREE.Vector3(
      THREE.MathUtils.clamp(-grab.x * 0.45, -this.width * 0.42, this.width * 0.42),
      0,
      THREE.MathUtils.clamp(-grab.z * 0.45, -this.height * 0.42, this.height * 0.42),
    );
  }

  isGoodGrabPoint(point: THREE.Vector3): boolean {
    const edgeDistance = Math.min(
      Math.abs(point.x + this.width / 2),
      Math.abs(point.x - this.width / 2),
      Math.abs(point.z + this.height / 2),
      Math.abs(point.z - this.height / 2),
    );
    return edgeDistance < 0.3;
  }

  private createGeometry(): THREE.BufferGeometry {
    const geometry = new THREE.BufferGeometry();
    const positions = this.createFlatPositions();
    const uvs: number[] = [];
    const indices: number[] = [];

    for (let row = 0; row <= this.rows; row += 1) {
      for (let col = 0; col <= this.columns; col += 1) {
        uvs.push(col / this.columns, row / this.rows);
      }
    }

    for (let row = 0; row < this.rows; row += 1) {
      for (let col = 0; col < this.columns; col += 1) {
        const a = row * (this.columns + 1) + col;
        const b = a + 1;
        const c = a + this.columns + 1;
        const d = c + 1;
        indices.push(a, c, b, b, c, d);
      }
    }

    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
    geometry.setIndex(indices);
    geometry.computeVertexNormals();
    return geometry;
  }

  private createFlatPositions(): Float32Array {
    const positions: number[] = [];
    for (let row = 0; row <= this.rows; row += 1) {
      const z = (row / this.rows - 0.5) * this.height;
      for (let col = 0; col <= this.columns; col += 1) {
        const x = (col / this.columns - 0.5) * this.width;
        positions.push(x, 0, z);
      }
    }
    return new Float32Array(positions);
  }

  private writePositions(next: Float32Array): void {
    const normals = calculateVertexNormals(next, this.topGeometry.getIndex()?.array ?? []);
    const top = new Float32Array(next.length);
    const bottom = new Float32Array(next.length);

    for (let index = 0; index < next.length; index += 3) {
      const normal = new THREE.Vector3(normals[index], normals[index + 1], normals[index + 2]);
      top[index] = next[index] + normal.x * this.tuning.paperThickness * 0.5;
      top[index + 1] = next[index + 1] + normal.y * this.tuning.paperThickness * 0.5;
      top[index + 2] = next[index + 2] + normal.z * this.tuning.paperThickness * 0.5;
      bottom[index] = next[index] - normal.x * this.tuning.paperThickness * 0.5;
      bottom[index + 1] = next[index + 1] - normal.y * this.tuning.paperThickness * 0.5;
      bottom[index + 2] = next[index + 2] - normal.z * this.tuning.paperThickness * 0.5;
    }

    this.writeGeometryPositions(this.topGeometry, top);
    this.writeGeometryPositions(this.bottomGeometry, bottom);
    this.updateRimGeometry(top, bottom);
  }

  private showCrease(crease: CreaseState): void {
    const halfLength = 2.1;
    const start = crease.point.clone().addScaledVector(crease.direction, -halfLength);
    const end = crease.point.clone().addScaledVector(crease.direction, halfLength);
    start.y += 0.018;
    end.y += 0.018;

    this.creaseGeometry.setFromPoints([start, end]);
    this.creaseLine.visible = true;
  }

  private midPositions(): Float32Array {
    const top = this.topGeometry.getAttribute('position').array as Float32Array;
    const bottom = this.bottomGeometry.getAttribute('position').array as Float32Array;
    const mid = new Float32Array(top.length);
    for (let index = 0; index < top.length; index += 1) {
      mid[index] = (top[index] + bottom[index]) * 0.5;
    }
    return mid;
  }

  private writeGeometryPositions(geometry: THREE.BufferGeometry, positions: Float32Array): void {
    const attribute = geometry.getAttribute('position') as THREE.BufferAttribute;
    attribute.array.set(positions);
    attribute.needsUpdate = true;
    geometry.computeVertexNormals();
    geometry.computeBoundingSphere();
  }

  private updateRimGeometry(top: Float32Array, bottom: Float32Array): void {
    const positions: number[] = [];
    const indices: number[] = [];

    for (const [a, b] of this.boundaryEdges) {
      const base = positions.length / 3;
      pushVertex(positions, top, a);
      pushVertex(positions, top, b);
      pushVertex(positions, bottom, a);
      pushVertex(positions, bottom, b);
      indices.push(base, base + 2, base + 1, base + 1, base + 2, base + 3);
    }

    this.rimGeometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    this.rimGeometry.setIndex(indices);
    this.rimGeometry.computeVertexNormals();
    this.rimGeometry.computeBoundingSphere();
  }
}

function createPaperTexture(side: 'front' | 'back'): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 512;
  const context = canvas.getContext('2d');
  if (!context) {
    throw new Error('Could not create paper texture context.');
  }

  context.fillStyle = side === 'front' ? '#fffdf2' : '#83d1e3';
  context.fillRect(0, 0, canvas.width, canvas.height);

  for (let i = 0; i < 900; i += 1) {
    const x = Math.random() * canvas.width;
    const y = Math.random() * canvas.height;
    const alpha = side === 'front' ? 0.055 : 0.045;
    context.fillStyle = `rgba(34, 55, 53, ${alpha})`;
    context.fillRect(x, y, Math.random() * 1.8 + 0.4, Math.random() * 1.4 + 0.3);
  }

  context.strokeStyle = side === 'front' ? 'rgba(20, 38, 35, 0.035)' : 'rgba(255, 255, 255, 0.10)';
  context.lineWidth = 1;
  for (let y = 8; y < canvas.height; y += 14) {
    context.beginPath();
    context.moveTo(0, y + Math.sin(y) * 1.5);
    context.lineTo(canvas.width, y + Math.cos(y) * 1.5);
    context.stroke();
  }

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.RepeatWrapping;
  texture.repeat.set(1.2, 1.7);
  texture.anisotropy = 8;
  return texture;
}

function pushVertex(target: number[], positions: Float32Array, vertexIndex: number): void {
  const index = vertexIndex * 3;
  target.push(positions[index], positions[index + 1], positions[index + 2]);
}

function calculateVertexNormals(positions: Float32Array, indexArray: ArrayLike<number>): Float32Array {
  const normals = new Float32Array(positions.length);

  for (let index = 0; index < indexArray.length; index += 3) {
    const ia = indexArray[index] * 3;
    const ib = indexArray[index + 1] * 3;
    const ic = indexArray[index + 2] * 3;
    const a = new THREE.Vector3(positions[ia], positions[ia + 1], positions[ia + 2]);
    const b = new THREE.Vector3(positions[ib], positions[ib + 1], positions[ib + 2]);
    const c = new THREE.Vector3(positions[ic], positions[ic + 1], positions[ic + 2]);
    const normal = new THREE.Vector3().crossVectors(b.clone().sub(a), c.clone().sub(a));
    if (normal.lengthSq() > 0) {
      normal.normalize();
    }

    for (const vertexIndex of [ia, ib, ic]) {
      normals[vertexIndex] += normal.x;
      normals[vertexIndex + 1] += normal.y;
      normals[vertexIndex + 2] += normal.z;
    }
  }

  for (let index = 0; index < normals.length; index += 3) {
    const normal = new THREE.Vector3(normals[index], normals[index + 1], normals[index + 2]);
    if (normal.lengthSq() < 0.000001) {
      normal.set(0, 1, 0);
    } else {
      normal.normalize();
    }
    normals[index] = normal.x;
    normals[index + 1] = normal.y;
    normals[index + 2] = normal.z;
  }

  return normals;
}
