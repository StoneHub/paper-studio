import * as THREE from 'three';
import { InteractionTuning } from '../config/interaction-tuning';
import { CreaseState, FoldPreview } from './FoldModel';

type FoldSolveMode = 'preview' | 'settled';

type FoldSolveInput = {
  sourcePositions: Float32Array;
  originalGrab: THREE.Vector3;
  target: THREE.Vector3;
  pin: THREE.Vector3;
  width: number;
  height: number;
  pressAngle: number;
  tuning: InteractionTuning;
  mode: FoldSolveMode;
};

type PressSolveInput = {
  sourcePositions: Float32Array;
  crease: CreaseState;
  width: number;
  tuning: InteractionTuning;
};

type SolverVertex = {
  moves: boolean;
  target: THREE.Vector3;
  invMass: number;
};

const up = new THREE.Vector3(0, 1, 0);

export class PaperSolver {
  private readonly edges: Array<[number, number]> = [];

  constructor(private readonly columns: number, private readonly rows: number) {
    this.buildConstraints();
  }

  solveFold(input: FoldSolveInput): FoldPreview {
    const target = input.target.clone();
    target.x = THREE.MathUtils.clamp(target.x, -input.width * input.tuning.foldTargetClampX, input.width * input.tuning.foldTargetClampX);
    target.z = THREE.MathUtils.clamp(target.z, -input.height * input.tuning.foldTargetClampZ, input.height * input.tuning.foldTargetClampZ);
    target.y = Math.max(0, target.y);

    const crease = calculateCrease(input.originalGrab, target, input.pin, input.tuning.pinInfluence);
    const sideForGrab = signedDistance(input.originalGrab, crease.point, crease.direction);
    const sign = sideForGrab >= 0 ? 1 : -1;
    const foldSign = chooseFoldSign(input.originalGrab, crease.point, crease.direction, sign);
    const dragDistance = input.originalGrab.distanceTo(target);
    const dragRamp = THREE.MathUtils.smoothstep(dragDistance, input.tuning.foldDragRampStart, input.tuning.foldDragRampEnd);
    const previewAngle = THREE.MathUtils.clamp(
      input.pressAngle * input.tuning.foldPreviewOvershootScale + THREE.MathUtils.degToRad(input.tuning.foldPreviewOvershootDeg),
      0.04,
      Math.PI * 0.98,
    );
    const settledAngle = THREE.MathUtils.clamp(input.pressAngle * input.tuning.foldSpringBack, 0.04, Math.PI * 0.94);
    const targetAngle = input.mode === 'preview' ? previewAngle : settledAngle;
    const angle = THREE.MathUtils.clamp(targetAngle * dragRamp, 0.04, Math.PI * 0.98);

    const vertices = this.makeFoldTargets(input.sourcePositions, crease, sign, foldSign, angle, input.width, input.tuning, 'soft');
    const positions = this.solvePositions(input.sourcePositions, vertices, input.tuning);
    const movingCount = vertices.reduce((count, vertex) => count + (vertex.moves ? 1 : 0), 0);

    crease.angle = angle;
    crease.restAngle = THREE.MathUtils.clamp(angle * input.tuning.foldSpringBack, 0.04, Math.PI * 0.94);
    crease.movingSideSign = sign;
    crease.foldSign = foldSign;
    return { positions, crease, movingCount };
  }

  solvePress(input: PressSolveInput): FoldPreview {
    const hardAngle = THREE.MathUtils.degToRad(input.tuning.pressHardAngleDeg);
    const crease: CreaseState = {
      point: input.crease.point.clone(),
      direction: input.crease.direction.clone(),
      angle: hardAngle,
      restAngle: hardAngle,
      movingSideSign: input.crease.movingSideSign,
      foldSign: input.crease.foldSign,
      sourcePositions: input.crease.sourcePositions ? new Float32Array(input.crease.sourcePositions) : undefined,
    };
    const vertices = this.makeFoldTargets(
      input.sourcePositions,
      crease,
      crease.movingSideSign,
      crease.foldSign,
      hardAngle,
      input.width,
      input.tuning,
      'pressed',
    );
    const positions = this.solvePositions(input.sourcePositions, vertices, input.tuning);
    const movingCount = vertices.reduce((count, vertex) => count + (vertex.moves ? 1 : 0), 0);
    return { positions, crease, movingCount };
  }

  private buildConstraints(): void {
    const stride = this.columns + 1;
    const addEdge = (a: number, b: number): void => {
      this.edges.push([a, b]);
    };

    for (let row = 0; row <= this.rows; row += 1) {
      for (let col = 0; col <= this.columns; col += 1) {
        const id = row * stride + col;
        if (col < this.columns) {
          addEdge(id, id + 1);
        }
        if (row < this.rows) {
          addEdge(id, id + stride);
        }
        if (col < this.columns && row < this.rows) {
          addEdge(id + 1, id + stride);
          addEdge(id, id + stride + 1);
        }
      }
    }
  }

  private makeFoldTargets(
    sourcePositions: Float32Array,
    crease: CreaseState,
    movingSideSign: number,
    foldSign: number,
    angle: number,
    width: number,
    tuning: InteractionTuning,
    mode: 'soft' | 'pressed',
  ): SolverVertex[] {
    const vertices: SolverVertex[] = [];
    const bandOffset = mode === 'pressed' ? tuning.pressFoldBandOffset : tuning.foldBandOffset;
    const bandRatio = mode === 'pressed' ? tuning.pressFoldBandWidthRatio : tuning.foldBandWidthRatio;
    const baseLift = mode === 'pressed' ? tuning.pressLayerLiftBase : tuning.minPaperLift;
    const extraLift = mode === 'pressed' ? tuning.pressLayerLiftExtra : tuning.layerLift;

    for (let index = 0; index < sourcePositions.length; index += 3) {
      const source = new THREE.Vector3(sourcePositions[index], sourcePositions[index + 1], sourcePositions[index + 2]);
      const distance = signedDistance(source, crease.point, crease.direction);
      const moves = Math.sign(distance || movingSideSign) === Math.sign(movingSideSign);
      const foldBand = THREE.MathUtils.clamp((Math.abs(distance) - bandOffset) / (width * bandRatio), 0, 1);
      const target = moves ? rotateAroundLine(source, crease.point, crease.direction, angle * foldSign * foldBand) : source.clone();
      const layerLift = baseLift + foldBand * extraLift;

      if (moves) {
        const creaseLift =
          mode === 'soft' ? Math.exp(-Math.abs(distance) * tuning.creaseLiftFalloff) * Math.sin(foldBand * Math.PI) * tuning.creaseLift : 0;
        target.y += creaseLift + layerLift;
        target.y = Math.max(target.y, layerLift);
      }

      vertices.push({
        moves,
        target,
        invMass: moves ? 1 : 0,
      });
    }

    return vertices;
  }

  private solvePositions(sourcePositions: Float32Array, vertices: SolverVertex[], tuning: InteractionTuning): Float32Array {
    const positions = vectorize(sourcePositions);
    const restLengths = this.edges.map(([a, b]) => positions[a].distanceTo(positions[b]));
    const iterations = Math.max(1, Math.round(tuning.solverIterations));
    const distanceStiffness = THREE.MathUtils.clamp(tuning.solverDistanceStiffness, 0, 1);
    const creaseStiffness = THREE.MathUtils.clamp(tuning.solverCreaseStiffness, 0, 1);

    for (let iteration = 0; iteration < iterations; iteration += 1) {
      for (let index = 0; index < positions.length; index += 1) {
        const vertex = vertices[index];
        if (vertex.invMass === 0) {
          positions[index].copy(vertex.target);
        } else {
          positions[index].lerp(vertex.target, creaseStiffness);
        }
      }

      for (let edgeIndex = 0; edgeIndex < this.edges.length; edgeIndex += 1) {
        const [a, b] = this.edges[edgeIndex];
        const invA = vertices[a].invMass;
        const invB = vertices[b].invMass;
        const invSum = invA + invB;
        if (invSum === 0) {
          continue;
        }

        const delta = positions[b].clone().sub(positions[a]);
        const length = delta.length();
        if (length < 0.000001) {
          continue;
        }
        const correction = delta.multiplyScalar(((length - restLengths[edgeIndex]) / length) * distanceStiffness);
        positions[a].addScaledVector(correction, invA / invSum);
        positions[b].addScaledVector(correction, -invB / invSum);
      }

      for (let index = 0; index < positions.length; index += 1) {
        const vertex = vertices[index];
        if (vertex.invMass === 0) {
          positions[index].copy(vertex.target);
        } else if (vertex.moves) {
          positions[index].y = Math.max(positions[index].y, vertex.target.y - tuning.solverContactTolerance);
        }
      }
    }

    return flatten(positions);
  }
}

function calculateCrease(originalGrab: THREE.Vector3, target: THREE.Vector3, pin: THREE.Vector3, pinInfluenceAmount: number): CreaseState {
  const midpoint = originalGrab.clone().add(target).multiplyScalar(0.5);
  midpoint.y = 0;

  const travel = target.clone().sub(originalGrab);
  travel.y = 0;

  const perpendicular = new THREE.Vector3(-travel.z, 0, travel.x);
  if (perpendicular.lengthSq() < 0.0001) {
    perpendicular.set(pin.z - originalGrab.z, 0, originalGrab.x - pin.x);
  }
  perpendicular.normalize();

  const pinInfluence = pin.clone().sub(midpoint);
  pinInfluence.y = 0;
  if (pinInfluence.lengthSq() > 0.0001) {
    perpendicular.lerp(pinInfluence.normalize(), pinInfluenceAmount).normalize();
  }

  return {
    point: midpoint.lerp(pin, 0.18),
    direction: perpendicular,
    angle: 0,
    restAngle: 0,
    movingSideSign: 1,
    foldSign: 1,
  };
}

function signedDistance(point: THREE.Vector3, creasePoint: THREE.Vector3, creaseDirection: THREE.Vector3): number {
  const normal = new THREE.Vector3().crossVectors(creaseDirection, up).normalize();
  return point.clone().sub(creasePoint).dot(normal);
}

function rotateAroundLine(point: THREE.Vector3, linePoint: THREE.Vector3, lineDirection: THREE.Vector3, angle: number): THREE.Vector3 {
  return point
    .clone()
    .sub(linePoint)
    .applyAxisAngle(lineDirection, angle)
    .add(linePoint);
}

function chooseFoldSign(grab: THREE.Vector3, creasePoint: THREE.Vector3, creaseDirection: THREE.Vector3, sideSign: number): number {
  const testA = rotateAroundLine(grab, creasePoint, creaseDirection, sideSign * Math.PI * 0.5);
  const testB = rotateAroundLine(grab, creasePoint, creaseDirection, -sideSign * Math.PI * 0.5);
  return testA.y >= testB.y ? sideSign : -sideSign;
}

function vectorize(positions: Float32Array): THREE.Vector3[] {
  const vertices: THREE.Vector3[] = [];
  for (let index = 0; index < positions.length; index += 3) {
    vertices.push(new THREE.Vector3(positions[index], positions[index + 1], positions[index + 2]));
  }
  return vertices;
}

function flatten(vertices: THREE.Vector3[]): Float32Array {
  const positions = new Float32Array(vertices.length * 3);
  for (let index = 0; index < vertices.length; index += 1) {
    const vertex = vertices[index];
    const offset = index * 3;
    positions[offset] = vertex.x;
    positions[offset + 1] = vertex.y;
    positions[offset + 2] = vertex.z;
  }
  return positions;
}
