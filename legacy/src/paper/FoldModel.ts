import * as THREE from 'three';
import { InteractionTuning } from '../config/interaction-tuning';

export type CreaseState = {
  point: THREE.Vector3;
  direction: THREE.Vector3;
  angle: number;
  restAngle: number;
  movingSideSign: number;
  foldSign: number;
  sourcePositions?: Float32Array;
};

export type FoldPreview = {
  positions: Float32Array;
  crease: CreaseState;
  movingCount: number;
};

type FoldInput = {
  basePositions: Float32Array;
  originalGrab: THREE.Vector3;
  target: THREE.Vector3;
  pin: THREE.Vector3;
  width: number;
  height: number;
  pressAngle: number;
  tuning: InteractionTuning;
  mode: 'preview' | 'settled';
};

const up = new THREE.Vector3(0, 1, 0);

export class FoldModel {
  static preview(input: FoldInput): FoldPreview {
    const target = input.target.clone();
    target.x = THREE.MathUtils.clamp(target.x, -input.width * input.tuning.foldTargetClampX, input.width * input.tuning.foldTargetClampX);
    target.z = THREE.MathUtils.clamp(target.z, -input.height * input.tuning.foldTargetClampZ, input.height * input.tuning.foldTargetClampZ);
    target.y = Math.max(0, target.y);

    const crease = this.calculateCrease(input.originalGrab, target, input.pin, input.tuning.pinInfluence);
    const positions = new Float32Array(input.basePositions);
    const sideForGrab = signedDistance(input.originalGrab, crease.point, crease.direction);
    const dragDistance = input.originalGrab.distanceTo(target);
    const dragRamp = THREE.MathUtils.smoothstep(dragDistance, input.tuning.foldDragRampStart, input.tuning.foldDragRampEnd);
    const previewOvershoot = THREE.MathUtils.clamp(
      input.pressAngle * input.tuning.foldPreviewOvershootScale + THREE.MathUtils.degToRad(input.tuning.foldPreviewOvershootDeg),
      0.04,
      Math.PI * 0.98,
    );
    const springRest = THREE.MathUtils.clamp(previewOvershoot * input.tuning.foldSpringBack, 0.04, Math.PI * 0.92);
    const targetAngle = input.mode === 'preview' ? previewOvershoot : springRest;
    const angle = THREE.MathUtils.clamp(targetAngle * dragRamp, 0.04, Math.PI * 0.98);
    const sign = sideForGrab >= 0 ? 1 : -1;
    const foldSign = chooseFoldSign(input.originalGrab, crease.point, crease.direction, sign);
    let movingCount = 0;

    for (let index = 0; index < positions.length; index += 3) {
      const vertex = new THREE.Vector3(positions[index], positions[index + 1], positions[index + 2]);
      const distance = signedDistance(vertex, crease.point, crease.direction);
      const moves = Math.sign(distance || sign) === Math.sign(sideForGrab || sign);

      if (!moves) {
        continue;
      }

      movingCount += 1;
      const foldBand = THREE.MathUtils.clamp(
        (Math.abs(distance) - input.tuning.foldBandOffset) / (input.width * input.tuning.foldBandWidthRatio),
        0,
        1,
      );
      const creaseLift =
        Math.exp(-Math.abs(distance) * input.tuning.creaseLiftFalloff) * Math.sin(foldBand * Math.PI) * input.tuning.creaseLift;
      const layerLift = foldBand * input.tuning.layerLift;
      const rotated = rotateAroundLine(vertex, crease.point, crease.direction, angle * foldSign * foldBand);
      rotated.y += creaseLift + layerLift;
      rotated.y = Math.max(rotated.y, input.tuning.minPaperLift + layerLift);

      positions[index] = rotated.x;
      positions[index + 1] = rotated.y;
      positions[index + 2] = rotated.z;
    }

    crease.angle = angle;
    crease.restAngle = THREE.MathUtils.clamp(angle * input.tuning.foldSpringBack, 0.04, Math.PI * 0.92);
    crease.movingSideSign = sign;
    crease.foldSign = foldSign;
    return { positions, crease, movingCount };
  }

  private static calculateCrease(
    originalGrab: THREE.Vector3,
    target: THREE.Vector3,
    pin: THREE.Vector3,
    pinInfluenceAmount: number,
  ): CreaseState {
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
}

function signedDistance(point: THREE.Vector3, creasePoint: THREE.Vector3, creaseDirection: THREE.Vector3): number {
  const normal = new THREE.Vector3().crossVectors(creaseDirection, up).normalize();
  return point.clone().sub(creasePoint).dot(normal);
}

function rotateAroundLine(
  point: THREE.Vector3,
  linePoint: THREE.Vector3,
  lineDirection: THREE.Vector3,
  angle: number,
): THREE.Vector3 {
  return point
    .clone()
    .sub(linePoint)
    .applyAxisAngle(lineDirection, angle)
    .add(linePoint);
}

function chooseFoldSign(
  grab: THREE.Vector3,
  creasePoint: THREE.Vector3,
  creaseDirection: THREE.Vector3,
  sideSign: number,
): number {
  const testA = rotateAroundLine(grab, creasePoint, creaseDirection, sideSign * Math.PI * 0.5);
  const testB = rotateAroundLine(grab, creasePoint, creaseDirection, -sideSign * Math.PI * 0.5);
  return testA.y >= testB.y ? sideSign : -sideSign;
}
