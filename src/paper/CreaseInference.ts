import * as THREE from 'three';

export type Line2 = {
  point: THREE.Vector2;
  direction: THREE.Vector2;
};

export type CreaseCandidate = {
  line: Line2;
  strategy: 'point-to-point' | 'pin-grab' | 'feature-snap';
  score: number;
};

const centerLineX: Line2 = {
  point: new THREE.Vector2(0.5, 0.5),
  direction: new THREE.Vector2(0, 1),
};

const centerLineY: Line2 = {
  point: new THREE.Vector2(0.5, 0.5),
  direction: new THREE.Vector2(1, 0),
};

const diagonalA: Line2 = {
  point: new THREE.Vector2(0.5, 0.5),
  direction: new THREE.Vector2(1, 1).normalize(),
};

const diagonalB: Line2 = {
  point: new THREE.Vector2(0.5, 0.5),
  direction: new THREE.Vector2(1, -1).normalize(),
};

export function inferCreaseCandidates(pinUV: THREE.Vector2, grabUV: THREE.Vector2, targetUV: THREE.Vector2): CreaseCandidate[] {
  const drag = targetUV.clone().sub(grabUV);
  const pointToPoint = creaseFromPointToPointFold(grabUV, targetUV);
  const pinGrab = creaseFromPinGrab(pinUV, grabUV, drag);
  const candidates: CreaseCandidate[] = [
    {
      line: pointToPoint,
      strategy: 'point-to-point',
      score: scoreCrease(pointToPoint, grabUV, drag, 0),
    },
    {
      line: pinGrab,
      strategy: 'pin-grab',
      score: scoreCrease(pinGrab, grabUV, drag, 0.12),
    },
  ];

  for (const feature of [centerLineX, centerLineY, diagonalA, diagonalB]) {
    candidates.push({
      line: feature,
      strategy: 'feature-snap',
      score: scoreCrease(feature, grabUV, drag, 0.18),
    });
  }

  return candidates.sort((a, b) => a.score - b.score);
}

export function creaseFromPointToPointFold(movingPoint: THREE.Vector2, targetPoint: THREE.Vector2): Line2 {
  const midpoint = movingPoint.clone().add(targetPoint).multiplyScalar(0.5);
  const direction = perpendicular(targetPoint.clone().sub(movingPoint));
  return stabilizeLine({ point: midpoint, direction });
}

export function creaseFromPinGrab(pinUV: THREE.Vector2, grabUV: THREE.Vector2, dragDirectionUV: THREE.Vector2): Line2 {
  const direction = perpendicular(dragDirectionUV.lengthSq() > 0.000001 ? dragDirectionUV : grabUV.clone().sub(pinUV));
  const through = pinUV.clone().lerp(grabUV, 0.35);
  return stabilizeLine({ point: through, direction });
}

export function stabilizeLine(line: Line2): Line2 {
  const direction = line.direction.clone();
  if (direction.lengthSq() < 0.000001) {
    direction.set(1, 0);
  }
  direction.normalize();
  if (direction.x < -0.000001 || (Math.abs(direction.x) < 0.000001 && direction.y < 0)) {
    direction.multiplyScalar(-1);
  }
  return {
    point: new THREE.Vector2(THREE.MathUtils.clamp(line.point.x, 0, 1), THREE.MathUtils.clamp(line.point.y, 0, 1)),
    direction,
  };
}

function perpendicular(vector: THREE.Vector2): THREE.Vector2 {
  return new THREE.Vector2(-vector.y, vector.x);
}

function scoreCrease(line: Line2, touchedFeature: THREE.Vector2, drag: THREE.Vector2, penalty: number): number {
  const distanceToTouch = Math.abs(signedLineDistance(touchedFeature, line));
  const dragNormal = perpendicular(drag.lengthSq() > 0.000001 ? drag.clone().normalize() : new THREE.Vector2(1, 0));
  const angleDifference = 1 - Math.abs(line.direction.dot(dragNormal));
  const centerBias = Math.abs(signedLineDistance(new THREE.Vector2(0.5, 0.5), line));
  return 2 * distanceToTouch + 1.5 * angleDifference + 1.2 * centerBias + penalty;
}

function signedLineDistance(point: THREE.Vector2, line: Line2): number {
  const normal = perpendicular(line.direction).normalize();
  return point.clone().sub(line.point).dot(normal);
}
