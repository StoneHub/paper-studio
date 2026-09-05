import * as THREE from 'three';

export type PanelId = number;
export type CreaseId = number;

export type PaperPanel = {
  id: PanelId;
  materialPoints: THREE.Vector2[];
  transform: THREE.Matrix4;
};

export type PaperCrease = {
  id: CreaseId;
  linePoint: THREE.Vector2;
  lineDirection: THREE.Vector2;
  segment: [THREE.Vector2, THREE.Vector2];
  movingPanelIds: Set<PanelId>;
  stationaryCarrierPanelId: PanelId;
  movingSideSign: number;
  foldSign: number;
  currentAngle: number;
  softAngle: number;
  restAngle: number;
  strength: number;
};

export type PaperDocumentSnapshot = {
  nextPanelId: number;
  nextCreaseId: number;
  panels: Array<{ id: PanelId; materialPoints: Array<[number, number]> }>;
  creases: Array<{
    id: CreaseId;
    linePoint: [number, number];
    lineDirection: [number, number];
    segment: [[number, number], [number, number]];
    movingPanelIds: PanelId[];
    stationaryCarrierPanelId: PanelId;
    movingSideSign: number;
    foldSign: number;
    currentAngle: number;
    softAngle: number;
    restAngle: number;
    strength: number;
  }>;
};

export type CreaseInsertion = {
  panelId: PanelId;
  linePoint: THREE.Vector2;
  lineDirection: THREE.Vector2;
  movingSideSign: number;
  foldSign: number;
  currentAngle: number;
  softAngle: number;
  restAngle: number;
};

const EPSILON = 0.00001;

/**
 * Persistent material topology plus rigid, ordered hinge kinematics.
 *
 * This milestone intentionally supports nested folds. Each new crease splits one
 * convex panel. Crossing an older hinge is rejected by construction rather than
 * approximated with a visually plausible but mechanically false fold.
 */
export class RigidPaperDocument {
  readonly panels = new Map<PanelId, PaperPanel>();
  readonly creases: PaperCrease[] = [];

  private nextPanelId = 1;
  private nextCreaseId = 1;

  constructor(width: number, height: number) {
    this.panels.set(0, {
      id: 0,
      materialPoints: rectangle(width, height),
      transform: new THREE.Matrix4(),
    });
  }

  getPanel(panelId: PanelId): PaperPanel | null {
    return this.panels.get(panelId) ?? null;
  }

  getCrease(creaseId: CreaseId): PaperCrease | null {
    return this.creases.find((crease) => crease.id === creaseId) ?? null;
  }

  splitPreview(panelId: PanelId, linePoint: THREE.Vector2, lineDirection: THREE.Vector2): PanelSplit | null {
    const panel = this.panels.get(panelId);
    if (!panel) return null;
    return splitConvexPanel(panel.materialPoints, linePoint, lineDirection);
  }

  insertCrease(input: CreaseInsertion): PaperCrease | null {
    const parent = this.panels.get(input.panelId);
    if (!parent) return null;
    const split = splitConvexPanel(parent.materialPoints, input.linePoint, input.lineDirection);
    if (!split) return null;

    const positiveId = this.nextPanelId++;
    const negativeId = this.nextPanelId++;
    const positive: PaperPanel = {
      id: positiveId,
      materialPoints: split.positive,
      transform: parent.transform.clone(),
    };
    const negative: PaperPanel = {
      id: negativeId,
      materialPoints: split.negative,
      transform: parent.transform.clone(),
    };

    this.panels.delete(parent.id);
    this.panels.set(positiveId, positive);
    this.panels.set(negativeId, negative);

    for (const crease of this.creases) {
      if (crease.movingPanelIds.delete(parent.id)) {
        crease.movingPanelIds.add(positiveId);
        crease.movingPanelIds.add(negativeId);
      }
      if (crease.stationaryCarrierPanelId === parent.id) {
        crease.stationaryCarrierPanelId = positiveId;
      }
    }

    const movingPanel = input.movingSideSign > 0 ? positive : negative;
    const stationaryPanel = input.movingSideSign > 0 ? negative : positive;
    const crease: PaperCrease = {
      id: this.nextCreaseId++,
      linePoint: input.linePoint.clone(),
      lineDirection: input.lineDirection.clone().normalize(),
      segment: [split.segment[0].clone(), split.segment[1].clone()],
      movingPanelIds: new Set([movingPanel.id]),
      stationaryCarrierPanelId: stationaryPanel.id,
      movingSideSign: input.movingSideSign,
      foldSign: input.foldSign,
      currentAngle: input.currentAngle,
      softAngle: input.softAngle,
      restAngle: input.restAngle,
      strength: 0,
    };
    this.creases.push(crease);
    this.recomputeTransforms();
    return crease;
  }

  setCreaseAngle(creaseId: CreaseId, angle: number): void {
    const crease = this.getCrease(creaseId);
    if (!crease) return;
    crease.currentAngle = THREE.MathUtils.clamp(angle, 0, Math.PI * 0.995);
    this.recomputeTransforms();
  }

  recomputeTransforms(): void {
    for (const panel of this.panels.values()) panel.transform.identity();

    for (const crease of this.creases) {
      const carrier = this.panels.get(crease.stationaryCarrierPanelId);
      if (!carrier) continue;
      const axisStart = materialToWorld(crease.segment[0], carrier.transform);
      const axisEnd = materialToWorld(crease.segment[1], carrier.transform);
      const axis = axisEnd.clone().sub(axisStart).normalize();
      if (axis.lengthSq() < EPSILON) continue;
      const rotation = rotationAroundAxis(axisStart, axis, crease.currentAngle * crease.foldSign);
      for (const panelId of crease.movingPanelIds) {
        this.panels.get(panelId)?.transform.premultiply(rotation);
      }
    }
  }

  worldPoint(panelId: PanelId, materialPoint: THREE.Vector2): THREE.Vector3 {
    const panel = this.panels.get(panelId);
    return materialToWorld(materialPoint, panel?.transform ?? new THREE.Matrix4());
  }

  worldCreaseSegment(crease: PaperCrease): [THREE.Vector3, THREE.Vector3] {
    const carrier = this.panels.get(crease.stationaryCarrierPanelId);
    const transform = carrier?.transform ?? new THREE.Matrix4();
    return [materialToWorld(crease.segment[0], transform), materialToWorld(crease.segment[1], transform)];
  }

  materialPointFromWorld(panelId: PanelId, worldPoint: THREE.Vector3): THREE.Vector2 {
    const panel = this.panels.get(panelId);
    const inverse = (panel?.transform ?? new THREE.Matrix4()).clone().invert();
    const local = worldPoint.clone().applyMatrix4(inverse);
    return new THREE.Vector2(local.x, local.z);
  }

  snapshot(): PaperDocumentSnapshot {
    return {
      nextPanelId: this.nextPanelId,
      nextCreaseId: this.nextCreaseId,
      panels: [...this.panels.values()].map((panel) => ({
        id: panel.id,
        materialPoints: panel.materialPoints.map((point) => [point.x, point.y]),
      })),
      creases: this.creases.map((crease) => ({
        id: crease.id,
        linePoint: [crease.linePoint.x, crease.linePoint.y],
        lineDirection: [crease.lineDirection.x, crease.lineDirection.y],
        segment: [
          [crease.segment[0].x, crease.segment[0].y],
          [crease.segment[1].x, crease.segment[1].y],
        ],
        movingPanelIds: [...crease.movingPanelIds],
        stationaryCarrierPanelId: crease.stationaryCarrierPanelId,
        movingSideSign: crease.movingSideSign,
        foldSign: crease.foldSign,
        currentAngle: crease.currentAngle,
        softAngle: crease.softAngle,
        restAngle: crease.restAngle,
        strength: crease.strength,
      })),
    };
  }

  restore(snapshot: PaperDocumentSnapshot): void {
    this.nextPanelId = snapshot.nextPanelId;
    this.nextCreaseId = snapshot.nextCreaseId;
    this.panels.clear();
    for (const panel of snapshot.panels) {
      this.panels.set(panel.id, {
        id: panel.id,
        materialPoints: panel.materialPoints.map(([x, y]) => new THREE.Vector2(x, y)),
        transform: new THREE.Matrix4(),
      });
    }
    this.creases.length = 0;
    for (const crease of snapshot.creases) {
      this.creases.push({
        id: crease.id,
        linePoint: new THREE.Vector2(...crease.linePoint),
        lineDirection: new THREE.Vector2(...crease.lineDirection),
        segment: [new THREE.Vector2(...crease.segment[0]), new THREE.Vector2(...crease.segment[1])],
        movingPanelIds: new Set(crease.movingPanelIds),
        stationaryCarrierPanelId: crease.stationaryCarrierPanelId,
        movingSideSign: crease.movingSideSign,
        foldSign: crease.foldSign,
        currentAngle: crease.currentAngle,
        softAngle: crease.softAngle,
        restAngle: crease.restAngle,
        strength: crease.strength,
      });
    }
    this.recomputeTransforms();
  }
}

export type PanelSplit = {
  positive: THREE.Vector2[];
  negative: THREE.Vector2[];
  segment: [THREE.Vector2, THREE.Vector2];
};

function splitConvexPanel(polygon: THREE.Vector2[], linePoint: THREE.Vector2, lineDirection: THREE.Vector2): PanelSplit | null {
  const positive = clipPolygon(polygon, linePoint, lineDirection, 1);
  const negative = clipPolygon(polygon, linePoint, lineDirection, -1);
  if (positive.length < 3 || negative.length < 3 || polygonArea(positive) < 0.012 || polygonArea(negative) < 0.012) return null;

  const intersections: THREE.Vector2[] = [];
  for (let index = 0; index < polygon.length; index += 1) {
    const current = polygon[index];
    const next = polygon[(index + 1) % polygon.length];
    const currentDistance = signedLineDistance(current, linePoint, lineDirection);
    const nextDistance = signedLineDistance(next, linePoint, lineDirection);
    if (Math.abs(currentDistance) < EPSILON) intersections.push(current.clone());
    if (currentDistance * nextDistance < -EPSILON * EPSILON) {
      intersections.push(current.clone().lerp(next, currentDistance / (currentDistance - nextDistance)));
    }
  }
  const unique = dedupePoints(intersections);
  if (unique.length < 2) return null;
  unique.sort((a, b) => a.dot(lineDirection) - b.dot(lineDirection));
  return { positive, negative, segment: [unique[0], unique[unique.length - 1]] };
}

export function signedLineDistance(point: THREE.Vector2, linePoint: THREE.Vector2, lineDirection: THREE.Vector2): number {
  return point.clone().sub(linePoint).dot(new THREE.Vector2(-lineDirection.y, lineDirection.x));
}

export function distanceToSegment(point: THREE.Vector2, a: THREE.Vector2, b: THREE.Vector2): number {
  const ab = b.clone().sub(a);
  const amount = THREE.MathUtils.clamp(point.clone().sub(a).dot(ab) / Math.max(ab.lengthSq(), EPSILON), 0, 1);
  return point.distanceTo(a.clone().addScaledVector(ab, amount));
}

export function materialToWorld(point: THREE.Vector2, transform: THREE.Matrix4): THREE.Vector3 {
  return new THREE.Vector3(point.x, 0, point.y).applyMatrix4(transform);
}

function rectangle(width: number, height: number): THREE.Vector2[] {
  const halfWidth = width / 2;
  const halfHeight = height / 2;
  return [
    new THREE.Vector2(-halfWidth, -halfHeight),
    new THREE.Vector2(-halfWidth, halfHeight),
    new THREE.Vector2(halfWidth, halfHeight),
    new THREE.Vector2(halfWidth, -halfHeight),
  ];
}

function clipPolygon(polygon: THREE.Vector2[], linePoint: THREE.Vector2, lineDirection: THREE.Vector2, keepSign: number): THREE.Vector2[] {
  const output: THREE.Vector2[] = [];
  for (let index = 0; index < polygon.length; index += 1) {
    const current = polygon[index];
    const next = polygon[(index + 1) % polygon.length];
    const currentDistance = signedLineDistance(current, linePoint, lineDirection) * keepSign;
    const nextDistance = signedLineDistance(next, linePoint, lineDirection) * keepSign;
    const currentInside = currentDistance >= -EPSILON;
    const nextInside = nextDistance >= -EPSILON;
    if (currentInside) output.push(current.clone());
    if (currentInside !== nextInside) {
      output.push(current.clone().lerp(next, currentDistance / (currentDistance - nextDistance)));
    }
  }
  return dedupePoints(output);
}

function dedupePoints(points: THREE.Vector2[]): THREE.Vector2[] {
  const result: THREE.Vector2[] = [];
  for (const point of points) {
    if (!result.some((other) => other.distanceToSquared(point) < EPSILON * EPSILON)) result.push(point);
  }
  if (result.length > 2 && result[0].distanceToSquared(result[result.length - 1]) < EPSILON * EPSILON) result.pop();
  return result;
}

function polygonArea(points: THREE.Vector2[]): number {
  let twiceArea = 0;
  for (let index = 0; index < points.length; index += 1) {
    const next = points[(index + 1) % points.length];
    twiceArea += points[index].x * next.y - next.x * points[index].y;
  }
  return Math.abs(twiceArea) * 0.5;
}

function rotationAroundAxis(origin: THREE.Vector3, axis: THREE.Vector3, angle: number): THREE.Matrix4 {
  const toOrigin = new THREE.Matrix4().makeTranslation(-origin.x, -origin.y, -origin.z);
  const rotation = new THREE.Matrix4().makeRotationAxis(axis, angle);
  const back = new THREE.Matrix4().makeTranslation(origin.x, origin.y, origin.z);
  return back.multiply(rotation).multiply(toOrigin);
}
