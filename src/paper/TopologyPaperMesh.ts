import * as THREE from 'three';
import { InteractionTuning } from '../config/interaction-tuning';
import { CreaseState } from './FoldModel';
import { PaperSurface } from './PaperSurface';
import {
  CreaseId,
  PanelId,
  PaperCrease,
  PaperDocumentSnapshot,
  PaperPanel,
  RigidPaperDocument,
  distanceToSegment,
  materialToWorld,
  signedLineDistance,
} from './RigidPaperDocument';

type FoldPreview = {
  panelId: PanelId;
  linePoint: THREE.Vector2;
  lineDirection: THREE.Vector2;
  movingSideSign: number;
  foldSign: number;
  angle: number;
  softAngle: number;
  pressedAngle: number;
  snapped: boolean;
};

type RenderPanel = {
  id: PanelId;
  materialPoints: THREE.Vector2[];
  transform: THREE.Matrix4;
  selected: boolean;
};

type MaterialEdgeSegment = { a: THREE.Vector2; b: THREE.Vector2 };

const EPSILON = 0.00001;

export class TopologyPaperMesh implements PaperSurface {
  readonly group = new THREE.Group();
  readonly hitMesh = new THREE.Group();

  private readonly width = 2.15;
  private readonly height = 3.05;
  private readonly thickness = 0.022;
  private readonly content = new THREE.Group();
  private readonly topMaterial: THREE.MeshStandardMaterial;
  private readonly selectedTopMaterial: THREE.MeshStandardMaterial;
  private readonly undersideMaterial: THREE.MeshStandardMaterial;
  private readonly rimMaterial: THREE.MeshStandardMaterial;
  private readonly hitMaterial = new THREE.MeshBasicMaterial({
    side: THREE.DoubleSide,
    transparent: true,
    opacity: 0,
    depthWrite: false,
    colorWrite: false,
  });
  private readonly creaseMaterial = new THREE.MeshBasicMaterial({ color: 0x887a5d, transparent: true, opacity: 0.62, depthTest: false });
  private readonly selectedCreaseMaterial = new THREE.MeshBasicMaterial({ color: 0xd3983e, transparent: true, opacity: 0.98, depthTest: false });
  private readonly pressedCreaseMaterial = new THREE.MeshBasicMaterial({ color: 0x267763, transparent: true, opacity: 0.94, depthTest: false });
  private readonly previewCreaseMaterial = new THREE.LineDashedMaterial({
    color: 0x2d8c73,
    dashSize: 0.07,
    gapSize: 0.045,
    transparent: true,
    opacity: 0.92,
    depthTest: false,
  });
  private readonly snappedCreaseMaterial = new THREE.LineDashedMaterial({
    color: 0xd3983e,
    dashSize: 0.085,
    gapSize: 0.035,
    transparent: true,
    opacity: 0.96,
    depthTest: false,
  });
  private readonly edgeHover = new THREE.Line(
    new THREE.BufferGeometry(),
    new THREE.LineBasicMaterial({ color: 0x68b9a5, transparent: true, opacity: 0.82, depthTest: false }),
  );
  private readonly coachFinger = createFingerCoachSprite();

  private document: RigidPaperDocument;
  private readonly history: PaperDocumentSnapshot[] = [];
  private preview: FoldPreview | null = null;
  private activePanelId: PanelId | null = 0;
  private pendingPressCreaseId: CreaseId | null = null;
  private selectedCreaseId: CreaseId | null = null;
  private hoveredEdge: MaterialEdgeSegment | null = null;
  private coachAnimationFrame = 0;
  private pressMinPosition: number | null = null;
  private pressMaxPosition: number | null = null;
  private adjustingCreaseId: CreaseId | null = null;
  private adjustStartAngle = 0;
  private adjustAxisStart = new THREE.Vector3();
  private adjustAxisEnd = new THREE.Vector3();
  private adjustStartDistance = 0;
  private adjustDirectionSign = 1;

  constructor(private tuning: InteractionTuning) {
    this.document = new RigidPaperDocument(this.width, this.height);
    this.topMaterial = new THREE.MeshStandardMaterial({
      color: 0xfffdf3,
      map: createDeterministicPaperTexture('top'),
      roughness: 0.84,
      metalness: 0,
      side: THREE.FrontSide,
    });
    this.selectedTopMaterial = this.topMaterial.clone();
    this.selectedTopMaterial.color.setHex(0xe8f5e8);
    this.selectedTopMaterial.emissive.setHex(0x163d31);
    this.selectedTopMaterial.emissiveIntensity = 0.08;
    this.undersideMaterial = new THREE.MeshStandardMaterial({
      color: 0xdcecf0,
      map: createDeterministicPaperTexture('underside'),
      roughness: 0.88,
      metalness: 0,
      side: THREE.FrontSide,
    });
    this.rimMaterial = new THREE.MeshStandardMaterial({ color: 0xeee7d5, roughness: 0.9, side: THREE.DoubleSide });

    this.edgeHover.visible = false;
    this.edgeHover.renderOrder = 30;
    this.coachFinger.visible = false;
    this.group.add(this.content, this.hitMesh, this.edgeHover, this.coachFinger);
    this.renderSheet();
  }

  setTuning(tuning: InteractionTuning): void {
    this.tuning = tuning;
  }

  interactionPoint(hit: THREE.Intersection): THREE.Vector3 | null {
    const panelId = Number(hit.object.userData.panelId);
    if (!Number.isFinite(panelId) || !hit.uv) return null;
    this.activePanelId = panelId;
    return new THREE.Vector3(hit.uv.x, 0, hit.uv.y);
  }

  interactionPointFromWorld(point: THREE.Vector3): THREE.Vector3 | null {
    if (this.activePanelId === null) return null;
    const material = this.document.materialPointFromWorld(this.activePanelId, point);
    return new THREE.Vector3(material.x, 0, material.y);
  }

  canStartFold(): boolean {
    return this.pendingPressCreaseId === null;
  }

  previewFold(originalGrab: THREE.Vector3, target: THREE.Vector3, pressAngle: number): CreaseState {
    const panelId = this.activePanelId;
    if (panelId === null || this.pendingPressCreaseId !== null) return this.emptyCreaseState();
    const panel = this.document.getPanel(panelId);
    if (!panel) return this.emptyCreaseState();

    const grab = new THREE.Vector2(originalGrab.x, originalGrab.z);
    const targetMaterial = this.document.materialPointFromWorld(panelId, target);
    const travel = targetMaterial.clone().sub(grab);
    if (travel.lengthSq() < 0.001) {
      this.preview = null;
      this.renderSheet();
      return this.emptyCreaseState();
    }

    let direction = new THREE.Vector2(-travel.y, travel.x).normalize();
    let point = grab.clone().add(targetMaterial).multiplyScalar(0.5);
    const snap = this.findSnapCrease(point, direction, panelId);
    if (snap) {
      point = snap.linePoint.clone();
      direction = snap.lineDirection.clone();
    }
    const split = this.document.splitPreview(panelId, point, direction);
    if (!split) {
      this.preview = null;
      this.renderSheet();
      return this.emptyCreaseState();
    }

    const movingSideSign = Math.sign(signedLineDistance(grab, point, direction) || 1);
    const dragRamp = THREE.MathUtils.smoothstep(travel.length(), 0.04, Math.min(this.width, this.height) * 0.62);
    const requestedAngle = THREE.MathUtils.clamp(pressAngle, THREE.MathUtils.degToRad(150), THREE.MathUtils.degToRad(178));
    const angle = requestedAngle * dragRamp;
    const [axisStart, axisEnd] = split.segment.map((segmentPoint) => materialToWorld(segmentPoint, panel.transform)) as [THREE.Vector3, THREE.Vector3];
    const foldSign = chooseWorldLiftSign(materialToWorld(grab, panel.transform), axisStart, axisEnd);

    const preview: FoldPreview = {
      panelId,
      linePoint: point,
      lineDirection: direction,
      movingSideSign,
      foldSign,
      angle,
      softAngle: Math.min(angle, THREE.MathUtils.degToRad(164)),
      pressedAngle: THREE.MathUtils.degToRad(Math.max(178.5, this.tuning.pressHardAngleDeg)),
      snapped: Boolean(snap),
    };
    this.preview = preview;
    this.renderSheet();
    return this.toCreaseState(preview);
  }

  commitFold(crease: CreaseState | null): void {
    if (!crease || !this.preview || this.preview.angle < THREE.MathUtils.degToRad(8)) {
      this.preview = null;
      this.renderSheet();
      return;
    }

    this.rememberHistory();
    const inserted = this.document.insertCrease({
      panelId: this.preview.panelId,
      linePoint: this.preview.linePoint,
      lineDirection: this.preview.lineDirection,
      movingSideSign: this.preview.movingSideSign,
      foldSign: this.preview.foldSign,
      currentAngle: this.preview.softAngle,
      softAngle: this.preview.softAngle,
      restAngle: this.preview.pressedAngle,
    });
    this.preview = null;
    if (inserted) {
      this.pendingPressCreaseId = inserted.id;
      this.selectedCreaseId = inserted.id;
      this.activePanelId = [...inserted.movingPanelIds][0] ?? inserted.stationaryCarrierPanelId;
      this.renderSheet();
      this.maybeShowCreaseCoach(inserted);
      return;
    }
    this.history.pop();
    this.renderSheet();
  }

  cancelPreview(): void {
    this.preview = null;
    this.renderSheet();
  }

  undo(): void {
    this.hideCreaseCoach();
    const snapshot = this.history.pop();
    if (!snapshot) return;
    this.document.restore(snapshot);
    this.preview = null;
    const latest = this.document.creases[this.document.creases.length - 1] ?? null;
    this.pendingPressCreaseId = latest && latest.strength < 0.96 ? latest.id : null;
    this.selectedCreaseId = latest?.id ?? null;
    this.activePanelId = this.document.panels.keys().next().value ?? null;
    this.renderSheet();
  }

  reset(): void {
    this.hideCreaseCoach();
    this.document = new RigidPaperDocument(this.width, this.height);
    this.history.length = 0;
    this.preview = null;
    this.pendingPressCreaseId = null;
    this.selectedCreaseId = null;
    this.activePanelId = 0;
    this.renderSheet();
  }

  async openFold(): Promise<boolean> {
    const crease = this.selectedCrease() ?? [...this.document.creases].reverse().find((candidate) => candidate.strength >= 0.96) ?? null;
    if (!crease || crease.strength < 0.96) return false;
    this.hideCreaseCoach();
    this.rememberHistory();
    const startAngle = crease.currentAngle;
    const duration = 460;
    const startTime = performance.now();
    await new Promise<void>((resolve) => {
      const animate = (time: number) => {
        const progress = THREE.MathUtils.clamp((time - startTime) / duration, 0, 1);
        const eased = 1 - Math.pow(1 - progress, 3);
        this.document.setCreaseAngle(crease.id, THREE.MathUtils.lerp(startAngle, 0, eased));
        this.renderSheet();
        if (progress < 1) requestAnimationFrame(animate);
        else resolve();
      };
      requestAnimationFrame(animate);
    });
    this.selectedCreaseId = crease.id;
    this.renderSheet();
    return true;
  }

  isPreviewSnapped(): boolean {
    return this.preview?.snapped ?? false;
  }

  isGoodGrabPoint(point: THREE.Vector3): boolean {
    const panel = this.activePanelId === null ? null : this.document.getPanel(this.activePanelId);
    if (!panel) return false;
    const materialPoint = new THREE.Vector2(point.x, point.z);
    return nearestEdge(materialPoint, panel.materialPoints).distance < 0.16;
  }

  canPressCrease(point: THREE.Vector3): boolean {
    const crease = this.pendingPressCrease();
    return Boolean(crease && distanceToSegment(new THREE.Vector2(point.x, point.z), crease.segment[0], crease.segment[1]) < 0.28);
  }

  beginCreasePress(point: THREE.Vector3): boolean {
    const crease = this.pendingPressCrease();
    if (!crease || !this.canPressCrease(point)) return false;
    this.hideCreaseCoach();
    this.rememberHistory();
    const position = projectOntoSegment(new THREE.Vector2(point.x, point.z), crease.segment[0], crease.segment[1]);
    this.pressMinPosition = position;
    this.pressMaxPosition = position;
    return true;
  }

  updateCreasePress(point: THREE.Vector3): number {
    const crease = this.pendingPressCrease();
    if (!crease || this.pressMinPosition === null || this.pressMaxPosition === null) return crease?.strength ?? 0;
    const position = projectOntoSegment(new THREE.Vector2(point.x, point.z), crease.segment[0], crease.segment[1]);
    this.pressMinPosition = Math.min(this.pressMinPosition, position);
    this.pressMaxPosition = Math.max(this.pressMaxPosition, position);
    const covered = this.pressMaxPosition - this.pressMinPosition;
    crease.strength = Math.max(crease.strength, THREE.MathUtils.clamp(covered / 0.48, 0, 1));
    const eased = THREE.MathUtils.smoothstep(crease.strength, 0, 1);
    this.document.setCreaseAngle(crease.id, THREE.MathUtils.lerp(crease.softAngle, crease.restAngle, eased));
    this.renderSheet();
    return crease.strength;
  }

  endCreasePress(): number {
    const crease = this.pendingPressCrease();
    this.pressMinPosition = null;
    this.pressMaxPosition = null;
    if (crease && crease.strength >= 0.96) this.pendingPressCreaseId = null;
    return crease?.strength ?? 0;
  }

  canAdjustCrease(point: THREE.Vector3): boolean {
    if (this.pendingPressCreaseId !== null) return false;
    return this.findNearestCrease(new THREE.Vector2(point.x, point.z), 0.18) !== null;
  }

  beginCreaseAdjust(point: THREE.Vector3): boolean {
    const nearest = this.findNearestCrease(new THREE.Vector2(point.x, point.z), 0.18);
    if (!nearest || nearest.crease.strength < 0.96) return false;
    this.rememberHistory();
    this.adjustingCreaseId = nearest.crease.id;
    this.selectedCreaseId = nearest.crease.id;
    this.adjustStartAngle = nearest.crease.currentAngle;
    [this.adjustAxisStart, this.adjustAxisEnd] = this.document.worldCreaseSegment(nearest.crease).map((value) => value.clone()) as [THREE.Vector3, THREE.Vector3];
    const worldPoint = this.activePanelId === null
      ? new THREE.Vector3(point.x, 0, point.z)
      : this.document.worldPoint(this.activePanelId, new THREE.Vector2(point.x, point.z));
    this.adjustStartDistance = signedWorldDistance(worldPoint, this.adjustAxisStart, this.adjustAxisEnd);
    const materialNormal = new THREE.Vector2(-nearest.crease.lineDirection.y, nearest.crease.lineDirection.x)
      .multiplyScalar(nearest.crease.movingSideSign * 0.12);
    const carrier = this.document.getPanel(nearest.crease.stationaryCarrierPanelId);
    const movingSideProbe = carrier
      ? materialToWorld(nearest.crease.linePoint.clone().add(materialNormal), carrier.transform)
      : new THREE.Vector3(nearest.crease.linePoint.x + materialNormal.x, 0, nearest.crease.linePoint.y + materialNormal.y);
    const probeDistance = signedWorldDistance(movingSideProbe, this.adjustAxisStart, this.adjustAxisEnd);
    this.adjustDirectionSign = Math.sign(probeDistance || 1);
    this.renderSheet();
    return true;
  }

  updateCreaseAdjust(point: THREE.Vector3): number {
    const crease = this.adjustingCreaseId === null ? null : this.document.getCrease(this.adjustingCreaseId);
    if (!crease) return 0;
    const worldPoint = this.activePanelId === null
      ? new THREE.Vector3(point.x, 0, point.z)
      : this.document.worldPoint(this.activePanelId, new THREE.Vector2(point.x, point.z));
    const distance = signedWorldDistance(worldPoint, this.adjustAxisStart, this.adjustAxisEnd);
    const delta = (distance - this.adjustStartDistance) * this.adjustDirectionSign;
    const angle = THREE.MathUtils.clamp(this.adjustStartAngle + (delta / 0.72) * Math.PI, 0, crease.restAngle);
    this.document.setCreaseAngle(crease.id, angle);
    this.renderSheet();
    return angle / Math.max(crease.restAngle, EPSILON);
  }

  endCreaseAdjust(): number {
    const crease = this.adjustingCreaseId === null ? null : this.document.getCrease(this.adjustingCreaseId);
    this.adjustingCreaseId = null;
    return crease ? crease.currentAngle / Math.max(crease.restAngle, EPSILON) : 0;
  }

  setHoverPoint(point: THREE.Vector3 | null): void {
    if (!point || this.pendingPressCreaseId !== null || this.preview) {
      this.hoveredEdge = null;
      this.edgeHover.visible = false;
      return;
    }
    const panel = this.activePanelId === null ? null : this.document.getPanel(this.activePanelId);
    if (!panel) return;
    const nearest = nearestEdge(new THREE.Vector2(point.x, point.z), panel.materialPoints);
    this.hoveredEdge = nearest.distance < 0.16 ? nearest.edge : null;
    this.updateEdgeHoverGeometry();
  }

  private renderSheet(): void {
    this.disposeRenderGroups();
    for (const panel of this.renderPanels()) this.addRenderedPanel(panel);

    for (const crease of this.document.creases) {
      const selected = crease.id === this.selectedCreaseId;
      this.content.add(this.createCreaseRibbon(crease, 1, selected ? this.selectedCreaseMaterial : this.creaseMaterial, selected ? 0.032 : 0.015, selected ? 24 : 18));
      if (crease.strength > 0) {
        this.content.add(this.createCreaseRibbon(crease, crease.strength, this.pressedCreaseMaterial, 0.022, 21));
      }
    }

    if (this.preview) this.content.add(this.createPreviewCrease(this.preview));
    this.updateEdgeHoverGeometry();
  }

  private renderPanels(): RenderPanel[] {
    const selected = this.selectedCrease();
    const panels: RenderPanel[] = [];
    for (const panel of this.document.panels.values()) {
      if (!this.preview || panel.id !== this.preview.panelId) {
        panels.push({
          id: panel.id,
          materialPoints: panel.materialPoints,
          transform: panel.transform,
          selected: Boolean(selected?.movingPanelIds.has(panel.id)),
        });
        continue;
      }
      const split = this.document.splitPreview(panel.id, this.preview.linePoint, this.preview.lineDirection);
      if (!split) {
        panels.push({ id: panel.id, materialPoints: panel.materialPoints, transform: panel.transform, selected: false });
        continue;
      }
      const [axisStart, axisEnd] = split.segment.map((point) => materialToWorld(point, panel.transform)) as [THREE.Vector3, THREE.Vector3];
      const axis = axisEnd.clone().sub(axisStart).normalize();
      const rotation = rotationAroundAxis(axisStart, axis, this.preview.angle * this.preview.foldSign);
      const moving = this.preview.movingSideSign > 0 ? split.positive : split.negative;
      const fixed = this.preview.movingSideSign > 0 ? split.negative : split.positive;
      panels.push(
        { id: panel.id, materialPoints: fixed, transform: panel.transform, selected: false },
        { id: panel.id, materialPoints: moving, transform: panel.transform.clone().premultiply(rotation), selected: true },
      );
    }
    return panels;
  }

  private addRenderedPanel(panel: RenderPanel): void {
    const points = panel.materialPoints.map((point) => materialToWorld(point, panel.transform));
    this.content.add(
      this.createPanelMesh(points, panel.materialPoints, 'top', panel.selected),
      this.createPanelMesh(points, panel.materialPoints, 'bottom', false),
      this.createRimMesh(points),
    );
    const hitGeometry = polygonGeometry(points, panel.materialPoints, false);
    const hit = new THREE.Mesh(hitGeometry, this.hitMaterial);
    hit.userData.panelId = panel.id;
    hit.renderOrder = -1;
    this.hitMesh.add(hit);
  }

  private createPanelMesh(points: THREE.Vector3[], materialPoints: THREE.Vector2[], side: 'top' | 'bottom', selected: boolean): THREE.Mesh {
    const normal = polygonNormal(points);
    const offset = normal.clone().multiplyScalar(this.thickness * (side === 'top' ? 0.5 : -0.5));
    const vertices = points.map((point) => point.clone().add(offset));
    const geometry = polygonGeometry(vertices, materialPoints, side === 'bottom');
    const material = side === 'top' ? (selected ? this.selectedTopMaterial : this.topMaterial) : this.undersideMaterial;
    const mesh = new THREE.Mesh(geometry, material);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    return mesh;
  }

  private createRimMesh(points: THREE.Vector3[]): THREE.Mesh {
    const normal = polygonNormal(points);
    const positions: number[] = [];
    const indices: number[] = [];
    for (let index = 0; index < points.length; index += 1) {
      const next = (index + 1) % points.length;
      const base = positions.length / 3;
      for (const point of [points[index], points[next]]) pushVector(positions, point.clone().addScaledVector(normal, this.thickness * 0.5));
      for (const point of [points[index], points[next]]) pushVector(positions, point.clone().addScaledVector(normal, -this.thickness * 0.5));
      indices.push(base, base + 2, base + 1, base + 1, base + 2, base + 3);
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geometry.setIndex(indices);
    geometry.computeVertexNormals();
    const mesh = new THREE.Mesh(geometry, this.rimMaterial);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    return mesh;
  }

  private createPreviewCrease(preview: FoldPreview): THREE.Line {
    const panel = this.document.getPanel(preview.panelId);
    const split = this.document.splitPreview(preview.panelId, preview.linePoint, preview.lineDirection);
    const points = panel && split
      ? split.segment.map((point) => materialToWorld(point, panel.transform).add(new THREE.Vector3(0, this.thickness + 0.014, 0)))
      : [new THREE.Vector3(), new THREE.Vector3()];
    const line = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(points),
      preview.snapped ? this.snappedCreaseMaterial : this.previewCreaseMaterial,
    );
    line.computeLineDistances();
    line.renderOrder = 20;
    return line;
  }

  private createCreaseRibbon(
    crease: PaperCrease,
    fraction: number,
    material: THREE.MeshBasicMaterial,
    width: number,
    renderOrder: number,
  ): THREE.Mesh {
    const [start, fullEnd] = this.document.worldCreaseSegment(crease);
    const end = start.clone().lerp(fullEnd, fraction);
    const normal = this.panelNormal(crease.stationaryCarrierPanelId);
    const startWorld = start.clone().addScaledVector(normal, this.thickness + 0.014);
    const endWorld = end.clone().addScaledVector(normal, this.thickness + 0.014);
    const direction = endWorld.clone().sub(startWorld);
    const length = Math.max(direction.length(), 0.001);
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(length, 0.005, width), material);
    mesh.position.copy(startWorld).add(endWorld).multiplyScalar(0.5);
    mesh.quaternion.setFromUnitVectors(new THREE.Vector3(1, 0, 0), direction.normalize());
    mesh.renderOrder = renderOrder;
    return mesh;
  }

  private panelNormal(panelId: PanelId): THREE.Vector3 {
    const panel = this.document.getPanel(panelId);
    if (!panel || panel.materialPoints.length < 3) return new THREE.Vector3(0, 1, 0);
    return polygonNormal(panel.materialPoints.slice(0, 3).map((point) => materialToWorld(point, panel.transform)));
  }

  private findSnapCrease(point: THREE.Vector2, direction: THREE.Vector2, panelId: PanelId): PaperCrease | null {
    let best: { crease: PaperCrease; score: number } | null = null;
    for (const crease of this.document.creases) {
      if (!crease.movingPanelIds.has(panelId) && crease.stationaryCarrierPanelId !== panelId) continue;
      const lineOffset = Math.abs(signedLineDistance(point, crease.linePoint, crease.lineDirection));
      const angleDifference = 1 - Math.abs(direction.dot(crease.lineDirection));
      if (lineOffset > 0.13 || angleDifference > 0.045) continue;
      const score = lineOffset + angleDifference * 2;
      if (!best || score < best.score) best = { crease, score };
    }
    return best?.crease ?? null;
  }

  private findNearestCrease(point: THREE.Vector2, threshold: number): { crease: PaperCrease; distance: number } | null {
    let nearest: { crease: PaperCrease; distance: number } | null = null;
    for (const crease of this.document.creases) {
      const distance = distanceToSegment(point, crease.segment[0], crease.segment[1]);
      if (distance > threshold) continue;
      if (!nearest || distance < nearest.distance) nearest = { crease, distance };
    }
    return nearest;
  }

  private pendingPressCrease(): PaperCrease | null {
    return this.pendingPressCreaseId === null ? null : this.document.getCrease(this.pendingPressCreaseId);
  }

  private selectedCrease(): PaperCrease | null {
    return this.selectedCreaseId === null ? null : this.document.getCrease(this.selectedCreaseId);
  }

  private rememberHistory(): void {
    this.history.push(this.document.snapshot());
    if (this.history.length > 30) this.history.shift();
  }

  private maybeShowCreaseCoach(crease: PaperCrease): void {
    try {
      const key = 'paper-plane-crease-coach-v3';
      if (window.localStorage.getItem(key)) return;
      window.localStorage.setItem(key, 'shown');
    } catch {
      // Storage can be unavailable in privacy modes; the coach remains safe.
    }
    this.hideCreaseCoach();
    const [start, end] = this.document.worldCreaseSegment(crease);
    const startedAt = performance.now();
    const duration = 2800;
    this.coachFinger.visible = true;
    const animate = (time: number) => {
      const elapsed = time - startedAt;
      if (elapsed >= duration || this.pendingPressCreaseId !== crease.id) {
        this.hideCreaseCoach();
        return;
      }
      const phase = (elapsed % 1200) / 1200;
      const amount = phase < 0.5 ? THREE.MathUtils.lerp(0.12, 0.88, phase * 2) : THREE.MathUtils.lerp(0.88, 0.12, (phase - 0.5) * 2);
      this.coachFinger.position.copy(start.clone().lerp(end, amount)).add(new THREE.Vector3(0, 0.19, 0));
      const pulse = 0.92 + Math.sin(elapsed * 0.012) * 0.06;
      this.coachFinger.scale.set(0.26 * pulse, 0.34 * pulse, 1);
      this.coachAnimationFrame = requestAnimationFrame(animate);
    };
    this.coachAnimationFrame = requestAnimationFrame(animate);
  }

  private hideCreaseCoach(): void {
    cancelAnimationFrame(this.coachAnimationFrame);
    this.coachAnimationFrame = 0;
    this.coachFinger.visible = false;
  }

  private updateEdgeHoverGeometry(): void {
    if (!this.hoveredEdge || this.pendingPressCreaseId !== null) {
      this.edgeHover.visible = false;
      return;
    }
    const panel = this.activePanelId === null ? null : this.document.getPanel(this.activePanelId);
    if (!panel) return;
    this.edgeHover.geometry.dispose();
    this.edgeHover.geometry = new THREE.BufferGeometry().setFromPoints([
      materialToWorld(this.hoveredEdge.a, panel.transform).add(new THREE.Vector3(0, 0.032, 0)),
      materialToWorld(this.hoveredEdge.b, panel.transform).add(new THREE.Vector3(0, 0.032, 0)),
    ]);
    this.edgeHover.visible = true;
  }

  private toCreaseState(fold: FoldPreview): CreaseState {
    return {
      point: new THREE.Vector3(fold.linePoint.x, 0, fold.linePoint.y),
      direction: new THREE.Vector3(fold.lineDirection.x, 0, fold.lineDirection.y),
      angle: fold.angle,
      restAngle: fold.pressedAngle,
      movingSideSign: fold.movingSideSign,
      foldSign: fold.foldSign,
    };
  }

  private emptyCreaseState(): CreaseState {
    return { point: new THREE.Vector3(), direction: new THREE.Vector3(1, 0, 0), angle: 0, restAngle: 0, movingSideSign: 1, foldSign: 1 };
  }

  private disposeRenderGroups(): void {
    for (const group of [this.content, this.hitMesh]) {
      group.traverse((object) => {
        const geometry = (object as THREE.Mesh).geometry;
        if (geometry) geometry.dispose();
      });
      group.clear();
    }
  }
}

function nearestEdge(point: THREE.Vector2, polygon: THREE.Vector2[]): { edge: MaterialEdgeSegment | null; distance: number } {
  let edge: MaterialEdgeSegment | null = null;
  let distance = Number.POSITIVE_INFINITY;
  for (let index = 0; index < polygon.length; index += 1) {
    const candidate = { a: polygon[index], b: polygon[(index + 1) % polygon.length] };
    const candidateDistance = distanceToSegment(point, candidate.a, candidate.b);
    if (candidateDistance < distance) {
      edge = candidate;
      distance = candidateDistance;
    }
  }
  return { edge, distance };
}

function projectOntoSegment(point: THREE.Vector2, start: THREE.Vector2, end: THREE.Vector2): number {
  const direction = end.clone().sub(start);
  return THREE.MathUtils.clamp(point.clone().sub(start).dot(direction) / Math.max(direction.lengthSq(), EPSILON), 0, 1);
}

function signedWorldDistance(point: THREE.Vector3, start: THREE.Vector3, end: THREE.Vector3): number {
  const direction = new THREE.Vector2(end.x - start.x, end.z - start.z).normalize();
  const normal = new THREE.Vector2(-direction.y, direction.x);
  return new THREE.Vector2(point.x - start.x, point.z - start.z).dot(normal);
}

function chooseWorldLiftSign(source: THREE.Vector3, axisStart: THREE.Vector3, axisEnd: THREE.Vector3): number {
  const axis = axisEnd.clone().sub(axisStart).normalize();
  const positive = source.clone().sub(axisStart).applyAxisAngle(axis, Math.PI * 0.5).add(axisStart);
  const negative = source.clone().sub(axisStart).applyAxisAngle(axis, -Math.PI * 0.5).add(axisStart);
  return positive.y >= negative.y ? 1 : -1;
}

function rotationAroundAxis(origin: THREE.Vector3, axis: THREE.Vector3, angle: number): THREE.Matrix4 {
  return new THREE.Matrix4()
    .makeTranslation(origin.x, origin.y, origin.z)
    .multiply(new THREE.Matrix4().makeRotationAxis(axis, angle))
    .multiply(new THREE.Matrix4().makeTranslation(-origin.x, -origin.y, -origin.z));
}

function polygonNormal(points: THREE.Vector3[]): THREE.Vector3 {
  if (points.length < 3) return new THREE.Vector3(0, 1, 0);
  const normal = new THREE.Vector3().crossVectors(points[1].clone().sub(points[0]), points[2].clone().sub(points[0])).normalize();
  return normal.lengthSq() > 0 ? normal : new THREE.Vector3(0, 1, 0);
}

function polygonGeometry(points: THREE.Vector3[], materialPoints: THREE.Vector2[], reverse: boolean): THREE.BufferGeometry {
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  for (let index = 0; index < points.length; index += 1) {
    pushVector(positions, points[index]);
    uvs.push(materialPoints[index].x, materialPoints[index].y);
  }
  for (let index = 1; index < points.length - 1; index += 1) {
    indices.push(...(reverse ? [0, index + 1, index] : [0, index, index + 1]));
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  return geometry;
}

function createDeterministicPaperTexture(side: 'top' | 'underside'): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 512;
  const context = canvas.getContext('2d');
  if (!context) throw new Error('Could not create paper texture context.');
  context.fillStyle = side === 'top' ? '#fffdf3' : '#dcecf0';
  context.fillRect(0, 0, canvas.width, canvas.height);
  let seed = side === 'top' ? 142857 : 918273;
  const random = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);
  for (let index = 0; index < 900; index += 1) {
    const x = random() * canvas.width;
    const y = random() * canvas.height;
    context.strokeStyle = `rgba(42, 52, 47, ${side === 'top' ? 0.035 : 0.028})`;
    context.lineWidth = 0.45 + random() * 0.55;
    context.beginPath();
    context.moveTo(x, y);
    context.lineTo(x + 2 + random() * 6, y + (random() - 0.5));
    context.stroke();
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  return texture;
}

function createFingerCoachSprite(): THREE.Sprite {
  const canvas = document.createElement('canvas');
  canvas.width = 128;
  canvas.height = 160;
  const context = canvas.getContext('2d');
  if (!context) throw new Error('Could not create crease coach texture context.');
  context.shadowColor = 'rgba(35, 24, 18, 0.28)';
  context.shadowBlur = 12;
  context.shadowOffsetY = 7;
  const gradient = context.createLinearGradient(0, 20, 0, 145);
  gradient.addColorStop(0, '#f6d8c6');
  gradient.addColorStop(1, '#d9a98f');
  context.fillStyle = gradient;
  context.beginPath();
  context.roundRect(34, 10, 60, 138, 30);
  context.fill();
  context.shadowColor = 'transparent';
  context.strokeStyle = 'rgba(113, 69, 52, 0.28)';
  context.lineWidth = 3;
  context.stroke();
  context.fillStyle = 'rgba(255, 248, 240, 0.42)';
  context.beginPath();
  context.ellipse(64, 42, 18, 24, 0, 0, Math.PI * 2);
  context.fill();
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  const material = new THREE.SpriteMaterial({ map: texture, transparent: true, depthTest: false, depthWrite: false });
  const sprite = new THREE.Sprite(material);
  sprite.renderOrder = 40;
  return sprite;
}

function pushVector(target: number[], point: THREE.Vector3): void {
  target.push(point.x, point.y, point.z);
}
