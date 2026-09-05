import * as THREE from 'three';
import { CreaseState } from '../paper/FoldModel';
import { PaperSurface } from '../paper/PaperSurface';
import { SceneRenderer } from '../render/SceneRenderer';

export type InteractionStage = 'fold' | 'crease' | 'done' | 'hinge';

type TouchControllerOptions = {
  canvas: HTMLCanvasElement;
  renderer: SceneRenderer;
  paper: PaperSurface;
  getFoldAngleRadians: () => number;
  onStateChange: (text: string, stage?: InteractionStage) => void;
};

type ActiveGesture = 'fold' | 'press' | 'adjust';

export class TouchController {
  private readonly canvas: HTMLCanvasElement;
  private readonly renderer: SceneRenderer;
  private readonly paper: PaperSurface;
  private readonly getFoldAngleRadians: () => number;
  private readonly onStateChange: (text: string, stage?: InteractionStage) => void;
  private activePointerId: number | null = null;
  private activePointerType = 'mouse';
  private activeGesture: ActiveGesture | null = null;
  private startClientX = 0;
  private startClientY = 0;
  private originalGrab: THREE.Vector3 | null = null;
  private activeTarget: THREE.Vector3 | null = null;
  private activeCrease: CreaseState | null = null;

  constructor(options: TouchControllerOptions) {
    this.canvas = options.canvas;
    this.renderer = options.renderer;
    this.paper = options.paper;
    this.getFoldAngleRadians = options.getFoldAngleRadians;
    this.onStateChange = options.onStateChange;

    this.canvas.addEventListener('pointerdown', this.onPointerDown);
    this.canvas.addEventListener('pointermove', this.onPointerMove);
    this.canvas.addEventListener('pointerleave', this.onPointerLeave);
    this.canvas.addEventListener('pointerup', this.onPointerUp);
    this.canvas.addEventListener('pointercancel', this.onPointerCancel);
    this.canvas.addEventListener('lostpointercapture', this.onPointerCancel);
  }

  private readonly onPointerDown = (event: PointerEvent): void => {
    if (this.activePointerId !== null) return;

    const hit = this.renderer.hitTest(event.clientX, event.clientY, this.paper.hitMesh);
    const paperPoint = hit ? (this.paper.interactionPoint?.(hit) ?? hit.point.clone()) : null;
    this.paper.setHoverPoint?.(paperPoint);
    if (!paperPoint) return;

    if (this.paper.canPressCrease?.(paperPoint) && this.paper.beginCreasePress?.(paperPoint)) {
      this.activeGesture = 'press';
      this.onStateChange('Run your finger along the crease to press it flat.', 'crease');
    } else if (this.paper.canAdjustCrease?.(paperPoint) && this.paper.beginCreaseAdjust?.(paperPoint)) {
      this.activeGesture = 'adjust';
      this.onStateChange('Hinge selected. Drag across it to open or close this fold.', 'hinge');
    } else if (this.paper.canStartFold()) {
      if (!this.paper.isGoodGrabPoint(paperPoint)) {
        this.onStateChange('Start from a visible panel edge, or drag a saved crease to adjust it.', 'fold');
        return;
      }
      this.activeGesture = 'fold';
      this.originalGrab = paperPoint;
      this.onStateChange('Pull the edge across the sheet. The corner floats above your fingertip.', 'fold');
    } else {
      this.onStateChange('Touch the crease, then smooth along its length.', 'crease');
      return;
    }

    this.activePointerId = event.pointerId;
    this.activePointerType = event.pointerType;
    this.startClientX = event.clientX;
    this.startClientY = event.clientY;
    this.canvas.setPointerCapture(event.pointerId);
    event.preventDefault();
  };

  private readonly onPointerMove = (event: PointerEvent): void => {
    if (event.pointerId !== this.activePointerId) {
      if (this.activePointerId === null) {
        const hoverPoint = this.renderer.hitTest(event.clientX, event.clientY, this.paper.hitMesh)?.point.clone() ?? null;
        this.paper.setHoverPoint?.(hoverPoint);
      }
      return;
    }

    event.preventDefault();
    this.paper.setHoverPoint?.(null);
    if (this.activeGesture === 'fold') this.updateFold(event);
    if (this.activeGesture === 'press') this.updatePress(event);
    if (this.activeGesture === 'adjust') this.updateAdjust(event);
  };

  private readonly onPointerUp = (event: PointerEvent): void => {
    if (event.pointerId !== this.activePointerId) return;

    if (this.activeGesture === 'fold') {
      const wasFold = Boolean(this.activeCrease && this.activeCrease.angle > 0.14);
      this.paper.commitFold(this.activeCrease, this.originalGrab ?? undefined, this.activeTarget ?? undefined);
      this.onStateChange(
        wasFold ? 'Soft fold set. Now run one finger down the crease.' : 'That was too small to fold. Try a longer pull.',
        wasFold ? 'crease' : 'fold',
      );
    } else if (this.activeGesture === 'press') {
      const progress = this.paper.endCreasePress?.() ?? 0;
      this.onStateChange(
        progress >= 0.96 ? 'Crease pressed flat. The hinge angle is saved for reopening later.' : 'Keep smoothing farther along the crease.',
        progress >= 0.96 ? 'done' : 'crease',
      );
    } else if (this.activeGesture === 'adjust') {
      const amount = this.paper.endCreaseAdjust?.() ?? 0;
      this.onStateChange(`Hinge held at ${Math.round(amount * 100)}%. Its crease is still saved.`, 'hinge');
    }

    this.clearGesture(event.pointerId);
  };

  private readonly onPointerCancel = (event: PointerEvent): void => {
    if (event.pointerId !== this.activePointerId) return;
    if (this.activeGesture === 'fold') this.paper.cancelPreview();
    if (this.activeGesture === 'press') this.paper.endCreasePress?.();
    if (this.activeGesture === 'adjust') this.paper.endCreaseAdjust?.();
    this.onStateChange(this.paper.canStartFold() ? 'Gesture canceled.' : 'Crease press paused.', this.paper.canStartFold() ? 'fold' : 'crease');
    this.clearGesture(event.pointerId);
  };

  private readonly onPointerLeave = (): void => {
    if (this.activePointerId === null) this.paper.setHoverPoint?.(null);
  };

  private updateFold(event: PointerEvent): void {
    if (!this.originalGrab) return;
    const dragDistance = Math.hypot(event.clientX - this.startClientX, event.clientY - this.startClientY);
    const offsetRamp = THREE.MathUtils.smoothstep(dragDistance, 10, 82);
    const fullOffset = this.activePointerType === 'touch' ? 46 : 18;
    const target = this.renderer.pointOnTable(event.clientX, event.clientY - fullOffset * offsetRamp);
    if (!target) return;

    this.activeTarget = target;
    this.activeCrease = this.paper.previewFold(this.originalGrab, target, this.getFoldAngleRadians());
    if (this.paper.isPreviewSnapped?.()) this.onStateChange('Snapped to a saved crease.', 'fold');
  }

  private updatePress(event: PointerEvent): void {
    const point = this.interactionPointForEvent(event);
    if (!point) return;
    const progress = this.paper.updateCreasePress?.(point) ?? 0;
    this.onStateChange(`Smoothing the crease · ${Math.round(progress * 100)}%`, progress >= 0.96 ? 'done' : 'crease');
  }

  private updateAdjust(event: PointerEvent): void {
    const point = this.interactionPointForEvent(event);
    if (!point) return;
    const amount = this.paper.updateCreaseAdjust?.(point) ?? 0;
    this.onStateChange(`Adjusting selected hinge · ${Math.round(amount * 100)}% folded`, 'hinge');
  }

  private interactionPointForEvent(event: PointerEvent): THREE.Vector3 | null {
    const hit = this.renderer.hitTest(event.clientX, event.clientY, this.paper.hitMesh);
    if (hit) return this.paper.interactionPoint?.(hit) ?? hit.point.clone();
    const tablePoint = this.renderer.pointOnTable(event.clientX, event.clientY);
    return tablePoint ? (this.paper.interactionPointFromWorld?.(tablePoint) ?? tablePoint) : null;
  }

  private clearGesture(pointerId: number): void {
    this.activePointerId = null;
    this.activeGesture = null;
    this.originalGrab = null;
    this.activeTarget = null;
    this.activeCrease = null;
    this.paper.setHoverPoint?.(null);
    if (this.canvas.hasPointerCapture(pointerId)) this.canvas.releasePointerCapture(pointerId);
  }
}
