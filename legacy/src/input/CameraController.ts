import { InteractionTuning } from '../config/interaction-tuning';
import { PaperSurface } from '../paper/PaperSurface';
import { SceneRenderer } from '../render/SceneRenderer';

type CameraControllerOptions = {
  canvas: HTMLCanvasElement;
  renderer: SceneRenderer;
  paper: PaperSurface;
  getTuning: () => InteractionTuning;
  onStateChange: (text: string) => void;
};

type TrackPointer = {
  id: number;
  x: number;
  y: number;
};

type SafariGestureEvent = Event & {
  scale?: number;
  preventDefault: () => void;
};

export class CameraController {
  private readonly activePointers = new Map<number, TrackPointer>();
  private orbitPointer: TrackPointer | null = null;
  private lastGestureScale = 1;

  constructor(private readonly options: CameraControllerOptions) {
    options.canvas.addEventListener('pointerdown', this.onPointerDown);
    options.canvas.addEventListener('pointermove', this.onPointerMove);
    options.canvas.addEventListener('pointerup', this.onPointerUp);
    options.canvas.addEventListener('pointercancel', this.onPointerUp);
    options.canvas.addEventListener('wheel', this.onWheel, { passive: false });
    options.canvas.addEventListener('gesturestart', this.onGestureStart as EventListener, { passive: false });
    options.canvas.addEventListener('gesturechange', this.onGestureChange as EventListener, { passive: false });
  }

  private readonly onPointerDown = (event: PointerEvent): void => {
    if (this.options.renderer.isOrientationLocked) {
      return;
    }

    const pointer = { id: event.pointerId, x: event.clientX, y: event.clientY };
    this.activePointers.set(event.pointerId, pointer);

    const hitPaper = this.options.renderer.hitTest(event.clientX, event.clientY, this.options.paper.hitMesh);
    if (hitPaper) {
      return;
    }

    this.orbitPointer = pointer;
    this.options.canvas.setPointerCapture(event.pointerId);
    event.preventDefault();
    this.options.onStateChange('Free orbit. Top View locks orientation.');
  };

  private readonly onPointerMove = (event: PointerEvent): void => {
    const pointer = this.activePointers.get(event.pointerId);
    if (!pointer || this.options.renderer.isOrientationLocked) {
      return;
    }

    const deltaX = event.clientX - pointer.x;
    const deltaY = event.clientY - pointer.y;
    pointer.x = event.clientX;
    pointer.y = event.clientY;

    if (this.orbitPointer?.id !== event.pointerId) {
      return;
    }

    event.preventDefault();
    const tuning = this.options.getTuning();
    this.options.renderer.orbitBy(deltaX * tuning.touchOrbitScale, deltaY * tuning.touchOrbitScale);
  };

  private readonly onPointerUp = (event: PointerEvent): void => {
    this.activePointers.delete(event.pointerId);
    if (this.orbitPointer?.id === event.pointerId) {
      this.orbitPointer = null;
    }
  };

  private readonly onWheel = (event: WheelEvent): void => {
    if (this.options.renderer.isOrientationLocked) {
      return;
    }

    event.preventDefault();
    const { deltaX, deltaY } = normalizeWheel(event);

    if (event.ctrlKey || event.metaKey) {
      this.options.renderer.zoomBy(Math.exp(deltaY * this.options.getTuning().trackpadZoomScale));
      this.options.onStateChange('Trackpad pinch zoom.');
      return;
    }

    if (event.shiftKey) {
      this.options.renderer.panBy(deltaX, deltaY);
      this.options.onStateChange('Trackpad pan.');
      return;
    }

    const tuning = this.options.getTuning();
    this.options.renderer.orbitBy(deltaX * tuning.trackpadOrbitScale, deltaY * tuning.trackpadOrbitScale);
    this.options.onStateChange('Trackpad orbit. Use Top to lock orientation.');
  };

  private readonly onGestureStart = (event: SafariGestureEvent): void => {
    if (this.options.renderer.isOrientationLocked) {
      return;
    }
    event.preventDefault();
    this.lastGestureScale = event.scale ?? 1;
  };

  private readonly onGestureChange = (event: SafariGestureEvent): void => {
    if (this.options.renderer.isOrientationLocked) {
      return;
    }
    event.preventDefault();
    const scale = event.scale ?? 1;
    if (scale > 0 && this.lastGestureScale > 0) {
      this.options.renderer.zoomBy(this.lastGestureScale / scale);
    }
    this.lastGestureScale = scale;
    this.options.onStateChange('Trackpad pinch zoom.');
  };
}

function normalizeWheel(event: WheelEvent): { deltaX: number; deltaY: number } {
  const multiplier = event.deltaMode === WheelEvent.DOM_DELTA_LINE ? 16 : event.deltaMode === WheelEvent.DOM_DELTA_PAGE ? 360 : 1;
  return {
    deltaX: event.deltaX * multiplier,
    deltaY: event.deltaY * multiplier,
  };
}
