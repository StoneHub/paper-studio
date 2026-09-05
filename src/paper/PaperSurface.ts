import * as THREE from 'three';
import { InteractionTuning } from '../config/interaction-tuning';
import { CreaseState } from './FoldModel';

export interface PaperSurface {
  readonly group: THREE.Group;
  readonly hitMesh: THREE.Object3D;

  setTuning(tuning: InteractionTuning): void;
  canStartFold(): boolean;
  previewFold(originalGrab: THREE.Vector3, target: THREE.Vector3, pressAngle: number): CreaseState;
  commitFold(crease: CreaseState | null, originalGrab?: THREE.Vector3, target?: THREE.Vector3): void;
  cancelPreview(): void;
  reset(): void;
  undo(): void;
  openFold?(): Promise<boolean>;
  isGoodGrabPoint(point: THREE.Vector3): boolean;
  isPreviewSnapped?(): boolean;
  canPressCrease?(point: THREE.Vector3): boolean;
  beginCreasePress?(point: THREE.Vector3): boolean;
  updateCreasePress?(point: THREE.Vector3): number;
  endCreasePress?(): number;
  canAdjustCrease?(point: THREE.Vector3): boolean;
  beginCreaseAdjust?(point: THREE.Vector3): boolean;
  updateCreaseAdjust?(point: THREE.Vector3): number;
  endCreaseAdjust?(): number;
  interactionPoint?(hit: THREE.Intersection): THREE.Vector3 | null;
  interactionPointFromWorld?(point: THREE.Vector3): THREE.Vector3 | null;
  setHoverPoint?(point: THREE.Vector3 | null): void;
}
