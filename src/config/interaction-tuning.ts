export const interactionTuningDefaults = {
  foldPressAngleDeg: 135,
  foldSpringBack: 0.92,
  foldPreviewOvershootScale: 1.08,
  foldPreviewOvershootDeg: 3,
  foldTargetClampX: 0.55,
  foldTargetClampZ: 0.55,
  foldDragRampStart: 0.03,
  foldDragRampEnd: 0.38,
  foldBandOffset: 0.015,
  foldBandWidthRatio: 0.08,
  creaseLiftFalloff: 10,
  creaseLift: 0.035,
  layerLift: 0.026,
  minPaperLift: 0.012,
  pressHardAngleDeg: 177.3,
  pressFoldBandOffset: 0.012,
  pressFoldBandWidthRatio: 0.065,
  pressLayerLiftBase: 0.024,
  pressLayerLiftExtra: 0.018,
  pinInfluence: 0.28,
  solverIterations: 8,
  solverDistanceStiffness: 0.86,
  solverCreaseStiffness: 0.62,
  solverContactTolerance: 0.004,
  paperThickness: 0.028,
  touchOrbitScale: 0.006,
  trackpadOrbitScale: 0.0024,
  trackpadZoomScale: 0.0032,
  cameraPanScale: 0.00115,
  cameraMinDistance: 2.25,
  cameraMaxDistance: 10,
  cameraMinPitch: 0.18,
  cameraMaxPitch: 1.42,
  cameraPanLimitX: 1.8,
  cameraPanLimitZ: 2.2,
} as const;

export type InteractionTuning = { [Key in keyof typeof interactionTuningDefaults]: number };
export type InteractionTuningKey = keyof InteractionTuning;

export type TuningFieldMeta = {
  label: string;
  group: string;
  min: number;
  max: number;
  step: number;
  unit?: string;
  help: string;
};

export const interactionTuningMeta: Record<InteractionTuningKey, TuningFieldMeta> = {
  foldPressAngleDeg: {
    label: 'Fold press angle',
    group: 'Fold behavior',
    min: 30,
    max: 178,
    step: 1,
    unit: 'deg',
    help: 'Angle you are trying to press while dragging before the spring-back settles.',
  },
  foldSpringBack: {
    label: 'Spring-back',
    group: 'Fold behavior',
    min: 0.55,
    max: 1,
    step: 0.01,
    help: 'How much of the preview fold remains after release.',
  },
  foldPreviewOvershootScale: {
    label: 'Overshoot scale',
    group: 'Fold behavior',
    min: 0.8,
    max: 1.35,
    step: 0.01,
    help: 'Multiplies the target press angle while dragging so paper can be pushed past its resting crease.',
  },
  foldPreviewOvershootDeg: {
    label: 'Overshoot add',
    group: 'Fold behavior',
    min: -10,
    max: 18,
    step: 0.5,
    unit: 'deg',
    help: 'Extra degrees added to the drag preview before spring-back.',
  },
  foldTargetClampX: {
    label: 'Target clamp X',
    group: 'Fold behavior',
    min: 0.2,
    max: 0.9,
    step: 0.01,
    help: 'How far the dragged target may travel across sheet width.',
  },
  foldTargetClampZ: {
    label: 'Target clamp Z',
    group: 'Fold behavior',
    min: 0.2,
    max: 0.9,
    step: 0.01,
    help: 'How far the dragged target may travel across sheet height.',
  },
  foldDragRampStart: {
    label: 'Drag ramp start',
    group: 'Fold behavior',
    min: 0,
    max: 0.18,
    step: 0.005,
    help: 'Drag distance before folding starts building angle.',
  },
  foldDragRampEnd: {
    label: 'Drag ramp end',
    group: 'Fold behavior',
    min: 0.12,
    max: 0.75,
    step: 0.005,
    help: 'Drag distance where the fold reaches the requested press angle.',
  },
  foldBandOffset: {
    label: 'Soft crease gap',
    group: 'Paper layering',
    min: 0,
    max: 0.05,
    step: 0.001,
    help: 'Distance around the crease that stays less rotated to keep the fold rounded.',
  },
  foldBandWidthRatio: {
    label: 'Fold band width',
    group: 'Paper layering',
    min: 0.025,
    max: 0.18,
    step: 0.001,
    help: 'Width of the soft transition band as a fraction of sheet width.',
  },
  creaseLiftFalloff: {
    label: 'Crease lift falloff',
    group: 'Paper layering',
    min: 3,
    max: 22,
    step: 0.25,
    help: 'Higher values localize the rounded lift closer to the crease line.',
  },
  creaseLift: {
    label: 'Crease lift',
    group: 'Paper layering',
    min: 0,
    max: 0.1,
    step: 0.001,
    help: 'Vertical bowing added along the crease while previewing.',
  },
  layerLift: {
    label: 'Layer lift',
    group: 'Paper layering',
    min: 0,
    max: 0.08,
    step: 0.001,
    help: 'Keeps the folded side visibly above the sheet underneath.',
  },
  minPaperLift: {
    label: 'Minimum lift',
    group: 'Paper layering',
    min: 0,
    max: 0.05,
    step: 0.001,
    help: 'Floor height for the moving paper layer.',
  },
  pressHardAngleDeg: {
    label: 'Pressed angle',
    group: 'Press crease',
    min: 120,
    max: 179.5,
    step: 0.5,
    unit: 'deg',
    help: 'Angle used when you hit Press to make the last crease hard and permanent.',
  },
  pressFoldBandOffset: {
    label: 'Press crease gap',
    group: 'Press crease',
    min: 0,
    max: 0.05,
    step: 0.001,
    help: 'Soft gap used by the pressed hard crease.',
  },
  pressFoldBandWidthRatio: {
    label: 'Press band width',
    group: 'Press crease',
    min: 0.025,
    max: 0.16,
    step: 0.001,
    help: 'Width of the transition band when flattening a crease.',
  },
  pressLayerLiftBase: {
    label: 'Press base lift',
    group: 'Press crease',
    min: 0,
    max: 0.08,
    step: 0.001,
    help: 'Minimum layer separation after pressing a crease hard.',
  },
  pressLayerLiftExtra: {
    label: 'Press extra lift',
    group: 'Press crease',
    min: 0,
    max: 0.06,
    step: 0.001,
    help: 'Additional separation toward the outside of the pressed fold.',
  },
  pinInfluence: {
    label: 'Pin influence',
    group: 'Crease inference',
    min: 0,
    max: 0.75,
    step: 0.01,
    help: 'How strongly the second touch or inferred pin steers crease direction.',
  },
  solverIterations: {
    label: 'Solver iterations',
    group: 'Solver',
    min: 1,
    max: 18,
    step: 1,
    help: 'Number of constraint passes used by the paper solver each preview frame.',
  },
  solverDistanceStiffness: {
    label: 'Distance stiffness',
    group: 'Solver',
    min: 0.1,
    max: 1,
    step: 0.01,
    help: 'How strongly the solver preserves sheet edge lengths to fight stretching.',
  },
  solverCreaseStiffness: {
    label: 'Crease stiffness',
    group: 'Solver',
    min: 0.05,
    max: 1,
    step: 0.01,
    help: 'How strongly the sheet is driven toward the requested crease target.',
  },
  solverContactTolerance: {
    label: 'Contact tolerance',
    group: 'Solver',
    min: 0,
    max: 0.04,
    step: 0.001,
    help: 'Allowed vertical give before the moving folded layer is held above its target layer.',
  },
  paperThickness: {
    label: 'Paper thickness',
    group: 'Look',
    min: 0.004,
    max: 0.08,
    step: 0.001,
    help: 'Visual sheet thickness used for the top, bottom, and rim geometry.',
  },
  touchOrbitScale: {
    label: 'Touch orbit scale',
    group: 'Camera',
    min: 0.001,
    max: 0.018,
    step: 0.0005,
    help: 'Drag sensitivity for free orbit on touch screens.',
  },
  trackpadOrbitScale: {
    label: 'Trackpad orbit scale',
    group: 'Camera',
    min: 0.0005,
    max: 0.008,
    step: 0.0001,
    help: 'Two-finger trackpad orbit sensitivity.',
  },
  trackpadZoomScale: {
    label: 'Trackpad zoom scale',
    group: 'Camera',
    min: 0.0005,
    max: 0.012,
    step: 0.0001,
    help: 'Trackpad pinch zoom sensitivity.',
  },
  cameraPanScale: {
    label: 'Camera pan scale',
    group: 'Camera',
    min: 0.0002,
    max: 0.004,
    step: 0.00005,
    help: 'Trackpad pan amount per pixel at the current camera distance.',
  },
  cameraMinDistance: {
    label: 'Min distance',
    group: 'Camera',
    min: 1.2,
    max: 5,
    step: 0.05,
    help: 'Closest camera zoom distance.',
  },
  cameraMaxDistance: {
    label: 'Max distance',
    group: 'Camera',
    min: 5,
    max: 18,
    step: 0.1,
    help: 'Farthest camera zoom distance.',
  },
  cameraMinPitch: {
    label: 'Min pitch',
    group: 'Camera',
    min: 0.02,
    max: 0.7,
    step: 0.01,
    help: 'Lowest free-orbit pitch in radians.',
  },
  cameraMaxPitch: {
    label: 'Max pitch',
    group: 'Camera',
    min: 0.8,
    max: 1.55,
    step: 0.01,
    help: 'Highest free-orbit pitch in radians.',
  },
  cameraPanLimitX: {
    label: 'Pan limit X',
    group: 'Camera',
    min: 0.5,
    max: 4,
    step: 0.05,
    help: 'Left/right camera target clamp.',
  },
  cameraPanLimitZ: {
    label: 'Pan limit Z',
    group: 'Camera',
    min: 0.5,
    max: 5,
    step: 0.05,
    help: 'Forward/back camera target clamp.',
  },
};

const storageKey = 'paper-plane-interaction-tuning:v1';
const channelName = 'paper-plane-interaction-tuning';

let channel: BroadcastChannel | null = null;

export function loadInteractionTuning(): InteractionTuning {
  if (!hasBrowserStorage()) {
    return { ...interactionTuningDefaults };
  }

  try {
    return normalizeTuning(JSON.parse(window.localStorage.getItem(storageKey) ?? '{}'));
  } catch {
    return { ...interactionTuningDefaults };
  }
}

export function saveInteractionTuning(tuning: InteractionTuning): InteractionTuning {
  const normalized = normalizeTuning(tuning);
  if (hasBrowserStorage()) {
    window.localStorage.setItem(storageKey, JSON.stringify(normalized));
  }
  return normalized;
}

export function publishLocalInteractionTuning(tuning: InteractionTuning): void {
  getChannel()?.postMessage({ type: 'tuning:update', tuning });
}

export function subscribeLocalInteractionTuning(onUpdate: (tuning: InteractionTuning) => void): () => void {
  const broadcast = getChannel();
  const onMessage = (event: MessageEvent) => {
    if (event.data?.type === 'tuning:update') {
      onUpdate(normalizeTuning(event.data.tuning));
    }
  };
  const onStorage = (event: StorageEvent) => {
    if (event.key === storageKey && event.newValue) {
      onUpdate(normalizeTuning(JSON.parse(event.newValue)));
    }
  };

  broadcast?.addEventListener('message', onMessage);
  window.addEventListener('storage', onStorage);
  return () => {
    broadcast?.removeEventListener('message', onMessage);
    window.removeEventListener('storage', onStorage);
  };
}

export async function publishRemoteInteractionTuning(tuning: InteractionTuning): Promise<void> {
  const baseUrl = tuningServerBaseUrl();
  if (!baseUrl) {
    return;
  }

  await fetch(`${baseUrl}/tuning`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(saveInteractionTuning(tuning)),
  });
}

export function subscribeRemoteInteractionTuning(
  onUpdate: (tuning: InteractionTuning) => void,
  onStatus?: (status: string) => void,
): () => void {
  const baseUrl = tuningServerBaseUrl();
  if (!baseUrl || typeof EventSource === 'undefined') {
    onStatus?.('Remote tuning unavailable in this browser.');
    return () => undefined;
  }

  let closed = false;
  fetch(`${baseUrl}/tuning`)
    .then((response) => (response.ok ? response.json() : Promise.reject(new Error(`${response.status}`))))
    .then((next) => {
      if (!closed && hasTuningValue(next)) {
        onUpdate(normalizeTuning(next));
        onStatus?.('Remote tuning connected.');
      }
    })
    .catch(() => onStatus?.('Remote tuning relay not reachable.'));

  const events = new EventSource(`${baseUrl}/events`);
  events.addEventListener('tuning', (event) => {
    const next = JSON.parse((event as MessageEvent).data);
    if (hasTuningValue(next)) {
      onUpdate(normalizeTuning(next));
    }
  });
  events.addEventListener('open', () => onStatus?.('Remote tuning connected.'));
  events.addEventListener('error', () => onStatus?.('Remote tuning relay reconnecting.'));

  return () => {
    closed = true;
    events.close();
  };
}

export function resetInteractionTuning(): InteractionTuning {
  return saveInteractionTuning({ ...interactionTuningDefaults });
}

export function normalizeTuning(input: unknown): InteractionTuning {
  const source = isRecord(input) ? input : {};
  const next = { ...interactionTuningDefaults } as Record<InteractionTuningKey, number>;

  for (const key of Object.keys(interactionTuningDefaults) as InteractionTuningKey[]) {
    const value = Number(source[key]);
    const meta = interactionTuningMeta[key];
    next[key] = Number.isFinite(value) ? clamp(value, meta.min, meta.max) : interactionTuningDefaults[key];
  }

  if (next.foldDragRampEnd <= next.foldDragRampStart) {
    next.foldDragRampEnd = next.foldDragRampStart + 0.01;
  }
  if (next.cameraMaxDistance <= next.cameraMinDistance) {
    next.cameraMaxDistance = next.cameraMinDistance + 0.1;
  }
  if (next.cameraMaxPitch <= next.cameraMinPitch) {
    next.cameraMaxPitch = next.cameraMinPitch + 0.01;
  }

  return next as InteractionTuning;
}

function tuningServerBaseUrl(): string | null {
  if (typeof window === 'undefined' || !window.location.hostname) {
    return null;
  }
  const port = new URLSearchParams(window.location.search).get('tuningPort') ?? '5174';
  return `${window.location.protocol}//${window.location.hostname}:${port}`;
}

function getChannel(): BroadcastChannel | null {
  if (typeof BroadcastChannel === 'undefined') {
    return null;
  }
  channel ??= new BroadcastChannel(channelName);
  return channel;
}

function hasBrowserStorage(): boolean {
  return typeof window !== 'undefined' && Boolean(window.localStorage);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

function hasTuningValue(value: unknown): boolean {
  return isRecord(value) && Object.keys(interactionTuningDefaults).some((key) => key in value);
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}
