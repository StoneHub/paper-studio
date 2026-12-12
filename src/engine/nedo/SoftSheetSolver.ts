/**
 * Reversible live paper-flex solver backed by `nedo-web-sim@0.5.0`.
 *
 * Keeps `PaperEngine` as the authoritative rigid-panel fold/UV/Document source of truth:
 * - Entering flex mode snapshots `PaperEngine.panels()` into a welded manifold cloth mesh.
 * - Live pointer drags and wing-flex impulses deform only the solver's preview mesh.
 * - Exiting flex mode disposes the `nedo-web-sim` world cleanly and restores canonical rendering.
 */

import type {
  ClothBody,
  ClothMaterial,
  SpringHandle,
  Vec3Tuple,
  World,
} from 'nedo-web-sim';
import type { Panel } from '../PaperEngine';
import {
  buildFoldedClothMesh,
  computeEdgeStrainMetrics,
  computeWingDisplacementMm,
  METERS_TO_WORLD,
  WORLD_TO_METERS,
  type FoldedClothMesh,
} from './foldedMesh';

export type FlexWeightPreset = 'trained' | 'stock';
export type FlexBackendKind = 'webgpu' | 'cpu-ref';

export const FLEX_WEIGHT_URLS: Record<FlexWeightPreset, string> = {
  trained: './nedo/nedo-paper-v1.fp16.nedw',
  stock: './nedo/nedo-2026-12-05.fp16.nedw',
};

export interface FlexMaterialParams {
  gsm: number;
  stiffness: number;
}

export interface SoftSheetInitOptions {
  panels: readonly Panel[];
  gsm: number;
  stiffness: number;
  /** Current model roll around local Z in radians (used to align gravity with the upright dart). */
  rollRad: number;
  weightPreset?: FlexWeightPreset;
  /** Optional raw `.nedw` bytes (bypasses `fetch`, used in Node tests). */
  weightsBytes?: Uint8Array;
  /** Preferred backend; defaults to `'webgpu'` with automatic `'cpu-ref'` fallback. */
  preferredBackend?: FlexBackendKind;
  subdivisions?: number;
  solverIterations?: number;
  fixedDt?: number;
}

export interface FlexTelemetry {
  active: boolean;
  backend: FlexBackendKind | 'off';
  weightPreset: FlexWeightPreset;
  fallbackReason: string | null;
  vertexCount: number;
  triangleCount: number;
  pinnedCount: number;
  stepCount: number;
  lastStepMs: number;
  edgeStrainRmsPct: number;
  edgeStrainMaxPct: number;
  wingDispRmsMm: number;
  wingDispMaxMm: number;
  finite: boolean;
  exploded: boolean;
  pulseSubstepsRemaining: number;
}

const weightCache = new Map<string, Uint8Array>();

export function computePaperClothMaterial(params: FlexMaterialParams): ClothMaterial {
  const gsm = Math.max(50, Math.min(200, params.gsm || 80));
  const stiffness = Math.max(20, Math.min(150, params.stiffness || 80));
  const stiffScale = 0.5 + (stiffness / 80) * 0.75; // 1.25 at default stiffness=80
  const triKe = Math.round((gsm / 80) * 1200 * stiffScale);
  const triKa = triKe * 2;
  const edgeKe = Number((((gsm / 80) ** 1.5) * 0.032 * stiffScale).toFixed(4));
  return {
    density: gsm * 1e-3,
    triKe,
    triKa,
    edgeKe,
    friction: 0.45,
    clothFriction: 0.45,
    dampingRate: 4.0,
  };
}

/** Map world-down `[0, -9.81, 0]` into `StudioScene.group` local coordinates for a given Z roll. */
export function localGravityForRoll(rollRad: number, g = 9.81): Vec3Tuple {
  return [-g * Math.sin(rollRad), -g * Math.cos(rollRad), 0];
}

let nedoModulePromise: Promise<typeof import('nedo-web-sim')> | null = null;

function loadNedoWebSim(): Promise<typeof import('nedo-web-sim')> {
  if (!nedoModulePromise) {
    nedoModulePromise = import('nedo-web-sim');
  }
  return nedoModulePromise;
}

export async function loadFlexWeights(preset: FlexWeightPreset): Promise<Uint8Array> {
  const url = FLEX_WEIGHT_URLS[preset];
  const cached = weightCache.get(url);
  if (cached) return cached;
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to fetch NeDO weights (${url}): HTTP ${response.status}`);
  }
  const bytes = new Uint8Array(await response.arrayBuffer());
  const { parseNedoWeights } = await loadNedoWebSim();
  // Validate header + CRC32 immediately before handing to WebGPU
  parseNedoWeights(bytes);
  weightCache.set(url, bytes);
  return bytes;
}

export class SoftSheetSolver {
  private world: World | null = null;
  private cloth: ClothBody | null = null;
  private meshData: FoldedClothMesh | null = null;
  private positionsWorld: Float32Array | null = null;
  private positionsMeters: Float32Array | null = null;
  private grabSpring: SpringHandle | null = null;
  private pulseSprings: SpringHandle[] = [];
  private pulseRemaining = 0;
  private stepping = false;
  private stepPromise: Promise<boolean> | null = null;
  private disposed = false;
  private materialParams: FlexMaterialParams = { gsm: 80, stiffness: 80 };
  private rollRad = 0;
  private fixedDt = 1 / 300;
  private solverIterations = 12;
  private weightPreset: FlexWeightPreset = 'trained';
  private backend: FlexBackendKind | 'off' = 'off';
  private fallbackReason: string | null = null;
  private lastStepMs = 0;
  private stepCount = 0;
  private edgeStrainRmsPct = 0;
  private edgeStrainMaxPct = 0;
  private wingDispRmsMm = 0;
  private wingDispMaxMm = 0;
  private finite = true;
  private exploded = false;

  get active(): boolean {
    return this.world !== null && this.cloth !== null && this.meshData !== null && !this.disposed;
  }

  get mesh(): FoldedClothMesh | null {
    return this.meshData;
  }

  get currentPositionsWorld(): Float32Array | null {
    return this.positionsWorld;
  }

  get currentPositionsMeters(): Float32Array | null {
    return this.positionsMeters;
  }

  get telemetry(): FlexTelemetry {
    return {
      active: this.active,
      backend: this.backend,
      weightPreset: this.weightPreset,
      fallbackReason: this.fallbackReason,
      vertexCount: this.meshData?.vertexCount ?? 0,
      triangleCount: this.meshData?.triangleCount ?? 0,
      pinnedCount: this.meshData?.pinnedVertices.length ?? 0,
      stepCount: this.stepCount,
      lastStepMs: this.lastStepMs,
      edgeStrainRmsPct: this.edgeStrainRmsPct,
      edgeStrainMaxPct: this.edgeStrainMaxPct,
      wingDispRmsMm: this.wingDispRmsMm,
      wingDispMaxMm: this.wingDispMaxMm,
      finite: this.finite,
      exploded: this.exploded,
      pulseSubstepsRemaining: this.pulseRemaining,
    };
  }

  async init(options: SoftSheetInitOptions): Promise<FlexTelemetry> {
    this.dispose();
    this.disposed = false;
    this.weightPreset = options.weightPreset ?? 'trained';
    this.materialParams = { gsm: options.gsm, stiffness: options.stiffness };
    this.rollRad = options.rollRad;
    this.fixedDt = options.fixedDt ?? 1 / 300;
    this.solverIterations = options.solverIterations ?? 12;
    this.fallbackReason = null;
    this.stepCount = 0;
    this.lastStepMs = 0;
    this.edgeStrainRmsPct = 0;
    this.edgeStrainMaxPct = 0;
    this.wingDispRmsMm = 0;
    this.wingDispMaxMm = 0;
    this.finite = true;
    this.exploded = false;

    const { createWorld, parseNedoWeights } = await loadNedoWebSim();
    const weights = options.weightsBytes ?? (await loadFlexWeights(this.weightPreset));
    parseNedoWeights(weights);

    const upright = Math.abs(Math.sin(this.rollRad)) > 0.5;
    const mesh = buildFoldedClothMesh(options.panels, {
      subdivisions: options.subdivisions ?? 2,
      upright,
    });

    const preferred = options.preferredBackend ?? 'webgpu';
    const gravity = localGravityForRoll(this.rollRad);

    let world: World;
    let activeBackend: FlexBackendKind = preferred;
    if (preferred === 'webgpu') {
      try {
        world = await createWorld({
          backend: 'webgpu',
          precision: 'auto',
          weights,
          gravity,
          fixedDt: this.fixedDt,
          solverIterations: this.solverIterations,
          initialization: 'inertial',
          contact: { dat: false, selfContact: false },
        });
        activeBackend = 'webgpu';
      } catch (err) {
        this.fallbackReason = err instanceof Error ? err.message : String(err);
        world = await createWorld({
          backend: 'cpu-ref',
          weights,
          gravity,
          fixedDt: this.fixedDt,
          solverIterations: this.solverIterations,
          initialization: 'inertial',
          contact: { dat: false, selfContact: false },
        });
        activeBackend = 'cpu-ref';
      }
    } else {
      world = await createWorld({
        backend: 'cpu-ref',
        weights,
        gravity,
        fixedDt: this.fixedDt,
        solverIterations: this.solverIterations,
        initialization: 'inertial',
        contact: { dat: false, selfContact: false },
      });
      activeBackend = 'cpu-ref';
    }

    if (this.disposed) {
      world.dispose();
      return this.telemetry;
    }

    const material = computePaperClothMaterial(this.materialParams);
    const cloth = world.addCloth({
      positions: mesh.positionsMeters,
      triangles: mesh.triangles,
      pinnedVertices: mesh.pinnedVertices,
      preserveRestCurvature: true,
      selfContact: false,
      material,
      label: 'paper-studio-folded-sheet',
    });

    this.world = world;
    this.cloth = cloth;
    this.meshData = mesh;
    this.backend = activeBackend;
    this.positionsMeters = new Float32Array(mesh.positionsMeters);
    this.positionsWorld = new Float32Array(mesh.positionsWorld);
    return this.telemetry;
  }

  setMaterial(params: FlexMaterialParams): void {
    this.materialParams = { ...params };
    if (this.cloth) {
      this.cloth.setMaterial(computePaperClothMaterial(this.materialParams));
    }
  }

  beginGrab(vertexIndex: number, targetWorld: readonly [number, number, number]): void {
    if (!this.world || !this.cloth || !this.meshData) return;
    if (vertexIndex < 0 || vertexIndex >= this.meshData.vertexCount) return;
    this.endGrab();
    const targetMeters: Vec3Tuple = [
      targetWorld[0] * WORLD_TO_METERS,
      targetWorld[1] * WORLD_TO_METERS,
      targetWorld[2] * WORLD_TO_METERS,
    ];
    this.grabSpring = this.world.addSpring({
      body: this.cloth,
      vertexIndex,
      target: targetMeters,
      stiffness: 180,
      radius: 0.028,
      damping: 0.8,
    });
  }

  moveGrab(targetWorld: readonly [number, number, number]): void {
    if (!this.grabSpring) return;
    this.grabSpring.setTarget([
      targetWorld[0] * WORLD_TO_METERS,
      targetWorld[1] * WORLD_TO_METERS,
      targetWorld[2] * WORLD_TO_METERS,
    ]);
  }

  endGrab(): void {
    if (this.grabSpring) {
      this.grabSpring.dispose();
      this.grabSpring = null;
    }
  }

  /**
   * Apply a repeatable symmetric upward wing-tip flex pulse for `holdSubsteps` physics substeps,
   * then release automatically so the wings spring back toward their folded rest dihedral.
   */
  pulseWingFlex(amplitudeMeters = 0.025, holdSubsteps = 20, stiffness = 120): void {
    if (!this.world || !this.cloth || !this.meshData) return;
    this.clearPulse();
    const mesh = this.meshData;
    const count = Math.min(8, mesh.wingTipVertices.length);
    // Upward direction in local coordinates is opposite local gravity
    const g = localGravityForRoll(this.rollRad, 1.0);
    const upX = -g[0];
    const upY = -g[1];
    const upZ = -g[2];
    for (let i = 0; i < count; i++) {
      const vid = mesh.wingTipVertices[i];
      const x0 = mesh.positionsMeters[vid * 3];
      const y0 = mesh.positionsMeters[vid * 3 + 1];
      const z0 = mesh.positionsMeters[vid * 3 + 2];
      const handle = this.world.addSpring({
        body: this.cloth,
        vertexIndex: vid,
        target: [
          x0 + upX * amplitudeMeters,
          y0 + upY * amplitudeMeters,
          z0 + upZ * amplitudeMeters,
        ],
        stiffness,
      });
      this.pulseSprings.push(handle);
    }
    this.pulseRemaining = Math.max(1, Math.round(holdSubsteps));
  }

  clearPulse(): void {
    for (const handle of this.pulseSprings) handle.dispose();
    this.pulseSprings = [];
    this.pulseRemaining = 0;
  }

  resetPose(): void {
    if (!this.cloth || !this.meshData) return;
    this.endGrab();
    this.clearPulse();
    this.cloth.reset();
    this.positionsMeters = new Float32Array(this.meshData.positionsMeters);
    this.positionsWorld = new Float32Array(this.meshData.positionsWorld);
    this.edgeStrainRmsPct = 0;
    this.edgeStrainMaxPct = 0;
    this.wingDispRmsMm = 0;
    this.wingDispMaxMm = 0;
    this.finite = true;
    this.exploded = false;
  }

  /** Step simulation by `substeps` and refresh world-unit positions + strain telemetry. */
  stepAndSync(substeps = 2): Promise<boolean> {
    if (!this.active || this.stepping || !this.world || !this.cloth || !this.meshData) {
      return Promise.resolve(false);
    }
    const world = this.world;
    const cloth = this.cloth;
    const mesh = this.meshData;
    this.stepping = true;
    const t0 = performance.now();
    const run = (async (): Promise<boolean> => {
      try {
        const n = Math.max(1, Math.min(8, Math.round(substeps)));
        for (let i = 0; i < n; i++) {
          if (this.disposed) return false;
          world.step(1);
          this.stepCount += 1;
          if (this.pulseRemaining > 0) {
            this.pulseRemaining -= 1;
            if (this.pulseRemaining === 0) this.clearPulse();
          }
        }
        let posMeters: Float32Array;
        try {
          posMeters = await cloth.readPositions();
        } catch (err) {
          if (this.disposed) return false;
          throw err;
        }
        if (this.disposed || !this.positionsWorld || !this.positionsMeters || this.meshData !== mesh) {
          return false;
        }

        let allFinite = true;
        let maxAbsMeters = 0;
        for (let i = 0; i < posMeters.length; i++) {
          const v = posMeters[i];
          if (!Number.isFinite(v)) {
            allFinite = false;
            break;
          }
          const av = Math.abs(v);
          if (av > maxAbsMeters) maxAbsMeters = av;
        }

        this.finite = allFinite;
        this.exploded = !allFinite || maxAbsMeters > 0.65;
        this.lastStepMs = performance.now() - t0;

        if (allFinite) {
          this.positionsMeters.set(posMeters);
          const strain = computeEdgeStrainMetrics(mesh, posMeters);
          const disp = computeWingDisplacementMm(mesh, posMeters);
          this.edgeStrainRmsPct = strain.rmsPct;
          this.edgeStrainMaxPct = strain.maxPct;
          this.wingDispRmsMm = disp.rmsMm;
          this.wingDispMaxMm = disp.maxMm;
          if (strain.rmsPct > 25) this.exploded = true;

          // Convert to Paper Studio world units (soft-bound only extreme blowups so Three.js bounding sphere stays valid)
          const maxVisualMeters = 1.2;
          for (let i = 0; i < posMeters.length; i++) {
            const clamped = Math.max(-maxVisualMeters, Math.min(maxVisualMeters, posMeters[i]));
            this.positionsWorld[i] = clamped * METERS_TO_WORLD;
          }
        }
        return allFinite;
      } finally {
        this.stepping = false;
        this.stepPromise = null;
      }
    })();
    this.stepPromise = run;
    return run;
  }

  dispose(): void {
    this.disposed = true;
    this.endGrab();
    this.clearPulse();
    const worldToDispose = this.world;
    const inflight = this.stepPromise;
    this.world = null;
    this.cloth = null;
    this.meshData = null;
    this.positionsMeters = null;
    this.positionsWorld = null;
    this.backend = 'off';
    if (worldToDispose) {
      if (inflight) {
        void inflight.catch(() => false).finally(() => worldToDispose.dispose());
      } else {
        worldToDispose.dispose();
      }
    }
  }
}
