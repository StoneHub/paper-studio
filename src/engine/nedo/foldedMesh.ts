/**
 * Geometry bridge from `PaperEngine` rigid convex panels to a welded, subdivided,
 * manifold cloth mesh in SI meters for `nedo-web-sim@0.5.0` and external stage handoff.
 *
 * Coordinate contract (matches `PaperEngine.ts` and `trainer/src/nedo_paper/paper_mesh.py`):
 * - Flat A4 sheet lies in XZ (`y = 0`, `+Y` normal), world bounds `x in [-1, 1]`, `z in [-1.414, 1.414]`.
 * - Uniform physical scale: `WORLD_TO_METERS = 0.105` m/world-unit (`2.0 * 0.105 = 0.210 m` A4 width,
 *   `2.828 * 0.105 = 0.29694 m` ≈ `0.297 m` A4 height).
 * - Normalized Three.js TSL UVs: `u_tex = (uv[0] + 1) / 2`, `v_tex = (uv[1] + 1.414) / 2.828`.
 */

import type { Design, Panel, V3, Vertex } from '../PaperEngine';

export const A4_WIDTH_WORLD = 2.0;
export const A4_HEIGHT_WORLD = 2.828;
export const A4_WIDTH_METERS = 0.210;
export const A4_HEIGHT_METERS = 0.297;
export const WORLD_TO_METERS = A4_WIDTH_METERS / A4_WIDTH_WORLD; // 0.105 m / world unit
export const METERS_TO_WORLD = 1 / WORLD_TO_METERS;

export interface FoldedClothMesh {
  /** Welded vertex count. */
  readonly vertexCount: number;
  /** Triangle count. */
  readonly triangleCount: number;
  /** Rest folded positions in SI meters `[x0, y0, z0, ...]` (for `nedo-web-sim`). */
  readonly positionsMeters: Float32Array;
  /** Rest folded positions in Paper Studio local world units `[x0, y0, z0, ...]`. */
  readonly positionsWorld: Float32Array;
  /** Material coordinates in Paper Studio UV space `[-1..1, -1.414..1.414]` `[u0, v0, ...]`. */
  readonly materialUvs: Float32Array;
  /** Normalized Three.js TSL UVs `[0..1, 0..1]` `[u0, v0, ...]` preserving paper grain/fibers. */
  readonly renderUvs: Float32Array;
  /** Flat triangle indices `[i0, i1, i2, ...]`. */
  readonly triangles: Uint32Array;
  /** Boundary + crease line segment vertex-index pairs `[a0, b0, a1, b1, ...]` for crisp edge overlay. */
  readonly creaseEdges: Uint32Array;
  /** Anchored spine / base vertex indices for live flex preview. */
  readonly pinnedVertices: Uint32Array;
  /** Free outer wingtip / flap vertex indices sorted by distance from pin anchor (for flex impulse & testing). */
  readonly wingTipVertices: Uint32Array;
  /** Rest edge pairs `[u0, v0, ...]` and rest lengths in meters for strain telemetry. */
  readonly uniqueEdges: Uint32Array;
  readonly restEdgeLengthsMeters: Float32Array;
}

export interface FoldedGeometryHandoff {
  readonly format: 'paper-studio-folded-geometry';
  readonly version: 1;
  readonly design: Design;
  readonly progress: number;
  readonly gsm: number;
  readonly paper: string;
  readonly coordinateSystem: {
    readonly handedness: 'right-handed';
    readonly flatPlane: 'XZ';
    readonly flatNormal: '+Y';
    readonly worldToMeters: number;
    readonly metersToWorld: number;
    readonly uprightRollRad: number;
    readonly groupPositionWorld: readonly [number, number, number];
    readonly groupYawRad: number;
  };
  readonly vertexCount: number;
  readonly triangleCount: number;
  readonly positionsWorld: number[];
  readonly positionsMeters: number[];
  readonly renderUvs: number[];
  readonly triangles: number[];
  readonly creaseEdges: number[];
  readonly pinnedVertices: number[];
}

export interface BuildFoldedMeshOptions {
  /** Number of uniform 1-to-4 midpoint subdivision passes on triangles (default 2 -> ~250-450 verts on dart). */
  subdivisions?: number;
  /** Inter-layer spacing in Paper Studio world units applied to distinct stacked layers (default 0.0025). */
  layerSpacingWorld?: number;
  /** True when the model is in its upright posed dart/glider state (pins fuselage keel). */
  upright?: boolean;
}

const UV_EPS = 1e-5;
const UV_QUANT = 1e4;

function uvKey(u: number, v: number): string {
  const qu = Math.round(u * UV_QUANT);
  const qv = Math.round(v * UV_QUANT);
  return `${qu}:${qv}`;
}

function pointOnSegmentParam(
  px: number,
  py: number,
  ax: number,
  ay: number,
  bx: number,
  by: number,
): number | null {
  const dx = bx - ax;
  const dy = by - ay;
  const len2 = dx * dx + dy * dy;
  if (len2 < 1e-12) return null;
  const t = ((px - ax) * dx + (py - ay) * dy) / len2;
  if (t <= 1e-4 || t >= 1 - 1e-4) return null;
  const cx = ax + t * dx;
  const cy = ay + t * dy;
  return Math.hypot(px - cx, py - cy) < UV_EPS * 4 ? t : null;
}

function splitPolygonTJunctions(panel: Panel, allUvPoints: readonly [number, number][]): Vertex[] {
  const verts = panel.verts;
  const out: Vertex[] = [];
  for (let i = 0; i < verts.length; i++) {
    const a = verts[i];
    const b = verts[(i + 1) % verts.length];
    out.push(a);
    const splits: { t: number; uv: [number, number] }[] = [];
    for (const q of allUvPoints) {
      const t = pointOnSegmentParam(q[0], q[1], a.uv[0], a.uv[1], b.uv[0], b.uv[1]);
      if (t !== null) splits.push({ t, uv: q });
    }
    if (splits.length > 0) {
      splits.sort((x, y) => x.t - y.t);
      let prevT = 0;
      for (const s of splits) {
        if (s.t - prevT < 1e-4) continue;
        prevT = s.t;
        const p: V3 = [
          a.p[0] + (b.p[0] - a.p[0]) * s.t,
          a.p[1] + (b.p[1] - a.p[1]) * s.t,
          a.p[2] + (b.p[2] - a.p[2]) * s.t,
        ];
        out.push({ p, uv: [s.uv[0], s.uv[1]] });
      }
    }
  }
  return out;
}

function triUvSignedArea(
  u0: number, v0: number,
  u1: number, v1: number,
  u2: number, v2: number,
): number {
  return 0.5 * ((u1 - u0) * (v2 - v0) - (v1 - v0) * (u2 - u0));
}

function tri3DArea(pos: number[], i0: number, i1: number, i2: number): number {
  const ax = pos[i0 * 3], ay = pos[i0 * 3 + 1], az = pos[i0 * 3 + 2];
  const ux = pos[i1 * 3] - ax, uy = pos[i1 * 3 + 1] - ay, uz = pos[i1 * 3 + 2] - az;
  const wx = pos[i2 * 3] - ax, wy = pos[i2 * 3 + 1] - ay, wz = pos[i2 * 3 + 2] - az;
  return 0.5 * Math.hypot(uy * wz - uz * wy, uz * wx - ux * wz, ux * wy - uy * wx);
}

/**
 * Convert `PaperEngine.panels()` into a single-sheet welded, subdivided, manifold cloth mesh
 * validated for `nedo-web-sim@0.5.0` (`preserveRestCurvature: true`).
 */
export function buildFoldedClothMesh(
  panels: readonly Panel[],
  options: BuildFoldedMeshOptions = {},
): FoldedClothMesh {
  const subdivisions = Math.max(0, Math.min(3, options.subdivisions ?? 2));
  const layerSpacingWorld = options.layerSpacingWorld ?? 0.0025;

  // 1. Gather unique UV vertices across all panels for T-junction splitting
  const uvMap = new Map<string, [number, number]>();
  for (const panel of panels) {
    for (const v of panel.verts) {
      const k = uvKey(v.uv[0], v.uv[1]);
      if (!uvMap.has(k)) uvMap.set(k, [v.uv[0], v.uv[1]]);
    }
  }
  const allUvPoints = [...uvMap.values()];

  // 2. Weld vertices by quantized material UV (an uncut folded sheet is homeomorphic to a rectangle)
  const vertexIndexByUv = new Map<string, number>();
  const posSum: number[] = [];
  const uvArr: number[] = [];
  const layerSum: number[] = [];
  const layerCount: number[] = [];
  const baseTriangles: number[] = [];
  const creaseEdgeSet = new Set<string>();
  const creaseEdgesList: number[] = [];

  const getOrAddVertex = (v: Vertex, layer: number): number => {
    const k = uvKey(v.uv[0], v.uv[1]);
    const existing = vertexIndexByUv.get(k);
    if (existing !== undefined) {
      posSum[existing * 3] += v.p[0];
      posSum[existing * 3 + 1] += v.p[1];
      posSum[existing * 3 + 2] += v.p[2];
      layerSum[existing] += layer;
      layerCount[existing] += 1;
      return existing;
    }
    const idx = layerCount.length;
    vertexIndexByUv.set(k, idx);
    posSum.push(v.p[0], v.p[1], v.p[2]);
    uvArr.push(v.uv[0], v.uv[1]);
    layerSum.push(layer);
    layerCount.push(1);
    return idx;
  };

  for (const panel of panels) {
    const split = splitPolygonTJunctions(panel, allUvPoints);
    const ids: number[] = [];
    for (const v of split) {
      const idx = getOrAddVertex(v, panel.layer);
      if (ids.length === 0 || ids[ids.length - 1] !== idx) ids.push(idx);
    }
    if (ids.length > 1 && ids[0] === ids[ids.length - 1]) ids.pop();
    if (ids.length < 3) continue;

    // Track original panel boundary/crease edges
    for (let i = 0; i < ids.length; i++) {
      const a = ids[i];
      const b = ids[(i + 1) % ids.length];
      if (a === b) continue;
      const key = a < b ? `${a}:${b}` : `${b}:${a}`;
      if (!creaseEdgeSet.has(key)) {
        creaseEdgeSet.add(key);
        creaseEdgesList.push(a, b);
      }
    }

    // Fan triangulate convex panel with consistent UV orientation (+Y normal on flat sheet)
    const i0 = ids[0];
    for (let j = 1; j < ids.length - 1; j++) {
      let a = i0;
      let b = ids[j];
      let c = ids[j + 1];
      if (a === b || b === c || c === a) continue;
      const areaUv = triUvSignedArea(
        uvArr[a * 2], uvArr[a * 2 + 1],
        uvArr[b * 2], uvArr[b * 2 + 1],
        uvArr[c * 2], uvArr[c * 2 + 1],
      );
      if (Math.abs(areaUv) < 1e-7) continue;
      // In PaperEngine XZ flat sheet, cross((x1-x0,0,z1-z0),(x2-x0,0,z2-z0)).y = (z1-z0)*(x2-x0)-(x1-x0)*(z2-z0) = -2*areaUv
      if (areaUv > 0) {
        const tmp = b;
        b = c;
        c = tmp;
      }
      baseTriangles.push(a, b, c);
    }
  }

  // Average welded coordinates and add subtle layer separation matching StudioScene
  const vertsPos: number[] = new Array(posSum.length);
  for (let i = 0; i < layerCount.length; i++) {
    const inv = 1 / layerCount[i];
    const avgLayer = layerSum[i] * inv;
    vertsPos[i * 3] = posSum[i * 3] * inv;
    vertsPos[i * 3 + 1] = posSum[i * 3 + 1] * inv + avgLayer * layerSpacingWorld;
    vertsPos[i * 3 + 2] = posSum[i * 3 + 2] * inv;
  }

  // Filter any degenerate base triangles in 3D
  let triangles: number[] = [];
  for (let t = 0; t < baseTriangles.length; t += 3) {
    const a = baseTriangles[t], b = baseTriangles[t + 1], c = baseTriangles[t + 2];
    if (tri3DArea(vertsPos, a, b, c) > 1e-7) triangles.push(a, b, c);
  }
  let creaseEdges = creaseEdgesList;

  // 3. Global edge-keyed 1-to-4 midpoint subdivision (guarantees 0 T-junctions & manifold topology)
  for (let pass = 0; pass < subdivisions; pass++) {
    const midCache = new Map<string, number>();
    const getMid = (a: number, b: number): number => {
      const key = a < b ? `${a}:${b}` : `${b}:${a}`;
      const hit = midCache.get(key);
      if (hit !== undefined) return hit;
      const idx = vertsPos.length / 3;
      vertsPos.push(
        0.5 * (vertsPos[a * 3] + vertsPos[b * 3]),
        0.5 * (vertsPos[a * 3 + 1] + vertsPos[b * 3 + 1]),
        0.5 * (vertsPos[a * 3 + 2] + vertsPos[b * 3 + 2]),
      );
      uvArr.push(
        0.5 * (uvArr[a * 2] + uvArr[b * 2]),
        0.5 * (uvArr[a * 2 + 1] + uvArr[b * 2 + 1]),
      );
      midCache.set(key, idx);
      return idx;
    };

    const nextTris: number[] = [];
    for (let t = 0; t < triangles.length; t += 3) {
      const a = triangles[t], b = triangles[t + 1], c = triangles[t + 2];
      const ab = getMid(a, b);
      const bc = getMid(b, c);
      const ca = getMid(c, a);
      nextTris.push(a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca);
    }
    triangles = nextTris;

    // Subdivide tracked crease edge overlay so edge lines bend smoothly with the cloth
    const nextCreases: number[] = [];
    for (let e = 0; e < creaseEdges.length; e += 2) {
      const a = creaseEdges[e], b = creaseEdges[e + 1];
      const key = a < b ? `${a}:${b}` : `${b}:${a}`;
      const mid = midCache.get(key);
      if (mid !== undefined) nextCreases.push(a, mid, mid, b);
      else nextCreases.push(a, b);
    }
    creaseEdges = nextCreases;
  }

  // Compact unreferenced vertices (if any degenerate base triangles were dropped)
  const used = new Uint8Array(vertsPos.length / 3);
  for (const idx of triangles) used[idx] = 1;
  const remap = new Int32Array(used.length).fill(-1);
  let vertexCount = 0;
  for (let i = 0; i < used.length; i++) {
    if (used[i]) remap[i] = vertexCount++;
  }

  const positionsWorld = new Float32Array(vertexCount * 3);
  const positionsMeters = new Float32Array(vertexCount * 3);
  const materialUvs = new Float32Array(vertexCount * 2);
  const renderUvs = new Float32Array(vertexCount * 2);

  for (let old = 0; old < used.length; old++) {
    const n = remap[old];
    if (n < 0) continue;
    const x = vertsPos[old * 3];
    const y = vertsPos[old * 3 + 1];
    const z = vertsPos[old * 3 + 2];
    positionsWorld[n * 3] = x;
    positionsWorld[n * 3 + 1] = y;
    positionsWorld[n * 3 + 2] = z;
    positionsMeters[n * 3] = x * WORLD_TO_METERS;
    positionsMeters[n * 3 + 1] = y * WORLD_TO_METERS;
    positionsMeters[n * 3 + 2] = z * WORLD_TO_METERS;
    const u = uvArr[old * 2];
    const v = uvArr[old * 2 + 1];
    materialUvs[n * 2] = u;
    materialUvs[n * 2 + 1] = v;
    renderUvs[n * 2] = (u + 1) / 2;
    renderUvs[n * 2 + 1] = (v + 1.414) / 2.828;
  }

  const triOut = new Uint32Array(triangles.length);
  for (let i = 0; i < triangles.length; i++) triOut[i] = remap[triangles[i]];

  const creaseFiltered: number[] = [];
  for (let i = 0; i < creaseEdges.length; i += 2) {
    const a = remap[creaseEdges[i]];
    const b = remap[creaseEdges[i + 1]];
    if (a >= 0 && b >= 0 && a !== b) creaseFiltered.push(a, b);
  }
  const creaseOut = new Uint32Array(creaseFiltered);

  // 4. Identify pinned anchor vertices & outer wingtip vertices
  let minY = Infinity, maxY = -Infinity, maxX = -Infinity;
  for (let i = 0; i < vertexCount; i++) {
    const x = positionsWorld[i * 3];
    const y = positionsWorld[i * 3 + 1];
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    if (x > maxX) maxX = x;
  }
  const ySpan = maxY - minY;
  const isUprightFolded = options.upright ?? ySpan > 0.35;

  const pinnedList: number[] = [];
  const freeWithDist: { idx: number; dist: number }[] = [];

  if (isUprightFolded) {
    // Anchor the fuselage keel/spine strip (x near maxX=0, |y| near 0) so both wings flex freely
    const keelCutX = maxX - 0.125;
    const keelCutY = Math.max(0.06, 0.08 * ySpan);
    for (let i = 0; i < vertexCount; i++) {
      const x = positionsWorld[i * 3];
      const y = positionsWorld[i * 3 + 1];
      if (x >= keelCutX && Math.abs(y) <= keelCutY) {
        pinnedList.push(i);
      } else {
        freeWithDist.push({ idx: i, dist: Math.abs(y) });
      }
    }
  } else {
    // Flat / partially folded sheet: anchor the central strip near z = 0 or base edge
    for (let i = 0; i < vertexCount; i++) {
      const x = positionsWorld[i * 3];
      const y = positionsWorld[i * 3 + 1];
      if (Math.abs(x) <= 0.18 && Math.abs(y) <= 0.08) {
        pinnedList.push(i);
      } else {
        freeWithDist.push({ idx: i, dist: Math.hypot(x, y) });
      }
    }
  }
  // Safety fallback so mesh always has pinned anchors and free vertices
  if (pinnedList.length < 3) {
    const byCenter = Array.from({ length: vertexCount }, (_, idx) => ({
      idx,
      d: Math.hypot(positionsWorld[idx * 3] - maxX, positionsWorld[idx * 3 + 1]),
    })).sort((a, b) => a.d - b.d);
    const keep = Math.max(3, Math.floor(vertexCount * 0.1));
    pinnedList.length = 0;
    for (let i = 0; i < keep; i++) pinnedList.push(byCenter[i].idx);
    const pinSet = new Set(pinnedList);
    freeWithDist.length = 0;
    for (let i = 0; i < vertexCount; i++) {
      if (!pinSet.has(i)) freeWithDist.push({ idx: i, dist: Math.abs(positionsWorld[i * 3 + 1]) + Math.abs(positionsWorld[i * 3]) });
    }
  }

  // Interleave farthest +Y and -Y free vertices so wingtip loads stay symmetric on both wings
  const posSide = freeWithDist.filter(v => positionsWorld[v.idx * 3 + 1] >= 0).sort((a, b) => b.dist - a.dist);
  const negSide = freeWithDist.filter(v => positionsWorld[v.idx * 3 + 1] < 0).sort((a, b) => b.dist - a.dist);
  const interleaved: number[] = [];
  const maxSide = Math.max(posSide.length, negSide.length);
  for (let i = 0; i < maxSide; i++) {
    if (i < posSide.length) interleaved.push(posSide[i].idx);
    if (i < negSide.length) interleaved.push(negSide[i].idx);
  }
  const wingTipCount = Math.min(interleaved.length, Math.max(8, Math.floor(interleaved.length * 0.14)));
  const wingTipVertices = new Uint32Array(wingTipCount);
  for (let i = 0; i < wingTipCount; i++) wingTipVertices[i] = interleaved[i];

  // 5. Unique edges & rest lengths in meters (for fast strain telemetry)
  const edgeSeen = new Set<string>();
  const uniqueEdgesList: number[] = [];
  const restLenList: number[] = [];
  for (let t = 0; t < triOut.length; t += 3) {
    const tri = [triOut[t], triOut[t + 1], triOut[t + 2]];
    for (let k = 0; k < 3; k++) {
      const a = Math.min(tri[k], tri[(k + 1) % 3]);
      const b = Math.max(tri[k], tri[(k + 1) % 3]);
      const key = `${a}:${b}`;
      if (edgeSeen.has(key)) continue;
      edgeSeen.add(key);
      uniqueEdgesList.push(a, b);
      const dx = positionsMeters[b * 3] - positionsMeters[a * 3];
      const dy = positionsMeters[b * 3 + 1] - positionsMeters[a * 3 + 1];
      const dz = positionsMeters[b * 3 + 2] - positionsMeters[a * 3 + 2];
      restLenList.push(Math.hypot(dx, dy, dz));
    }
  }

  return {
    vertexCount,
    triangleCount: triOut.length / 3,
    positionsMeters,
    positionsWorld,
    materialUvs,
    renderUvs,
    triangles: triOut,
    creaseEdges: creaseOut,
    pinnedVertices: new Uint32Array(pinnedList),
    wingTipVertices,
    uniqueEdges: new Uint32Array(uniqueEdgesList),
    restEdgeLengthsMeters: new Float32Array(restLenList),
  };
}

export function computeEdgeStrainMetrics(
  mesh: FoldedClothMesh,
  currentPositionsMeters: Float32Array,
): { rmsPct: number; maxPct: number } {
  const edges = mesh.uniqueEdges;
  const rest = mesh.restEdgeLengthsMeters;
  const count = rest.length;
  if (count === 0) return { rmsPct: 0, maxPct: 0 };
  let sumSq = 0;
  let maxS = 0;
  for (let i = 0; i < count; i++) {
    const a = edges[i * 2];
    const b = edges[i * 2 + 1];
    const dx = currentPositionsMeters[b * 3] - currentPositionsMeters[a * 3];
    const dy = currentPositionsMeters[b * 3 + 1] - currentPositionsMeters[a * 3 + 1];
    const dz = currentPositionsMeters[b * 3 + 2] - currentPositionsMeters[a * 3 + 2];
    const cur = Math.hypot(dx, dy, dz);
    const l0 = Math.max(rest[i], 1e-8);
    const s = Math.abs(cur - l0) / l0;
    sumSq += s * s;
    if (s > maxS) maxS = s;
  }
  return {
    rmsPct: Math.sqrt(sumSq / count) * 100,
    maxPct: maxS * 100,
  };
}

export function computeWingDisplacementMm(
  mesh: FoldedClothMesh,
  currentPositionsMeters: Float32Array,
): { rmsMm: number; maxMm: number } {
  const tips = mesh.wingTipVertices;
  if (tips.length === 0) return { rmsMm: 0, maxMm: 0 };
  let sumSq = 0;
  let maxD = 0;
  for (let i = 0; i < tips.length; i++) {
    const v = tips[i];
    const dx = currentPositionsMeters[v * 3] - mesh.positionsMeters[v * 3];
    const dy = currentPositionsMeters[v * 3 + 1] - mesh.positionsMeters[v * 3 + 1];
    const dz = currentPositionsMeters[v * 3 + 2] - mesh.positionsMeters[v * 3 + 2];
    const d = Math.hypot(dx, dy, dz);
    sumSq += d * d;
    if (d > maxD) maxD = d;
  }
  return {
    rmsMm: Math.sqrt(sumSq / tips.length) * 1000,
    maxMm: maxD * 1000,
  };
}

/**
 * Minimal serializable geometry handoff for external stage consumers (e.g. `splat-tools`).
 */
export function exportFoldedGeometryHandoff(
  panels: readonly Panel[],
  meta: {
    design: Design;
    progress: number;
    gsm: number;
    paper: string;
    uprightRollRad: number;
    groupPositionWorld?: readonly [number, number, number];
    groupYawRad?: number;
    subdivisions?: number;
  },
): FoldedGeometryHandoff {
  const mesh = buildFoldedClothMesh(panels, {
    subdivisions: meta.subdivisions ?? 1,
    upright: Math.abs(meta.uprightRollRad) > 0.5,
  });
  return {
    format: 'paper-studio-folded-geometry',
    version: 1,
    design: meta.design,
    progress: meta.progress,
    gsm: meta.gsm,
    paper: meta.paper,
    coordinateSystem: {
      handedness: 'right-handed',
      flatPlane: 'XZ',
      flatNormal: '+Y',
      worldToMeters: WORLD_TO_METERS,
      metersToWorld: METERS_TO_WORLD,
      uprightRollRad: meta.uprightRollRad,
      groupPositionWorld: meta.groupPositionWorld ?? [0, 0.62, 0],
      groupYawRad: meta.groupYawRad ?? -0.4,
    },
    vertexCount: mesh.vertexCount,
    triangleCount: mesh.triangleCount,
    positionsWorld: Array.from(mesh.positionsWorld),
    positionsMeters: Array.from(mesh.positionsMeters),
    renderUvs: Array.from(mesh.renderUvs),
    triangles: Array.from(mesh.triangles),
    creaseEdges: Array.from(mesh.creaseEdges),
    pinnedVertices: Array.from(mesh.pinnedVertices),
  };
}
