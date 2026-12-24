#!/usr/bin/env node
/**
 * Drop-in compatibility & stiff-paper physics verification against `nedo-web-sim@0.5.0`.
 *
 * Usage:
 *   NEDO_WEB_SIM_PATH=/tmp/nedo-web-sim-inspect/package/dist/index.js \
 *     node scripts/verify_nedo_web_sim.mjs \
 *     assets/weights/nedo-2026-12-05.fp16.nedw \
 *     assets/weights/nedo-paper-v1.fp16.nedw \
 *     assets/weights/nedo-paper-v1.fp32.nedw
 */

import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const simModulePath =
  process.env.NEDO_WEB_SIM_PATH || "nedo-web-sim";
const simMod = await import(
  simModulePath.startsWith("/") || simModulePath.startsWith(".")
    ? pathToFileURL(path.resolve(simModulePath)).href
    : simModulePath
);

const {
  createWorld,
  parseNedoWeights,
  createClothGrid,
  NEDO_PARAM_COUNT,
  NEDO_WIDTH,
  NEDO_DEPTH,
} = simMod;

const weightPaths = process.argv.slice(2);
if (weightPaths.length === 0) {
  console.error("Usage: node scripts/verify_nedo_web_sim.mjs <weights1.nedw> [weights2.nedw ...]");
  process.exit(2);
}

function buildA4StiffPaperMesh() {
  // 0.210 x 0.297 m A4 sheet in XZ plane at y=0.002 m
  const grid = createClothGrid({
    width: 0.21,
    height: 0.297,
    segmentsX: 8,
    segmentsY: 10,
    center: [0, 0.002, 0],
    orientation: "xz",
  });
  const numVerts = grid.positions.length / 3;
  // Ensure sheet sits cleanly at y=0.002 regardless of createClothGrid default offset
  for (let i = 0; i < numVerts; i++) {
    grid.positions[i * 3 + 1] = 0.002;
  }
  const pinnedVertices = [];
  const grabVertices = [];
  for (let i = 0; i < numVerts; i++) {
    const z = grid.positions[i * 3 + 2];
    if (z <= -0.055) pinnedVertices.push(i);
    if (z >= 0.13) grabVertices.push(i);
  }
  return { grid, numVerts, pinnedVertices, grabVertices };
}

function computeMeshEdgeStrain(restPos, curPos, triangles) {
  const seen = new Set();
  const strains = [];
  for (let t = 0; t < triangles.length; t += 3) {
    const tri = [triangles[t], triangles[t + 1], triangles[t + 2]];
    for (let k = 0; k < 3; k++) {
      const a = Math.min(tri[k], tri[(k + 1) % 3]);
      const b = Math.max(tri[k], tri[(k + 1) % 3]);
      const key = `${a}:${b}`;
      if (seen.has(key)) continue;
      seen.add(key);
      const dx0 = restPos[b * 3] - restPos[a * 3];
      const dy0 = restPos[b * 3 + 1] - restPos[a * 3 + 1];
      const dz0 = restPos[b * 3 + 2] - restPos[a * 3 + 2];
      const l0 = Math.hypot(dx0, dy0, dz0);
      const dx = curPos[b * 3] - curPos[a * 3];
      const dy = curPos[b * 3 + 1] - curPos[a * 3 + 1];
      const dz = curPos[b * 3 + 2] - curPos[a * 3 + 2];
      const l = Math.hypot(dx, dy, dz);
      strains.push(Math.abs(l - l0) / Math.max(l0, 1e-8));
    }
  }
  let sumSq = 0;
  let maxS = 0;
  for (const s of strains) {
    sumSq += s * s;
    if (s > maxS) maxS = s;
  }
  return {
    rmsPct: Math.sqrt(sumSq / strains.length) * 100,
    maxPct: maxS * 100,
  };
}

const results = [];

for (const wPath of weightPaths) {
  const absPath = path.resolve(wPath);
  const raw = fs.readFileSync(absPath);
  const bytes = new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);

  // 1. Strict parser + CRC32 + architecture contract check
  const parsed = parseNedoWeights(bytes);
  if (
    parsed.width !== NEDO_WIDTH ||
    parsed.depth !== NEDO_DEPTH ||
    parsed.paramCount !== NEDO_PARAM_COUNT
  ) {
    throw new Error(
      `Architecture mismatch in ${wPath}: width=${parsed.width}, depth=${parsed.depth}, params=${parsed.paramCount}`
    );
  }

  // 2. End-to-end `nedo-web-sim@0.5.0` CPU reference world simulation on 100 gsm A4 stiff paper
  const world = await createWorld({
    backend: "cpu-ref",
    weights: bytes,
    gravity: [0, -9.81, 0],
    fixedDt: 1 / 300,
    solverIterations: 15,
    initialization: "inertial",
    contact: {
      dat: true,
      selfContact: true,
      clothContactRadius: 0.002,
      clothContactStiffness: 2000,
      bodyContactRadius: 0.002,
      bodyContactStiffness: 2000,
    },
  });

  world.addCollider({
    type: "plane",
    center: [0, 0, 0],
    normal: [0, 1, 0],
  });

  const { grid, numVerts, pinnedVertices, grabVertices } = buildA4StiffPaperMesh();
  const cloth = world.addCloth({
    positions: grid.positions,
    triangles: grid.triangles,
    pinnedVertices,
    material: {
      density: 0.1,        // 100 gsm
      triKe: 2000,         // ultra-stiff paper membrane
      triKa: 4000,
      edgeKe: 0.05,        // stiff paper bending
      friction: 0.45,
      clothFriction: 0.45,
      dampingRate: 2.0,
    },
    label: "a4-100gsm",
  });

  // Attach hinged-fold actuation springs along the moving short edge (z ≈ +0.1485 m)
  const springs = grabVertices.map((vid) => {
    const x0 = grid.positions[vid * 3];
    const y0 = grid.positions[vid * 3 + 1];
    const z0 = grid.positions[vid * 3 + 2];
    const handle = world.addSpring({
      body: cloth,
      vertexIndex: vid,
      target: [x0, y0, z0],
      stiffness: 150,
    });
    return { vid, x0, y0, z0, handle };
  });

  // Smoothly fold moving flap along circular arc around z=0 up to 135° over 30 substeps
  const numSteps = 30;
  const maxAngle = (Math.PI * 3) / 4;
  for (let step = 0; step < numSteps; step++) {
    const u = (step + 1) / numSteps;
    const phi = maxAngle * 0.5 * (1 - Math.cos(Math.PI * u));
    const cosA = Math.cos(phi);
    const sinA = Math.sin(phi);
    for (const s of springs) {
      // Rotate (x0, y0, z0) around X-axis at (0, 0.002, 0) lifting +Z toward +Y then -Z
      const dy = s.y0 - 0.002;
      const dz = s.z0;
      const ny = 0.002 + dy * cosA + dz * sinA;
      const nz = -dy * sinA + dz * cosA;
      s.handle.setTarget([s.x0, ny, nz]);
    }
    world.step(1);
  }

  const finalPos = await cloth.readPositions();
  let allFinite = true;
  let maxCoord = 0;
  for (let i = 0; i < finalPos.length; i++) {
    const v = finalPos[i];
    if (!Number.isFinite(v)) allFinite = false;
    maxCoord = Math.max(maxCoord, Math.abs(v));
  }
  const strain = computeMeshEdgeStrain(grid.positions, finalPos, grid.triangles);
  const stats = world.getStats();

  // Compute flap tip lift height (z >= 0.13 vertices mean Y)
  let meanTipY = 0;
  for (const vid of grabVertices) meanTipY += finalPos[vid * 3 + 1];
  meanTipY /= grabVertices.length;

  world.dispose();

  results.push({
    file: path.basename(wPath),
    version: parsed.version,
    dtype: parsed.dtype,
    bytes: bytes.byteLength,
    crc32: `0x${(parsed.payloadCrc32 >>> 0).toString(16).padStart(8, "0")}`,
    paramCount: parsed.paramCount,
    allFinite,
    maxCoordM: Number(maxCoord.toFixed(4)),
    edgeStrainRmsPct: Number(strain.rmsPct.toFixed(4)),
    edgeStrainMaxPct: Number(strain.maxPct.toFixed(4)),
    meanTipLiftM: Number(meanTipY.toFixed(4)),
    stepCount: stats.stepCount,
    finalPos,
  });
}

// Print summary table
console.log("\n=== nedo-web-sim@0.5.0 Drop-In Verification (100 gsm A4 Stiff Paper, 30 substeps x 15 iters) ===");
for (const r of results) {
  console.log(
    `${r.file.padEnd(32)} | v${r.version} ${r.dtype.padEnd(4)} | ${String(r.bytes).padStart(6)} B | crc=${r.crc32} ` +
      `| finite=${r.allFinite} | strain_rms=${r.edgeStrainRmsPct.toFixed(3)}% (max ${r.edgeStrainMaxPct.toFixed(2)}%) ` +
      `| tipY=${r.meanTipLiftM.toFixed(4)} m`
  );
  if (!r.allFinite) {
    throw new Error(`Non-finite simulation positions for ${r.file}`);
  }
}

// If both FP16 and FP32 variants of our paper checkpoint were supplied, verify FP16 vs FP32 parity inside nedo-web-sim
const paper16 = results.find((r) => r.file.includes("paper") && r.dtype === "fp16");
const paper32 = results.find((r) => r.file.includes("paper") && r.dtype === "fp32");
if (paper16 && paper32) {
  let maxDiff = 0;
  for (let i = 0; i < paper16.finalPos.length; i += 3) {
    const d = Math.hypot(
      paper16.finalPos[i] - paper32.finalPos[i],
      paper16.finalPos[i + 1] - paper32.finalPos[i + 1],
      paper16.finalPos[i + 2] - paper32.finalPos[i + 2]
    );
    if (d > maxDiff) maxDiff = d;
  }
  console.log(`\nFP32 vs FP16 max vertex delta inside nedo-web-sim@0.5.0: ${maxDiff.toExponential(3)} m`);
}
