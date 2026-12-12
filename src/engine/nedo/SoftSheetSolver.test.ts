import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { parseNedoWeights, validateClothMesh } from 'nedo-web-sim';
import { PaperEngine } from '../PaperEngine';
import {
  buildFoldedClothMesh,
  exportFoldedGeometryHandoff,
  WORLD_TO_METERS,
} from './foldedMesh';
import { SoftSheetSolver } from './SoftSheetSolver';

const ROOT = resolve(import.meta.dirname, '../../..');
const STOCK_PATH = resolve(ROOT, 'public/nedo/nedo-2026-12-05.fp16.nedw');
const TRAINED_PATH = resolve(ROOT, 'public/nedo/nedo-paper-v1.fp16.nedw');

function loadBytes(path: string): Uint8Array {
  const buf = readFileSync(path);
  return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
}

test('folded dart and glider meshes pass nedo-web-sim validateClothMesh and preserve UVs and SI scale', () => {
  const engine = new PaperEngine();
  // Flat sheet scale check
  engine.seek(0, true);
  const flatMesh = buildFoldedClothMesh(engine.panels(), { subdivisions: 1, upright: false });
  let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
  for (let i = 0; i < flatMesh.vertexCount; i++) {
    minX = Math.min(minX, flatMesh.positionsMeters[i * 3]);
    maxX = Math.max(maxX, flatMesh.positionsMeters[i * 3]);
    minZ = Math.min(minZ, flatMesh.positionsMeters[i * 3 + 2]);
    maxZ = Math.max(maxZ, flatMesh.positionsMeters[i * 3 + 2]);
  }
  assert.ok(Math.abs((maxX - minX) - 0.210) < 1e-4, `A4 width meters: ${maxX - minX}`);
  assert.ok(Math.abs((maxZ - minZ) - 0.29694) < 1e-3, `A4 height meters: ${maxZ - minZ}`);
  assert.equal(validateClothMesh(flatMesh.positionsMeters, flatMesh.triangles).valid, true);

  // Dart across fold states including default 6.65 and fully folded 7
  for (const progress of [4, 6.65, 7]) {
    engine.seek(progress, true);
    const mesh = buildFoldedClothMesh(engine.panels(), { subdivisions: 2, upright: progress >= 5 });
    const report = validateClothMesh(mesh.positionsMeters, mesh.triangles);
    assert.equal(report.valid, true, `dart progress=${progress} issues: ${JSON.stringify(report.issues)}`);
    assert.ok(mesh.pinnedVertices.length >= 3);
    assert.ok(mesh.wingTipVertices.length >= 8);
    for (let i = 0; i < mesh.renderUvs.length; i++) {
      assert.ok(mesh.renderUvs[i] >= -1e-4 && mesh.renderUvs[i] <= 1 + 1e-4, `UV out of range: ${mesh.renderUvs[i]}`);
    }
  }

  // Glider fully folded
  engine.setDesign('glider');
  engine.seek(engine.folds.length, true);
  const gliderMesh = buildFoldedClothMesh(engine.panels(), { subdivisions: 2, upright: true });
  assert.equal(validateClothMesh(gliderMesh.positionsMeters, gliderMesh.triangles).valid, true);
});

test('live flex preview is strictly reversible and never mutates PaperEngine folds, undo state, or UVs', async () => {
  const engine = new PaperEngine();
  engine.seek(engine.folds.length, true);
  const docBefore = JSON.stringify(engine.serialize(80, 'ivory'));
  const panelsBefore = JSON.stringify(engine.panels());

  const solver = new SoftSheetSolver();
  await solver.init({
    panels: engine.panels(),
    gsm: 80,
    stiffness: engine.stiffness,
    rollRad: -Math.PI / 2,
    weightPreset: 'trained',
    weightsBytes: loadBytes(TRAINED_PATH),
    preferredBackend: 'cpu-ref',
    subdivisions: 2,
  });

  solver.pulseWingFlex(0.025, 10, 120);
  await solver.stepAndSync(5);
  assert.equal(JSON.stringify(engine.serialize(80, 'ivory')), docBefore);
  assert.equal(JSON.stringify(engine.panels()), panelsBefore);

  solver.dispose();
  assert.equal(solver.active, false);
  assert.equal(JSON.stringify(engine.serialize(80, 'ivory')), docBefore);
  assert.equal(JSON.stringify(engine.panels()), panelsBefore);
});

test('replayable folded dart flex benchmark: trained nedo-paper-v1 outperforms stock nedo-2026-12-05', async () => {
  const stockBytes = loadBytes(STOCK_PATH);
  const trainedBytes = loadBytes(TRAINED_PATH);
  assert.equal(parseNedoWeights(stockBytes).paramCount, 113_574);
  assert.equal(parseNedoWeights(trainedBytes).paramCount, 113_574);

  const engine = new PaperEngine();
  engine.seek(engine.folds.length, true); // actual 7-fold dart
  const panels = engine.panels();

  async function runReplay(preset: 'stock' | 'trained', weightsBytes: Uint8Array) {
    const solver = new SoftSheetSolver();
    await solver.init({
      panels,
      gsm: 80,
      stiffness: 80,
      rollRad: -Math.PI / 2,
      weightPreset: preset,
      weightsBytes,
      preferredBackend: 'cpu-ref',
      subdivisions: 2,
      solverIterations: 12,
    });
    // Phase 1: 20 substeps of 2.5 cm symmetric upward wingtip flex
    solver.pulseWingFlex(0.025, 20, 120);
    for (let i = 0; i < 10; i++) await solver.stepAndSync(2);
    const loaded = solver.telemetry;

    // Phase 2: 26 substeps of free springback recovery after release
    for (let i = 0; i < 13; i++) await solver.stepAndSync(2);
    const recovered = solver.telemetry;
    solver.dispose();
    return { loaded, recovered };
  }

  const stock = await runReplay('stock', stockBytes);
  const trained = await runReplay('trained', trainedBytes);

  // Trained checkpoint flexes cleanly under load and springs back stiffly without instability
  assert.equal(trained.loaded.finite, true);
  assert.equal(trained.recovered.finite, true);
  assert.equal(trained.recovered.exploded, false);
  assert.ok(trained.loaded.wingDispMaxMm >= 10, `expected visible flex under load, got ${trained.loaded.wingDispMaxMm} mm`);
  assert.ok(trained.recovered.edgeStrainRmsPct < 0.5, `expected stiff recovery strain < 0.5%, got ${trained.recovered.edgeStrainRmsPct}%`);
  assert.ok(
    trained.recovered.wingDispRmsMm < trained.loaded.wingDispRmsMm,
    `expected wings to spring back after release (${trained.recovered.wingDispRmsMm} < ${trained.loaded.wingDispRmsMm})`,
  );

  // Trained dramatically beats stock on post-release recovery stability & stretch strain
  assert.ok(
    trained.recovered.edgeStrainRmsPct < stock.recovered.edgeStrainRmsPct,
    `expected trained recovery strain (${trained.recovered.edgeStrainRmsPct}%) < stock (${stock.recovered.edgeStrainRmsPct}%)`,
  );
  assert.ok(
    trained.recovered.wingDispMaxMm < stock.recovered.wingDispMaxMm,
    `expected trained recovery max disp (${trained.recovered.wingDispMaxMm} mm) < stock (${stock.recovered.wingDispMaxMm} mm)`,
  );
});

test('exportFoldedGeometryHandoff emits consistent world and SI meter coordinates for stage handoff', () => {
  const engine = new PaperEngine();
  engine.seek(engine.folds.length, true);
  const handoff = exportFoldedGeometryHandoff(engine.panels(), {
    design: engine.design,
    progress: engine.progress,
    gsm: 80,
    paper: 'ivory',
    uprightRollRad: -Math.PI / 2,
  });
  assert.equal(handoff.format, 'paper-studio-folded-geometry');
  assert.equal(handoff.version, 1);
  assert.equal(handoff.coordinateSystem.worldToMeters, WORLD_TO_METERS);
  assert.equal(handoff.positionsWorld.length, handoff.vertexCount * 3);
  assert.equal(handoff.positionsMeters.length, handoff.vertexCount * 3);
  assert.equal(handoff.renderUvs.length, handoff.vertexCount * 2);
  assert.equal(handoff.triangles.length, handoff.triangleCount * 3);
  for (let i = 0; i < handoff.positionsWorld.length; i++) {
    assert.ok(Math.abs(handoff.positionsMeters[i] - handoff.positionsWorld[i] * WORLD_TO_METERS) < 1e-6);
  }
});
