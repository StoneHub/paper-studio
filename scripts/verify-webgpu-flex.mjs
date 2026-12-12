// End-to-end WebGPU live paper-flex verification on an actual folded dart:
// compares trained (nedo-paper-v1.fp16.nedw) vs stock (nedo-2026-12-05.fp16.nedw),
// tests live pointer wing drag, strict reversibility/undo, and WebGL->CPU fallback.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdir, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { chromium } from 'playwright';

const root = resolve(import.meta.dirname, '..');
const output = resolve(root, 'output/nedo-flex-verification');
await mkdir(output, { recursive: true });

const port = Number(process.env.PAPER_FLEX_PORT || 5196);
const baseUrl = `http://127.0.0.1:${port}/`;
const server = spawn(
  process.execPath,
  ['node_modules/vite/bin/vite.js', '--host', '127.0.0.1', '--port', String(port), '--strictPort'],
  { cwd: root, stdio: ['ignore', 'pipe', 'pipe'] },
);

let serverOutput = '';
server.stdout.on('data', d => (serverOutput += d));
server.stderr.on('data', d => (serverOutput += d));

const report = {
  status: 'running',
  checks: [],
  pageErrors: [],
  consoleErrors: [],
  metrics: {},
  screenshots: {},
};
const check = name => {
  report.checks.push(name);
  console.log(`PASS ${name}`);
};

let browser;
try {
  for (let i = 0; i < 100 && !serverOutput.includes('Local:'); i++) {
    if (server.exitCode !== null) throw new Error(`Vite failed: ${serverOutput}`);
    await new Promise(r => setTimeout(r, 50));
  }
  assert.ok(serverOutput.includes('Local:'), serverOutput);

  // Launch Chromium with real Metal WebGPU enabled on macOS
  browser = await chromium.launch({
    channel: 'chromium',
    headless: true,
    args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan,UseSkiaRenderer'],
    ...(process.env.CHROMIUM_EXECUTABLE_PATH && { executablePath: process.env.CHROMIUM_EXECUTABLE_PATH }),
  });
  report.browser = browser.version();

  const context = await browser.newContext({ viewport: { width: 1440, height: 1000 } });
  await context.route('https://fonts.googleapis.com/**', route => route.fulfill({ contentType: 'text/css', body: '' }));
  const page = await context.newPage();
  page.on('pageerror', err => report.pageErrors.push(err.message));
  page.on('console', msg => {
    if (msg.type() === 'error') report.consoleErrors.push(msg.text());
  });

  const waitReady = () => page.waitForFunction(() => window.studio && !document.getElementById('loading'));

  // 1. Boot Paper Studio with real WebGPU and seek to fully folded 7-fold dart
  await page.goto(baseUrl);
  await waitReady();
  const rendererBackend = await page.locator('#backend').textContent();
  report.metrics.rendererBackend = rendererBackend?.trim();
  assert.match(rendererBackend || '', /WebGPU/, `Expected WebGPU renderer, got: ${rendererBackend}`);

  await page.evaluate(() => {
    window.studio.engine.seek(window.studio.engine.folds.length, true);
    window.studio.scene.view(false);
  });
  await page.waitForTimeout(350);
  const docBefore = await page.evaluate(() => JSON.stringify(window.studio.engine.serialize(80, 'ivory')));
  const canonicalShot = resolve(output, '01-dart-canonical.png');
  await page.screenshot({ path: canonicalShot });
  report.screenshots.canonical = canonicalShot;
  check('booted real WebGPU renderer and captured canonical 7-fold dart');

  // 2. Enable Live flex (Trained nedo-paper-v1.fp16.nedw on WebGPU)
  await page.locator('#flex-mode').click();
  await page.waitForFunction(() => window.studio.scene.flexMode && window.studio.scene.flex.active);
  await page.waitForFunction(() => window.studio.scene.flex.telemetry.stepCount >= 12);
  const trainedIdle = await page.evaluate(() => window.studio.scene.flex.telemetry);
  report.metrics.trainedIdle = trainedIdle;
  assert.equal(trainedIdle.backend, 'webgpu', `Expected WebGPU flex backend, got ${trainedIdle.backend}`);
  assert.equal(trainedIdle.weightPreset, 'trained');
  assert.equal(trainedIdle.finite, true);
  assert.equal(trainedIdle.exploded, false);
  check('Live flex booted nedo-web-sim on real WebGPU with nedo-paper-v1.fp16.nedw');

  // 3. Real pointer wing-drag interaction on WebGPU
  const dragCoords = await page.evaluate(() => {
    const { scene } = window.studio;
    const mesh = scene.flex.mesh;
    const pos = scene.flex.currentPositionsWorld;
    const rect = scene.renderer.domElement.getBoundingClientRect();
    // Pick a free outer wingtip vertex and project it to viewport coordinates
    const vid = mesh.wingTipVertices[0];
    const pLocal = scene.camera.position.clone().set(pos[vid * 3], pos[vid * 3 + 1], pos[vid * 3 + 2]);
    const pWorld = scene.group.localToWorld(pLocal.clone());
    const ndc = pWorld.clone().project(scene.camera);
    const startX = rect.left + (ndc.x + 1) * rect.width / 2;
    const startY = rect.top + (1 - ndc.y) * rect.height / 2;
    return { vid, startX, startY, endX: startX - 35, endY: startY - 90 };
  });
  await page.mouse.move(dragCoords.startX, dragCoords.startY);
  await page.mouse.down();
  await page.mouse.move(dragCoords.endX, dragCoords.endY, { steps: 14 });
  await page.waitForTimeout(300);
  const trainedDrag = await page.evaluate(() => window.studio.scene.flex.telemetry);
  report.metrics.trainedPointerDrag = trainedDrag;
  const dragShot = resolve(output, '02-dart-webgpu-trained-drag.png');
  await page.screenshot({ path: dragShot });
  report.screenshots.trainedDrag = dragShot;
  await page.mouse.up();
  await page.waitForTimeout(450);
  const trainedAfterDrag = await page.evaluate(() => window.studio.scene.flex.telemetry);
  report.metrics.trainedAfterDrag = trainedAfterDrag;
  assert.equal(trainedDrag.finite, true);
  assert.equal(trainedDrag.exploded, false);
  assert.ok(trainedDrag.wingDispMaxMm > 5, `Expected live pointer drag displacement > 5 mm, got ${trainedDrag.wingDispMaxMm}`);
  assert.ok(trainedAfterDrag.edgeStrainRmsPct < 1.0, `Expected low post-drag strain, got ${trainedAfterDrag.edgeStrainRmsPct}%`);
  check('live WebGPU pointer wing drag flexed dart wing and recovered cleanly');

  // 4. Replayable Flex wings pulse on Trained (nedo-paper-v1.fp16.nedw) in WebGPU
  await page.locator('#flex-reset').click();
  await page.waitForTimeout(150);
  const baseStepsT = await page.evaluate(() => window.studio.scene.flex.telemetry.stepCount);
  await page.locator('#flex-impulse').click();
  await page.waitForFunction(b => window.studio.scene.flex.telemetry.stepCount >= b + 16, baseStepsT);
  const trainedPulseLoaded = await page.evaluate(() => window.studio.scene.flex.telemetry);
  const trainedFlexShot = resolve(output, '03-dart-webgpu-trained-pulse.png');
  await page.screenshot({ path: trainedFlexShot });
  report.screenshots.trainedPulse = trainedFlexShot;

  await page.waitForFunction(b => window.studio.scene.flex.telemetry.stepCount >= b + 46, baseStepsT);
  const trainedPulseRecovered = await page.evaluate(() => window.studio.scene.flex.telemetry);
  const trainedRecShot = resolve(output, '04-dart-webgpu-trained-recovered.png');
  await page.screenshot({ path: trainedRecShot });
  report.screenshots.trainedRecovered = trainedRecShot;
  report.metrics.trainedPulseLoaded = trainedPulseLoaded;
  report.metrics.trainedPulseRecovered = trainedPulseRecovered;
  assert.equal(trainedPulseRecovered.finite, true);
  assert.equal(trainedPulseRecovered.exploded, false);
  assert.ok(trainedPulseRecovered.edgeStrainRmsPct < 0.5, `Trained recovery strain too high: ${trainedPulseRecovered.edgeStrainRmsPct}%`);
  check('WebGPU trained wing-flex pulse stayed stiff and recovered cleanly');

  // 5. Switch to Stock (nedo-2026-12-05.fp16.nedw) in WebGPU and run the EXACT same pulse
  await page.locator('#flex-weights').selectOption('stock');
  await page.waitForFunction(
    () => window.studio.scene.flexMode && window.studio.scene.flex.active && window.studio.scene.flex.telemetry.weightPreset === 'stock',
  );
  await page.waitForTimeout(150);
  const baseStepsS = await page.evaluate(() => window.studio.scene.flex.telemetry.stepCount);
  await page.locator('#flex-impulse').click();
  await page.waitForFunction(b => window.studio.scene.flex.telemetry.stepCount >= b + 16, baseStepsS);
  const stockPulseLoaded = await page.evaluate(() => window.studio.scene.flex.telemetry);
  await page.waitForFunction(b => window.studio.scene.flex.telemetry.stepCount >= b + 46, baseStepsS);
  const stockPulseRecovered = await page.evaluate(() => window.studio.scene.flex.telemetry);
  const stockRecShot = resolve(output, '05-dart-webgpu-stock-recovered.png');
  await page.screenshot({ path: stockRecShot });
  report.screenshots.stockRecovered = stockRecShot;
  report.metrics.stockPulseLoaded = stockPulseLoaded;
  report.metrics.stockPulseRecovered = stockPulseRecovered;
  assert.ok(
    trainedPulseRecovered.edgeStrainRmsPct < stockPulseRecovered.edgeStrainRmsPct,
    `Expected WebGPU trained strain (${trainedPulseRecovered.edgeStrainRmsPct}%) < stock (${stockPulseRecovered.edgeStrainRmsPct}%)`,
  );
  check('WebGPU stock vs trained comparison confirmed trained superiority on live GPU');

  // 6. Verify strict reversibility (toggle off & undo leave canonical document intact)
  await page.locator('#flex-mode').click();
  await page.waitForFunction(() => !window.studio.scene.flexMode && !window.studio.scene.flex.active);
  const docAfter = await page.evaluate(() => JSON.stringify(window.studio.engine.serialize(80, 'ivory')));
  assert.equal(docAfter, docBefore, 'Canonical document mutated after entering/exiting Live flex!');

  // Re-enter flex and click Undo -> must exit flex cleanly and step canonical fold back by 1
  await page.locator('#flex-mode').click();
  await page.waitForFunction(() => window.studio.scene.flexMode && window.studio.scene.flex.active);
  await page.locator('#undo').click();
  await page.waitForFunction(() => !window.studio.scene.flexMode && window.studio.engine.target === 6);
  const handoffCheck = await page.evaluate(() => {
    const h = window.studio.exportHandoff();
    return { format: h.format, v: h.vertexCount, t: h.triangleCount, scale: h.coordinateSystem.worldToMeters };
  });
  report.metrics.handoffSample = handoffCheck;
  assert.equal(handoffCheck.format, 'paper-studio-folded-geometry');
  assert.equal(handoffCheck.scale, 0.105);
  check('Live flex toggle and Undo preserve canonical folds and exit cleanly');

  // 7. Verify WebGL renderer fallback cleanly uses CPU-ref flex backend without error
  const fallbackPage = await context.newPage();
  fallbackPage.on('pageerror', err => report.pageErrors.push(err.message));
  fallbackPage.on('console', msg => {
    if (msg.type() === 'error') report.consoleErrors.push(msg.text());
  });
  await fallbackPage.goto(`${baseUrl}?renderer=webgl`);
  await fallbackPage.waitForFunction(() => window.studio && !document.getElementById('loading'));
  await fallbackPage.locator('#flex-mode').click();
  await fallbackPage.waitForFunction(() => window.studio.scene.flexMode && window.studio.scene.flex.active);
  const fallbackTelemetry = await fallbackPage.evaluate(() => window.studio.scene.flex.telemetry);
  report.metrics.webglFallback = fallbackTelemetry;
  assert.equal(fallbackTelemetry.backend, 'cpu-ref');
  assert.equal(fallbackTelemetry.finite, true);
  await fallbackPage.locator('#flex-mode').click();
  await fallbackPage.close();
  check('WebGL fallback cleanly runs CPU-ref flex solver and restores canonical mode');

  assert.deepEqual(report.pageErrors, []);
  assert.deepEqual(report.consoleErrors, []);
  report.status = 'passed';
} catch (error) {
  report.status = 'failed';
  report.error = error instanceof Error ? error.stack : String(error);
  throw error;
} finally {
  await writeFile(resolve(output, 'report.json'), JSON.stringify(report, null, 2));
  await browser?.close();
  server.kill();
}
