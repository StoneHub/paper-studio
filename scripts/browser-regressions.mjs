// Isolated synthetic documents only. Run against Vite so the existing DEV inspection hook is available.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { chromium } from 'playwright';

const root = resolve(import.meta.dirname, '..'), output = resolve(root, 'output/document-regressions');
await mkdir(output, { recursive: true });
const port = Number(process.env.PAPER_BROWSER_PORT || 5195), url = `http://127.0.0.1:${port}/?renderer=webgl`;
const server = spawn(process.execPath, ['node_modules/vite/bin/vite.js', '--host', '127.0.0.1', '--port', String(port), '--strictPort'], { cwd: root, stdio: ['ignore', 'pipe', 'pipe'] });
let serverOutput = ''; server.stdout.on('data', data => serverOutput += data); server.stderr.on('data', data => serverOutput += data);
const report = { base: '34fb7a984a1a5bff00881b7fbe512119a915a58d', status: 'running', checks: [], pageErrors: [], consoleErrors: [] };
const check = name => { report.checks.push(name); console.log(`PASS ${name}`); };
await writeFile(resolve(output, 'report.json'), JSON.stringify(report, null, 2));
let browser;
try {
  for (let attempt = 0; attempt < 100 && !serverOutput.includes('Local:'); attempt++) {
    if (server.exitCode !== null) throw new Error(`Vite failed: ${serverOutput}`);
    await new Promise(resolve => setTimeout(resolve, 50));
  }
  assert.ok(serverOutput.includes('Local:'), serverOutput);
  browser = await chromium.launch({ channel: 'chromium', headless: true, ...(process.env.CHROMIUM_EXECUTABLE_PATH && { executablePath: process.env.CHROMIUM_EXECUTABLE_PATH }) });
  report.browser = browser.version();
  const context = await browser.newContext({ viewport: { width: 1440, height: 1000 }, acceptDownloads: true });
  // Remote fonts are unrelated to the document tests; use the app's documented local fallback.
  await context.route('https://fonts.googleapis.com/**', route => route.fulfill({ contentType: 'text/css', body: '' }));
  const page = await context.newPage();
  page.on('pageerror', error => report.pageErrors.push(error.message));
  page.on('console', message => { if (message.type() === 'error') report.consoleErrors.push(message.text()); });
  const ready = async () => { await page.waitForFunction(() => window.studio && !document.getElementById('loading')); };
  const open = async document => {
    await page.locator('#toast').evaluate(toast => { toast.textContent = ''; });
    await page.locator('#import-file').setInputFiles({ name: 'synthetic-design.json', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify(document)) });
    await page.waitForFunction(() => document.getElementById('toast').textContent === 'Design opened.');
  };
  const stored = () => page.evaluate(() => localStorage.getItem('paper-studio-v1'));
  const document = {
    format: 'paper-studio', version: 2, design: 'dart', stiffness: 80, gsm: 120, paper: 'sage', progress: .5,
    folds: [{ name: 'Your crease ordinary', hint: 'A literal hint', a: [0, -1.414], b: [0, 1.414], side: -1, angle: Math.PI }],
  };
  await page.goto(url); await ready();
  assert.match(await page.locator('#backend').textContent(), /WebGL/);
  const harmless = "document.documentElement.dataset.paperMarker='executed'";
  const entities = [...harmless].map(char => `&#${char.codePointAt(0)};`).join('');
  const name = `Your crease <svg onload="${entities}"></svg>`, hint = '<img src=x onerror="literal-only">';
  await open({ ...document, folds: [{ ...document.folds[0], name, hint }] });
  assert.equal(await page.locator('#crease-options .tiny-label').textContent(), name.toUpperCase());
  assert.equal(await page.locator('#step-name').textContent(), name);
  assert.equal(await page.locator('#step-hint').textContent(), hint);
  assert.equal(await page.locator('#crease-options svg, #step-hint img').count(), 0);
  assert.equal(await page.evaluate(() => document.documentElement.dataset.paperMarker), undefined);
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
  await page.screenshot({ path: resolve(output, 'literal-import.png') });
  await page.setViewportSize({ width: 390, height: 844 });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
  await page.screenshot({ path: resolve(output, 'literal-import-mobile.png'), fullPage: true });
  await page.setViewportSize({ width: 1440, height: 1000 });
  check('entity-encoded imported names and hints render literally without handler execution');

  await open(document);
  await page.locator('#crease-options [data-flip]').click();
  await page.locator('#crease-options .angle input').evaluate(input => { input.value = '90'; input.dispatchEvent(new Event('input', { bubbles: true })); input.dispatchEvent(new Event('change', { bubbles: true })); });
  await page.waitForFunction(() => Math.abs(window.studio.engine.folds[0].angle) === Math.PI / 2);
  check('ordinary custom crease side and angle controls still work');
  await page.locator('#crease-options [data-remove]').click();
  await page.waitForFunction(() => window.studio.engine.folds.length === 0);
  assert.equal(await page.locator('#step-count').textContent(), 'FLAT SHEET');
  assert.equal(await page.locator('#angle').textContent(), '0°');
  assert.equal(await page.locator('#model-name').textContent(), 'Blank sheet');
  assert.match(await page.locator('#stage-note').textContent(), /Draw a crease/);
  for (const id of ['progress', 'play', 'undo', 'next']) assert.equal(await page.locator(`#${id}`).isDisabled(), true, id);
  assert.equal(await page.locator('#custom-crease').isEnabled(), true);
  assert.equal(await page.locator('#progress').evaluate(input => input.style.getPropertyValue('--progress')), '0%');
  await page.locator('body').click({ position: { x: 1, y: 1 } });
  await page.keyboard.press('Space'); await page.keyboard.press('ArrowRight');
  await page.locator('#tunnel-mode').click(); await page.locator('#studio-mode').click();
  assert.equal(await page.locator('#play').isDisabled(), true);
  await page.waitForFunction(() => JSON.parse(localStorage.getItem('paper-studio-v1') || '{}').folds?.length === 0);
  await page.reload(); await ready();
  assert.equal(await page.evaluate(() => window.studio.engine.folds.length), 0);
  assert.equal(await page.locator('#step-count').textContent(), 'FLAT SHEET');
  await page.screenshot({ path: resolve(output, 'empty-sheet.png') });
  check('sole-crease removal, zero-fold controls, autosave and reload leave a usable flat sheet');

  await page.locator('#custom-crease').click();
  const points = await page.evaluate(() => {
    const { scene } = window.studio, rect = scene.renderer.domElement.getBoundingClientRect();
    return [-1.3, 1.3].map(z => {
      const point = scene.group.localToWorld(scene.camera.position.clone().set(0, 0, z)).project(scene.camera);
      return { x: rect.left + (point.x + 1) * rect.width / 2, y: rect.top + (1 - point.y) * rect.height / 2 };
    });
  });
  await page.mouse.move(points[0].x, points[0].y); await page.mouse.down();
  await page.mouse.move(points[1].x, points[1].y, { steps: 12 }); await page.mouse.up();
  await page.waitForFunction(() => window.studio.engine.folds.length === 1);
  assert.equal(await page.locator('#play').isEnabled(), true);
  const downloadEvent = page.waitForEvent('download'); await page.locator('#export').click();
  const download = await downloadEvent, exported = JSON.parse(await readFile(await download.path(), 'utf8'));
  assert.equal(exported.folds.length, 1); assert.equal(exported.paper, 'sage'); assert.equal(exported.gsm, 120);
  await open(exported); await page.screenshot({ path: resolve(output, 'recreated-sheet.png') });
  check('pointer drawing after an empty-sheet reload creates a new crease that exports and reopens');

  const beforeBounds = await page.evaluate(() => JSON.stringify(window.studio.engine.serialize(120, 'sage')));
  await page.evaluate(() => window.studio.scene.onCrease([0, -4], [0, 4]));
  assert.match(await page.locator('#toast').textContent(), /endpoints/);
  assert.equal(await page.evaluate(() => JSON.stringify(window.studio.engine.serialize(120, 'sage'))), beforeBounds);
  check('unsupported long endpoint edits show a reason and leave the document unchanged');

  const raw = '{"format":"paper-studio","version":999,"untrusted":"<svg onload=alert(1)>"}';
  await page.evaluate(raw => localStorage.setItem('paper-studio-v1', raw), raw);
  await page.reload(); await ready();
  assert.match(await page.locator('.local-note').textContent(), /could not be recovered.*paused/);
  assert.equal(await page.locator('#recovery-actions').isVisible(), true);
  await page.locator('#new-sheet').click();
  await page.waitForTimeout(900); assert.equal(await stored(), raw);
  const recoveryEvent = page.waitForEvent('download'); await page.locator('#download-recovery').click();
  const recovery = await recoveryEvent; assert.equal(await readFile(await recovery.path(), 'utf8'), raw);
  page.once('dialog', dialog => dialog.dismiss()); await page.locator('#resume-autosave').click();
  assert.equal(await stored(), raw); assert.equal(await page.locator('#recovery-actions').isVisible(), true);
  await page.evaluate(() => { window.originalSetItem = Storage.prototype.setItem; Storage.prototype.setItem = function() { throw new DOMException('Synthetic full storage', 'QuotaExceededError'); }; });
  page.once('dialog', dialog => dialog.accept()); await page.locator('#resume-autosave').click();
  assert.equal(await stored(), raw); assert.equal(await page.locator('#recovery-actions').isVisible(), true);
  await page.evaluate(() => { Storage.prototype.setItem = window.originalSetItem; });
  await page.screenshot({ path: resolve(output, 'recovery-warning.png') });
  page.once('dialog', dialog => { assert.match(dialog.message(), /Replace the unrecovered browser save/); return dialog.accept(); });
  await page.locator('#resume-autosave').click();
  assert.equal(await page.locator('#recovery-actions').isVisible(), false);
  assert.equal(JSON.parse(await stored()).version, 2);
  await page.reload(); await ready(); assert.equal(await page.locator('#recovery-actions').isVisible(), false);
  check('failed recovery preserves and downloads raw data; cancel and storage failures preserve it; explicit replacement resumes recovery');
  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({ path: resolve(output, 'mobile-sheet.png'), fullPage: true });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
  assert.deepEqual(report.pageErrors, []); assert.deepEqual(report.consoleErrors, []);
  check('desktop and mobile browser flows finish with zero page or console errors');
  report.status = 'passed';
} catch (error) { report.status = 'failed'; report.error = error.stack; throw error; }
finally {
  await writeFile(resolve(output, 'report.json'), JSON.stringify(report, null, 2));
  await browser?.close(); server.kill();
}
