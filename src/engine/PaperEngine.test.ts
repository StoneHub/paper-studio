import { test } from 'node:test';
import assert from 'node:assert/strict';
import { PaperEngine, area, rotate, recipe } from './PaperEngine';

for (const design of ['dart', 'glider'] as const) {
  test(`${design}: folds conserve the area of one uncut sheet through the full sequence`, () => {
    const engine = new PaperEngine(); engine.setDesign(design);
    for (let t = 0; t <= engine.folds.length; t += .125) {
      const panels = engine.panels(t);
      assert.ok(Math.abs(panels.reduce((sum, p) => sum + area(p), 0) - 5.656) < 1e-6, `world area at ${t}`);
      assert.ok(Math.abs(panels.reduce((sum, p) => sum + area(p, true), 0) - 5.656) < 1e-6, `material area at ${t}`);
      for (const panel of panels) assert.ok(Math.abs(area(panel) - area(panel, true)) < 1e-7, `individual panel stretch at ${t}`);
    }
  });
  test(`${design}: reversed scrubbing reconstructs identical geometry`, () => {
    const engine = new PaperEngine(); engine.setDesign(design);
    const before = JSON.stringify(engine.panels(1.37)); engine.panels(6); engine.panels(0);
    assert.equal(JSON.stringify(engine.panels(1.37)), before);
  });
}
test('points on a hinge stay fixed throughout a rotation', () => {
  for (const f of recipe('dart')) for (const angle of [0, .5, 2, Math.PI]) {
    const p: [number, number, number] = [(f.a[0] + f.b[0]) / 2, 0, (f.a[1] + f.b[1]) / 2];
    assert.ok(rotate(p, f, angle).every((n, i) => Math.abs(n - p[i]) < 1e-10));
  }
});
test('spring remains bounded and settles after a long frame', () => {
  const engine = new PaperEngine(); engine.seek(0, true); engine.seek(6);
  for (let i = 0; i < 500; i++) { engine.update(i === 12 ? 80 : 1 / 60); assert.ok(engine.progress >= 0 && engine.progress <= 6); }
  assert.ok(Math.abs(engine.progress - 6) < .0001);
});
test('custom crease bisects material, rejects non-intersecting lines, and round trips', () => {
  const engine = new PaperEngine(); engine.seek(0, true);
  assert.equal(engine.addFold([2, -1], [2, 1]), false);
  assert.equal(engine.addFold([0, -1.414], [0, 1.414]), true);
  assert.equal(engine.folds.length, 1);
  assert.ok(Math.abs(engine.panels(.5).reduce((s, p) => s + area(p), 0) - 5.656) < 1e-7);
  const save = engine.serialize(80, 'ivory'), restored = new PaperEngine(); restored.restore(JSON.parse(JSON.stringify(save)));
  assert.deepEqual(restored.panels(.5), engine.panels(.5));
});
test('invalid imports are rejected without changing the current document', () => {
  const engine = new PaperEngine(), before = JSON.stringify(engine.serialize(80, 'ivory'));
  const save = engine.serialize(80, 'ivory'); save.folds = [{ ...save.folds[0], a: [NaN, 0] }];
  assert.throws(() => engine.restore(save));
  assert.equal(JSON.stringify(engine.serialize(80, 'ivory')), before);
});
