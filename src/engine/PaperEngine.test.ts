import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { PaperEngine, area, rotate, recipe, flaps, MAX_FOLDS, MAX_COORDINATE, type Panel, type Vertex } from './PaperEngine';

const SHEET_AREA = 5.656;
const total = (panels: Panel[], material = false) => panels.reduce((sum, p) => sum + area(p.verts, material), 0);
const round = (n: number) => Math.round(n * 1e5) / 1e5 + 0;
/** Order-independent geometry key: rounded vertices, each polygon rotated to its smallest vertex, polygons sorted. */
function canonical(panels: Panel[]) {
  return panels.map(panel => {
    const verts = panel.verts.map(v => ({ p: v.p.map(round), uv: v.uv.map(round) })), keys = verts.map(v => JSON.stringify(v));
    let start = 0; for (let i = 1; i < keys.length; i++) if (keys[i] < keys[start]) start = i;
    return [...verts.slice(start), ...verts.slice(0, start)];
  }).sort((a, b) => JSON.stringify(a) < JSON.stringify(b) ? -1 : 1);
}
const golden = JSON.parse(readFileSync(new URL('./fixtures/recipe-golden.json', import.meta.url), 'utf8'));

for (const design of ['dart', 'glider'] as const) {
  test(`${design}: folds conserve the area of one uncut sheet through the full sequence`, () => {
    const engine = new PaperEngine(); engine.setDesign(design);
    for (let t = 0; t <= engine.folds.length; t += .125) {
      const panels = engine.panels(t);
      assert.ok(Math.abs(total(panels) - SHEET_AREA) < 1e-6, `world area at ${t}`);
      assert.ok(Math.abs(total(panels, true) - SHEET_AREA) < 1e-6, `material area at ${t}`);
      for (const panel of panels) assert.ok(Math.abs(area(panel.verts) - area(panel.verts, true)) < 1e-7, `individual panel stretch at ${t}`);
    }
  });
  test(`${design}: reversed scrubbing reconstructs identical geometry`, () => {
    const engine = new PaperEngine(); engine.setDesign(design);
    const before = JSON.stringify(engine.panels(1.37)); engine.panels(6); engine.panels(0);
    assert.equal(JSON.stringify(engine.panels(1.37)), before);
  });
  test(`${design}: layer-based flap selection reproduces the recorded recipe geometry`, () => {
    const engine = new PaperEngine(); engine.setDesign(design);
    for (const [step, expected] of Object.entries(golden[design])) assert.deepEqual(canonical(engine.panels(Number(step))), expected, `geometry at step ${step}`);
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
test('a flat fold stacks the lifted half on top, reversed, and the wing fold lifts exactly the top half', () => {
  const engine = new PaperEngine(); engine.setDesign('dart');
  const layer = (panels: Panel[], uv: [number, number]) => panels.find(p => p.verts.some(v => Math.abs(v.uv[0] - uv[0]) < 1e-9 && Math.abs(v.uv[1] - uv[1]) < 1e-9))!.layer;
  const half = engine.panels(5);
  assert.equal(engine.layerCount(5), 8);
  assert.ok(layer(half, [1, 1.414]) > layer(half, [-1, 1.414]), 'the right half lands above the left half');
  const wing = engine.flapGroups(5);
  assert.equal(wing.length, 2, 'the fuselage fold offers a top flap and the whole stack');
  assert.equal(wing[0].layers, 4, 'the top flap is the four right-hand layers');
  assert.equal(engine.layerCount(7), 8, 'the finished fuselage is eight layers deep; the wings are no longer flat');
});
test('a crease across an earlier spine can only lift the whole stack, a parallel crease offers the top flap', () => {
  const engine = new PaperEngine(); engine.setDesign('dart'); engine.seek(0, true);
  assert.deepEqual(engine.addFold([0, -1.414], [0, 1.414]).length, 1, 'a fresh sheet has one flap');
  engine.seek(1, true);
  assert.ok(engine.isFlat());
  const across = engine.addFold([-1, .5], [1, .5]);
  assert.equal(typeof across, 'object'); assert.equal((across as unknown[]).length, 1, 'crossing the spine must carry both layers');
  engine.seek(1, true);
  const parallel = engine.addFold([-.6, -1.414], [-.6, 1.414]);
  assert.equal((parallel as unknown[]).length, 2, 'parallel to the spine the top layer can lift alone');
  assert.equal(engine.folds.length, 2);
  assert.equal(engine.layerCount(2), 4, 'whole stack: four layers');
  engine.retune({ flap: 1 });
  assert.equal(engine.layerCount(2), 3, 'top flap only: three layers');
  assert.ok(Math.abs(total(engine.panels(2)) - SHEET_AREA) < 1e-6);
  engine.retune({ flip: true });
  assert.equal(engine.folds[1].side, -1, 'flipping lifts the spine side instead'); assert.equal(engine.folds[1].flap, undefined);
  engine.removeLast();
  assert.equal(engine.folds.length, 1);
});
test('the lifted side lands under the stack for a mountain fold', () => {
  const sheet: Panel = { verts: [[-1, -1], [-1, 1], [1, 1], [1, -1]].map(([x, z]) => ({ p: [x, 0, z], uv: [x, z] }) as Vertex), layer: 0 };
  const valley = flaps([sheet], { name: '', hint: '', a: [0, -1], b: [0, 1], side: -1, angle: Math.PI });
  const mountain = flaps([sheet], { name: '', hint: '', a: [0, -1], b: [0, 1], side: -1, angle: -Math.PI });
  assert.equal(valley.groups.length, 1); assert.equal(mountain.groups.length, 1);
  const engine = new PaperEngine(); engine.seek(0, true); engine.addFold([0, -1.414], [0, 1.414]); engine.retune({ flip: true });
  const panels = engine.panels(1), lifted = panels.find(p => p.verts.some(v => v.uv[0] < -.99))!, base = panels.find(p => p.verts.some(v => v.uv[0] > .99))!;
  assert.ok(lifted.layer > base.layer);
});
test('a grabbed material point follows the crease and lands where the fold puts it', () => {
  const engine = new PaperEngine(); engine.setDesign('dart'); engine.seek(0, true);
  assert.equal(engine.grab([-.9, -1.3]), null, 'the left corner is not part of the first fold');
  const grab = engine.grab([.9, -1.3])!;
  assert.equal(grab.index, 0);
  assert.deepEqual(grab.path(0).map(round), [.9, 0, -1.3]);
  const folded = engine.panels(1).find(p => p.verts.some(v => Math.abs(v.uv[0] - 1) < 1e-9 && Math.abs(v.uv[1] + 1.414) < 1e-9))!;
  const cornerAfter = folded.verts.find(v => Math.abs(v.uv[0] - 1) < 1e-9 && Math.abs(v.uv[1] + 1.414) < 1e-9)!.p;
  const landed = engine.grab([1, -1.414])!.path(1);
  assert.deepEqual(landed.map(round), cornerAfter.map(round));
  engine.seek(1, true);
  assert.equal(engine.grab([.9, -1.3])!.index, 0, 'at a completed step the finished flap can be reopened');
  assert.equal(engine.grab([-.9, -1.3])!.index, 1, 'and the next flap can be started');
});
test('creases go into the flat paper beside a standing wing, but not into paper attached to it', () => {
  const engine = new PaperEngine(); engine.setDesign('dart'); engine.seek(6, true);
  assert.ok(!engine.isFlat() && engine.canCrease(), 'one wing is open, the rest is flat');
  const acrossRoot = engine.addFold([-1, .3], [1, .3]);
  assert.equal(typeof acrossRoot, 'string'); assert.match(acrossRoot as string, /standing flap/);
  assert.equal(engine.folds.length, 7, 'refused creases leave the document alone');
  engine.seek(6, true);
  const secondWing = engine.addFold([-.5, -1.414], [-.5, 1.414]);
  assert.equal(typeof secondWing, 'object', 'the flat bottom layer can still become the other wing');
  assert.equal(engine.folds.length, 7);
  assert.ok(Math.abs(total(engine.panels(7)) - SHEET_AREA) < 1e-6);
  engine.seek(0, true);
  assert.equal(typeof engine.addFold([2, -1], [2, 1]), 'string');
  assert.equal(typeof engine.addFold([0, 0], [.05, 0]), 'string');
});
test('a custom crease can stay open at a chosen angle and later creases avoid the standing flap', () => {
  const engine = new PaperEngine(); engine.seek(0, true);
  engine.addFold([.5, -1.414], [.5, 1.414]);
  engine.retune({ angle: Math.PI / 2 });
  assert.equal(engine.target, 1, 'an angle change shows the fold closed to that angle');
  assert.ok(!engine.isFlat(1) && engine.canCrease(1));
  const tip = engine.panels(1).find(p => p.verts.some(v => v.uv[0] > .99))!.verts.find(v => v.uv[0] > .99)!.p;
  assert.ok(Math.abs(tip[1] - .5) < 1e-9 && Math.abs(tip[0] - .5) < 1e-9, 'the flap stands straight up from the crease');
  engine.seek(1, true);
  assert.match(engine.addFold([-1, 0], [1, 0]) as string, /standing flap/);
  assert.equal(typeof engine.addFold([-.4, -1.414], [-.4, 1.414]), 'object', 'a crease away from the flap still works');
  const save = engine.serialize(80, 'ivory'), restored = new PaperEngine(); restored.restore(JSON.parse(JSON.stringify(save)));
  assert.deepEqual(restored.folds, engine.folds);
});
test('documents round trip, version 1 files migrate, and invalid imports are rejected', () => {
  const engine = new PaperEngine(); engine.seek(0, true); engine.addFold([0, -1.414], [0, 1.414]);
  const save = engine.serialize(80, 'ivory'), restored = new PaperEngine(); restored.restore(JSON.parse(JSON.stringify(save)));
  assert.deepEqual(restored.panels(.5), engine.panels(.5));
  const v1 = { format: 'paper-studio', version: 1, design: 'glider', progress: 7, stiffness: 80, gsm: 80, paper: 'blue', folds: recipe('glider').map(f => ({ name: f.name, hint: f.hint, a: f.a, b: f.b, side: f.side, angle: f.angle, ...(f.flap && { materialSide: 1 }) })) };
  const migrated = new PaperEngine(); migrated.restore(v1);
  assert.deepEqual(migrated.folds, recipe('glider'));
  const before = JSON.stringify(engine.serialize(80, 'ivory'));
  const bad = engine.serialize(80, 'ivory'); bad.folds = [{ ...bad.folds[0], a: [NaN, 0] }];
  assert.throws(() => engine.restore(bad));
  assert.throws(() => engine.restore({ ...engine.serialize(80, 'ivory'), folds: [{ ...bad.folds[0], a: [0, 0], flap: 0 }] }));
  assert.equal(JSON.stringify(engine.serialize(80, 'ivory')), before);
});

function assertRoundTrip(engine: PaperEngine) {
  const save = JSON.parse(JSON.stringify(engine.serialize(120, 'sage'))), restored = new PaperEngine();
  assert.deepEqual(restored.restore(save), save);
  assert.deepEqual(restored.serialize(120, 'sage'), save);
  for (const step of [0, engine.folds.length / 2, engine.folds.length]) assert.deepEqual(restored.panels(step), engine.panels(step));
}
function snapshot(engine: PaperEngine) {
  return JSON.stringify({ save: engine.serialize(80, 'ivory'), progress: engine.progress, velocity: engine.velocity, revision: engine.revision, panels: engine.panels() });
}
test('create, remove the sole crease, save the empty sheet, and create again', () => {
  const engine = new PaperEngine(); engine.seek(0, true);
  assert.equal(typeof engine.addFold([0, -1.414], [0, 1.414]), 'object');
  engine.seek(1, true); engine.removeLast();
  assert.equal(engine.folds.length, 0); assert.equal(engine.target, 0);
  engine.update(.05);
  assert.equal(engine.progress, 0); assert.equal(engine.canCrease(), true); assert.equal(engine.grab([.5, .5]), null);
  assert.equal(total(engine.panels()), SHEET_AREA);
  assertRoundTrip(engine);
  assert.equal(typeof engine.addFold([-.5, -1.414], [-.5, 1.414]), 'object');
  assertRoundTrip(engine);
});
test('editor and restore share the fold-count boundary, while earlier replacement remains valid', () => {
  const engine = new PaperEngine(); engine.seek(0, true);
  for (let i = 0; i < MAX_FOLDS; i++) {
    assert.equal(typeof engine.addFold([.98 - i * .03, -1.4], [.98 - i * .03, 1.4]), 'object', `crease ${i + 1}`);
    engine.seek(i + 1, true);
    assertRoundTrip(engine);
  }
  const before = snapshot(engine);
  assert.match(engine.addFold([.26, -1.4], [.26, 1.4]) as string, /24 folds/);
  assert.equal(snapshot(engine), before, 'refused 25th fold is atomic');
  assert.throws(() => engine.restore({ ...engine.serialize(80, 'ivory'), folds: [...engine.folds, engine.folds[0]] }));
  assert.equal(snapshot(engine), before, 'refused import is atomic');
  engine.seek(MAX_FOLDS - 1, true);
  assert.equal(typeof engine.addFold([.26, -1.4], [.26, 1.4]), 'object', 'replacing the final crease does not add a 25th step');
  assert.equal(engine.folds.length, MAX_FOLDS); assertRoundTrip(engine);
});
test('bounded long crease endpoints round trip and invalid endpoint edits never mutate the sheet', () => {
  const engine = new PaperEngine(); engine.seek(0, true);
  assert.equal(typeof engine.addFold([0, -MAX_COORDINATE], [0, MAX_COORDINATE]), 'object');
  assertRoundTrip(engine); engine.seek(0, true);
  for (const value of [MAX_COORDINATE + .001, 4, Infinity, NaN]) {
    const before = snapshot(engine);
    assert.match(engine.addFold([0, -value], [0, value]) as string, /endpoints/);
    assert.equal(snapshot(engine), before);
    assert.throws(() => engine.restore({ ...engine.serialize(80, 'ivory'), folds: [{ ...engine.folds[0], a: [0, -value], b: [0, value] }] }));
    assert.equal(snapshot(engine), before);
  }
});
test('invalid retunes are rejected atomically, and accepted flap and angle bounds restore', () => {
  const engine = new PaperEngine(); engine.seek(0, true); engine.addFold([0, -1.414], [0, 1.414]);
  for (const options of [{ flap: 0 }, { flap: 25 }, { flap: 1.5 }, { flap: NaN }, { angle: NaN }, { angle: Infinity }, { angle: 0 }, { angle: Math.PI + .001 }, { flip: true, angle: NaN }]) {
    const before = snapshot(engine);
    assert.equal(typeof engine.retune(options), 'string'); assert.equal(snapshot(engine), before);
  }
  for (const angle of [Math.PI / 12, Math.PI / 2, Math.PI]) {
    assert.equal(typeof engine.retune({ flap: MAX_FOLDS, angle }), 'object'); assertRoundTrip(engine);
  }
});
test('empty version 1 saves migrate and malformed fold fields stay rejected without mutation', () => {
  const engine = new PaperEngine(), empty = { ...engine.serialize(80, 'blue'), version: 1, folds: [], progress: 0 };
  assert.equal(engine.restore(empty).version, 2); assert.equal(engine.folds.length, 0); assertRoundTrip(engine);
  const fold = recipe('dart')[0];
  for (const invalid of [null, { ...fold, a: [0] }, { ...fold, a: [0, 0], b: [0, 0] }, { ...fold, side: 0 }, { ...fold, angle: NaN }, { ...fold, hint: null }, { ...fold, name: {} }, { ...fold, pose: 'sideways' }, { ...fold, materialSide: 0 }]) {
    const before = snapshot(engine);
    assert.throws(() => engine.restore({ ...empty, version: 2, folds: [invalid] })); assert.equal(snapshot(engine), before);
  }
});
