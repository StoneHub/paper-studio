/** Material coordinates survive each split; world coordinates rotate rigidly around hinges. */
export type V3 = [number, number, number];
export type Vertex = { p: V3; uv: [number, number] };
export type Panel = Vertex[];
export type Fold = { name: string; hint: string; a: [number, number]; b: [number, number]; side: number; angle: number; materialSide?: number };
export type Design = 'dart' | 'glider';
const EPS = 1e-8;
export const clamp = (n: number, a: number, b: number) => Math.max(a, Math.min(b, n));
export function recipe(design: Design): Fold[] {
  const inset = design === 'dart' ? 0.586 : 0.82;
  return [
    { name: 'First corner', hint: 'Bring the right corner into the centerline.', a: [0, -1.414], b: [1, -.414], side: -1, angle: Math.PI },
    { name: 'Make it symmetric', hint: 'Match the left corner to its partner.', a: [0, -1.414], b: [-1, -.414], side: 1, angle: -Math.PI },
    { name: 'Shape the nose', hint: 'Fold the right edge inward to sharpen the nose.', a: [0, -1.414], b: [inset, 0], side: -1, angle: Math.PI },
    { name: 'Match the nose', hint: 'Mirror the fold. Keep the tip aligned.', a: [0, -1.414], b: [-inset, 0], side: 1, angle: -Math.PI },
    { name: 'Fold the fuselage', hint: 'Close the two halves along the centerline.', a: [0, -1.414], b: [0, 1.414], side: -1, angle: Math.PI },
    { name: 'Open the right wing', hint: 'Fold the top layer outward, leaving a narrow fuselage.', a: [-.12, -1.414], b: [-.12, 1.414], side: 1, angle: Math.PI / 2 - .12, materialSide: 1 },
    { name: 'Balance the left wing', hint: 'Open the other wing. A little dihedral completes your plane.', a: [-.12, -1.414], b: [-.12, 1.414], side: 1, angle: -Math.PI / 2 + .12, materialSide: -1 },
  ];
}
function signed(v: Vertex, f: Fold) { return (f.b[0] - f.a[0]) * (v.p[2] - f.a[1]) - (f.b[1] - f.a[1]) * (v.p[0] - f.a[0]); }
function interpolate(a: Vertex, b: Vertex, t: number): Vertex {
  return { p: a.p.map((v, i) => v + (b.p[i] - v) * t) as V3, uv: [a.uv[0] + (b.uv[0] - a.uv[0]) * t, a.uv[1] + (b.uv[1] - a.uv[1]) * t] };
}
export function clip(panel: Panel, fold: Fold, side: number): Panel {
  const out: Panel = [];
  for (let i = 0; i < panel.length; i++) {
    const a = panel[i], b = panel[(i + 1) % panel.length];
    const da = signed(a, fold) * side, db = signed(b, fold) * side;
    if (da >= -EPS) out.push({ p: [...a.p], uv: [...a.uv] });
    if ((da > EPS && db < -EPS) || (da < -EPS && db > EPS)) out.push(interpolate(a, b, da / (da - db)));
  }
  return out.filter((v, i) => i === 0 || Math.hypot(...v.p.map((n, k) => n - out[i - 1].p[k])) > EPS);
}
export function rotate(p: V3, fold: Fold, angle: number): V3 {
  const dx = fold.b[0] - fold.a[0], dz = fold.b[1] - fold.a[1], length = Math.hypot(dx, dz);
  const ux = dx / length, uz = dz / length, x = p[0] - fold.a[0], y = p[1], z = p[2] - fold.a[1];
  const c = Math.cos(angle), s = Math.sin(angle), dot = ux * x + uz * z;
  return [fold.a[0] + x * c - uz * y * s + ux * dot * (1 - c), y * c + (uz * x - ux * z) * s, fold.a[1] + z * c + ux * y * s + uz * dot * (1 - c)];
}
export function area(panel: Panel, material = false): number {
  let total = 0;
  for (let i = 1; i < panel.length - 1; i++) {
    const v = (j: number): V3 => material ? [panel[j].uv[0], 0, panel[j].uv[1]] : panel[j].p;
    const a = v(0), b = v(i), c = v(i + 1);
    const u = b.map((n, k) => n - a[k]), w = c.map((n, k) => n - a[k]);
    total += Math.hypot(u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]) / 2;
  }
  return total;
}
export class PaperEngine {
  design: Design = 'dart';
  folds = recipe(this.design);
  progress = 6.65;
  target = 6.65;
  velocity = 0;
  stiffness = 80;
  revision = 0;
  private cache: Panel[][] = [];
  constructor() { this.rebuild(); }
  setDesign(design: Design) { this.design = design; this.folds = recipe(design); this.rebuild(); this.seek(0); }
  seek(value: number, immediate = false) { this.target = clamp(value, 0, this.folds.length); if (immediate) { this.progress = this.target; this.velocity = 0; } }
  update(dt: number) {
    // Substeps keep the spring stable after a slow frame or background tab.
    const h = Math.min(dt, .05) / 8, k = this.stiffness * 2;
    for (let i = 0; i < 8; i++) {
      this.velocity += ((this.target - this.progress) * k - this.velocity * 2 * Math.sqrt(k)) * h;
      this.progress = clamp(this.progress + this.velocity * h, 0, this.folds.length);
    }
    if (Math.abs(this.progress - this.target) < .00001 && Math.abs(this.velocity) < .0001) { this.progress = this.target; this.velocity = 0; }
  }
  private apply(panels: Panel[], fold: Fold, fraction: number): Panel[] {
    return panels.flatMap(panel => {
      if (panel.every(v => Math.abs(signed(v, fold)) < EPS)) return [panel];
      if (fold.materialSide && Math.sign(panel.reduce((s, v) => s + v.uv[0], 0)) !== fold.materialSide) return [panel];
      const fixed = clip(panel, fold, -fold.side), moving = clip(panel, fold, fold.side);
      moving.forEach(v => { v.p = rotate(v.p, fold, fold.angle * fraction); });
      return [fixed, moving].filter(p => p.length >= 3 && area(p) > EPS);
    });
  }
  private rebuild() {
    this.revision++;
    const sheet: Panel = [[-1, -1.414], [-1, 1.414], [1, 1.414], [1, -1.414]].map(([x, z]) => ({ p: [x, 0, z], uv: [x, z] }));
    this.cache = [[sheet]];
    for (const fold of this.folds) this.cache.push(this.apply(this.cache[this.cache.length - 1], fold, 1));
  }
  panels(at = this.progress): Panel[] {
    const bounded = clamp(at, 0, this.folds.length), i = Math.floor(bounded);
    return i === this.folds.length ? this.cache[i] : this.apply(this.cache[i], this.folds[i], bounded - i);
  }
  addFold(a: [number, number], b: [number, number]) {
    // Free creases are supported on a fresh flat sheet only, avoiding ambiguous layer picking.
    if (this.target > .001 || Math.hypot(b[0] - a[0], b[1] - a[1]) < .2) return false;
    const fold: Fold = { name: 'Your crease', hint: 'Scrub the angle to explore your fold.', a, b, side: -1, angle: Math.PI };
    const sheet = this.cache[0][0];
    if (area(clip(sheet, fold, 1)) < .02 || area(clip(sheet, fold, -1)) < .02) return false;
    this.folds = [fold]; this.rebuild(); this.seek(.5); return true;
  }
  serialize(gsm: number, paper: string) { return { format: 'paper-studio', version: 1, design: this.design, folds: this.folds, progress: this.target, stiffness: this.stiffness, gsm, paper }; }
  restore(data: unknown) {
    const d = data as ReturnType<PaperEngine['serialize']>;
    const point = (p: unknown): p is [number, number] => Array.isArray(p) && p.length === 2 && p.every(v => typeof v === 'number' && Number.isFinite(v) && Math.abs(v) <= 3);
    if (!d || d.format !== 'paper-studio' || d.version !== 1 || !['dart', 'glider'].includes(d.design) || !Array.isArray(d.folds) || !d.folds.length || d.folds.length > 12 || !Number.isFinite(d.progress) || !Number.isFinite(d.stiffness) || d.stiffness < 20 || d.stiffness > 150) throw new Error('This is not a supported Paper Studio design.');
    for (const f of d.folds) if (!point(f.a) || !point(f.b) || Math.hypot(f.a[0] - f.b[0], f.a[1] - f.b[1]) < .01 || ![-1, 1].includes(f.side) || !Number.isFinite(f.angle) || Math.abs(f.angle) > Math.PI || typeof f.name !== 'string' || typeof f.hint !== 'string' || (f.materialSide !== undefined && ![-1, 1].includes(f.materialSide))) throw new Error('Invalid fold geometry.');
    this.design = d.design; this.folds = d.folds; this.stiffness = d.stiffness; this.rebuild(); this.seek(d.progress, true);
    return d;
  }
}
