/**
 * Rigid-panel paper construction engine.
 *
 * A sheet is a set of convex panels. Each vertex keeps its original material coordinate (uv) beside its
 * current world position (p), so material area can be checked against rendered area at any time.
 * Folds are ordered hinges; every fold clips the flat panels on its lifting side and rotates the pieces
 * rigidly around the crease axis. Each panel also carries an integer stack layer so a flat-folded
 * state has a consistent top-to-bottom order, which is what makes "fold only the top flap" meaningful.
 */
export type V3 = [number, number, number];
export type Vertex = { p: V3; uv: [number, number] };
export type Panel = { verts: Vertex[]; layer: number };
export type Fold = {
  name: string; hint: string;
  /** Crease endpoints in the flat sheet plane (x, z) of the state the fold is applied to. */
  a: [number, number]; b: [number, number];
  /** Which side of a→b lifts: -1 is the right-hand side, 1 the left. */
  side: number;
  /** Full rotation in radians. Sign chooses the lift direction; ±π presses the fold flat. */
  angle: number;
  /** How many flap groups to fold, counted from the landing face. Undefined folds the whole stack. */
  flap?: number;
  /** Presentation hint: stand the model on its spine as this fold closes. */
  pose?: 'upright';
};
export type Design = 'dart' | 'glider';
export type FlapGroup = { pieces: number[]; layers: number };
export type Document = { format: 'paper-studio'; version: 2; design: Design; folds: Fold[]; progress: number; stiffness: number; gsm: number; paper: string };

const EPS = 1e-8;
export const clamp = (n: number, a: number, b: number) => Math.max(a, Math.min(b, n));
export const CUSTOM = 'Your crease';
/** Portable document bounds apply equally to import and editor-created creases. */
export const MAX_FOLDS = 24;
export const MAX_COORDINATE = 3;
const point = (p: unknown): p is [number, number] => Array.isArray(p) && p.length === 2 && p.every(v => typeof v === 'number' && Number.isFinite(v) && Math.abs(v) <= MAX_COORDINATE);
const validFlap = (flap: unknown): flap is number => Number.isInteger(flap) && (flap as number) >= 1 && (flap as number) <= MAX_FOLDS;
const validAngle = (angle: unknown): angle is number => typeof angle === 'number' && Number.isFinite(angle) && Math.abs(angle) <= Math.PI;
function validFold(f: Fold & { materialSide?: number }): boolean {
  return !!f && point(f.a) && point(f.b) && Math.hypot(f.a[0] - f.b[0], f.a[1] - f.b[1]) >= .01 && [-1, 1].includes(f.side) && validAngle(f.angle) && typeof f.name === 'string' && typeof f.hint === 'string' && (f.flap === undefined || validFlap(f.flap)) && (f.pose === undefined || f.pose === 'upright') && (f.materialSide === undefined || [-1, 1].includes(f.materialSide));
}

export function recipe(design: Design): Fold[] {
  const inset = design === 'dart' ? 0.586 : 0.82;
  return [
    { name: 'First corner', hint: 'Bring the right corner into the centerline.', a: [0, -1.414], b: [1, -.414], side: -1, angle: Math.PI },
    { name: 'Make it symmetric', hint: 'Match the left corner to its partner.', a: [0, -1.414], b: [-1, -.414], side: 1, angle: -Math.PI },
    { name: 'Shape the nose', hint: 'Fold the right edge inward to sharpen the nose.', a: [0, -1.414], b: [inset, 0], side: -1, angle: Math.PI },
    { name: 'Match the nose', hint: 'Mirror the fold. Keep the tip aligned.', a: [0, -1.414], b: [-inset, 0], side: 1, angle: -Math.PI },
    { name: 'Fold the fuselage', hint: 'Close the two halves along the centerline.', a: [0, -1.414], b: [0, 1.414], side: -1, angle: Math.PI, pose: 'upright' },
    { name: 'Open the right wing', hint: 'Fold the top layer outward, leaving a narrow fuselage.', a: [-.12, -1.414], b: [-.12, 1.414], side: 1, angle: -Math.PI / 2 + .12, flap: 1 },
    { name: 'Balance the left wing', hint: 'Open the other wing. A little dihedral completes your plane.', a: [-.12, -1.414], b: [-.12, 1.414], side: 1, angle: Math.PI / 2 - .12 },
  ];
}

function signed(v: Vertex, f: Fold) { return (f.b[0] - f.a[0]) * (v.p[2] - f.a[1]) - (f.b[1] - f.a[1]) * (v.p[0] - f.a[0]); }
function interpolate(a: Vertex, b: Vertex, t: number): Vertex {
  return { p: a.p.map((v, i) => v + (b.p[i] - v) * t) as V3, uv: [a.uv[0] + (b.uv[0] - a.uv[0]) * t, a.uv[1] + (b.uv[1] - a.uv[1]) * t] };
}
export function clip(verts: Vertex[], fold: Fold, side: number): Vertex[] {
  const out: Vertex[] = [];
  for (let i = 0; i < verts.length; i++) {
    const a = verts[i], b = verts[(i + 1) % verts.length];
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
export function area(verts: Vertex[], material = false): number {
  let total = 0;
  for (let i = 1; i < verts.length - 1; i++) {
    const v = (j: number): V3 => material ? [verts[j].uv[0], 0, verts[j].uv[1]] : verts[j].p;
    const a = v(0), b = v(i), c = v(i + 1);
    const u = b.map((n, k) => n - a[k]), w = c.map((n, k) => n - a[k]);
    total += Math.hypot(u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]) / 2;
  }
  return total;
}
export const isFlat = (verts: Vertex[]) => verts.every(v => Math.abs(v.p[1]) < 1e-7);
/** +1 when the lifted side lands on top of the rest of the stack, -1 when it tucks underneath. */
export const landsOnTop = (fold: Fold) => fold.side * fold.angle < 0 ? 1 : -1;

/** True when two pieces of paper are physically joined: they share a material edge of positive length. */
export function sharesEdge(a: Vertex[], b: Vertex[]): boolean {
  for (let i = 0; i < a.length; i++) {
    const a0 = a[i].uv, a1 = a[(i + 1) % a.length].uv, dx = a1[0] - a0[0], dy = a1[1] - a0[1], len = Math.hypot(dx, dy);
    if (len < EPS) continue;
    const ux = dx / len, uy = dy / len;
    for (let j = 0; j < b.length; j++) {
      const b0 = b[j].uv, b1 = b[(j + 1) % b.length].uv;
      const off = (p: [number, number]) => Math.abs((p[0] - a0[0]) * uy - (p[1] - a0[1]) * ux);
      if (off(b0) > 1e-6 || off(b1) > 1e-6) continue;
      const t0 = (b0[0] - a0[0]) * ux + (b0[1] - a0[1]) * uy, t1 = (b1[0] - a0[0]) * ux + (b1[1] - a0[1]) * uy;
      if (Math.min(len, Math.max(t0, t1)) - Math.max(0, Math.min(t0, t1)) > 1e-6) return true;
    }
  }
  return false;
}
export function containsUV(verts: Vertex[], uv: [number, number]): boolean {
  let sign = 0;
  for (let i = 0; i < verts.length; i++) {
    const a = verts[i].uv, b = verts[(i + 1) % verts.length].uv;
    const cross = (b[0] - a[0]) * (uv[1] - a[1]) - (b[1] - a[1]) * (uv[0] - a[0]);
    if (Math.abs(cross) < 1e-9) continue;
    if (sign === 0) sign = Math.sign(cross); else if (Math.sign(cross) !== sign) return false;
  }
  return true;
}
/** Maps a material point to its world position on a rigid panel. */
export function worldPoint(verts: Vertex[], uv: [number, number]): V3 {
  for (let i = 1; i < verts.length - 1; i++) {
    const u0 = verts[0].uv, u1 = verts[i].uv, u2 = verts[i + 1].uv, e1 = [u1[0] - u0[0], u1[1] - u0[1]], e2 = [u2[0] - u0[0], u2[1] - u0[1]];
    const det = e1[0] * e2[1] - e1[1] * e2[0];
    if (Math.abs(det) < 1e-9) continue;
    const d = [uv[0] - u0[0], uv[1] - u0[1]], s = (d[0] * e2[1] - d[1] * e2[0]) / det, t = (e1[0] * d[1] - e1[1] * d[0]) / det;
    return verts[0].p.map((n, k) => n + s * (verts[i].p[k] - n) + t * (verts[i + 1].p[k] - n)) as V3;
  }
  return [...verts[0].p];
}

type Piece = { index: number; fixed: Vertex[]; moving: Vertex[]; layer: number };
/**
 * Splits the flat panels on a fold's lifting side and groups the moving pieces into flaps.
 * Pieces joined by a material edge inside the lifting region must move together or the paper tears.
 * Groups are ordered from the landing face inward; folding the first n groups never lifts a piece
 * through another one, because a group also absorbs every piece stacked beyond its deepest member.
 */
export function flaps(panels: Panel[], fold: Fold): { pieces: Piece[]; groups: FlapGroup[]; blocked: boolean } {
  const top = landsOnTop(fold);
  const pieces: Piece[] = [];
  const standing = panels.filter(p => !isFlat(p.verts));
  panels.forEach((panel, index) => {
    if (!isFlat(panel.verts) || panel.verts.every(v => Math.abs(signed(v, fold)) < EPS)) return;
    const moving = clip(panel.verts, fold, fold.side);
    if (moving.length < 3 || area(moving) <= EPS) return;
    pieces.push({ index, fixed: clip(panel.verts, fold, -fold.side), moving, layer: panel.layer });
  });
  const parent = pieces.map((_, i) => i), find = (i: number): number => parent[i] === i ? i : (parent[i] = find(parent[i]));
  for (let i = 0; i < pieces.length; i++) for (let j = i + 1; j < pieces.length; j++) if (sharesEdge(pieces[i].moving, pieces[j].moving)) parent[find(i)] = find(j);
  const components = new Map<number, number[]>();
  pieces.forEach((_, i) => components.set(find(i), [...(components.get(find(i)) ?? []), i]));
  const outer = (c: number[]) => Math.max(...c.map(i => pieces[i].layer * top));
  const ordered = [...components.values()].sort((x, y) => outer(y) - outer(x));
  // Paper still joined to a standing (non-flat) flap cannot flip over without tearing that hinge or sweeping through it.
  const isBlocked = (c: number[]) => c.some(i => standing.some(p => sharesEdge(pieces[i].moving, p.verts)));
  const groups: FlapGroup[] = [];
  let pending: number[] = [], blocked = false;
  for (let i = 0; i < ordered.length; i++) {
    if (isBlocked(ordered[i])) { blocked = true; break; }
    pending.push(...ordered[i]);
    const depth = Math.min(...pending.map(k => pieces[k].layer * top));
    if (!ordered.slice(i + 1).some(c => outer(c) > depth)) { groups.push({ pieces: pending, layers: new Set(pending.map(k => pieces[k].layer)).size }); pending = []; }
  }
  return { pieces, groups, blocked };
}
function normalizeLayers(panels: Panel[]): Panel[] {
  const order = [...new Set(panels.map(p => p.layer))].sort((a, b) => a - b);
  return panels.map(p => ({ verts: p.verts, layer: order.indexOf(p.layer) }));
}
export function applyFold(panels: Panel[], fold: Fold, fraction: number): Panel[] {
  const { pieces, groups } = flaps(panels, fold);
  if (!groups.length) return panels;
  const count = clamp(fold.flap ?? groups.length, 1, groups.length);
  const byPanel = new Map<number, Piece>();
  groups.slice(0, count).flatMap(g => g.pieces).forEach(i => byPanel.set(pieces[i].index, pieces[i]));
  const top = landsOnTop(fold);
  const staying = panels.filter((_, i) => !byPanel.has(i) || area(byPanel.get(i)!.fixed) > EPS).map(p => p.layer);
  const lifted = [...byPanel.values()].map(p => p.layer);
  const edge = staying.length ? (top > 0 ? Math.max(...staying) : Math.min(...staying)) : -top;
  const far = top > 0 ? Math.max(...lifted) : Math.min(...lifted);
  const out: Panel[] = [];
  panels.forEach((panel, i) => {
    const piece = byPanel.get(i);
    if (!piece) { out.push(panel); return; }
    if (piece.fixed.length >= 3 && area(piece.fixed) > EPS) out.push({ verts: piece.fixed, layer: panel.layer });
    const verts = piece.moving.map(v => ({ p: rotate(v.p, fold, fold.angle * fraction), uv: v.uv }));
    // The lifted stack lands reversed: whatever was outermost ends up nearest the rest of the paper.
    out.push({ verts, layer: fraction > 0 ? edge + top + (far - panel.layer) : panel.layer });
  });
  return normalizeLayers(out);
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
  private rebuild() {
    this.revision++;
    const sheet: Panel = { verts: [[-1, -1.414], [-1, 1.414], [1, 1.414], [1, -1.414]].map(([x, z]) => ({ p: [x, 0, z], uv: [x, z] })), layer: 0 };
    this.cache = [[sheet]];
    for (const fold of this.folds) this.cache.push(applyFold(this.cache[this.cache.length - 1], fold, 1));
  }
  panels(at = this.progress): Panel[] {
    const bounded = clamp(at, 0, this.folds.length), i = Math.floor(bounded);
    return i === this.folds.length ? this.cache[i] : applyFold(this.cache[i], this.folds[i], bounded - i);
  }
  /** Depth of the flat stack: distinct layers among panels still lying in the sheet plane. */
  layerCount(at = this.progress) { const panels = this.panels(at), flat = panels.filter(p => isFlat(p.verts)); return new Set((flat.length ? flat : panels).map(p => p.layer)).size; }
  /** The completed step nearest the current target. Creases and grabs are resolved against it. */
  step() { return clamp(Math.round(this.target), 0, this.folds.length); }
  isFlat(step = this.step()) { return this.cache[step].every(p => isFlat(p.verts)); }
  /** A crease needs flat paper to press into; standing flaps are simply left out of the lift. */
  canCrease(step = this.step()) { return this.cache[step].some(p => isFlat(p.verts)); }
  isCustom() { return this.folds.some(f => f.name.startsWith(CUSTOM)); }
  flapGroups(index: number): FlapGroup[] { return index >= 0 && index < this.folds.length ? flaps(this.cache[index], this.folds[index]).groups : []; }
  private movingPiece(index: number, uv: [number, number]): Piece | undefined {
    if (index < 0 || index >= this.folds.length) return undefined;
    const fold = this.folds[index], { pieces, groups } = flaps(this.cache[index], fold);
    const count = clamp(fold.flap ?? groups.length, 1, groups.length);
    return groups.slice(0, count).flatMap(g => g.pieces).map(i => pieces[i]).find(piece => containsUV(piece.moving, uv));
  }
  /**
   * Resolves which fold a touch on the paper should drive. Returns the fold index and the world path of
   * the grabbed material point as that fold closes, so a pointer can drive the hinge directly.
   */
  grab(uv: [number, number]): { index: number; path: (fraction: number) => V3 } | null {
    const i = Math.floor(this.target + 1e-6), partial = this.target - i > 1e-6;
    for (const index of partial ? [i] : [i, i - 1]) {
      const piece = this.movingPiece(index, uv);
      if (!piece) continue;
      const start = worldPoint(piece.moving, uv), fold = this.folds[index];
      return { index, path: fraction => rotate(start, fold, fold.angle * clamp(fraction, 0, 1)) };
    }
    return null;
  }
  /** Proposes a crease on the flat paper of the current step. The smaller flat side lifts unless flipped. */
  proposeFold(a: [number, number], b: [number, number], flip = false): Fold | string {
    const step = this.step();
    if (step >= MAX_FOLDS) return `A design supports up to ${MAX_FOLDS} folds. Step back or remove a crease first.`;
    if (!point(a) || !point(b)) return `Keep both crease endpoints within ±${MAX_COORDINATE} of the sheet center.`;
    if (!this.canCrease(step)) return 'There is no flat paper left to crease here. Step back first.';
    if (Math.hypot(b[0] - a[0], b[1] - a[1]) < .2) return 'Draw a longer line through the paper.';
    const probe: Fold = { name: '', hint: '', a, b, side: -1, angle: Math.PI };
    const flat = this.cache[step].filter(p => isFlat(p.verts));
    const right = flat.reduce((s, p) => s + area(clip(p.verts, probe, -1)), 0), left = flat.reduce((s, p) => s + area(clip(p.verts, probe, 1)), 0);
    if (right < .02 || left < .02) return 'Draw the line across the flat paper so both sides have room to fold.';
    const side = (right <= left ? -1 : 1) * (flip ? -1 : 1);
    const n = this.folds.slice(0, step).filter(f => f.name.startsWith(CUSTOM)).length + 1;
    const fold: Fold = { name: `${CUSTOM} ${n}`, hint: 'Drag the flap or scrub the timeline.', a: [...a], b: [...b], side, angle: side < 0 ? Math.PI : -Math.PI };
    const { groups, blocked } = flaps(this.cache[step], fold);
    if (!groups.length) return blocked ? 'That paper is still attached to a standing flap. Fold it flat first, or crease somewhere else.' : 'Nothing on that side of the line can lift.';
    return fold;
  }
  /** Commits a crease after the current step, replacing any later steps. Returns the flap choices. */
  addFold(a: [number, number], b: [number, number], flip = false): FlapGroup[] | string {
    const fold = this.proposeFold(a, b, flip);
    if (typeof fold === 'string') return fold;
    const step = this.step();
    this.folds = [...this.folds.slice(0, step), fold];
    this.rebuild(); this.seek(step + .5);
    return this.flapGroups(step);
  }
  /** Adjusts the newest crease: which flaps lift, which side lifts, or how far it closes. Returns the new flap choices. */
  retune(options: { flap?: number; flip?: boolean; angle?: number }): FlapGroup[] | string {
    const index = this.folds.length - 1, last = this.folds[index];
    if (index < 0 || !last.name.startsWith(CUSTOM)) return [];
    if (options.flap !== undefined && !validFlap(options.flap)) return `Choose a whole number of flaps from 1 to ${MAX_FOLDS}.`;
    if (options.angle !== undefined && (!validAngle(options.angle) || options.angle < Math.PI / 12)) return 'Choose a crease angle from 15° to 180°.';
    let fold: Fold = { ...last };
    if (options.flip) {
      const flipped = { ...fold, side: -fold.side, angle: -fold.angle };
      delete flipped.flap;
      if (!flaps(this.cache[index], flipped).groups.length) return this.flapGroups(index);
      fold = flipped;
    }
    if (options.flap !== undefined) fold = { ...fold, flap: options.flap };
    if (options.angle !== undefined) fold = { ...fold, angle: Math.sign(fold.angle) * clamp(options.angle, Math.PI / 12, Math.PI) };
    this.folds = [...this.folds.slice(0, index), fold];
    this.rebuild(); this.seek(options.angle !== undefined ? index + 1 : index + .5);
    return this.flapGroups(index);
  }
  removeLast() {
    if (!this.folds.length) return;
    this.folds = this.folds.slice(0, -1); this.rebuild(); this.seek(this.folds.length);
  }
  serialize(gsm: number, paper: string): Document { return { format: 'paper-studio', version: 2, design: this.design, folds: this.folds, progress: this.target, stiffness: this.stiffness, gsm, paper }; }
  restore(data: unknown): Document {
    const d = data as Omit<Document, 'version' | 'folds'> & { version: number; folds: (Fold & { materialSide?: number })[] };
    if (!d || d.format !== 'paper-studio' || ![1, 2].includes(d.version) || !['dart', 'glider'].includes(d.design) || !Array.isArray(d.folds) || d.folds.length > MAX_FOLDS || !Number.isFinite(d.progress) || !Number.isFinite(d.stiffness) || d.stiffness < 20 || d.stiffness > 150) throw new Error('This is not a supported Paper Studio design.');
    for (const f of d.folds) if (!validFold(f)) throw new Error('Invalid fold geometry.');
    let folds: Fold[] = d.folds.map(f => ({ name: f.name, hint: f.hint, a: [...f.a], b: [...f.b], side: f.side, angle: f.angle, ...(f.flap !== undefined && { flap: f.flap }), ...(f.pose !== undefined && { pose: f.pose }) }));
    // Version 1 files held either a full recipe (with a different wing-selection field) or one crease on a fresh sheet.
    if (d.version === 1) folds = folds.length === recipe(d.design).length ? recipe(d.design) : folds.slice(0, 1).map(f => ({ ...f, name: `${CUSTOM} 1` }));
    this.design = d.design; this.folds = folds; this.stiffness = d.stiffness; this.rebuild(); this.seek(d.progress, true);
    return { ...d, version: 2, folds };
  }
}
