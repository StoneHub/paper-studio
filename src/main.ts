import './styles.css';
import { PaperEngine, clamp, CUSTOM, type Design, type FlapGroup } from './engine/PaperEngine';
import type { FlexBackendKind, FlexWeightPreset } from './engine/nedo/SoftSheetSolver';
import { StudioScene } from './scene/StudioScene';
import { PaperAudio } from './audio/PaperAudio';

const icon = (name: string, size = 20) => {
  const paths: Record<string, string> = {
    plane: '<path d="m3 10 18-7-7 18-3-8-8-3Z"/><path d="m11 13 10-10"/>',
    play: '<path d="m8 5 11 7-11 7Z"/>', pause: '<path d="M8 5v14M16 5v14"/>',
    undo: '<path d="M8 4 3 9l5 5M3 9h11a6 6 0 0 1 0 12"/>',
    arrow: '<path d="M4 12h16m-6-6 6 6-6 6"/>',
    export: '<path d="M12 15V3m-4 4 4-4 4 4M4 14v6h16v-6"/>',
    layers: '<path d="m12 3 10 6-10 6L2 9l10-6Zm-9 11 9 6 9-6M3 18l9 5 9-5"/>',
    orbit: '<ellipse cx="12" cy="12" rx="10" ry="4" transform="rotate(-30 12 12)"/><path d="M12 2v20M2 12h20"/>',
    cut: '<path d="m3 20 18-16M4 4v4m0 4v4m5 4h4m4 0h4"/>',
    wind: '<path d="M3 8h13a3 3 0 1 0-3-3M3 12h16a3 3 0 1 1-3 3M3 16h6"/>',
    sound: '<path d="M4 9v6h4l5 4V5L8 9H4Z"/><path d="M16 8.5a5 5 0 0 1 0 7M18.5 6a8.5 8.5 0 0 1 0 12"/>',
    roll: '<path d="M20 12a8 8 0 1 1-2.3-5.7M20 3v4h-4"/>',
    muted: '<path d="M4 9v6h4l5 4V5L8 9H4Z"/><path d="m16 9 5 6m0-6-5 6"/>',
  };
  return `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${paths[name] || paths.plane}</svg>`;
};
const thumbnail = (wide = false) => `<svg viewBox="0 0 160 90" aria-hidden="true"><path d="${wide ? 'M20 64 124 15 141 70 81 57 65 78 61 56Z' : 'M17 68 137 17 101 78 82 57 67 73 65 53Z'}" fill="#e8e0cb" stroke="#a59e8c" stroke-width=".8"/><path d="M17 68 137 17 65 53 67 73 82 57 137 17" fill="none" stroke="#a59e8c" stroke-width=".8"/><path d="m65 53 17 4 55-40Z" fill="#c9c4b3" opacity=".6"/></svg>`;
const root = document.querySelector<HTMLDivElement>('#app')!;
root.innerHTML = `
<header class="header"><a class="brand" href="./" aria-label="Paper Studio home"><span class="brand-mark">${icon('plane', 25)}</span>paper<span>studio</span></a><nav class="mode-switch" aria-label="Workspace"><button id="studio-mode" class="active" aria-pressed="true">Fold studio</button><button id="tunnel-mode" aria-pressed="false">${icon('wind', 16)} Wind tunnel</button></nav><button id="export" class="export-button">Save design ${icon('export', 17)}</button></header>
<main class="workspace">
<aside class="sidebar" aria-label="Design settings">
  <div class="sidebar-heading"><span>SETTINGS</span><span class="dot"></span></div>
  <section><h2><span>01</span> Airframe</h2><div class="designs"><button class="design-card selected" data-design="dart" aria-pressed="true">${thumbnail()}<span><strong>Dart</strong><small>7 folds · narrow wings</small></span><span class="radio"></span></button><button class="design-card" data-design="glider" aria-pressed="false">${thumbnail(true)}<span><strong>Glider</strong><small>7 folds · wide wings</small></span><span class="radio"></span></button></div></section>
  <section><h2><span>02</span> Paper stock</h2><div class="swatches" aria-label="Paper color"><button class="swatch selected" data-paper="ivory" aria-label="Ivory paper" aria-pressed="true" style="--swatch:#e9dcc0"></button><button class="swatch" data-paper="blue" aria-label="Blue paper" aria-pressed="false" style="--swatch:#acc8da"></button><button class="swatch" data-paper="coral" aria-label="Coral paper" aria-pressed="false" style="--swatch:#dda58c"></button><button class="swatch" data-paper="sage" aria-label="Sage paper" aria-pressed="false" style="--swatch:#b3c19e"></button><span id="paper-name">Ivory</span></div><label class="select-row" for="stock">Weight <select id="stock"><option value="70">70 gsm · Light</option><option value="80" selected>80 gsm · Classic</option><option value="120">120 gsm · Heavy</option></select></label><div class="stock-note">A4 sheet <span>210 × 297 mm</span></div></section>
  <section class="mechanics"><h2><span>03</span> Fold feel</h2><label class="range-label" for="stiffness">Spring stiffness <output id="stiffness-value">80</output></label><input id="stiffness" type="range" min="20" max="150" value="80"/><div class="range-ends"><span>Soft</span><span>Crisp</span></div><div class="flex-controls"><button id="flex-mode" class="flex-toggle" aria-pressed="false">Live flex</button><div id="flex-panel" class="flex-panel" hidden><label class="select-row" for="flex-weights">Weights <select id="flex-weights"><option value="trained" selected>Trained (paper-v1)</option><option value="stock">Stock (2026-12-05)</option></select></label><div class="flex-actions"><button id="flex-impulse" class="quiet-button">Flex wings</button><button id="flex-reset" class="quiet-button">Reset</button></div><div class="flex-stats" id="flex-stats" role="status"></div></div></div></section>
  <div class="sidebar-bottom"><button id="import" class="text-button">Open a saved design <span>↗</span></button><input id="import-file" type="file" accept="application/json,.json" hidden/><span class="local-note" role="status"><span class="dot"></span> Saved in this browser</span><div id="recovery-actions" hidden><button id="download-recovery" class="text-button">Download unrecovered save</button><button id="resume-autosave" class="text-button">Use current design instead</button></div></div>
</aside>
<section class="studio" aria-label="Paper folding studio">
  <div class="viewport" id="viewport">
    <div class="view-tools" role="group" aria-label="View controls"><button id="orbit" title="Reset orbit view" aria-label="Reset orbit view">${icon('orbit')}</button><button id="top" title="Top view" aria-label="Top view">⊞</button><span></span><button id="explode" title="Separate layers" aria-label="Separate layers" aria-pressed="false">${icon('layers')}</button><button id="wireframe" title="Show mesh" aria-label="Show mesh" aria-pressed="false">◇</button><span></span><button id="roll" title="Roll the model a quarter turn" aria-label="Roll the model a quarter turn">${icon('roll')}</button><button id="sound" title="Paper sounds" aria-label="Paper sounds" aria-pressed="true">${icon('sound')}</button></div>
    <div class="model-label"><span class="tiny-label">DESIGN</span><strong id="model-name">Dart</strong><small id="model-meta">6 folds / A4</small></div>
    <div class="stage-note" id="stage-note"><span class="pulse"></span> Drag a flap to fold it.</div>
    <div class="tunnel-panel" id="tunnel-panel" hidden><span class="tiny-label">WIND TUNNEL</span><label class="range-label" for="airspeed">Air speed <output id="airspeed-value">5 m/s</output></label><input id="airspeed" type="range" min="1" max="15" step=".5" value="5"/><label class="range-label" for="pitch">Angle of attack <output id="pitch-value">8°</output></label><input id="pitch" type="range" min="-10" max="25" step="1" value="8"/><div class="flow-stat"><span>Dynamic pressure</span><strong id="pressure">15.3 Pa</strong></div><div class="flow-stat"><span>Reynolds number</span><strong id="reynolds">1.0 × 10⁵</strong></div><div class="flow-stat"><span>Sheet mass</span><strong id="mass">5.0 g</strong></div><p>Smoke rides a uniform stream and, where it meets the folded surface, slides along it. Not a fluid solver: no pressure field, lift, or wake is computed. Streaks warm up where they touched paper.<br/>q = ½ρv², Re = ρvL/μ with L = 297 mm, ρ = 1.225 kg/m³, μ = 1.81 × 10⁻⁵ Pa·s.</p></div>
    <div class="viewport-bottom"><span id="backend">Starting renderer…</span><span id="view-hint">Drag background to orbit <b>·</b> Scroll to zoom</span></div>
    <div class="loading" id="loading">Setting out a fresh sheet…</div>
  </div>
  <div class="fold-deck"><div class="fold-heading"><div><span class="tiny-label" id="step-count">FOLD 05 / 06</span><h2 id="step-name"></h2><p id="step-hint"></p></div><div class="fold-actions"><button id="new-sheet" class="quiet-button">Fresh sheet</button><button id="custom-crease" class="quiet-button">${icon('cut', 16)} Draw crease</button><button id="next" class="primary-button">Next fold ${icon('arrow', 17)}</button></div></div><div class="crease-options" id="crease-options" hidden></div><div class="timeline"><button id="play" class="play-button" aria-label="Play folding sequence">${icon('play', 17)}</button><button id="undo" class="undo-button" aria-label="Previous fold">${icon('undo', 17)}</button><div class="scrubber"><input id="progress" aria-label="Fold sequence" type="range" min="0" max="6" step=".001" value="4.35"/><div class="timeline-labels"><span>FLAT</span><div id="ticks"><span>01</span><span>02</span><span>03</span><span>04</span><span>05</span></div><span>DONE</span></div></div><output id="angle">5°</output></div></div>
</section></main><footer class="footer"><span>Paper Studio 0.3</span><span></span><span>Local only · nothing is uploaded</span></footer><div class="toast" id="toast" role="status"></div>`;
const get = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const engine = new PaperEngine();
const audio = new PaperAudio();
let paper = 'ivory', gsm = 80, playing = false, lastStored = '', autosaveClock = 0;
let flexWeightPreset: FlexWeightPreset = 'trained', flexPending = false;
let storageAvailable = true, unrecoveredSave: string | null = null;
try {
  const stored = localStorage.getItem('paper-studio-v1');
  if (stored !== null) {
    try {
      const data = engine.restore(JSON.parse(stored)); paper = ['ivory','blue','coral','sage'].includes(data.paper) ? data.paper : 'ivory'; gsm = [70,80,120].includes(data.gsm) ? data.gsm : 80;
    } catch {
      unrecoveredSave = stored;
      document.querySelector('.local-note')!.textContent = 'Saved design could not be recovered. Autosave is paused.';
      get('recovery-actions').hidden = false;
    }
  }
} catch {
  storageAvailable = false;
  document.querySelector('.local-note')!.textContent = 'Browser storage unavailable. Use Save design to keep your work.';
}
function download(text: string, filename: string) {
  const url = URL.createObjectURL(new Blob([text], { type: 'application/json' }));
  const a = document.createElement('a'); a.href = url; a.download = filename; a.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
}
get('download-recovery').onclick = () => { if (unrecoveredSave !== null) download(unrecoveredSave, 'paper-studio-unrecovered.json'); };
get('resume-autosave').onclick = () => {
  if (!window.confirm('Replace the unrecovered browser save with this current design? Download the unrecovered save first if you want to keep it.')) return;
  // Write before dismissing the warning. A full/unavailable store must leave recovery data intact.
  try {
    const save = JSON.stringify(engine.serialize(gsm, paper)); localStorage.setItem('paper-studio-v1', save); lastStored = save;
    unrecoveredSave = null; get('recovery-actions').hidden = true;
    document.querySelector('.local-note')!.textContent = 'Saved in this browser';
  } catch { toast('Could not save in this browser. Download your designs to keep them.'); }
};
const scene = new StudioScene(get('viewport'), engine);
scene.setPaper(paper);
window.addEventListener('pointerdown', () => audio.unlock(), { capture: true });
window.addEventListener('keydown', () => audio.unlock(), { capture: true });
function toast(message: string) { get('toast').textContent = message; get('toast').classList.add('visible'); window.setTimeout(() => get('toast').classList.remove('visible'), 3500); }
function setPlaying(value: boolean) { playing = value; get('play').innerHTML = icon(value ? 'pause' : 'play', 17); get('play').setAttribute('aria-label', value ? 'Pause folding sequence' : 'Play folding sequence'); }
function setCrease(value: boolean) { if (value) disableFlex(); scene.creaseMode = value; get('custom-crease').classList.toggle('active', value); get('custom-crease').setAttribute('aria-pressed', String(value)); get('stage-note').innerHTML = `<span class="pulse"></span>${value ? 'Draw a line across the paper. The smaller side lifts.' : 'Drag a flap to fold it.'}`; if (value) hideCreaseOptions(); }
function syncFlexControls() {
  const active = scene.flexMode && scene.flex.active;
  const btn = get<HTMLButtonElement>('flex-mode');
  btn.classList.toggle('active', active);
  btn.setAttribute('aria-pressed', String(active));
  btn.disabled = flexPending || scene.tunnel;
  get('flex-panel').hidden = !active;
  get<HTMLSelectElement>('flex-weights').value = flexWeightPreset;
  if (!active) {
    get('flex-stats').textContent = '';
    return;
  }
  const t = scene.flex.telemetry;
  const backendLabel = t.backend === 'webgpu' ? 'WebGPU' : 'CPU';
  const strainLabel = t.exploded ? `UNSTABLE (${t.edgeStrainRmsPct.toFixed(1)}%)` : `${t.edgeStrainRmsPct.toFixed(2)}% strain`;
  get('flex-stats').textContent = `${backendLabel} · ${t.lastStepMs.toFixed(1)} ms · ${strainLabel} · ${t.wingDispMaxMm.toFixed(1)} mm`;
}
function disableFlex() {
  if (!scene.flexMode && !scene.flex.active) return;
  scene.exitFlex();
  syncFlexControls();
  updateUI();
}
async function setFlexMode(
  enabled: boolean,
  options?: { weightPreset?: FlexWeightPreset; preferredBackend?: FlexBackendKind },
) {
  if (!enabled) {
    disableFlex();
    return;
  }
  if (flexPending) return;
  flexPending = true;
  if (options?.weightPreset) flexWeightPreset = options.weightPreset;
  setPlaying(false);
  if (scene.creaseMode) setCrease(false);
  if (scene.tunnel) setMode(false);
  if (scene.exploded) {
    scene.exploded = 0;
    get('explode').classList.remove('active');
    get('explode').setAttribute('aria-pressed', 'false');
  }
  syncFlexControls();
  try {
    const telemetry = await scene.enterFlex({
      gsm,
      stiffness: engine.stiffness,
      weightPreset: flexWeightPreset,
      preferredBackend: options?.preferredBackend,
    });
    if (telemetry.fallbackReason) {
      toast('WebGPU unavailable for flex solver; using CPU fallback.');
    }
  } catch (error) {
    scene.exitFlex();
    toast(error instanceof Error ? error.message : 'Live flex could not start.');
  } finally {
    flexPending = false;
    syncFlexControls();
    updateUI();
  }
}
function hideCreaseOptions() { get('crease-options').hidden = true; }
let renderedCrease = '';
/** The newest crease, while you are on it, shows which flaps can lift without tearing, its side, and how far it closes. */
function renderCreaseOptions() {
  const index = engine.folds.length - 1, last = engine.folds[index], bar = get('crease-options');
  const key = last?.name.startsWith(CUSTOM) ? `${engine.revision}` : '';
  if (key === renderedCrease) return;
  renderedCrease = key;
  if (!key) { bar.innerHTML = ''; bar.hidden = true; return; }
  const groups = engine.flapGroups(index), chosen = Math.min(last.flap ?? groups.length, groups.length), degrees = Math.round(Math.abs(last.angle) * 180 / Math.PI);
  let layers = 0;
  const choices = groups.map((g, i) => { layers += g.layers; const n = i + 1; const label = n === groups.length ? 'Whole stack' : n === 1 ? 'Top flap' : `Top ${n} flaps`; return `<button data-flap="${n}" class="${n === chosen ? 'active' : ''}" aria-pressed="${n === chosen}">${label} <small>${layers} ${layers === 1 ? 'layer' : 'layers'}</small></button>`; });
  bar.innerHTML = `<span class="tiny-label"></span>${groups.length > 1 ? choices.join('') : ''}<button data-flip>Lift the other side</button><label class="angle">Close to <input type="range" min="15" max="180" step="5" value="${degrees}" aria-label="Crease angle"/><output>${degrees === 180 ? 'flat' : `${degrees}°`}</output></label><span class="gap"></span><button data-remove>Remove crease</button>`;
  bar.querySelector('.tiny-label')!.textContent = last.name.toUpperCase();
  bar.querySelectorAll<HTMLButtonElement>('[data-flap]').forEach(b => b.onclick = () => { setPlaying(false); const result = engine.retune({ flap: Number(b.dataset.flap) }); if (typeof result === 'string') toast(result); updateSettings(); });
  bar.querySelector<HTMLButtonElement>('[data-flip]')!.onclick = () => { setPlaying(false); const before = engine.folds[index].side; const result = engine.retune({ flip: true }); if (typeof result === 'string') toast(result); else if (engine.folds[index].side === before) toast('The other side is attached to a standing flap and cannot lift.'); updateSettings(); };
  const angle = bar.querySelector<HTMLInputElement>('.angle input')!;
  angle.oninput = () => { const d = Number(angle.value); bar.querySelector('.angle output')!.textContent = d === 180 ? 'flat' : `${d}°`; };
  angle.onchange = () => { setPlaying(false); const result = engine.retune({ angle: Number(angle.value) * Math.PI / 180 }); if (typeof result === 'string') toast(result); updateSettings(); };
  bar.querySelector<HTMLButtonElement>('[data-remove]')!.onclick = () => { setPlaying(false); engine.removeLast(); updateSettings(); updateUI(); toast('Crease removed.'); };
}
function updateSettings() {
  document.querySelectorAll<HTMLButtonElement>('[data-design]').forEach(b => { const selected = b.dataset.design === engine.design; b.classList.toggle('selected', selected); b.setAttribute('aria-pressed', String(selected)); });
  document.querySelectorAll<HTMLButtonElement>('[data-paper]').forEach(b => { const selected = b.dataset.paper === paper; b.classList.toggle('selected', selected); b.setAttribute('aria-pressed', String(selected)); });
  get('paper-name').textContent = paper[0].toUpperCase() + paper.slice(1);
  get<HTMLInputElement>('stiffness').value = String(engine.stiffness); get('stiffness-value').textContent = String(engine.stiffness);
  get<HTMLSelectElement>('stock').value = String(gsm);
  get('model-name').textContent = !engine.folds.length ? 'Blank sheet' : engine.isCustom() ? 'Custom' : engine.design === 'dart' ? 'Dart' : 'Glider';
  const layers = engine.layerCount(engine.folds.length);
  get('model-meta').textContent = `${engine.folds.length} ${engine.folds.length === 1 ? 'fold' : 'folds'} · ${layers} ${layers === 1 ? 'layer' : 'layers'} · A4${engine.isCustom() ? ` · from ${engine.design}` : ''}`;
  get<HTMLInputElement>('progress').max = String(engine.folds.length);
  get('ticks').innerHTML = engine.folds.slice(1).map((_, i) => `<span>${String(i + 1).padStart(2, '0')}</span>`).join('');
  get('mass').textContent = `${(.210 * .297 * gsm).toFixed(1)} g`;
  renderCreaseOptions();
}
function updateUI() {
  const empty = engine.folds.length === 0;
  get('stage-note').lastChild!.textContent = scene.flexMode ? 'Drag a wing to flex it.' : scene.creaseMode ? 'Draw a line across the paper. The smaller side lifts.' : empty ? 'Draw a crease to start folding.' : 'Drag a flap to fold it.';
  const i = Math.min(Math.floor(engine.target), engine.folds.length - 1), done = engine.target >= engine.folds.length - .001;
  get('step-count').textContent = empty ? 'FLAT SHEET' : done ? 'COMPLETE' : `FOLD ${String(i + 1).padStart(2, '0')} / ${String(engine.folds.length).padStart(2, '0')}`;
  get('step-name').textContent = empty ? 'Your blank sheet' : done ? 'Finished' : engine.folds[i].name;
  get('step-hint').textContent = empty ? 'Draw a crease to start your own design.' : done ? (engine.canCrease(engine.folds.length) ? 'Draw another crease, separate the layers, or open the wind tunnel.' : 'Separate the layers or open the wind tunnel.') : engine.folds[i].hint;
  get<HTMLInputElement>('progress').value = String(engine.progress);
  get<HTMLInputElement>('progress').style.setProperty('--progress', `${empty ? 0 : engine.progress / engine.folds.length * 100}%`);
  const actualIndex = Math.min(Math.floor(engine.progress), engine.folds.length - 1);
  const fraction = engine.progress === engine.folds.length ? 1 : engine.progress % 1;
  get('angle').textContent = `${empty ? 0 : Math.round(Math.abs(engine.folds[actualIndex].angle) * fraction * 180 / Math.PI)}°`;
  get<HTMLInputElement>('progress').disabled = empty || scene.tunnel;
  get<HTMLButtonElement>('play').disabled = empty || scene.tunnel;
  get<HTMLButtonElement>('undo').disabled = empty || scene.tunnel || engine.target <= .001;
  get<HTMLButtonElement>('next').disabled = done || scene.tunnel;
  get<HTMLButtonElement>('custom-crease').disabled = scene.tunnel || !engine.canCrease();
  get<HTMLButtonElement>('custom-crease').title = engine.canCrease() ? 'Draw a new crease on the flat paper' : 'No flat paper left to crease here';
  const last = engine.folds[engine.folds.length - 1];
  get('crease-options').hidden = scene.tunnel || scene.creaseMode || scene.flexMode || !last?.name.startsWith(CUSTOM) || engine.target < engine.folds.length - 1 + 1e-6;
  get<HTMLButtonElement>('new-sheet').disabled = scene.tunnel;
  if (scene.flexMode) syncFlexControls();
}
scene.onFold = value => { setPlaying(false); engine.seek(value); };
scene.onRelease = value => engine.seek(value);
scene.onInteract = () => setPlaying(false);
scene.onCrease = (a, b) => { const result = engine.addFold(a, b); if (typeof result === 'string') { toast(result); return; } setCrease(false); scene.view(); updateSettings(); updateUI(); audio.crease(.7); toast(result.length > 1 ? 'Crease added. Choose what lifts, then drag the flap.' : 'Crease added. Drag the flap or scrub the timeline.'); };
get('progress').addEventListener('input', event => { disableFlex(); setPlaying(false); setCrease(false); engine.seek(Number((event.target as HTMLInputElement).value), true); });
get('play').onclick = () => { disableFlex(); setCrease(false); if (!playing && engine.target >= engine.folds.length - .01) engine.seek(0, true); setPlaying(!playing); };
get('next').onclick = () => { disableFlex(); setPlaying(false); engine.seek(Math.floor(engine.target + .001) + 1); };
get('undo').onclick = () => { disableFlex(); setPlaying(false); engine.seek(Math.max(0, Math.ceil(engine.target - .001) - 1)); };
get('new-sheet').onclick = () => { disableFlex(); setPlaying(false); setCrease(false); engine.setDesign(engine.design); updateSettings(); toast('Fresh sheet.'); };
get('custom-crease').onclick = () => {
  disableFlex();
  setPlaying(false);
  if (scene.creaseMode) { setCrease(false); return; }
  engine.seek(engine.step(), true);
  if (!engine.canCrease()) { toast('No flat paper left to crease here. Step back first.'); return; }
  setCrease(true); scene.view(true);
  if (engine.step() < engine.folds.length) toast(`A crease here replaces the recipe after step ${engine.step()}.`);
};
get('orbit').onclick = () => scene.view();
get('top').onclick = () => scene.view(true);
get('explode').onclick = () => { if (!scene.exploded) disableFlex(); scene.exploded = scene.exploded ? 0 : 1; get('explode').classList.toggle('active', !!scene.exploded); get('explode').setAttribute('aria-pressed', String(!!scene.exploded)); if (scene.exploded) toast('Layers separated. Turn off to fold again.'); };
get('roll').onclick = () => { scene.roll = (scene.roll + 1) % 4; if (scene.flexMode) void setFlexMode(true); };
get('sound').onclick = () => { audio.unlock(); audio.setEnabled(!audio.enabled); syncSound(); if (audio.enabled) audio.crease(.6); };
function syncSound() { get('sound').innerHTML = icon(audio.enabled ? 'sound' : 'muted'); get('sound').setAttribute('aria-pressed', String(audio.enabled)); get('sound').classList.toggle('active', !audio.enabled); get('sound').title = audio.enabled ? 'Paper sounds on' : 'Paper sounds off'; }
syncSound();
get('wireframe').onclick = () => { scene.setWireframe(!scene.wireframe); get('wireframe').classList.toggle('active', scene.wireframe); get('wireframe').setAttribute('aria-pressed', String(scene.wireframe)); };
document.querySelectorAll<HTMLButtonElement>('[data-design]').forEach(b => b.onclick = () => { disableFlex(); setPlaying(false); setCrease(false); setMode(false); engine.setDesign(b.dataset.design as Design); updateSettings(); });
document.querySelectorAll<HTMLButtonElement>('[data-paper]').forEach(b => b.onclick = () => { paper = b.dataset.paper!; scene.setPaper(paper); updateSettings(); });
get('stock').onchange = () => { gsm = Number(get<HTMLSelectElement>('stock').value); if (scene.flexMode) scene.flex.setMaterial({ gsm, stiffness: engine.stiffness }); updateSettings(); };
get('stiffness').oninput = () => { engine.stiffness = Number(get<HTMLInputElement>('stiffness').value); get('stiffness-value').textContent = String(engine.stiffness); if (scene.flexMode) scene.flex.setMaterial({ gsm, stiffness: engine.stiffness }); };
get('flex-mode').onclick = () => { void setFlexMode(!scene.flexMode); };
get('flex-weights').onchange = () => { flexWeightPreset = get<HTMLSelectElement>('flex-weights').value as FlexWeightPreset; if (scene.flexMode) void setFlexMode(true, { weightPreset: flexWeightPreset }); };
get('flex-impulse').onclick = () => { if (scene.flexMode && scene.flex.active) scene.flex.pulseWingFlex(0.025, 20, 120); };
get('flex-reset').onclick = () => { if (scene.flexMode && scene.flex.active) { scene.flex.resetPose(); syncFlexControls(); } };
function setMode(tunnel: boolean) {
  if (tunnel) disableFlex();
  scene.tunnel = tunnel; setCrease(false); setPlaying(false);
  if (tunnel) { engine.seek(engine.folds.length); scene.view(); }
  get('tunnel-panel').hidden = !tunnel; get('viewport').classList.toggle('is-tunnel', tunnel);
  for (const [id, active] of [['studio-mode', !tunnel], ['tunnel-mode', tunnel]] as const) { get(id).classList.toggle('active', active); get(id).setAttribute('aria-pressed', String(active)); }
  get('stage-note').hidden = tunnel;
  syncFlexControls();
  updateUI();
}
get('studio-mode').onclick = () => setMode(false);
get('tunnel-mode').onclick = () => setMode(true);
get('pitch').oninput = () => { scene.pitch = Number(get<HTMLInputElement>('pitch').value); get('pitch-value').textContent = `${scene.pitch}°`; };
get('airspeed').oninput = () => { scene.windSpeed = Number(get<HTMLInputElement>('airspeed').value); get('airspeed-value').textContent = `${scene.windSpeed} m/s`; get('pressure').textContent = `${(.5 * 1.225 * scene.windSpeed ** 2).toFixed(1)} Pa`; const re = 1.225 * scene.windSpeed * .297 / 1.81e-5; get('reynolds').textContent = `${(re / 10 ** Math.floor(Math.log10(re))).toFixed(1)} × 10${String(Math.floor(Math.log10(re))).replace(/\d/g, d => '⁰¹²³⁴⁵⁶⁷⁸⁹'[Number(d)])}`; };
get('export').onclick = () => {
  download(JSON.stringify(engine.serialize(gsm, paper), null, 2), `paper-studio-${engine.design}.json`); toast('Design saved.');
};
get('import').onclick = () => get<HTMLInputElement>('import-file').click();
get('import-file').onchange = async () => {
  const input = get<HTMLInputElement>('import-file'), file = input.files?.[0]; if (!file) return;
  try {
    if (file.size > 100_000) throw new Error('Design file is too large.');
    disableFlex();
    const data = engine.restore(JSON.parse(await file.text())); paper = ['ivory','blue','coral','sage'].includes(data.paper) ? data.paper : 'ivory'; gsm = [70,80,120].includes(data.gsm) ? data.gsm : 80;
    scene.setPaper(paper); setMode(false); updateSettings(); toast('Design opened.');
  } catch (error) { toast(error instanceof Error ? error.message : 'Could not open that design.'); } finally { input.value = ''; }
};
window.addEventListener('keydown', e => { if ((e.target as HTMLElement).matches('input,select,button,a') || e.ctrlKey || e.metaKey || scene.tunnel) return; if (e.code === 'Space') { e.preventDefault(); get('play').click(); } if (e.key === 'ArrowRight') get('next').click(); if (e.key === 'ArrowLeft') get('undo').click(); });
updateSettings(); updateUI();
if (import.meta.env.DEV) Object.assign(window, { studio: { engine, scene, audio, updateUI, updateSettings, setFlexMode, exportHandoff: () => scene.exportHandoff(gsm, paper) } });
async function start() {
  try {
    await scene.init(); get('backend').innerHTML = `<span class="dot"></span> ${scene.backend} / TSL paper`; get('loading').remove();
    let last = performance.now(), elapsed = 0, lastStep = Math.floor(engine.progress + 1e-6);
    scene.renderer.setAnimationLoop((now: number) => {
      const dt = clamp((now - last) / 1000, 0, .05); last = now; elapsed += dt;
      if (playing) { engine.seek(engine.target + dt * .42); if (engine.target >= engine.folds.length) setPlaying(false); }
      engine.update(dt); scene.render(dt, elapsed); updateUI();
      // Rustle follows paper motion under the pointer and around the hinge; a press sounds when a fold crosses a step.
      audio.slide(Math.max(scene.contact * .8, Math.min(1, Math.abs(engine.velocity) / 2.5)), dt);
      const step = Math.floor(engine.progress + 1e-6);
      if (step !== lastStep) {
        // Arriving on a step is a firm press; leaving one is the softer sound of a crease being lifted.
        const arriving = Math.abs(engine.progress - Math.round(engine.progress)) < 1e-4;
        audio.crease(arriving ? Math.min(1, .5 + Math.abs(engine.velocity) / 3) : .3);
      }
      lastStep = step;
      autosaveClock += dt;
      if (autosaveClock > .5 && storageAvailable && unrecoveredSave === null) {
        autosaveClock = 0; const save = JSON.stringify(engine.serialize(gsm, paper));
        if (save !== lastStored) try { localStorage.setItem('paper-studio-v1', save); lastStored = save; } catch { storageAvailable = false; document.querySelector('.local-note')!.textContent = 'Use Save design to keep your work'; }
      }
    });
  } catch (error) { get('loading').textContent = 'The 3D renderer could not start. Try a browser with WebGPU or WebGL 2 enabled.'; console.error(error); }
}
void start();
