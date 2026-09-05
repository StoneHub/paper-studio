import {
  InteractionTuning,
  InteractionTuningKey,
  interactionTuningDefaults,
  interactionTuningMeta,
  loadInteractionTuning,
  normalizeTuning,
  publishLocalInteractionTuning,
  publishRemoteInteractionTuning,
  resetInteractionTuning,
  saveInteractionTuning,
  subscribeLocalInteractionTuning,
  subscribeRemoteInteractionTuning,
} from '../config/interaction-tuning';
import '../styles.css';
import './tuning.css';

const root = document.querySelector<HTMLElement>('#tuning-app');
if (!root) {
  throw new Error('Missing tuning app root.');
}
const appRoot = root;

let tuning = loadInteractionTuning();
const controls = new Map<InteractionTuningKey, { range: HTMLInputElement; number: HTMLInputElement; readout: HTMLElement }>();
const status = document.createElement('div');
status.className = 'tuning-status';
status.textContent = 'Local tuning ready.';

render();
subscribeLocalInteractionTuning((next) => applyTuning(next, 'Updated locally.'));
subscribeRemoteInteractionTuning((next) => applyTuning(next, 'Updated from relay.'), (message) => {
  status.textContent = message;
});

function render(): void {
  const header = document.createElement('header');
  header.className = 'tuning-header';
  header.innerHTML = `
    <div>
      <p>Paper Plane Dev Tuning</p>
      <h1>Live interaction variables</h1>
    </div>
  `;

  const openApp = document.createElement('a');
  openApp.href = '/';
  openApp.textContent = 'Open simulator';
  openApp.className = 'tuning-link';

  const reset = document.createElement('button');
  reset.type = 'button';
  reset.textContent = 'Reset defaults';
  reset.addEventListener('click', () => {
    publishTuning(resetInteractionTuning(), 'Defaults restored.');
  });

  const actions = document.createElement('div');
  actions.className = 'tuning-actions';
  actions.append(openApp, reset);
  header.append(actions);

  const groups = new Map<string, InteractionTuningKey[]>();
  for (const key of Object.keys(interactionTuningDefaults) as InteractionTuningKey[]) {
    const group = interactionTuningMeta[key].group;
    groups.set(group, [...(groups.get(group) ?? []), key]);
  }

  const grid = document.createElement('section');
  grid.className = 'tuning-grid';
  for (const [group, keys] of groups) {
    const section = document.createElement('section');
    section.className = 'tuning-section';
    const title = document.createElement('h2');
    title.textContent = group;
    section.append(title, ...keys.map((key) => createControl(key)));
    grid.append(section);
  }

  const jsonPanel = document.createElement('section');
  jsonPanel.className = 'tuning-json';
  const jsonTitle = document.createElement('h2');
  jsonTitle.textContent = 'Editable source defaults';
  const jsonText = document.createElement('p');
  jsonText.textContent = 'Persistent source defaults live in src/config/interaction-tuning.ts. This page writes runtime values immediately to every connected simulator.';
  const json = document.createElement('textarea');
  json.readOnly = true;
  json.value = JSON.stringify(tuning, null, 2);
  json.dataset.role = 'tuning-json';
  jsonPanel.append(jsonTitle, jsonText, json);

  appRoot.append(header, status, grid, jsonPanel);
}

function createControl(key: InteractionTuningKey): HTMLElement {
  const meta = interactionTuningMeta[key];
  const field = document.createElement('label');
  field.className = 'tuning-field';
  field.dataset.tuningKey = key;

  const heading = document.createElement('span');
  heading.className = 'tuning-field__heading';

  const label = document.createElement('span');
  label.textContent = meta.label;
  const readout = document.createElement('span');
  readout.className = 'tuning-field__value';
  heading.append(label, readout);

  const range = document.createElement('input');
  range.type = 'range';
  range.min = String(meta.min);
  range.max = String(meta.max);
  range.step = String(meta.step);

  const number = document.createElement('input');
  number.type = 'number';
  number.min = String(meta.min);
  number.max = String(meta.max);
  number.step = String(meta.step);

  const help = document.createElement('span');
  help.className = 'tuning-field__help';
  help.textContent = meta.help;

  const inputs = document.createElement('span');
  inputs.className = 'tuning-field__inputs';
  inputs.append(range, number);
  field.append(heading, inputs, help);

  const onInput = (event: Event) => {
    const value = Number((event.currentTarget as HTMLInputElement).value);
    const next = normalizeTuning({ ...tuning, [key]: value });
    publishTuning(next, `${meta.label} set to ${formatValue(key, next[key])}.`);
  };
  range.addEventListener('input', onInput);
  number.addEventListener('input', onInput);
  controls.set(key, { range, number, readout });
  updateControl(key);

  return field;
}

function publishTuning(next: InteractionTuning, message: string): void {
  tuning = saveInteractionTuning(next);
  publishLocalInteractionTuning(tuning);
  void publishRemoteInteractionTuning(tuning).catch(() => {
    status.textContent = 'Local updated. Remote relay is not reachable.';
  });
  applyTuning(tuning, message);
}

function applyTuning(next: InteractionTuning, message: string): void {
  tuning = saveInteractionTuning(next);
  for (const key of controls.keys()) {
    updateControl(key);
  }
  const json = appRoot.querySelector<HTMLTextAreaElement>('[data-role="tuning-json"]');
  if (json) {
    json.value = JSON.stringify(tuning, null, 2);
  }
  status.textContent = message;
}

function updateControl(key: InteractionTuningKey): void {
  const control = controls.get(key);
  if (!control) {
    return;
  }
  const value = tuning[key];
  control.range.value = String(value);
  control.number.value = String(value);
  control.readout.textContent = formatValue(key, value);
}

function formatValue(key: InteractionTuningKey, value: number): string {
  const meta = interactionTuningMeta[key];
  const decimals = meta.step < 0.001 ? 4 : meta.step < 0.01 ? 3 : meta.step < 0.1 ? 2 : meta.step < 1 ? 1 : 0;
  return `${value.toFixed(decimals)}${meta.unit ? ` ${meta.unit}` : ''}`;
}
