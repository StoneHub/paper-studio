type ToolbarOptions = {
  onReset: () => void;
  onUndo: () => void;
  onViewToggle: () => void;
  onHelpToggle: () => void;
  onOpen: () => void;
};

export class Toolbar {
  readonly element = document.createElement('div');
  private readonly step = document.createElement('span');
  private readonly status = document.createElement('p');
  private readonly gesture = document.createElement('div');
  private readonly openButton: HTMLButtonElement;
  private readonly help = document.createElement('div');
  private helpVisible = false;

  constructor(private readonly options: ToolbarOptions) {
    this.element.className = 'fold-ui';

    const header = document.createElement('header');
    header.className = 'app-header';
    const identity = document.createElement('div');
    identity.className = 'app-identity';
    identity.innerHTML = '<span class="app-mark">◢</span><span><strong>Paper Plane</strong><small>Fold lab</small></span>';

    const actions = document.createElement('div');
    actions.className = 'app-actions';
    this.openButton = this.button('Open fold', openIcon, this.options.onOpen);
    this.openButton.classList.add('open-fold-button');
    actions.append(
      this.openButton,
      this.button('Undo', undoIcon, this.options.onUndo),
      this.button('Reset', resetIcon, this.options.onReset),
      this.button('View', viewIcon, this.options.onViewToggle),
      this.button('Help', helpIcon, () => this.toggleHelp()),
    );
    header.append(identity, actions);

    const coach = document.createElement('section');
    coach.className = 'fold-coach';
    this.step.className = 'coach-step';
    this.status.className = 'coach-status';
    this.gesture.className = 'gesture-key';
    coach.append(this.step, this.status, this.gesture);

    this.help.className = 'help-card';
    this.help.dataset.visible = 'false';
    this.help.innerHTML = '<strong>Fold, crease, adjust</strong><p>Drag a visible panel edge, then smooth the new crease. Start another fold from that panel, or drag a saved crease across its width to open that hinge partway.</p><small>The green-tinted paper is the subassembly controlled by the selected hinge. Nested folds travel with it; crossing an older hinge is intentionally held for the next engine step.</small>';

    this.element.append(header, coach, this.help);
    this.setMode('fold');
  }

  setStatus(text: string): void {
    this.status.textContent = text;
  }

  setMode(mode: 'fold' | 'crease' | 'done' | 'hinge'): void {
    if (mode === 'fold') {
      this.openButton.dataset.visible = 'false';
      this.step.textContent = 'FOLD';
      this.gesture.innerHTML = '<span><i class="pull-line"></i> Drag an edge</span>';
      return;
    }
    if (mode === 'crease') {
      this.openButton.dataset.visible = 'false';
      this.step.textContent = 'PRESS THE CREASE';
      this.gesture.innerHTML = '<span><i class="smooth-line"></i> Smooth</span>';
      return;
    }
    if (mode === 'hinge') {
      this.openButton.dataset.visible = 'true';
      this.step.textContent = 'HINGE SELECTED';
      this.gesture.innerHTML = '<span><i class="pull-line"></i> Drag across</span>';
      return;
    }
    this.step.textContent = 'CREASE SET';
    this.openButton.dataset.visible = 'true';
    this.gesture.innerHTML = '<span><i class="done-dot">✓</i> Ready</span>';
  }

  private button(label: string, icon: string, onClick: () => void): HTMLButtonElement {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'icon-button';
    button.title = label;
    button.setAttribute('aria-label', label);
    button.innerHTML = icon;
    button.addEventListener('click', onClick);
    return button;
  }

  private toggleHelp(): void {
    this.helpVisible = !this.helpVisible;
    this.help.dataset.visible = String(this.helpVisible);
    this.options.onHelpToggle();
  }
}

const iconAttrs = 'viewBox="0 0 24 24" aria-hidden="true" focusable="false"';
const undoIcon = `<svg ${iconAttrs}><path d="M9 8 5 12l4 4"/><path d="M6 12h7a5 5 0 0 1 5 5"/></svg>`;
const resetIcon = `<svg ${iconAttrs}><path d="M19 7v5h-5"/><path d="M18 12a6 6 0 1 1-1.7-4.2L19 10"/></svg>`;
const viewIcon = `<svg ${iconAttrs}><path d="m12 4 7 4-7 4-7-4 7-4Z"/><path d="m5 12 7 4 7-4M5 16l7 4 7-4"/></svg>`;
const helpIcon = `<svg ${iconAttrs}><circle cx="12" cy="12" r="9"/><path d="M9.8 9a2.3 2.3 0 1 1 3.5 2c-1 .6-1.3 1.1-1.3 2M12 17h.01"/></svg>`;
const openIcon = `<svg ${iconAttrs}><path d="M5 12c2.2-3.4 5.1-5 8.8-4.8"/><path d="m11 4 3 3-3 3"/><path d="M5 16h14"/></svg>`;
