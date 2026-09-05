export class DebugOverlay {
  readonly element = document.createElement('div');

  constructor() {
    this.element.className = 'debug-overlay';
    this.setVisible(false);
  }

  setVisible(visible: boolean): void {
    this.element.dataset.visible = String(visible);
  }

  update(message: string): void {
    this.element.textContent = message;
  }
}
