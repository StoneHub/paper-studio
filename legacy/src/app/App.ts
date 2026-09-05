import { DebugOverlay } from '../debug/DebugOverlay';
import { CameraController } from '../input/CameraController';
import { TouchController } from '../input/TouchController';
import { Toolbar } from '../ui/Toolbar';
import { PaperSceneV2 } from '../paper/PaperSceneV2';
import { PaperSurface } from '../paper/PaperSurface';
import { SceneRenderer } from '../render/SceneRenderer';
import {
  InteractionTuning,
  loadInteractionTuning,
  saveInteractionTuning,
  subscribeLocalInteractionTuning,
  subscribeRemoteInteractionTuning,
} from '../config/interaction-tuning';

export class App {
  private readonly renderer: SceneRenderer;
  private readonly paper: PaperSurface;
  private readonly toolbar: Toolbar;
  private readonly debugOverlay: DebugOverlay;
  private readonly touchController: TouchController;
  private readonly cameraController: CameraController;
  private tuning: InteractionTuning = loadInteractionTuning();

  constructor(private readonly root: HTMLElement) {
    this.root.className = 'app-shell';

    this.renderer = new SceneRenderer();
    this.renderer.setTuning(this.tuning);
    this.renderer.setTopView();
    this.paper = new PaperSceneV2(this.tuning);
    this.debugOverlay = new DebugOverlay();

    this.renderer.add(this.paper.group);
    this.root.append(this.renderer.canvas, this.debugOverlay.element);

    this.toolbar = new Toolbar({
      onReset: () => this.reset(),
      onUndo: () => this.undo(),
      onViewToggle: () => this.toggleView(),
      onHelpToggle: () => undefined,
      onOpen: () => void this.openFold(),
    });
    this.root.append(this.toolbar.element);

    this.touchController = new TouchController({
      canvas: this.renderer.canvas,
      renderer: this.renderer,
      paper: this.paper,
      getFoldAngleRadians: () => (Math.max(176, Math.min(178, this.tuning.foldPressAngleDeg)) * Math.PI) / 180,
      onStateChange: (text, stage) => this.setStatus(text, stage),
    });
    this.cameraController = new CameraController({
      canvas: this.renderer.canvas,
      renderer: this.renderer,
      paper: this.paper,
      getTuning: () => this.tuning,
      onStateChange: (text) => this.debugOverlay.update(text),
    });
  }

  start(): void {
    subscribeLocalInteractionTuning((next) => this.applyTuning(next, 'Runtime tuning updated locally.'));
    subscribeRemoteInteractionTuning((next) => this.applyTuning(next, 'Runtime tuning updated from tuning page.'), (message) =>
      this.debugOverlay.update(message),
    );
    this.renderer.start();
    this.setStatus('Drag any edge or corner across the sheet.', 'fold');
    this.debugOverlay.update('Persistent nested panel and hinge prototype.');
  }

  private reset(): void {
    this.paper.reset();
    this.renderer.setTopView();
    this.topView = true;
    this.setStatus('Drag any edge or corner across the sheet.', 'fold');
  }

  private undo(): void {
    this.paper.undo();
    this.renderer.setTopView();
    this.topView = true;
    this.setStatus('Crease undone. Drag an edge to try a new fold.', 'fold');
  }

  private async openFold(): Promise<void> {
    this.setStatus('Opening the fold while keeping its crease…', 'done');
    const opened = (await this.paper.openFold?.()) ?? false;
    this.setStatus(
      opened ? 'Hinge opened; its crease is preserved. Drag a panel edge for the next fold.' : 'Select and press a crease before opening it.',
      opened ? 'fold' : 'crease',
    );
  }

  private topView = true;

  private toggleView(): void {
    this.topView = !this.topView;
    if (this.topView) this.renderer.setTopView();
    else this.renderer.setOrbitView();
  }

  private setStatus(text: string, stage?: import('../input/TouchController').InteractionStage): void {
    this.toolbar.setStatus(text);
    if (stage) this.toolbar.setMode(stage);
    this.debugOverlay.update(text);
  }

  private applyTuning(next: InteractionTuning, message?: string): void {
    this.tuning = saveInteractionTuning(next);
    this.renderer.setTuning(this.tuning);
    this.paper.setTuning(this.tuning);
    if (message) {
      this.debugOverlay.update(message);
    }
  }

}
