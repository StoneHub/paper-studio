import { InteractionTuning } from '../config/interaction-tuning';
import { TopologyPaperMesh } from './TopologyPaperMesh';

export class PaperSceneV2 extends TopologyPaperMesh {
  constructor(tuning: InteractionTuning) {
    super(tuning);
  }
}
