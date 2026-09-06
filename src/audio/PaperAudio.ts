/**
 * Procedural paper sounds built from filtered noise, so the studio needs no audio downloads.
 *
 * Two voices: a continuous rustle whose loudness follows how fast paper is moving under the pointer
 * or around a hinge, textured with short random crackle grains; and a crease press, a sharp filtered
 * burst with a little low body and a scatter of fibre snaps. Everything is generated on demand and
 * the audio context is only created after a user gesture, as browsers require.
 */
export class PaperAudio {
  enabled = true;
  private ctx: AudioContext | null = null;
  private master!: GainNode;
  private rustle!: GainNode;
  private noise!: AudioBuffer;
  private level = 0;
  private grainDebt = 0;
  private lastPress = 0;

  constructor() {
    try { this.enabled = localStorage.getItem('paper-studio-sound') !== '0'; } catch { /* Preference is optional. */ }
  }
  setEnabled(value: boolean) {
    this.enabled = value;
    try { localStorage.setItem('paper-studio-sound', value ? '1' : '0'); } catch { /* Preference is optional. */ }
    if (this.master) this.master.gain.setTargetAtTime(value ? .22 : 0, this.ctx!.currentTime, .05);
  }
  /** Creates or resumes the context. Call from a pointer or key event; it is a no-op afterwards. */
  unlock() {
    if (!this.ctx) {
      const Ctx = window.AudioContext ?? (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!Ctx) return;
      this.ctx = new Ctx();
      const ctx = this.ctx;
      this.master = ctx.createGain(); this.master.gain.value = this.enabled ? .22 : 0; this.master.connect(ctx.destination);
      this.noise = ctx.createBuffer(1, ctx.sampleRate * 2, ctx.sampleRate);
      const data = this.noise.getChannelData(0);
      for (let i = 0; i < data.length; i++) data[i] = Math.random() * 2 - 1;
      // Rustle bed: broadband noise shaped toward the 2–6 kHz band where dry paper lives.
      const source = ctx.createBufferSource(); source.buffer = this.noise; source.loop = true;
      const high = ctx.createBiquadFilter(); high.type = 'highpass'; high.frequency.value = 700;
      const peak = ctx.createBiquadFilter(); peak.type = 'peaking'; peak.frequency.value = 3200; peak.Q.value = .9; peak.gain.value = 6;
      const low = ctx.createBiquadFilter(); low.type = 'lowpass'; low.frequency.value = 8500;
      this.rustle = ctx.createGain(); this.rustle.gain.value = 0;
      source.connect(high).connect(peak).connect(low).connect(this.rustle).connect(this.master);
      source.start();
    }
    if (this.ctx.state === 'suspended') void this.ctx.resume();
  }
  /** Drives the rustle. `intensity` is 0–1: how much paper is sliding or flexing right now. */
  slide(intensity: number, dt: number) {
    if (!this.ctx || !this.enabled) return;
    const target = Math.min(1, Math.max(0, intensity));
    // Loudness rises quickly under motion and dies away a little slower, like paper settling.
    this.level += (target - this.level) * (1 - Math.exp(-dt / (target > this.level ? .05 : .16)));
    this.rustle.gain.setTargetAtTime(.12 * Math.pow(this.level, 1.4), this.ctx.currentTime, .03);
    // Crackle grains: dry paper is not smooth noise, it snaps in tiny fibre events.
    this.grainDebt += dt * 40 * Math.pow(this.level, 1.6);
    while (this.grainDebt >= 1) { this.grainDebt -= 1; this.grain(1500 + Math.random() * 4500, .008 + Math.random() * .022, (.03 + .07 * this.level)); }
  }
  /** A crease being pressed home. `strength` scales loudness and body. */
  crease(strength = 1) {
    if (!this.ctx || !this.enabled) return;
    const now = this.ctx.currentTime;
    if (now - this.lastPress < .12) return;
    this.lastPress = now;
    const s = Math.min(1, Math.max(.25, strength));
    // Snap: a burst whose band sweeps down as the fibres give way.
    const snap = this.burst(.11, .2 * s);
    const band = this.ctx.createBiquadFilter(); band.type = 'bandpass'; band.Q.value = 1.6;
    band.frequency.setValueAtTime(5200, now); band.frequency.exponentialRampToValueAtTime(900, now + .09);
    snap.connect(band).connect(this.master);
    // Body: the dull thump of the sheet landing on the stack.
    const body = this.burst(.07, .08 * s);
    const lowpass = this.ctx.createBiquadFilter(); lowpass.type = 'lowpass'; lowpass.frequency.value = 480;
    body.connect(lowpass).connect(this.master);
    // Fibre snaps trailing the press.
    for (let i = 0; i < 7; i++) window.setTimeout(() => this.grain(2500 + Math.random() * 5000, .006 + Math.random() * .012, .07 * s), 8 + Math.random() * 90);
  }
  private burst(duration: number, gain: number): GainNode {
    const ctx = this.ctx!, now = ctx.currentTime;
    const source = ctx.createBufferSource(); source.buffer = this.noise; source.loopStart = Math.random() * 1.5; source.loop = true;
    const env = ctx.createGain(); env.gain.setValueAtTime(0, now);
    env.gain.linearRampToValueAtTime(gain, now + .003); env.gain.exponentialRampToValueAtTime(.0005, now + duration);
    source.connect(env); source.start(now, Math.random() * 1.5); source.stop(now + duration + .02);
    return env;
  }
  private grain(frequency: number, duration: number, gain: number) {
    if (!this.ctx) return;
    const band = this.ctx.createBiquadFilter(); band.type = 'bandpass'; band.frequency.value = frequency; band.Q.value = 2.5 + Math.random() * 3;
    this.burst(duration, gain).connect(band).connect(this.master);
  }
}
