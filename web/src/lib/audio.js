// Silnik audio: odtwarzanie pliku albo mikrofon -> (1) filtr basu do wizualizacji na zywo,
// (2) bufor pierscieniowy ostatnich N sekund wysylany do analizy na serwer.
export class AudioEngine {
  constructor() {
    this.el = new Audio();
    this.el.preload = 'auto';
    this.ctx = null;
    this.mode = null;          // 'file' | 'mic' | null
    this.mediaNode = null;
    this.micNode = null;
    this.micStream = null;
    this.ring = null;
    this.ringPos = 0;
    this.ringFilled = 0;
    this.peak = 1e-4;
  }

  async init(windowS = 6) {
    if (this.ctx) {
      if (this.ctx.state === 'suspended') await this.ctx.resume();
      return;
    }
    const Ctx = window.AudioContext || window.webkitAudioContext;
    const ctx = (this.ctx = new Ctx());

    this.input = ctx.createGain();
    // Pasmo sub-basu jak w audio_dsp.extract_hilbert_envelope (20-150 Hz)
    const hp = ctx.createBiquadFilter(); hp.type = 'highpass'; hp.frequency.value = this.bassLow ?? 20;
    const lp = ctx.createBiquadFilter(); lp.type = 'lowpass'; lp.frequency.value = this.bassHigh ?? 150;
    this.analyser = ctx.createAnalyser();
    this.analyser.fftSize = 1024;
    this.bassBuf = new Float32Array(this.analyser.fftSize);
    this.input.connect(hp); hp.connect(lp); lp.connect(this.analyser);

    // Pelne pasmo -> 3 pasma do kolorowej fali na zywo
    this.fullAnalyser = ctx.createAnalyser();
    this.fullAnalyser.fftSize = 2048;
    this.fullAnalyser.smoothingTimeConstant = 0.3;
    this.fBuf = new Float32Array(this.fullAnalyser.frequencyBinCount);
    this.bandPeak = { low: 1e-6, mid: 1e-6, high: 1e-6 };
    this.input.connect(this.fullAnalyser);

    // Przechwytywanie probek (ScriptProcessor: prosty i dziala wszedzie)
    this.ring = new Float32Array(Math.ceil(windowS * ctx.sampleRate));
    const proc = ctx.createScriptProcessor(4096, 1, 1);
    proc.onaudioprocess = (e) => {
      if (!this.mode) return;
      const data = e.inputBuffer.getChannelData(0);
      for (let i = 0; i < data.length; i++) {
        this.ring[this.ringPos] = data[i];
        this.ringPos = (this.ringPos + 1) % this.ring.length;
      }
      this.ringFilled = Math.min(this.ring.length, this.ringFilled + data.length);
    };
    const mute = ctx.createGain(); mute.gain.value = 0;
    this.input.connect(proc); proc.connect(mute); mute.connect(ctx.destination);
    await ctx.resume();
  }

  _detach() {
    if (this.mediaNode) { this.mediaNode.disconnect(); this.mediaNode.connect(this.ctx.destination); }
    if (this.micNode) { this.micNode.disconnect(); this.micNode = null; }
    if (this.micStream) { this.micStream.getTracks().forEach((t) => t.stop()); this.micStream = null; }
    this.ringFilled = 0;
    this.mode = null;
  }

  useFile(url) {
    const abs = new URL(url, location.href).href;
    if (this.el.src !== abs) this.el.src = abs;
    if (this.mode === 'file') return;
    this._detach();
    if (!this.mediaNode) {
      this.mediaNode = this.ctx.createMediaElementSource(this.el);
      this.mediaNode.connect(this.ctx.destination);
    }
    this.mediaNode.connect(this.input);
    this.mode = 'file';
  }

  async useMic() {
    if (this.mode === 'mic') return;
    this.el.pause();
    this._detach();
    this.micStream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
    this.micNode = this.ctx.createMediaStreamSource(this.micStream);
    this.micNode.connect(this.input); // nie do glosnikow - brak sprzezenia
    this.mode = 'mic';
  }

  stop() {
    this.el.pause();
    if (this.ctx) this._detach();
  }

  capturing() {
    return !!this.mode && (this.mode === 'mic' || !this.el.paused);
  }

  // Poziom basu 0..1 z automatyczna regulacja wzmocnienia (do wizualizacji)
  bassLevel() {
    if (!this.analyser || !this.capturing()) return null;
    this.analyser.getFloatTimeDomainData(this.bassBuf);
    let s = 0;
    for (let i = 0; i < this.bassBuf.length; i++) s += this.bassBuf[i] * this.bassBuf[i];
    const rms = Math.sqrt(s / this.bassBuf.length);
    this.peak = Math.max(rms, this.peak * 0.995, 1e-4);
    return Math.min(1, rms / this.peak);
  }

  // Poziomy 3 pasm 0..255 (jak fala z analizy), z automatycznym wzmocnieniem na pasmo
  bands() {
    if (!this.fullAnalyser || !this.capturing()) return null;
    this.fullAnalyser.getFloatFrequencyData(this.fBuf);
    const binHz = this.ctx.sampleRate / this.fullAnalyser.fftSize;
    const [loHz, hiHz] = this.bandsHz || [200, 2000];
    const sums = { low: 0, mid: 0, high: 0 };
    for (let i = 1; i < this.fBuf.length; i++) {
      const f = i * binHz;
      if (f < 20) continue;
      const p = Math.pow(10, this.fBuf[i] / 10);
      sums[f < loHz ? 'low' : f < hiHz ? 'mid' : 'high'] += p;
    }
    const out = {};
    for (const k of ['low', 'mid', 'high']) {
      const v = Math.sqrt(sums[k]);
      this.bandPeak[k] = Math.max(v, this.bandPeak[k] * 0.997, 1e-6);
      out[k] = 255 * Math.sqrt(Math.min(1, v / this.bandPeak[k]));
    }
    return out;
  }

  // Ostatnie N sekund w kolejnosci chronologicznej (null gdy < 1.5 s)
  window() {
    if (!this.ring || this.ringFilled < this.ctx.sampleRate * 1.5) return null;
    const n = this.ringFilled, len = this.ring.length;
    const out = new Float32Array(n);
    const start = (this.ringPos - n + len) % len;
    for (let i = 0; i < n; i++) out[i] = this.ring[(start + i) % len];
    return out;
  }
}
