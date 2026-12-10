// Kolorowa fala w trybie 3-pasmowym (jak w programach DJ):
// niebieski = niskie (bas), pomaranczowy = srednie, bialy = wysokie.
// Pasma rysowane warstwami od tylu: bas najszerszy, wysokie najwezsze.
import { fitCanvas } from './network.js';

export const WAVE_COLORS = { low: '#3B7BFF', mid: '#FF9F43', high: '#FFFFFF' };
const LAYERS = [['low', 1.0], ['mid', 0.62], ['high', 0.3]];
const GAMMA = 1.6; // dane sa skompresowane pierwiastkiem; tu czesciowo odwracamy, zeby pasma nie "zalewaly" fali

function drawBar(ctx, x, bw, cy, half, vals) {
  for (const [k, scale] of LAYERS) {
    const hh = Math.max(0.5, Math.pow(vals[k] / 255, GAMMA) * half * scale);
    ctx.fillStyle = WAVE_COLORS[k];
    ctx.fillRect(x, cy - hh, bw, hh * 2);
  }
}

// Przeglad calego utworu (pasek postepu). Obraz fali w cache, co klatke tylko glowica.
export function drawOverview(cv, wf, pos, dur, cache) {
  const { ctx, w, h } = fitCanvas(cv);
  const n = wf.low.length;
  const key = `${w}x${h}|${n}|${wf.low[0]}|${wf.low[n - 1]}`;
  if (cache.key !== key) {
    const dpr = window.devicePixelRatio || 1;
    const off = document.createElement('canvas');
    off.width = Math.round(w * dpr);
    off.height = Math.round(h * dpr);
    const o = off.getContext('2d');
    o.setTransform(dpr, 0, 0, dpr, 0, 0);
    const bw = 1;
    for (let x = 0; x < w; x += bw) {
      const a = Math.floor((x / w) * n), b = Math.max(a + 1, Math.floor(((x + bw) / w) * n));
      const v = { low: 0, mid: 0, high: 0 };
      for (let i = a; i < b && i < n; i++) {
        v.low = Math.max(v.low, wf.low[i]); v.mid = Math.max(v.mid, wf.mid[i]); v.high = Math.max(v.high, wf.high[i]);
      }
      drawBar(o, x, bw, h / 2, h / 2, v);
    }
    cache.key = key;
    cache.img = off;
  }
  ctx.clearRect(0, 0, w, h);
  ctx.drawImage(cache.img, 0, 0, w, h);
  if (dur > 0 && pos != null) {
    const px = Math.max(0, Math.min(w, (pos / dur) * w));
    ctx.fillStyle = 'rgba(0,0,0,0.55)'; // odegrana czesc przyciemniona
    ctx.fillRect(0, 0, px, h);
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(px - 0.5, 0, 1, h);
  }
}

// Przyblizenie +-span/2 s wokol glowicy, z siatka beatow (jak przewijana fala w decku)
export function drawZoom(cv, wf, pos, grid, span = 8) {
  const { ctx, w, h } = fitCanvas(cv);
  ctx.clearRect(0, 0, w, h);
  const rate = wf.rate, n = wf.low.length, t0 = pos - span / 2;
  const bw = Math.max(1, w / (span * rate) - 0.5);
  for (let x = 0; x < w; x += bw + 0.5) {
    const i = Math.floor((t0 + (x / w) * span) * rate);
    if (i < 0 || i >= n) continue;
    drawBar(ctx, x, bw, h / 2, h / 2 - 1, { low: wf.low[i], mid: wf.mid[i], high: wf.high[i] });
  }
  if (grid?.bpm) {
    const period = 60 / grid.bpm;
    ctx.fillStyle = 'rgba(255,255,255,0.35)';
    for (let k = Math.ceil((t0 - grid.first_beat) / period); ; k++) {
      const t = grid.first_beat + k * period;
      if (t > t0 + span) break;
      ctx.fillRect(((t - t0) / span) * w - 0.5, 0, 1, 4);
      ctx.fillRect(((t - t0) / span) * w - 0.5, h - 4, 1, 4);
    }
  }
  ctx.fillStyle = '#FFFFFF';
  ctx.fillRect(w / 2 - 0.5, 0, 1, h); // glowica
}

// Paski 3 pasm na zywo (mikrofon / plik w trakcie analizy), ostatnie ~2 s
export class BandBars {
  constructor(canvas) { this.cv = canvas; this.vals = []; this.acc = 0; this.prev = 0; }
  draw(now, bands) {
    const dt = this.prev ? Math.min(0.05, (now - this.prev) / 1000) : 0;
    this.prev = now;
    this.acc += dt;
    while (this.acc > 0.033) {
      this.acc -= 0.033;
      this.vals.push(bands || { low: 0, mid: 0, high: 0 });
      if (this.vals.length > 64) this.vals.shift();
    }
    const { ctx, w, h } = fitCanvas(this.cv);
    ctx.clearRect(0, 0, w, h);
    const step = w / 64;
    this.vals.forEach((v, i) => {
      ctx.globalAlpha = 0.25 + 0.75 * ((i + 1) / this.vals.length);
      drawBar(ctx, i * step, Math.max(1, step - 2), h / 2, h / 2 - 1, v);
    });
    ctx.globalAlpha = 1;
  }
}
