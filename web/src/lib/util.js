import { cap, metricLabel, num, t } from './i18n.js';

export const fmt = (s) => {
  if (s == null || !isFinite(s)) return '0:00';
  s = Math.max(0, Math.floor(s));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
};

export const r1 = (n) => Math.round(n * 10) / 10;

// 145 -> "145", 121.5 -> "121,5" (PL) / "121.5" (EN), 0/brak -> "—"
export const fmtBpm = (b) => {
  if (!b) return '—';
  return Math.abs(b - Math.round(b)) < 0.05 ? String(Math.round(b)) : num(b, 1);
};

// {camelot:'8A', name:'Am'} -> "8A · Am"
export const keyLabel = (k) => (k ? `${k.camelot} · ${k.name}` : '');

// Tytul utworu; brak / stary zapis "Nieznany utwor" -> nazwa w jezyku UI
export const trackTitle = (title) => (!title || title === 'Nieznany utwór' ? t('unknownTrack') : title);

// BPM do pokazania: stala siatka utworu (plik/cechy) albo lokalne BPM okna
export function displayBpm(app) {
  const g = app.analysis?.grid;
  if (app.source !== 'mikrofon' && g?.stable) return g.bpm;
  return app.now && !app.now.silent ? app.now.bpm : null;
}

// Czas (t), od ktorego trwa obecny stan
export function stateSince(hist) {
  if (!hist.length) return null;
  const s = hist[hist.length - 1].state;
  let i = hist.length - 1;
  while (i > 0 && hist[i - 1].state === s) i--;
  return hist[i].t;
}

// Najwieksza zmiana energii/nastroju w ostatnich lookback_s sekundach + poczatek trendu
export function trend(hist, cfg) {
  const { lookback_s, min_delta } = cfg.states.trend;
  if (hist.length < 2) return null;
  const last = hist[hist.length - 1];
  let ref = hist[0];
  for (const w of hist) { if (w.t <= last.t - lookback_s) ref = w; else break; }
  const best = ['energy', 'valence']
    .map((k) => ({ k, d: last[k] - ref[k] }))
    .sort((x, y) => Math.abs(y.d) - Math.abs(x.d))[0];
  if (Math.abs(best.d) < min_delta) return { arrow: '→', text: t('tr.none') };
  const dir = Math.sign(best.d);
  let i = hist.length - 1;
  while (i > 0 && dir * (hist[i][best.k] - hist[i - 1][best.k]) > -1) i--;
  return {
    arrow: dir > 0 ? '↑' : '↓',
    text: t('tr.change', { m: cap(metricLabel(best.k)), dir: t(dir > 0 ? 'tr.up' : 'tr.down'), t: fmt(hist[i].t) }),
  };
}

// Moment najwiekszej zmiany (|dEnergia| + |dNastroj| w oknie span_s)
export function largestChange(hist, span = 10) {
  if (hist.length < 3) return null;
  let best = null, j = 0;
  for (let i = 0; i < hist.length; i++) {
    while (j < hist.length - 1 && hist[j].t < hist[i].t + span) j++;
    if (j <= i) break;
    const d = Math.abs(hist[j].energy - hist[i].energy) + Math.abs(hist[j].valence - hist[i].valence);
    if (!best || d > best.d) best = { d, t: (hist[i].t + hist[j].t) / 2 };
  }
  return best && best.d > 0 ? best.t : null;
}
