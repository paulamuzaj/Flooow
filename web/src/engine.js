// Silnik aplikacji (poza Reactem): stan odtwarzania, analiza na zywo, sesja.
// Obiekt `app` jest mutowalny jak wczesniej; komponenty React subskrybuja zmiany
// przez useApp() (useSyncExternalStore) i odswiezaja sie przy kazdym emit().
import { api } from './lib/api.js';
import { AudioEngine } from './lib/audio.js';
import { setLang, t } from './lib/i18n.js';

const store = {
  get(k, d) { try { const v = localStorage.getItem('nl.' + k); return v === null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem('nl.' + k, JSON.stringify(v)); } catch { /* prywatne okno */ } },
};

// ------------------------------------------------------------ subskrypcja
let version = 0;
const listeners = new Set();
export function subscribe(fn) { listeners.add(fn); return () => listeners.delete(fn); }
export const getVersion = () => version;
export function emit() { version++; listeners.forEach((fn) => fn()); }

// ---------------------------------------------------------------- stan
export const app = {
  config: null,
  bootError: false,
  tracks: [],
  source: store.get('source', null),     // 'plik' | 'mikrofon' | 'cechy'
  trackId: store.get('trackId', null),
  goal: store.get('goal', null),
  analysis: null,                         // analiza biezacego utworu (z serwera)
  live: { history: [], current: null, on: false, t0: 0, inFlight: false, raws: [], sid: null },
  now: null,                              // biezace wskazniki
  history: [],                            // os czasu biezacego utworu/sluchania
  position: 0,
  duration: 0,
  error: null,
  audio: new AudioEngine(),
  store,

  get track() { return this.tracks.find((x) => x.id === this.trackId) || null; },

  setLang(l) { setLang(l); emit(); },

  setSource(src) {
    if (src === this.source) return;
    this.source = src;
    store.set('source', src);
    this.stopMic();
    this.audio.stop();
    this.resetLive();
    refresh();
  },

  selectTrack(id) {
    if (id === this.trackId) return;
    this.trackId = id;
    store.set('trackId', id);
    this.analysis = null;
    this.resetLive();
    if (this.source === 'plik') this.audio.el.pause();
    loadAnalysis();
    refresh();
  },

  setGoal(id) { this.goal = id; store.set('goal', id); emit(); },

  // Nowe sluchanie = nowy sid (serwer trzyma historie tempa osobno dla kazdego sid)
  resetLive() {
    Object.assign(this.live, { history: [], current: null, raws: [], sid: Math.random().toString(36).slice(2, 12) });
  },

  async play() {
    if (!this.track) return;
    this.error = null;
    await this.audio.init(this.config.live.window_s);
    this.audio.useFile(api.audioUrl(this.track.id));
    try { await this.audio.el.play(); } catch (e) { this.error = t('playFail', { e: e.message }); }
    refresh();
  },

  pause() { this.audio.el.pause(); refresh(); },

  async togglePlay() {
    if (this.audio.el.paused) await this.play(); else this.pause();
  },

  seek(frac) {
    const d = this.audio.el.duration;
    if (isFinite(d)) { this.audio.el.currentTime = frac * d; this.resetLive(); refresh(); }
  },

  async startMic() {
    this.error = null;
    try {
      await this.audio.init(this.config.live.window_s);
      await this.audio.useMic();
      this.resetLive();
      this.live.on = true;
      this.live.t0 = performance.now();
    } catch (e) {
      this.error = location.protocol === 'http:' && location.hostname !== 'localhost' && location.hostname !== '127.0.0.1'
        ? t('micHttps')
        : t('micDenied', { e: e.message });
    }
    refresh();
  },

  stopMic() {
    if (this.live.on) { this.live.on = false; this.audio.stop(); }
    refresh();
  },

  reloadTracks: () => loadTracks(),
};

// ------------------------------------------------------------ dane
async function loadTracks() {
  try { app.tracks = await api.tracks(); } catch (e) { console.warn(e); }
  const tr = app.track;
  if (tr && !app.analysis && tr.status === 'ready') loadAnalysis();
  emit();
}

let analysisReq = null;
async function loadAnalysis() {
  const tr = app.track;
  if (!tr || tr.status !== 'ready') return;
  const id = tr.id;
  if (analysisReq === id) return;
  analysisReq = id;
  try {
    const a = await api.analysis(id);
    if (app.trackId === id) { app.analysis = a; refresh(); }
  } catch (e) { console.warn(e); }
  analysisReq = null;
}

function computeNow() {
  let now = null, hist = [];
  const src = app.source;
  if (src === 'plik' && app.track) {
    const pos = app.audio.el.currentTime || 0;
    app.position = pos;
    app.duration = app.analysis?.duration || (isFinite(app.audio.el.duration) ? app.audio.el.duration : app.track.duration || 0);
    if (app.analysis) {
      // Okna maja t = koniec okna; bierzemy wszystkie do biezacej pozycji
      const ws = app.analysis.windows;
      let n = 0;
      while (n < ws.length && ws[n].t <= pos + 1e-6) n++;
      now = n ? ws[n - 1] : null;
      // ta sama tablica, dopoki nie przybedzie okien (stabilna referencja dla useMemo)
      if (n !== computeNow.n || ws !== computeNow.ws) {
        computeNow.n = n; computeNow.ws = ws;
        computeNow.hist = ws.slice(0, n).filter((w) => !w.silent); // cisza nie wchodzi do statystyk
      }
      hist = computeNow.hist;
    } else {
      hist = app.live.history;
      now = app.live.current;
    }
  } else if (src === 'mikrofon') {
    hist = app.live.history;
    now = app.live.current;
    app.position = app.live.on ? (performance.now() - app.live.t0) / 1000 : (hist.at(-1)?.t || 0);
    app.duration = 0;
  } else if (src === 'cechy' && app.analysis) {
    if (computeNow.cechy !== app.analysis) {
      computeNow.cechy = app.analysis;
      computeNow.cechyHist = app.analysis.windows.filter((w) => !w.silent);
    }
    hist = computeNow.cechyHist;
    now = { ...app.analysis.summary, bpm: app.analysis.bpm, t: app.analysis.duration };
    app.position = app.duration = app.analysis.duration;
  }
  app.now = now;
  app.history = hist;
}

export function refresh() {
  computeNow();
  emit();
}

function median(xs) {
  if (!xs.length) return null;
  const s = [...xs].sort((a, b) => a - b), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

// Analiza na zywo: mikrofon, albo plik ktorego analiza jeszcze trwa
async function liveStep() {
  const live = app.live;
  const need = app.audio.capturing() &&
    (app.source === 'mikrofon' ? live.on : app.source === 'plik' && !app.analysis);
  if (!need || live.inFlight) return;
  const buf = app.audio.window();
  if (!buf) return;
  live.inFlight = true;
  try {
    // Glosnosc wzgledna: mediana poziomu poprzednich buforow z ostatnich loudness_ref_s (jak w analizie pliku)
    const now = performance.now() / 1000;
    live.raws = live.raws.filter((r) => now - r.at <= app.config.live.loudness_ref_s);
    const ref = median(live.raws.map((r) => r.db));
    // Czas konca bufora: pozycja pliku albo czas od wlaczenia mikrofonu (historia tempa na serwerze)
    const tt = app.source === 'plik' ? app.audio.el.currentTime : (performance.now() - live.t0) / 1000;
    if (!live.sid) app.resetLive();
    const r = await api.live(buf, app.audio.ctx.sampleRate, ref, live.sid, tt);
    r.t = Math.round(tt * 10) / 10;
    live.current = r;
    if (!r.silent) {
      live.raws.push({ at: now, db: r.raw_db });
      // nowa tablica = nowa referencja (useMemo w wykresach widzi zmiane)
      live.history = [...live.history.slice(-2399), r];
    }
  } catch (e) { console.warn('live', e); }
  live.inFlight = false;
}

function sessionStep() {
  const n = app.now;
  const listening = (app.source === 'plik' && !app.audio.el.paused) || (app.source === 'mikrofon' && app.live.on);
  if (!n || n.silent || !listening) return;
  const tr = app.track;
  api.event({
    source: app.source, track_id: tr?.id ?? null, title: tr?.title ?? null, artist: tr?.artist ?? null,
    position: app.position, bpm: n.bpm,
    // wszystkie wskazniki (rdzen, kontekst, GEMS) - serwer wymaga pelnego zestawu
    ...Object.fromEntries(app.config.metrics.map((m) => [m.id, n[m.id]])),
  }).catch((e) => console.warn('session', e));
}

// ------------------------------------------------------------- start
let started = false;
export async function start(getRoute) {
  if (started) return;
  started = true;
  try {
    app.config = await api.config();
  } catch {
    app.bootError = true;
    emit();
    return;
  }
  app.audio.bassLow = app.config.bass_filter.low_hz;
  app.audio.bassHigh = app.config.bass_filter.high_hz;
  app.audio.bandsHz = app.config.waveform.bands_hz;
  if (!app.goal) app.goal = app.config.goals[0]?.id;
  await loadTracks();
  if (app.trackId && !app.track) app.selectTrack(null);

  app.audio.el.addEventListener('ended', refresh);
  app.audio.el.addEventListener('play', refresh);
  app.audio.el.addEventListener('pause', refresh);
  refresh();

  setInterval(refresh, 250);
  setInterval(liveStep, app.config.live.interval_s * 1000);
  setInterval(sessionStep, 2000);
  setInterval(() => {
    const busy = app.tracks.some((x) => x.status === 'queued' || x.status === 'analyzing');
    if (busy || getRoute() === 'zrodlo' || (app.track && !app.analysis)) loadTracks();
  }, 3000);
}
