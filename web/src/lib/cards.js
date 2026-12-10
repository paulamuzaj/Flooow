// Karty parametrow wedlug notatki "Co wyciagac z pliku .wav": kazdy wynik odpowiada na
// Co sie dzieje? / Dlaczego? (ktore cechy utworu) / Co to powoduje? (mechanizm z badan) + zrodlo.
// Wszystko to PRZEWIDYWANIE na podstawie dzwieku i badan, nie pomiar mozgu.
import { num, t } from './i18n.js';
import { fmt } from './util.js';

export const CORE_CARDS = ['entrainment', 'groove', 'anticipation', 'tension', 'chills', 'pulse', 'bass'];
export const CONTEXT_CARDS = ['energy', 'tense', 'valence'];

const SOURCES = {
  entrainment: 'Nozaradan i in. 2011; Fujioka i in. 2012; Adler 1946',
  groove: 'Witek i in. 2014; Janata i in. 2012',
  anticipation: 'Salimpoor i in. 2011; Cheung i in. 2019; Huron 2006',
  tension: 'Farbood 2012; Huron 2006',
  chills: 'Sloboda 1991; Grewe i in. 2007',
  pulse: 'Ravignani i Madison 2017; Ding i in. 2017',
  bass: 'Lenc i in. 2018',
  energy: 'Schimmack i Grob 2000; Eerola i Vuoskoski 2011',
  tense: 'Schimmack i Grob 2000; Arnal i in. 2015',
  valence: 'Eerola i Vuoskoski 2011',
};

export const level = (v) => (v >= 67 ? 'high' : v >= 34 ? 'mid' : 'low');
const word = (v, key) => t(`${key}.${level(v * 100)}`);   // v 0..1
const pct = (v) => Math.round((v ?? 0) * 100);

// Najblizsze zdarzenie z osi czasu utworu (tylko analiza pliku)
function nextEvent(app, kinds, horizon = 30) {
  const st = app.analysis?.structure;
  if (!st || app.source !== 'plik') return null;
  const pos = app.position;
  const evs = [
    ...st.sections.filter((s) => kinds.includes(s.kind)).map((s) => ({ t: s.t, kind: s.kind })),
    ...(kinds.includes('chills') ? st.chills.map((c) => ({ t: c.t, kind: 'chills', p: c.p })) : []),
  ].filter((e) => e.t > pos && e.t - pos <= horizon).sort((a, b) => a.t - b.t);
  return evs[0] || null;
}

function trendOf(hist, key, span = 10) {
  if (hist.length < 3) return 0;
  const last = hist[hist.length - 1];
  const ref = [...hist].reverse().find((w) => w.t <= last.t - span) || hist[0];
  return last[key] - ref[key];
}

export function buildCard(id, app) {
  const n = app.now, f = n.feat || {}, gp = n.groove_parts || {}, ad = n.adler || {};
  const v = n[id];
  const card = { id, value: v, level: level(v), source: SOURCES[id], what: '', why: '', effect: '' };
  const bpm = n.bpm || app.analysis?.bpm;
  const lv = card.level;

  switch (id) {
    case 'entrainment': {
      const ratio = { '1:1': 1, '2:1': 0.5, '1:2': 2 }[ad.ratio] ?? 1;
      const hz = bpm ? (bpm / 60) * ratio : 0;
      const band = hz < 4 ? 'delta' : 'theta';
      card.what = ad.locked
        ? t(ad.ratio === '1:1' ? 'c.ent.what.lock' : ad.ratio === '2:1' ? 'c.ent.what.half' : 'c.ent.what.double', { band, hz: num(hz, 2) })
        : t('c.ent.what.slip', { slip: num(ad.slip_hz ?? 0, 2) });
      card.why = t('c.ent.why', {
        pulse: word(f.pulse_clarity ?? 0, 'w.pulse'), P: num(f.pulse_clarity ?? 0, 2), bpm: Math.round(bpm || 0),
        bass: word(f.bass_share ?? 0, 'w.bass'),
        range: t(ad.locked ? 'c.ent.inrange' : 'c.ent.outrange'), K: num(ad.K ?? 0, 2), R: num(ad.R ?? 0, 2),
      });
      card.effect = t(lv === 'low' ? 'c.ent.eff.low' : 'c.ent.eff.high');
      break;
    }
    case 'groove': {
      const S = gp.S;
      const sync = S == null ? t('c.gr.sync.none') : Math.abs(S - 0.35) < 0.12 ? t('c.gr.sync.sweet')
        : S < 0.35 ? t('c.gr.sync.low') : t('c.gr.sync.high');
      card.what = t('c.gr.what', { lvl: t('lvl.' + lv) });
      card.why = t('c.gr.why', { S: S == null ? '—' : num(S, 2), sync, P: num(gp.P ?? 0, 2), B: num(gp.B ?? 0, 2), D: num(gp.D ?? 0, 1) });
      card.effect = t('c.gr.eff');
      break;
    }
    case 'anticipation': {
      const ev = nextEvent(app, ['drop', 'chills']);
      card.what = ev ? t('c.an.what.next', { s: Math.round(ev.t - app.position), kind: t('ev.' + ev.kind) })
        : t(lv === 'low' ? 'c.an.what.flat' : 'c.an.what.rise');
      card.why = t('c.an.why', {
        db: `${(f.loud_rel_db ?? 0) >= 0 ? '+' : '−'}${num(Math.abs(f.loud_rel_db ?? 0), 1)}`,
        bright: t((f.brightening ?? 0) > 0.15 ? 'c.an.bright.up' : 'c.an.bright.flat'),
        s: num(f.surprisal ?? 0, 2), e: num(f.entropy ?? 0, 2),
        ctx: t((f.entropy ?? 1) < 0.7 ? 'c.an.ctx.pred' : 'c.an.ctx.unc'),
      });
      card.effect = t('c.an.eff');
      break;
    }
    case 'tension': {
      const d = trendOf(app.history, 'tension');
      card.what = t('c.te.what', { dir: t(d > 4 ? 'dir.up' : d < -4 ? 'dir.down' : 'dir.flat'), lvl: t('lvl.' + lv) });
      card.why = t('c.te.why', {
        db: `${(f.loud_rel_db ?? 0) >= 0 ? '+' : '−'}${num(Math.abs(f.loud_rel_db ?? 0), 1)}`, on: num(f.onset_rate ?? 0, 1),
        d: num(f.dissonance ?? 0, 2), r: num(f.roughness ?? 0, 2),
      });
      card.effect = t('c.te.eff');
      break;
    }
    case 'chills': {
      const ev = nextEvent(app, ['chills'], 60);
      card.what = (v >= 30 ? t('c.ch.what.now', { p: Math.round(v) }) : t('c.ch.what.none'))
        + (ev ? ' ' + t('c.ch.what.next', { time: fmt(ev.t) }) : '');
      card.why = t('c.ch.why', {
        db: `${(f.jump_db ?? 0) >= 0 ? '+' : '−'}${num(Math.abs(f.jump_db ?? 0), 1)}`, s: num(f.surprisal ?? 0, 2),
      });
      card.effect = t('c.ch.eff');
      break;
    }
    case 'pulse':
      card.what = t('c.pu.what', { w: word(v / 100, 'w.pulse') });
      card.why = t('c.pu.why', {
        P: num(f.pulse_clarity ?? 0, 2), dev: f.iso_dev_ms == null ? '—' : num(f.iso_dev_ms, 0), peak: num(f.mod_peak_hz ?? 0, 2),
      });
      card.effect = t('c.pu.eff');
      break;
    case 'bass':
      card.what = t('c.ba.what', { w: word(v / 100, 'w.bass') });
      card.why = t('c.ba.why', { share: pct(f.bass_share), delta: pct(f.mod_delta_share) });
      card.effect = t('c.ba.eff');
      break;
    case 'energy':
      card.what = t('lvl.' + lv);
      card.why = t('c.en.why', {
        db: `${(f.loud_rel_db ?? 0) >= 0 ? '+' : '−'}${num(Math.abs(f.loud_rel_db ?? 0), 1)}`, on: num(f.onset_rate ?? 0, 1), bpm: Math.round(bpm || 0),
      });
      break;
    case 'tense':
      card.what = t('lvl.' + lv);
      card.why = t('c.ts.why', {
        d: num(f.dissonance ?? 0, 2), r: num(f.roughness ?? 0, 2), e: num(f.entropy ?? 0, 2),
        mode: t((f.mode ?? 0) >= 0 ? 'mode.major' : 'mode.minor'),
      });
      break;
    case 'valence':
      card.what = t('lvl.' + lv);
      card.why = t('c.va.why', { mode: t((f.mode ?? 0) >= 0 ? 'mode.major' : 'mode.minor') });
      break;
    default:
      break;
  }
  return card;
}
