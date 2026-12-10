// DJ USE: DOPASOWANE (lista + panel przejscia) i DL.
// Serwer zwraca liczby i kody (src/dj.py); teksty sklada tu i18n (PL/EN).
import { useEffect, useState } from 'react';
import { api } from '../lib/api.js';
import { getLang, num, stateLabel, t } from '../lib/i18n.js';
import { fmt, fmtBpm } from '../lib/util.js';
import { Empty, Header } from '../components/Header.jsx';
import { go, useApp } from '../hooks.js';

// Przelaczniki kryteriow -> klucze skladowych w src/dj.py
const CRITERIA = [
  ['tempo', (d) => `BPM ±${d?.tempo_max_pct ?? 6}%`],
  ['harmonia', () => 'CAMELOT ±1'],
  ['bas', () => t('dj.crit.bas')],
  ['klimat', () => 'VIBE'],
  ['flow', () => 'FLOW'],
];

// 'Cm' -> 'C-MOLL' / 'C MINOR'
const keyName = (k) => (k ? `${k.name.replace(/m$/, '')}${getLang() === 'pl' ? '-' : ' '}${t(k.mode === 'moll' ? 'minor' : 'major')}`.toUpperCase() : '');
const signed = (x, d = 1) => `${x >= 0 ? '+' : '−'}${num(Math.abs(x), d)}`;
const tagText = (code) => (code.startsWith('state:') ? stateLabel(code.slice(6)).toUpperCase() : t('tag.' + code));
const keyRel = (c) => t('kr.' + c.key_rel) + (c.key_uncertain ? t('kr.uncertain') : '');

function mixText(c, data) {
  const tr = c.transition;
  if (c.out_of_range) return t('mix.cut', { p: data.tempo_max_pct, t: fmt(tr.exit_s) });
  return t('mix.normal', { a: fmt(tr.exit_s), bars: tr.edge_bars, b: fmt(tr.entry_s), k: keyRel(c) })
    + (c.bass_swap ? t('mix.bassSwap') : '');
}

function pitchText(c) {
  if (c.out_of_range) return t('p.out', { p: signed(c.pitch_pct) }); // poza zasiegiem ma pierwszenstwo
  if (c.tempo_mult === 2) return t('p.double');
  if (c.tempo_mult === 0.5) return t('p.half');
  if (Math.abs(c.pitch_pct) < 0.1) return t('p.same');
  return t('p.new', { p: signed(c.pitch_pct) });
}

function flowText(c) {
  const d = Math.round(c.energy_delta);
  const dTxt = `${d >= 0 ? '+' : '−'}${Math.abs(d)}`;
  const s = stateLabel(c.state_b).toUpperCase();
  const txt = c.state_a === c.state_b
    ? t('f.keep', { s, x: Math.abs(d) >= 3 ? t('f.delta', { d: dTxt }) : t('f.nojump') })
    : t('f.change', { s, d: dTxt });
  return txt + (Math.abs(d) >= 12 ? t('f.risk') : '');
}

function Row({ c, on, onClick }) {
  const pitch = c.tempo_mult !== 1 ? (c.tempo_mult === 2 ? '×2' : '÷2') : `${signed(c.pitch_pct)}%`;
  const bar = (v) => ({ height: `${Math.round(v * 0.16)}px` });
  return (
    <button type="button" className={`dj-row${on ? ' on' : ''}`} aria-pressed={on} onClick={onClick}>
      <span className="dj-row-score">{c.score}</span>
      <span className="dj-row-mid">
        <span className="dj-row-t">{c.title}{c.artist ? ` — ${c.artist}` : ''}</span>
        <span className="mono10 soft">{fmtBpm(c.bpm)} BPM ({pitch}){c.key ? ` · ${c.key.camelot}` : ''}</span>
        <span className="mono9 muted ls06">{c.tags.map(tagText).join(' · ')}</span>
      </span>
      <span className="dj-row-r">
        <span className="dj-bars" aria-hidden="true">
          <i style={bar(c.parts.tempo)} /><i style={bar(c.parts.harmonia)} />
          <i className="b" style={bar(c.parts.bas)} /><i className="v" style={bar(c.parts.klimat)} />
        </span>
        <span className="mono9 ls06 dj-src">{t('dj.library')}</span>
      </span>
    </button>
  );
}

export default function Dj() {
  const app = useApp();
  const tr = app.track;
  const [tab, setTab] = useState('dopasowane');
  const [sel, setSel] = useState(0);
  const [off, setOff] = useState(() => new Set(app.store.get('djOff', []).map((k) => (k === 'energia' ? 'flow' : k)))); // stara nazwa
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(false);

  const ready = app.tracks.filter((x) => x.status === 'ready').length;
  const offKey = [...off].sort().join(',');

  // Nowy utwor bazowy -> od pierwszego kandydata
  useEffect(() => { setSel(0); }, [app.trackId, tr?.status, ready]);

  useEffect(() => {
    let cancel = false;
    setError(null);
    if (!tr) { setData(null); return undefined; }
    if (tr.status !== 'ready') { setData(null); setError('analiza'); return undefined; }
    setLoading(true);
    api.dj(tr.id, 'plynnie', [...off])
      .then((d) => { if (!cancel) { setData(d); setSel((s) => (s >= d.candidates.length ? 0 : s)); } })
      .catch((e) => { if (!cancel) { setData(null); setError(e.status === 409 ? 'analiza' : e.message); } })
      .finally(() => { if (!cancel) setLoading(false); });
    return () => { cancel = true; };
  }, [app.trackId, tr?.status, ready, offKey]); // eslint-disable-line react-hooks/exhaustive-deps

  const toggle = (k) => {
    const n = new Set(off);
    if (n.has(k)) n.delete(k); else n.add(k);
    app.store.set('djOff', [...n]);
    setOff(n);
  };
  const loadTrack = async (id) => {
    app.selectTrack(id);
    go('teraz');
    if (app.source === 'plik') await app.play(); // klikniecie = gest uzytkownika
  };

  let body;
  if (tab === 'dl') body = <Empty>{t('dj.dlEmpty')}</Empty>;
  else if (!tr) body = <Empty>{t('dj.noTrack')}</Empty>;
  else if (error === 'analiza') body = <Empty>{t('dj.analysing', { p: Math.round((tr.progress || 0) * 100) })}</Empty>;
  else if (error) body = <Empty>{t('error', { e: error })}</Empty>;
  else if (!data) body = <Empty>{t('loading')}</Empty>;
  else {
    const b = data.base;
    const weights = Object.entries(data.weights)
      .map(([k, w]) => `${t('dj.w.' + k)} ${off.has(k) ? '—' : Math.round(w * 100) + '%'}`).join(' · ');
    const s = data.candidates[sel];
    body = <>
      <div className="dj-main">
        <section className="dj-base">
          <span className="cap">{t('dj.start')}</span>
          <span className="dj-base-t">{tr.title}</span>
          <div className="dj-chips">
            <span className="chip strong">{fmtBpm(b.bpm)} BPM{b.tempo_stable ? '' : ' · ' + t('dj.variable')}</span>
            {b.key && <span className="chip strong">{b.key.camelot} · {keyName(b.key)}</span>}
            <span className="chip">{t('dj.energy', { v: Math.round(b.avg.energy) })}</span>
            <span className="chip">{t('dj.bass', { v: Math.round(b.outro.bass * 100) })}</span>
            <span className="chip">{t('dj.outro', { t: fmt(b.outro_s) })}</span>
          </div>
        </section>
        <section className="dj-crit">
          <div className="dj-crit-row" role="group" aria-label={t('dj.critAria')}>
            {CRITERIA.map(([k, label]) => (
              <button key={k} type="button" aria-pressed={!off.has(k)} className={off.has(k) ? '' : 'on'} onClick={() => toggle(k)}>{label(data)}</button>
            ))}
          </div>
          <span className="mono9 muted">{t('dj.score', { w: weights })}{loading ? ' · …' : ''}</span>
        </section>
        <section className="dj-list">
          {data.candidates.length
            ? data.candidates.map((c, i) => <Row key={c.id} c={c} on={i === sel} onClick={() => setSel(i)} />)
            : <Empty small>{t('dj.noCands')}</Empty>}
        </section>
      </div>
      {s && (
        <section className="dj-panel" aria-live="polite">
          <div className="dj-panel-h">
            <span className="cap">{t('dj.transition', { t: s.title.toUpperCase() })}</span>
            <button type="button" className="link-btn strong" onClick={() => loadTrack(s.id)}>{t('dj.load')}</button>
          </div>
          <span className="dj-panel-mix">{mixText(s, data)}</span>
          <span className="mono10 soft">{pitchText(s)}</span>
          <span className="mono10 soft">{flowText(s)}</span>
        </section>
      )}
    </>;
  }

  return (
    <>
      <Header><span className="mono10 muted ls14">DJ USE</span></Header>
      <nav className="dj-tabs" aria-label={t('dj.tabsAria')}>
        {[['dopasowane', t('dj.matches')], ['dl', t('dj.dl', { n: 0 })]].map(([id, label]) => (
          <button key={id} type="button" aria-current={tab === id ? 'page' : 'false'} className={tab === id ? 'on' : ''} onClick={() => setTab(id)}>{label}</button>
        ))}
      </nav>
      <div className="body dj-body">{body}</div>
    </>
  );
}
