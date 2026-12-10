// Szczegoly groove (otwierane z kafelka GROOVE na TERAZ): poglebiona analiza groove (src/groove.py)
// krzywa groove po taktach + momenty z przyczyna, wzor 16-krokowy wybranej frazy
// (takt x 16 szesnastek x instrument, obwodka = synkopa), poziom podzialu, mikrotiming i swing.
import { Fragment, useEffect, useMemo, useState } from 'react';
import { num, t } from '../lib/i18n.js';
import { fmt, fmtBpm, trackTitle } from '../lib/util.js';
import { Empty, Header } from '../components/Header.jsx';
import { useApp, useRaf, useWidth } from '../hooks.js';

const instName = (k) => t('inst.' + k);

// Takt i szesnastka dla pozycji odtwarzania (null poza siatka)
function locate(G, pos) {
  if (!G || pos == null) return null;
  const bt = G.bar_t;
  if (pos < bt[0] || pos >= bt[bt.length - 1]) return null;
  let lo = 0, hi = bt.length - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (bt[m] <= pos) lo = m; else hi = m; }
  const step = Math.min(15, Math.floor(((pos - bt[lo]) / (bt[lo + 1] - bt[lo])) * 16));
  return { bar: lo, step, phrase: Math.min(Math.floor(lo / G.phrase_bars), G.phrases.length - 1) };
}

// Pozycja odtwarzania w siatce, sledzona w rAF; stan zmienia sie tylko przy nowej szesnastce
function useLoc(app, G) {
  const [loc, setLoc] = useState(null);
  useRaf(() => {
    const on = G && app.source === 'plik';
    const l = on ? locate(G, app.audio.el.currentTime || 0) : null;
    const playing = !app.audio.el.paused;
    setLoc((p) => (p?.bar === l?.bar && p?.step === l?.step && p?.playing === playing && !!p === !!l)
      ? p : l && { ...l, playing });
  });
  return loc;
}

// Synkopy LHL w jednym takcie (jak lhl_cells w groove.py): uderzenie na slabszej pozycji,
// pauza na nastepnej mocniejszej (dla pozycji 14-15 to "raz" nastepnego taktu)
function barSync(row, next0) {
  const w = (k) => (k % 4 === 0 ? 0 : k % 4 === 2 ? -1 : -2);
  const out = new Set();
  for (let n = 0; n < 16; n++) {
    if (!row[n] || w(n) === 0) continue;
    const r = w(n) === -2 ? n + 1 : n + 2;
    if (!(r >= 16 ? next0 : row[r])) out.add(n);
  }
  return out;
}

function causeText(m) {
  const parts = m.causes.map((c) => {
    if (c.kind === 'subdiv') return t('gc.subdiv', { l: t('sub.' + c.level) });
    return t('gc.' + c.kind, { i: t('instg.' + c.inst), I: instName(c.inst) });
  });
  if (!parts.length && m.component && m.component.dg) {
    parts.push(t(`gc.comp.${m.component.part}.${m.component.dg > 0 ? 'up' : 'down'}`));
  }
  return parts.slice(0, 2).join(', ');
}

// Wykres slupkowy groove po taktach (W = szerokosc kontenera w px; viewBox 1:1)
const CURVE_H = 150, CURVE_TOP = 6, CURVE_B = CURVE_H - 4;
function Curve({ G, W, selPh, bar, onPick }) {
  const n = G.bars.length, B = CURVE_B, top = CURVE_TOP;
  const bw = W / n, gap = bw > 4 ? Math.min(2, bw * 0.25) : 0;
  const L = G.phrase_bars;
  const peak = G.phrases[G.peak_phrase];
  const static_ = useMemo(() => (
    <>
      <line x1="0" y1={B} x2={W} y2={B} stroke="#2A2A2A" />
      <line x1="0" y1={B - 0.5 * (B - top)} x2={W} y2={B - 0.5 * (B - top)} stroke="#1F1F1F" />
      {G.bars.map((b, i) => {
        const h = Math.max(1, (b.groove / 100) * (B - top));
        const ph = Math.floor(i / L);
        const inPeak = peak && i >= peak.bar0 && i < peak.bar1;
        return (
          <rect key={i} x={(i * bw).toFixed(1)} y={(B - h).toFixed(1)} width={Math.max(0.6, bw - gap).toFixed(1)} height={h.toFixed(1)}
            fill={inPeak ? '#FFFFFF' : ph === selPh ? '#BDBDBD' : '#5E5E5E'} data-phrase={Math.min(ph, G.phrases.length - 1)} />
        );
      })}
      {G.moments.map((m, i) => (
        <line key={'m' + i} x1={(m.bar * bw).toFixed(1)} y1={top} x2={(m.bar * bw).toFixed(1)} y2={CURVE_H} stroke="#8C8C8C" strokeDasharray="1 2" />
      ))}
    </>
  ), [G, W, selPh]); // eslint-disable-line react-hooks/exhaustive-deps
  const pick = (e) => { const p = e.target.closest('[data-phrase]'); if (p) onPick(Number(p.dataset.phrase)); };
  return (
    <svg viewBox={`0 0 ${W} ${CURVE_H}`} className="chart g-curve" role="img" aria-label={t('g.curveAria')} onClick={pick}>
      {static_}
      {bar >= 0 && (
        <rect className="g-now" x={(bar * bw).toFixed(1)} y={top} width={Math.max(1.5, bw - gap).toFixed(1)} height={B - top}
          fill="#3B82F6" fillOpacity="0.35" stroke="#3B82F6" strokeWidth="1" />
      )}
    </svg>
  );
}

// Etykiety momentow pod wykresem: pozycja wg taktu, kolejne wiersze gdy sie nakladaja
function MomentLabels({ G, W, onPick }) {
  const n = G.bars.length, LW = Math.min(220, W / 2);
  const rows = [];   // kazdy wiersz: zajete przedzialy [a, b]
  const items = G.moments.map((m, i) => {
    const x = (m.bar / n) * W;
    const right = x > W - LW;                       // etykieta po lewej stronie znacznika
    const a = right ? x - LW : x, b = right ? x : x + LW;
    let r = rows.findIndex((iv) => iv.every(([p, q]) => b <= p || a >= q));
    if (r < 0) { rows.push([]); r = rows.length - 1; }
    rows[r].push([a, b]);
    const d = `${m.delta >= 0 ? '+' : '−'}${num(Math.abs(m.delta), 0)}`;
    const cause = causeText(m) || '—';
    const style = { [right ? 'right' : 'left']: `${(right ? W - x : x).toFixed(0)}px`, top: `${r * 34}px`, maxWidth: `${LW.toFixed(0)}px` };
    return (
      <button key={i} type="button" className={`g-mom${right ? ' r' : ''}`} style={style} onClick={() => onPick(m.phrase)}
        title={`${t('g.bar', { n: m.bar + 1 })} · ${cause}`}>
        <span className="mono10 muted">{t('g.bar', { n: m.bar + 1 })} · {cause}</span>
        <span className="mono10"><b>{d}</b>{m.peak && <> · <b>{t('g.peak')}</b></>}</span>
      </button>
    );
  });
  return <>{items}<div style={{ height: `${Math.max(1, rows.length) * 34}px` }} /></>;
}

const HEAD = Array.from({ length: 16 }, (_, i) => (i % 4 === 0 ? i / 4 + 1 : i % 4 === 2 ? 'i' : '·'));

// Siatka 16 krokow: wzor usredniony z frazy; w trakcie odtwarzania tej frazy dziala jak sekwencer -
// w biezacym takcie zapalaja sie komorki z uderzeniami, ktore juz zabrzmialy, biezaca szesnastka blyska.
function PatternGrid({ G, ph, live }) {
  const thr = G.active9 ?? 2.7;
  const row = live ? G.matrix[live.bar] : null, nxt = live ? G.matrix[live.bar + 1] : null;
  return (
    <div className={`g-grid${live ? ' live' : ''}`}>
      <span />
      {HEAD.map((h, i) => <span key={i} className={`g-head mono10 muted${live?.step === i ? ' now' : ''}`}>{h}</span>)}
      {G.instruments.map((k, ri) => {
        const sync = new Set(ph.sync[k] || []);
        const cells = row?.[ri];
        const lsync = cells ? barSync(cells.map((v) => v >= thr), nxt ? nxt[ri][0] >= thr : false) : null;
        return (
          <Fragment key={k}>
            <span className="g-inst mono10">{instName(k)}</span>
            {ph.pattern[k].map((v, i) => {
              const on = v >= 0.5;                       // grane w wiekszosci taktow frazy
              const hv = cells?.[i] ?? 0;
              const hit = !!cells && i <= live.step && hv >= thr;
              const cls = ['g-cell', on ? 'on' : v >= 0.1 ? 'some' : '', on && sync.has(i) ? 'sync' : '', i % 4 === 0 ? 'beat' : '',
                hit ? 'hit' : '', hit && lsync.has(i) ? 'lsync' : '', hit && i === live.step ? 'flash' : ''].filter(Boolean).join(' ');
              const style = { '--a': (0.08 + 0.92 * Math.min(1, v)).toFixed(2) };
              if (hit) style['--h'] = (0.35 + 0.65 * hv / 9).toFixed(2);
              return <span key={i} className={cls} style={style} title={`${instName(k)} ${i + 1}/16 · ${Math.round(v * 100)}%`} />;
            })}
          </Fragment>
        );
      })}
    </div>
  );
}

function syncSummary(G, ph) {
  const cnt = G.instruments.map((k) => [k, (ph.sync[k] || []).length]);
  const total = cnt.reduce((s, [, c]) => s + c, 0);
  if (!total) return t('g.noSync');
  const [top, c] = cnt.sort((a, b) => b[1] - a[1])[0];
  return t('g.syncBy', { c, n: total, i: instName(top) });
}

function MicroPanel({ G }) {
  const sw = (v) => (v == null ? '—' : `${num(v, 0)}%`);
  return <>
    {G.instruments.map((k) => {
      const m = G.microtiming[k];
      let val;
      if (!m || m.ms == null) val = <span className="muted">—</span>;
      else if (k === 'kick') val = <span>0 ms <span className="muted">({t('g.ref')})</span></span>;
      else {
        const v = Math.round(m.ms), side = Math.abs(v) < 3 ? t('g.onBeat') : v > 0 ? t('g.late') : t('g.early');
        val = <span>{v > 0 ? '+' : v < 0 ? '−' : ''}{num(Math.abs(v), 0)} ms <span className="muted">({side})</span></span>;
      }
      return <div key={k} className="g-mt"><span>{instName(k)}</span>{val}</div>;
    })}
    <div className="g-mt"><span>{t('g.swing16')}</span><span>{sw(G.swing16)}</span></div>
    <div className="g-mt"><span>{t('g.swing8')}</span><span>{sw(G.swing8)}</span></div>
    <span className="mono9 muted">{t('g.swingNote')}</span>
  </>;
}

function CurLine({ G, loc, app, plik }) {
  if (!plik) return <span className="muted">{t('g.fileOnlyLive')}</span>;
  const b = loc ? G.bars[loc.bar] : null;
  if (!b) return <span className="muted">{t('g.outside')}</span>;
  const win = app.now && !app.now.silent ? Math.round(app.now.groove) : null;
  return <>
    {t('g.bar', { n: loc.bar + 1 })} · <b>{t('g.cur', { g: Math.round(b.groove) })}</b>
    {` · S ${b.S == null ? '—' : num(b.S, 2)} · D ${num(b.D, 2)} · P ${num(b.P, 2)} · B ${num(b.B, 2)}`}
    {win != null && <span className="muted"> · {t('g.cardVal', { g: win })}</span>}
  </>;
}

export default function Groove() {
  const app = useApp();
  const [wRef, W0] = useWidth(340);
  const tr = app.track, a = app.analysis, G = a?.groove?.ok ? a.groove : null;
  const plik = app.source === 'plik';
  const loc = useLoc(app, G);

  // sel = przypieta fraza (klik); null = widok podaza za odtwarzaniem
  const [sel, setSel] = useState(null);
  useEffect(() => { setSel(null); }, [app.trackId]);

  const W = Math.max(300, W0);
  const following = sel == null && !!loc && app.position > 0;
  const phIdx = G ? Math.min(sel ?? (following ? loc.phrase : G.peak_phrase), G.phrases.length - 1) : 0;
  const ph = G?.phrases[phIdx];
  const live = loc && loc.phrase === phIdx && loc.playing ? loc : null;

  const playFrom = async (t0) => {
    if (app.audio.el.paused) await app.play();
    if (isFinite(app.audio.el.duration)) app.seek(t0 / app.audio.el.duration);
    setSel(null);
  };

  let body;
  if (app.source === 'mikrofon') body = <Empty>{t('g.fileOnly')}</Empty>;
  else if (!tr) body = <Empty>{t('nd.choose')}</Empty>;
  else if (!a) body = <Empty>{t('g.waiting')}</Empty>;
  else if (!G) {
    const reason = a.groove?.reason;
    body = <Empty>{t('g.unavailable')}{reason && <><br /><span className="mono10">{t('g.reason.' + reason)}</span></>}</Empty>;
  } else {
    body = <>
      <section className="sec g-wrap">
        <span className="cap">{t('g.curve', { n: G.bars.length })}</span>
        <Curve G={G} W={W} selPh={phIdx} bar={loc ? loc.bar : -1} onPick={setSel} />
        <span className="mono10 soft g-curline"><CurLine G={G} loc={loc} app={app} plik={plik} /></span>
        <div className="g-moms" ref={wRef}><MomentLabels G={G} W={W} onPick={setSel} /></div>
      </section>
      <section className="sec">
        <div className="g-phead">
          <span className="cap">{t('g.pattern', { a: ph.bar0 + 1, b: ph.bar1 })}{phIdx === G.peak_phrase ? ` · ${t('g.peak')}` : ''}</span>
          <span className="g-acts">
            {sel != null
              ? <button type="button" className="g-btn mono10" onClick={() => setSel(null)}>↻ {t('g.follow')}</button>
              : following ? <span className="g-live mono10">● {t('g.live')}</span> : null}
            {plik && <button type="button" className="g-btn mono10" onClick={() => playFrom(ph.t0)}>▶ {t('g.playPhrase')}</button>}
          </span>
        </div>
        <span className="mono10 g-seq">{live ? t('g.seqBar', { n: live.bar + 1 }) : ''}</span>
        <PatternGrid G={G} ph={ph} live={live} />
        <span className="mono10 soft">{t('g.subdivCap')}: <b>{t('sub.' + ph.subdiv)}</b> · {t('g.lhl')} {ph.S == null ? '—' : num(ph.S, 2)} · {syncSummary(G, ph)}</span>
        <span className="mono9 muted">{t('g.clickHint')}</span>
      </section>
      <div className="g-panels">
        <section className="g-panel">
          <span className="cap">{t('g.micro')}</span>
          <MicroPanel G={G} />
        </section>
        <section className="g-panel">
          <span className="cap">{t('g.share')}</span>
          <span className="mono10 muted">{t('g.shareTodo')}</span>
          <span className="cap g-sub">{t('g.track')}</span>
          <div className="g-mt"><span>{t('g.subdivCap')}</span><span>{t('sub.' + G.subdiv)}</span></div>
          <div className="g-mt"><span>{t('g.downbeat')}</span><span>{t(G.tracked ? 'g.gridTracked' : 'g.gridFixed')}</span></div>
          <span className="mono9 muted">{t('g.method')}</span>
        </section>
      </div>
    </>;
  }

  const paused = app.audio.el.paused;
  return (
    <>
      <Header><span className="mono10 muted ls14">{ph ? `${fmt(ph.t0)} – ${fmt(ph.t1)}` : ''}</span></Header>
      <section className="np np-tight">
        <a href="#/teraz" className="mono10 g-back">← {t('g.back')}</a>
        <span className="np-title">{tr?.title || trackTitle(null)}</span>
        <span className="np-artist">{tr?.artist || ''}</span>
        <span className="mono10 muted ls10 meta">{a?.bpm ? `${fmtBpm(a.bpm)} BPM${G ? ` · ${t('g.bars', { n: G.bars.length })}` : ''}` : ''}</span>
        <div className="prog g-prog" hidden={!plik || !tr}>
          <button type="button" className="ctl" onClick={() => app.togglePlay()} aria-label={t(paused ? 'play' : 'pause')}>{paused ? '▶' : '❚❚'}</button>
          <span className="mono10 muted">{fmt(app.position)} / {fmt(app.duration)}</span>
        </div>
      </section>
      <div className="body groove-body">{body}</div>
    </>
  );
}
