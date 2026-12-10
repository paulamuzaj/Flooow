// Ekran "Utwor": mapa stanow (nastroj x energia), wskazniki w czasie, os zdarzen, czas w stanach.
import { useMemo } from 'react';
import { cap, getLang, metricLabel, stateLabel, t } from '../lib/i18n.js';
import { fmt, fmtBpm, keyLabel, largestChange, r1, trackTitle } from '../lib/util.js';
import { Empty, Header } from '../components/Header.jsx';
import { useApp, useWidth } from '../hooks.js';

// Wykres w czasie: wskazniki rdzenia [id, kolor, grubosc, dasharray]
const LINES = [
  ['chills', '#8C8C8C', 1, ''],
  ['tension', '#FFFFFF', 1.2, '5 3'],
  ['groove', '#FFFFFF', 1.6, '0.5 3.5'],
  ['entrainment', '#FFFFFF', 1.6, ''],
];
const LINE_KEYS = ['entrainment', 'groove', 'tension', 'chills'];
const EXTRA_KEYS = ['pulse', 'bass', 'anticipation', 'energy', 'tense', 'valence'];

function StateMap({ S }) {
  const mx = (v) => 24 + (v / 100) * 320, my = (a) => 240 - (a / 100) * 236;
  const pts = S.map((p) => `${r1(mx(p.valence))},${r1(my(p.energy))}`).join(' ');
  const f = S[0], l = S[S.length - 1];
  const q = (id, x, y, end) => (
    <text x={x} y={y} textAnchor={end ? 'end' : undefined} className="svg-cap" fill={l.state === id ? '#FFFFFF' : '#8C8C8C'}>
      {stateLabel(id).toUpperCase()}
    </text>
  );
  return (
    <svg viewBox="0 0 350 262" className="chart" role="img" aria-label={t('mapAria')}>
      <rect x="24" y="4" width="320" height="236" fill="none" stroke="#2A2A2A" />
      <line x1="184" y1="4" x2="184" y2="240" stroke="#2A2A2A" />
      <line x1="24" y1="122" x2="344" y2="122" stroke="#2A2A2A" />
      {q('energia', 336, 20, true)}{q('napiecie', 32, 20)}{q('spokoj', 336, 232, true)}{q('zadumanie', 32, 232)}
      <polyline points={pts} fill="none" stroke="#FFFFFF" strokeOpacity="0.55" strokeLinejoin="round" />
      {S.length <= 160 && S.map((p, i) => (
        <circle key={i} cx={r1(mx(p.valence))} cy={r1(my(p.energy))} r="1.6" fill="#FFFFFF"
          fillOpacity={(0.2 + 0.8 * (i / Math.max(1, S.length - 1))).toFixed(2)} />
      ))}
      <circle cx={r1(mx(f.valence))} cy={r1(my(f.energy))} r="3" fill="none" stroke="#8C8C8C" />
      <circle cx={r1(mx(l.valence))} cy={r1(my(l.energy))} r="9" fill="none" stroke="#FFFFFF" />
      <circle cx={r1(mx(l.valence))} cy={r1(my(l.energy))} r="3.5" fill="#FFFFFF" />
      <text x="184" y="256" textAnchor="middle" className="svg-axis">{metricLabel('valence')} →</text>
      <text x="12" y="122" textAnchor="middle" transform="rotate(-90 12 122)" className="svg-axis">{metricLabel('energy')} →</text>
    </svg>
  );
}

// W = szerokosc kolumny w px (viewBox 1:1, wiec tekst nie skaluje sie na laptopie)
function TimeChart({ S, t0, t1, W, st }) {
  const PW = W - 30, H = W > 450 ? 230 : 146, B = H - 26; // B = os zera
  const span = Math.max(1e-6, t1 - t0);
  const tx = (x) => 24 + ((x - t0) / span) * PW, ty = (v) => B - (v / 100) * (B - 10);
  const line = (k) => S.map((p) => `${r1(tx(p.t))},${r1(ty(p[k]))}`).join(' ');
  const mark = largestChange(S);
  const markX = mark != null ? tx(mark) : null;
  const labelLeft = markX != null && markX > W - 120;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img"
      aria-label={`${t('timeAria')}${mark != null ? '; ' + t('biggestChange') + ' ' + fmt(mark) : ''}`}>
      <line x1="24" y1="10" x2={24 + PW} y2="10" stroke="#1F1F1F" />
      <line x1="24" y1={r1(ty(50))} x2={24 + PW} y2={r1(ty(50))} stroke="#1F1F1F" />
      <line x1="24" y1={B} x2={24 + PW} y2={B} stroke="#2A2A2A" />
      <text x="18" y="13" textAnchor="end" className="svg-tick">100</text>
      <text x="18" y={r1(ty(50) + 3)} textAnchor="end" className="svg-tick">50</text>
      <text x="18" y={B + 3} textAnchor="end" className="svg-tick">0</text>
      {markX != null && <>
        <line x1={r1(markX)} y1="10" x2={r1(markX)} y2={B} stroke="#8C8C8C" strokeDasharray="2 3" />
        <text x={r1(labelLeft ? markX - 6 : markX + 6)} y="22" textAnchor={labelLeft ? 'end' : 'start'} className="svg-tick">
          {fmt(mark)} {t('biggestChange')}
        </text>
      </>}
      {(st?.sections || []).filter((x) => x.t >= t0 && x.t <= t1 && x.kind !== 'section').map((x, i) => (
        <g key={'s' + i}>
          <line x1={r1(tx(x.t))} y1="10" x2={r1(tx(x.t))} y2={B} stroke="#BDBDBD" strokeWidth="1" strokeDasharray="1 2" />
          <text x={r1(tx(x.t) + 3)} y={B - 4} className="svg-tick">{x.kind === 'drop' ? 'D' : 'B'}</text>
        </g>
      ))}
      {(st?.chills || []).filter((x) => x.t >= t0 && x.t <= t1).map((x, i) => (
        <circle key={'c' + i} cx={r1(tx(x.t))} cy="6" r="3" fill="#FFFFFF" />
      ))}
      {LINES.map(([k, c, w, d]) => (
        <polyline key={k} points={line(k)} fill="none" stroke={c} strokeWidth={w}
          strokeDasharray={d || undefined} strokeLinecap={k === 'groove' ? 'round' : undefined} />
      ))}
      {[0, 1 / 3, 2 / 3, 1].map((k, i) => (
        <text key={i} x={r1(24 + k * PW)} y={H - 8} textAnchor={i === 0 ? 'start' : i === 3 ? 'end' : 'middle'} className="svg-tick">
          {fmt(t0 + k * span)}
        </text>
      ))}
    </svg>
  );
}

function Timeline({ st, t1 }) {
  if (!st) return <span className="mono10 muted">{t('tl.empty')}</span>;
  const evs = [
    ...st.sections.filter((x) => x.kind !== 'section').map((x) => ({ t: x.t, label: t('tl.' + x.kind), strong: x.kind === 'drop' })),
    ...st.chills.map((x) => ({ t: x.t, label: t('tl.chills', { p: Math.round(x.p * 100) }), strong: true })),
  ].sort((a, b) => a.t - b.t);
  if (!evs.length) return <span className="mono10 muted">—</span>;
  return (
    <div className="tl">
      {evs.map((e, i) => (
        <span key={i} className={`tl-e${e.t <= t1 ? ' past' : ''}${e.strong ? ' strong' : ''}`}>
          <span className="mono10">{fmt(e.t)}</span> <span className="mono10">{e.label}</span>
        </span>
      ))}
    </div>
  );
}

const LEGEND = {
  entrainment: <line x1="0" y1="3" x2="22" y2="3" stroke="#FFFFFF" strokeWidth="1.6" />,
  tension: <line x1="0" y1="3" x2="22" y2="3" stroke="#FFFFFF" strokeWidth="1.2" strokeDasharray="5 3" />,
  groove: <line x1="1" y1="3" x2="22" y2="3" stroke="#FFFFFF" strokeWidth="1.6" strokeDasharray="0.5 3.5" strokeLinecap="round" />,
  chills: <line x1="0" y1="3" x2="22" y2="3" stroke="#8C8C8C" strokeWidth="1" />,
};

export default function Utwor() {
  const app = useApp();
  const [timeRef, timeW0] = useWidth(350);
  const tr = app.track, S = app.history, cfg = app.config, a = app.analysis;
  const g = a?.grid, k = a?.key || tr?.key;
  const meta = [
    a?.bpm ? `${fmtBpm(a.bpm)} BPM${g && !g.stable ? ` (${t('tempoVar')})` : ''}` : '',
    k ? `${t('keyCap', { k: keyLabel(k) })}${k.confidence === 'niska' ? ' ?' : ''}` : '',
  ].filter(Boolean).join(' · ');
  const t0 = S.length ? Math.max(0, S[0].t - (a?.hop_s || 0)) : 0;
  const t1 = S.length ? S[S.length - 1].t : 0;
  const timeW = Math.max(350, timeW0);
  const st = app.source !== 'mikrofon' ? a?.structure : null;
  const lang = getLang();

  // Wykresy przeliczane tylko przy nowych danych / zmianie szerokosci / jezyka
  const ok = S.length >= 2;
  /* eslint-disable react-hooks/exhaustive-deps */
  const map = useMemo(() => ok && <StateMap S={S} />, [S, lang]);
  const time = useMemo(() => ok && <TimeChart S={S} t0={t0} t1={t1} W={timeW} st={st} />, [S, t0, t1, timeW, st, lang]);
  /* eslint-enable react-hooks/exhaustive-deps */

  let body;
  if (!ok) {
    body = <Empty>{t('noData')}<br />{t(app.source === 'mikrofon' ? 'nd.mic' : tr ? 'nd.play' : 'nd.choose')}</Empty>;
  } else {
    const avg = (key) => Math.round(S.reduce((s, p) => s + p[key], 0) / S.length);
    const cnt = {};
    S.forEach((p) => { cnt[p.state] = (cnt[p.state] || 0) + 1; });
    body = <>
      <section className="sec a-map">
        <span className="cap">{t('stateMap', { a: metricLabel('energy'), v: metricLabel('valence') })}</span>
        {map}
      </section>
      <section className="sec a-time" ref={timeRef}>
        <span className="cap">{t('overTime')}</span>
        {time}
        <div className="legend">
          {LINE_KEYS.map((key) => (
            <span key={key} className={key === 'chills' ? 'dim' : ''}>
              <svg width="22" height="6" aria-hidden="true">{LEGEND[key]}</svg>{cap(metricLabel(key))} {avg(key)}
            </span>
          ))}
        </div>
        <div className="avg-grid">
          {EXTRA_KEYS.map((key) => <span key={key}><span className="mono9 muted">{metricLabel(key)}</span> <b>{avg(key)}</b></span>)}
        </div>
        <span className="mono9 muted">{t('avgNote', { x: t(app.source === 'cechy' ? 'avgTrack' : 'avgHeard') })}</span>
      </section>
      <section className="sec a-tl">
        <span className="cap">{t('tl.title')}</span>
        <Timeline st={st} t1={t1} />
      </section>
      <section className="sec grow a-share">
        <span className="cap">{t('timeInState')}</span>
        {Object.keys(cfg.states.labels).map((id) => {
          const pct = Math.round((100 * (cnt[id] || 0)) / S.length);
          return (
            <div key={id} className="share">
              <span>{stateLabel(id)}</span>
              <div className="share-bar"><div style={{ width: `${pct}%` }} /></div>
              <span className="mono11 tnum">{pct}%</span>
            </div>
          );
        })}
      </section>
    </>;
  }

  return (
    <>
      <Header><span className="mono10 muted ls14">{S.length ? `${fmt(t0)} – ${fmt(t1)}` : ''}</span></Header>
      <section className="np np-tight">
        <span className="np-title">{tr?.title || (app.source === 'mikrofon' ? trackTitle(null) : '—')}</span>
        <span className="np-artist">{tr?.artist || ''}</span>
        <span className="mono10 muted ls10 meta">{meta}</span>
      </section>
      <div className="body utwor-body">{body}</div>
    </>
  );
}
