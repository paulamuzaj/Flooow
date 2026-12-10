// Ekran "Sesja": historia sluchania (rozklad stanow, skrajne utwory, lista). Odswiezanie co 5 s.
// Cele sesji (skupienie / relaks / energia) sa poza zakresem aplikacji (notatka v2).
import { useState } from 'react';
import { api } from '../lib/api.js';
import { getLang, stateLabel, t } from '../lib/i18n.js';
import { fmt, trackTitle } from '../lib/util.js';
import { Empty, Header } from '../components/Header.jsx';
import { useApp, useInterval } from '../hooks.js';

const SHADES = { energia: '#FFFFFF', napiecie: '#BDBDBD', spokoj: '#6E6E6E', zadumanie: '#3A3A3A' };

function plural(n) {
  if (getLang() === 'en') return n === 1 ? 'TRACK' : 'TRACKS';
  if (n === 1) return 'UTWÓR';
  const d = n % 10, dd = n % 100;
  return d >= 2 && d <= 4 && (dd < 12 || dd > 14) ? 'UTWORY' : 'UTWORÓW';
}

function Extreme({ title, tr }) {
  return (
    <div className="ex">
      <span className="cap ls12">{title}</span>
      <span className="ex-t">{tr ? trackTitle(tr.title) : '—'}</span>
      <span className="mono10 muted">{tr ? t('energyVal', { v: Math.round(tr.energy) }) : t('needTwo')}</span>
    </div>
  );
}

export default function Sesja() {
  const app = useApp();
  const [s, setS] = useState(null);
  const load = async () => {
    try { setS(await api.session()); } catch (e) { console.warn(e); }
  };
  useInterval(load, 5000);

  const states = Object.keys(app.config.states.labels);
  let body;
  if (!s) body = <Empty>{t('loadingSession')}</Empty>;
  else if (!s.n_events) body = <Empty>{t('sessionEmpty')}</Empty>;
  else {
    body = <>
      <section className="sec a-dist">
        <span className="cap">{t('stateDist')}</span>
        <div className="dist">
          {states.map((id) => s.state_share[id]
            ? <div key={id} style={{ width: `${s.state_share[id]}%`, background: SHADES[id] || '#6E6E6E' }} /> : null)}
        </div>
        <div className="dist-legend">
          {states.map((id) => (
            <span key={id}>
              <i style={{ background: SHADES[id] || '#6E6E6E', outline: id === 'zadumanie' ? '1px solid #6E6E6E' : undefined }} />
              {stateLabel(id)} {s.state_share[id] || 0}%
            </span>
          ))}
        </div>
      </section>
      <section className="ex2 a-ex">
        <Extreme title={t('mostUp')} tr={s.most_arousing} />
        <Extreme title={t('mostDown')} tr={s.most_calming} />
      </section>
      <section className="sec grow a-list">
        <span className="cap">{t('tracksIn')}</span>
        <div>
          {[...s.tracks].reverse().map((tr, i) => (
            <div key={i} className="trow">
              <span className="mono10 muted">{fmt(tr.start_s)}</span>
              <span className="trow-t">{trackTitle(tr.title)}</span>
              <span className="mono10 ls08 soft">{stateLabel(tr.state).toUpperCase()}</span>
              <div className="trow-bar"><div style={{ width: `${Math.round(tr.energy ?? 0)}%` }} /></div>
            </div>
          ))}
        </div>
        <span className="mono9 muted pt8">{t('barNote')}</span>
        <button type="button" className="link-btn" onClick={async () => { await api.newSession(); load(); }}>{t('newSession')}</button>
      </section>
    </>;
  }

  return (
    <>
      <Header>
        <span className="mono10 muted ls14">
          {s?.n_events ? t('sessionHdr', { m: s.duration_min, n: s.n_tracks, tracks: plural(s.n_tracks) }) : t('session')}
        </span>
      </Header>
      <div className="body sesja-body">{body}</div>
    </>
  );
}
