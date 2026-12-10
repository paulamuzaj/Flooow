// Ekran "Teraz": karty parametrow (wartosc + poziom), puls z fala, profil GEMS.
// Rdzen = synchronizacja i to, co ja buduje; kontekst = charakter utworu.
import { useRef } from 'react';
import { BandBars, drawOverview, drawZoom } from '../lib/wave.js';
import { CONTEXT_CARDS, CORE_CARDS, level } from '../lib/cards.js';
import { metricLabel, num, stateLabel, t } from '../lib/i18n.js';
import { displayBpm, fmt, fmtBpm, keyLabel, stateSince, trackTitle, trend } from '../lib/util.js';
import { Header } from '../components/Header.jsx';
import { go, useApp, useRaf } from '../hooks.js';

// Kafelki z widokiem szczegolowym (klik -> osobny widok, powrot do TERAZ)
const DETAIL = { groove: 'groove' };

function Card({ id, n, ctx }) {
  const v = n?.[id];
  const ok = v != null;
  const lv = ok ? level(v) : null;
  const link = DETAIL[id];
  const open = (e) => {
    if (e.type === 'click' || e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(link); }
  };
  const linkProps = link
    ? { role: 'link', tabIndex: 0, onClick: open, onKeyDown: open, 'aria-label': `${metricLabel(id)} · ${t('card.details')}` }
    : {};
  return (
    <article className={`pcard${ctx ? ' ctx-card' : ''}${link ? ' link' : ''}`} data-card={id} {...linkProps}>
      <header className="pc-h">
        <span className="cap">{metricLabel(id)}</span>
        <span className="pc-lvl mono10" data-lvl={lv || undefined}>{lv ? t('lvlcap.' + lv) : ''}</span>
      </header>
      <div className="pc-v">
        <span className={ctx ? 'mid' : 'big'}>{ok ? Math.round(v) : '—'}</span>
        <div className="line"><div className="line-fill" style={{ width: `${ok ? Math.round(v) : 0}%` }} /></div>
      </div>
      {link && <span className="pc-more mono9">{t('card.details')} →</span>}
    </article>
  );
}

function statusText(app) {
  if (app.error) return app.error;
  const tr = app.track;
  if (!app.source) return t('st.chooseSource');
  if (app.source === 'mikrofon') {
    if (!app.live.on) return t('st.micStart');
    if (app.live.current?.silent) return t('st.noSignal');
    if (!app.live.current) return t('st.collecting');
    return '';
  }
  if (!tr) return t('st.chooseTrack');
  if (tr.status === 'error') return t('st.failed', { e: tr.error || '' });
  if (!app.analysis) {
    const p = Math.round((tr.progress || 0) * 100);
    return t(app.source === 'cechy' ? 'st.analyzingFeatures' : 'st.analyzingLive', { p });
  }
  if (app.source === 'plik' && app.audio.el.paused && !app.now) return t('st.pressPlay');
  if (app.source === 'cechy') return t('st.wholeTrack');
  return '';
}

// Pasek postepu z fala calego utworu + przyblizona fala z siatka beatow (rysowane w rAF)
function useWaves(app, barRef, ovRef, wvRef) {
  const bars = useRef(null), ovCache = useRef({});
  useRaf((now) => {
    if (!wvRef.current) return;
    if (!bars.current) bars.current = new BandBars(wvRef.current);
    const wf = app.analysis?.waveform;
    const fileWave = wf && app.source === 'plik';
    barRef.current?.classList.toggle('has-wave', !!fileWave);
    if (fileWave) {
      const pos = app.audio.el.currentTime || 0;
      if (ovRef.current) drawOverview(ovRef.current, wf, pos, app.duration, ovCache.current);
      drawZoom(wvRef.current, wf, pos, app.analysis.grid?.stable ? app.analysis.grid : null);
    } else {
      bars.current.draw(now, app.audio.bands()); // mikrofon / plik w trakcie analizy; cechy = puste
    }
  });
}

export default function Teraz() {
  const app = useApp();
  const barRef = useRef(null), ovRef = useRef(null), wvRef = useRef(null);
  useWaves(app, barRef, ovRef, wvRef);

  const src = app.source, tr = app.track, n = app.now, cfg = app.config;
  const valid = !!(n && !n.silent);
  const paused = app.audio.el.paused;

  const onCtl = async () => {
    if (src === 'plik') await app.togglePlay();
    else if (src === 'mikrofon') { if (app.live.on) app.stopMic(); else await app.startMic(); }
  };
  const onSeek = (e) => {
    if (src !== 'plik' || !app.audio.mode) return;
    const r = e.currentTarget.getBoundingClientRect();
    app.seek(Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)));
  };

  const since = valid ? stateSince(app.history) : null;
  const meta = valid
    ? `${src === 'cechy' ? t('wholeTrackCap') : t('since', { t: fmt(since ?? n.t) })} · ${t('confidence', { c: t('conf.' + n.confidence) })}`
    : n?.silent ? t('noSignalCap') : '';

  const gems = valid ? cfg.metrics.filter((m) => m.group === 'gems').map((m) => [m.id, n[m.id] ?? 0])
    .sort((x, y) => y[1] - x[1]).slice(0, 3) : [];

  const bpm = displayBpm(app);
  const key = src !== 'mikrofon' || tr ? (app.analysis?.key || tr?.key) : null;
  const ad = valid ? n.adler : null;
  const trd = valid && src !== 'cechy' ? trend(app.history, cfg) : null;

  const showProg = !(!src || src === 'cechy' || (src === 'plik' && !tr));
  const cardN = valid ? n : null;

  return (
    <>
      <Header>
        <a href="#/zrodlo" className="hdr-src" aria-label={t('changeSource')}>
          <span className={`dot${app.audio.capturing() ? ' on' : ''}`} />
          <span>{src ? t('src.' + src) : t('chooseSource')}</span>
        </a>
      </Header>

      <div className="body now-body">
        <section className="np">
          <span className="cap">{src ? `${t('nowPlaying')} · ${t('src.' + src)}` : t('nowPlaying')}</span>
          <span className="np-title">{tr?.title || (src === 'mikrofon' ? trackTitle(null) : '—')}</span>
          <span className="np-artist">{tr?.artist || (src === 'mikrofon' ? t('recogHint') : '')}</span>
          <div className="prog" hidden={!showProg}>
            {src === 'plik' ? <>
              <button type="button" className="ctl" onClick={onCtl} aria-label={t(paused ? 'play' : 'pause')}>{paused ? '▶' : '❚❚'}</button>
              <span className="mono10 muted">{fmt(app.position)}</span>
              <div className="bar seekable" ref={barRef} onClick={onSeek}>
                <div className="bar-fill" style={{ width: app.duration ? `${(100 * app.position) / app.duration}%` : '0%' }} />
                <canvas className="wave-ov" ref={ovRef} aria-hidden="true" />
              </div>
              <span className="mono10 muted">{fmt(app.duration)}</span>
            </> : <>
              <button type="button" className="ctl" onClick={onCtl} aria-label={t(app.live.on ? 'micStop' : 'micStart')}>{app.live.on ? 'STOP' : 'START'}</button>
              <span className="mono10 muted">{fmt(app.position)}</span>
              <div className="bar" ref={barRef}>
                <div className="bar-fill" style={{ width: app.live.on ? '100%' : '0%' }} />
                <canvas className="wave-ov" ref={ovRef} aria-hidden="true" />
              </div>
              <span className="mono10 muted" />
            </>}
          </div>
          <span className="status">{statusText(app)}</span>
          <div className="state-strip">
            <span className="state-sm">{valid ? stateLabel(n.state).toUpperCase() : '—'}</span>
            <span className="mono10 muted ls10">{meta}</span>
          </div>
        </section>

        <section className="pulse">
          <div className="pulse-l">
            <span className="cap">{t('pulse')}</span>
            <span className="bpm">{fmtBpm(bpm)} BPM</span>
            <span className="mono10 muted">{bpm ? `${num(bpm / 60, 2)} Hz · ${bpm / 60 < 4 ? 'DELTA' : 'THETA'}` : ''}</span>
            <span className="mono10 muted">{key ? t('keyCap', { k: keyLabel(key) }) : ''}</span>
            <span className="mono10 muted">{ad
              ? (ad.locked ? t('ad.locked', { r: ad.ratio }) : t('ad.slip', { f: num(ad.slip_hz, 2) }))
                + ' · ' + t('ad.params', { k: num(ad.K, 2), R: num(ad.R, 2) }) + (ad.pinn ? t('ad.pinn', { R: num(ad.pinn.R, 2) }) : '')
              : ''}</span>
          </div>
          <canvas ref={wvRef} role="img" aria-label={t('waveAria')} />
        </section>

        <section className="cards-sec">
          <span className="cap grp">{t('grp.core')}</span>
          <div className="cards">{CORE_CARDS.map((id) => <Card key={id} id={id} n={cardN} />)}</div>
        </section>

        <section className="cards-sec">
          <span className="cap grp">{t('grp.context')}</span>
          <div className="cards ctx-cards">
            {CONTEXT_CARDS.map((id) => <Card key={id} id={id} n={cardN} ctx />)}
            <article className="pcard ctx-card">
              <header className="pc-h"><span className="cap">{t('gems.profile')}</span></header>
              <div className="gems">
                {gems.map(([id, v]) => <span key={id} className={`chip${v >= 50 ? ' strong' : ''}`}>{metricLabel(id)} {Math.round(v)}</span>)}
              </div>
            </article>
          </div>
        </section>

        <section className="foot">
          <span className="trend">{trd ? `${trd.arrow} ${trd.text}` : ''}</span>
          <span className="disc">{`${t('pred.note')} ${t('disclaimer', { m: t(cfg.predictor === 'siec' ? 'model.siec' : 'model.reguly') }).split('. ').pop()}`}</span>
        </section>
      </div>
    </>
  );
}
