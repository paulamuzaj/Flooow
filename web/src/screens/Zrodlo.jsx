// Ekran "Zrodlo": wybor zrodla dzwieku (plik / mikrofon / cechy) i biblioteka utworow.
import { useRef, useState } from 'react';
import { api } from '../lib/api.js';
import { t } from '../lib/i18n.js';
import { fmt, fmtBpm, trackTitle } from '../lib/util.js';
import { Empty, Header } from '../components/Header.jsx';
import { go, useApp } from '../hooks.js';

const OPTS = ['plik', 'mikrofon', 'cechy'];

function statusLabel(tr) {
  if (tr.status === 'ready') return `${fmt(tr.duration)} · ${fmtBpm(tr.bpm)} BPM${tr.key ? ' · ' + tr.key.camelot : ''}`;
  if (tr.status === 'analyzing') return t('ts.analyzing', { p: Math.round((tr.progress || 0) * 100) });
  if (tr.status === 'queued') return t('ts.queued');
  if (tr.status === 'error') return t('ts.error');
  return t('ts.pending');
}

export default function Zrodlo() {
  const app = useApp();
  const [uploading, setUploading] = useState(null);
  const fileRef = useRef(null);
  const win = app.config.live.window_s;

  const onFile = async () => {
    const f = fileRef.current.files[0];
    if (!f) return;
    setUploading(f.name);
    try {
      const tr = await api.upload(f);
      await app.reloadTracks();
      app.selectTrack(tr.id);
    } catch (e) { alert(t('uploadFail', { e: e.message })); }
    setUploading(null);
    fileRef.current.value = '';
  };

  const onNext = async () => {
    if (!app.source) app.setSource('plik');
    go('teraz');
    // gest uzytkownika - mozna od razu wystartowac dzwiek
    if (app.source === 'plik' && app.track) await app.play();
    if (app.source === 'mikrofon') await app.startMic();
  };

  return (
    <>
      <Header><span className="mono10 muted ls14">{t('settings')}</span></Header>
      <div className="body zrodlo-body">
        <section className="intro">
          <h1>{t('srcH1')}</h1>
          <p>{t('srcIntro')}</p>
        </section>
        <fieldset className="opts a-opts">
          <legend className="sr">{t('srcLegend')}</legend>
          {OPTS.map((id) => (
            <label key={id} className={`opt${app.source === id ? ' on' : ''}`}>
              <input type="radio" name="zrodlo" value={id} checked={app.source === id} onChange={() => app.setSource(id)} />
              <span className="opt-b">
                <span className="opt-n">{t(`o.${id}.n`)}</span>
                <span className="opt-d">{t(`o.${id}.d`)}</span>
                <span className="mono10 muted ls10">{t(`o.${id}.t`, { w: win })}</span>
              </span>
            </label>
          ))}
        </fieldset>
        <section className="lib a-lib">
          <div className="lib-h">
            <span className="cap">{t(app.source === 'mikrofon' ? 'whatPlays' : 'trackCap')}</span>
            <label className="link-btn">{t('addFile')}
              <input type="file" accept={`${app.config.extensions.join(',')},audio/*`} ref={fileRef} onChange={onFile} hidden />
            </label>
          </div>
          <div>
            {app.source === 'mikrofon' && (
              <button type="button" className={`lrow${app.trackId ? '' : ' on'}`} onClick={() => app.selectTrack(null)}>
                <span className="lrow-t">{trackTitle(null)}</span><span className="mono10 muted">—</span>
              </button>
            )}
            {app.tracks.map((tr) => (
              <div key={tr.id} className="lrow-wrap">
                <button type="button" className={`lrow${tr.id === app.trackId ? ' on' : ''}`} onClick={() => app.selectTrack(tr.id)}>
                  <span className="lrow-t">{tr.title}<small>{tr.artist || ''}</small></span>
                  <span className={`mono10${tr.status === 'error' ? '' : ' muted'}`}>{statusLabel(tr)}</span>
                </button>
                {tr.status === 'error' && (
                  <button type="button" className="link-btn" onClick={() => api.analyze(tr.id, true).then(app.reloadTracks)}>{t('retry')}</button>
                )}
              </div>
            ))}
            {uploading && <div className="lrow"><span className="lrow-t">{uploading}</span><span className="mono10 muted">{t('uploading')}</span></div>}
            {!app.tracks.length && !uploading && <Empty small>{t('noTracks')}</Empty>}
          </div>
        </section>
        <section className="info a-info">
          <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
            <rect x="3" y="7" width="10" height="7" fill="none" stroke="#FFFFFF" />
            <path d="M5 7V5a3 3 0 0 1 6 0v2" fill="none" stroke="#FFFFFF" />
          </svg>
          <span>{t('srcInfo')}</span>
        </section>
        <div className="grow a-spacer" />
        <div className="cta-wrap"><button type="button" className="cta" onClick={onNext}>{t('next')}</button></div>
      </div>
    </>
  );
}
