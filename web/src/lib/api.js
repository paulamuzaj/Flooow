// Cienka warstwa nad API serwera (src/server.py).
async function req(method, url, body, headers = {}) {
  const res = await fetch(url, { method, body, headers });
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail ?? detail; } catch { /* brak JSON */ }
    const err = new Error(typeof detail === 'string' ? detail : (detail.message || res.statusText));
    err.status = res.status;
    err.detail = detail;
    throw err;
  }
  return res.json();
}

export const api = {
  config: () => req('GET', '/api/config'),
  tracks: () => req('GET', '/api/tracks'),
  analysis: (id) => req('GET', `/api/tracks/${id}/analysis`),
  analyze: (id, force = false) => req('POST', `/api/tracks/${id}/analyze?force=${force}`),
  audioUrl: (id) => `/api/tracks/${id}/audio`,
  upload: (file) => req('POST', `/api/tracks/upload?filename=${encodeURIComponent(file.name)}`, file,
    { 'Content-Type': 'application/octet-stream' }),

  // Float32Array -> PCM int16 -> analiza jednego okna na serwerze
  live(samples, sampleRate, refDb = null, sid = null, t = null) {
    const pcm = new Int16Array(samples.length);
    for (let i = 0; i < samples.length; i++) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      pcm[i] = s < 0 ? s * 32768 : s * 32767;
    }
    const ref = (refDb == null ? '' : `&ref_db=${refDb.toFixed(2)}`) + (sid ? `&sid=${sid}&t=${t.toFixed(3)}` : '');
    return req('POST', `/api/live/analyze?sr=${Math.round(sampleRate)}${ref}`, pcm.buffer,
      { 'Content-Type': 'application/octet-stream' });
  },

  event: (ev) => req('POST', '/api/session/events', JSON.stringify(ev), { 'Content-Type': 'application/json' }),
  session: () => req('GET', '/api/session/current'),
  newSession: () => req('POST', '/api/session/new'),
  dj: (id, mode, off = []) => req('GET', `/api/dj/${id}?mode=${encodeURIComponent(mode)}&off=${encodeURIComponent(off.join(','))}`),
};
