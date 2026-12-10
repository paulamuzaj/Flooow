"""
Analiza audio -> wskazniki stanu
oraz cechy utworu: BPM z dopasowana siatka beatow i tonacja (klucz Camelot).

Dwa tryby:
- analyze_file:   caly utwor -> os czasu okien (co hop_s sekund), cache w library.py
- analyze_buffer: bufor z mikrofonu (~6 s) -> jedno okno, na zywo

Spojnosc trybow: oba licza cechy z okna o tej samej dlugosci (context_s), a glosnosc
jest wzgledna (okno vs mediana ostatnich loudness_ref_s sekund), wiec nie zalezy od
normalizacji pliku ani od poziomu mikrofonu.

Wskazniki liczy model regulowy (pseudo-etykiety z config.yaml, sekcja rule_model).
Jesli istnieje wytrenowana siec (config.yaml -> model.path), jej wyjscia zastepuja
wyniki regul. Siec uczy sie na etykietach z tej samej sciezki co tryb na zywo
(analyze_buffer), wiec widzi dokladnie to, z czego liczono etykiete.
"""
import threading
import time
from dataclasses import dataclass

import librosa
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, find_peaks, hilbert as _hilbert, resample_poly, sosfiltfilt
from scipy.fft import next_fast_len

from .audio_dsp import AudioNeuralProcessor
from .config import load_config, metric_ids, project_path
from .states import classify_state, confidence

# wymusza ponowna analize utworow z cache.
ANALYZER_VERSION = 8

HR_RATE = 1000  # Hz - obwiednia basu w rozdzielczosci 1 ms (siatka beatow, izochronia)

# Profile tonacji Krumhansla-Schmucklera (dur / moll), indeks 0 = tonika
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
_MAJOR_NAMES = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
_MINOR_NAMES = ["Cm", "C#m", "Dm", "Ebm", "Em", "Fm", "F#m", "Gm", "G#m", "Am", "Bbm", "Bm"]


def _clip01(x):
    return float(min(1.0, max(0.0, x)))


def _scale(x, lo, hi):
    return _clip01((x - lo) / (hi - lo))


def _fit_len(arr, n, fill=0.0):
    arr = np.asarray(arr, dtype=np.float32)
    if len(arr) >= n:
        return arr[:n]
    return np.concatenate([arr, np.full(n - len(arr), fill, dtype=np.float32)])


def _norm(x):
    """Skala odporna na pojedyncze piki: 99. percentyl -> 1."""
    return np.clip(x / (np.percentile(x, 99) + 1e-9), 0, 1).astype(np.float32)


def make_processor():
    d = load_config()["dsp"]
    return AudioNeuralProcessor(
        sample_rate=d["sample_rate"], n_fft=d["n_fft"], hop_length=d["hop_length"], n_mels=d["n_mels"]
    )


def bpm_range():
    return tuple(load_config()["analysis"]["bpm_range"])


def fold_bpm(bpm, lo, hi):
    """Przenosi tempo do zakresu [lo, hi] mnozac/dzielac przez 2 (jak zakres BPM w programach DJ)."""
    if not bpm or not np.isfinite(bpm) or bpm <= 0:
        return 0.0
    while bpm > hi:
        bpm /= 2
    while bpm < lo:
        bpm *= 2
    if bpm > hi:  # zakres wezszy niz oktawa - wybierz blizsza granice
        bpm = bpm if bpm - hi < lo - bpm / 2 else bpm / 2
    return float(bpm)


def nn_window_frames():
    """Dlugosc wejscia sieci w ramkach = kontekst okna regul (domyslnie context_s)."""
    cfg = load_config()
    if cfg["model"].get("window_frames"):
        return int(cfg["model"]["window_frames"])
    d = cfg["dsp"]
    return int(round(cfg["analysis"]["context_s"] * d["sample_rate"] / d["hop_length"]))


# Cechy ramkowe (liczone raz dla calego sygnalu, potem ciete na okna)
@dataclass
class FrameFeatures:
    sr: int
    hop: int
    n_frames: int
    duration: float
    mel_db: np.ndarray         # (n_mels, T)
    rms: np.ndarray            # (T,)
    centroid: np.ndarray       # (T,)
    tempo: np.ndarray          # (T,) lokalne tempo BPM (librosa, bez zakresu)
    tempogram: np.ndarray      # (lags, T)
    chroma: np.ndarray         # (12, T) z pasma 60-5000 Hz
    onset: np.ndarray          # (T,) krzywa onsetow: pelne pasmo + niskie pasma (0..1)
    onset_frames: np.ndarray
    hilbert: np.ndarray        # (T,) obwiednia basu na ramkach
    bass_onset_hr: np.ndarray  # onsety basu, 1 kHz (0..1)
    bands: np.ndarray          # (3, T) RMS pasm: niskie / srednie / wysokie (kolorowa fala)
    roughness: np.ndarray      # (T,) szorstkosc: modulacja obwiedni 30-150 Hz w pasmach (Arnal 2015)
    surprisal: np.ndarray      # (T,) zaskoczenie harmoniczne 0..1 (model Markowa na akordach z chromy)
    entropy: np.ndarray        # (T,) niepewnosc przewidywania 0..1

    @property
    def frame_rate(self):
        return self.sr / self.hop

    def frame(self, t_s):
        return int(round(t_s * self.frame_rate))


def _bass_onsets(env):
    """Obwiednia basu (1 kHz) -> krzywa narastania energii (uderzenia stopy/basu)."""
    s = uniform_filter1d(env, max(1, int(0.01 * HR_RATE)))           # wygladzenie 10 ms
    c = np.log1p(s / (np.mean(s) + 1e-9))                             # kompresja, niezalezna od skali
    d = np.maximum(0.0, np.diff(c, prepend=c[0]))
    d = uniform_filter1d(d, max(1, int(0.005 * HR_RATE)))
    return _norm(d)


def _roughness(y, sr, hop, T):
    """
    Szorstkosc (Arnal i in. 2015; Plomp i Levelt 1965): szybkie wahania amplitudy 30-150 Hz.
    W kilku pasmach (filtr SOS) obwiednia Hilberta, potem pasmo modulacji 30-150 Hz.
    Wynik na ramke: energia modulacji / energia obwiedni (glebokosc modulacji), suma po pasmach.
    """
    rc = load_config()["rule_model"]["roughness"]
    env_sr = sr * 4 / 44                      # ~2 kHz wystarcza dla obwiedni
    mod_sos = butter(2, [30, 150], btype="band", fs=env_sr, output="sos")
    num = np.zeros(T)
    den = np.zeros(T)
    for lo, hi in rc["bands_hz"]:
        sos = butter(4, [lo, hi], btype="band", fs=sr, output="sos")
        x = sosfiltfilt(sos, y)
        n = len(x)
        env = np.abs(_hilbert(x, N=next_fast_len(n))[:n])
        env = resample_poly(env, 4, 44)
        mod = sosfiltfilt(mod_sos, env)
        idx = np.minimum((np.arange(len(env)) * (sr / env_sr) / hop).astype(int), T - 1)
        num += np.bincount(idx, weights=mod ** 2, minlength=T)[:T]
        den += np.bincount(idx, weights=env ** 2, minlength=T)[:T]
    den = np.maximum(den, 0.05 * np.median(den[den > 0]) if (den > 0).any() else 1e-12)
    return (num / den).astype(np.float32)


_TRIADS = None


def _triad_templates():
    """24 trojdzwieki (12 dur + 12 moll) jako wzorce chromy."""
    global _TRIADS
    if _TRIADS is None:
        t = []
        for minor in (False, True):
            for r in range(12):
                v = np.zeros(12)
                v[[r, (r + (3 if minor else 4)) % 12, (r + 7) % 12]] = 1
                t.append(v)
        _TRIADS = np.array(t)
    return _TRIADS


def _harmonic_expectation(chroma, frame_rate, T):
    """
    Zaskoczenie i niepewnosc (Cheung i in. 2019) - prosty model predykcyjny na chromie:
    co seg_s sekund akord (najlepiej pasujacy trojdzwiek), przewidywanie kolejnego akordu
    lancuchem Markowa uczonym przyczynowo w trakcie utworu (prior: akordy zwykle trwaja).
    surprisal = -log q(akord) / log 24, entropia = H(q) / log 24.
    """
    ec = load_config()["rule_model"]["expectation"]
    seg = max(1, int(round(ec["segment_s"] * frame_rate)))
    tmpl = _triad_templates()
    counts = np.full((24, 24), ec["alpha"]) + np.eye(24) * ec["self_bias"]
    surp = np.full(T, np.nan)
    ent = np.full(T, np.nan)
    prev = None
    log24 = np.log(24)
    for a in range(0, T, seg):
        ch = chroma[:, a:a + seg].mean(axis=1)
        if ch.sum() <= 1e-6:
            continue
        cur = int(np.argmax(tmpl @ (ch / (np.linalg.norm(ch) + 1e-9))))
        if prev is not None:
            q = counts[prev] / counts[prev].sum()
            surp[a:a + seg] = min(1.0, -np.log(q[cur]) / log24)   # q < 1/24 dawaloby > 1
            ent[a:a + seg] = -(q * np.log(q)).sum() / log24
            counts[prev, cur] += 1
        prev = cur
    # luki (cisza, poczatek) wypelnione ostatnia znana wartoscia
    for arr in (surp, ent):
        mask = np.isnan(arr)
        if mask.all():
            arr[:] = 0.5
        else:
            idx = np.where(~mask, np.arange(T), 0)
            np.maximum.accumulate(idx, out=idx)
            arr[:] = arr[idx]
            arr[np.isnan(arr)] = float(np.nanmean(arr))
    return surp.astype(np.float32), ent.astype(np.float32)


def compute_features(y, proc):
    dsp = load_config()["dsp"]
    sr, hop = proc.sr, proc.hop_length
    s_mag = np.abs(librosa.stft(y, n_fft=proc.n_fft, hop_length=hop))
    s_pow = s_mag ** 2
    mel_db = librosa.power_to_db(
        librosa.feature.melspectrogram(S=s_pow, sr=sr, n_mels=proc.n_mels), ref=np.max
    )
    T = mel_db.shape[1]

    onset_full = librosa.onset.onset_strength(S=mel_db, sr=sr)
    centers = librosa.mel_frequencies(n_mels=proc.n_mels + 2, fmax=sr / 2)[1:-1]
    low = centers < 200
    if low.sum() < 2:
        low[:4] = True
    onset_low = librosa.onset.onset_strength(S=mel_db[low], sr=sr)

    ac = float(min(8.0, max(2.0, len(y) / sr)))
    tempogram = librosa.feature.tempogram(
        onset_envelope=onset_full, sr=sr, hop_length=hop, win_length=max(16, int(ac * sr / hop))
    )
    tempo = librosa.feature.tempo(onset_envelope=onset_full, sr=sr, hop_length=hop, aggregate=None, ac_size=ac)

    env_hr = proc.extract_hilbert_envelope(
        y, dsp["bass_filter"]["low_hz"], dsp["bass_filter"]["high_hz"], target_rate=HR_RATE
    )
    hil = librosa.resample(env_hr, orig_sr=HR_RATE, target_sr=sr / hop)

    # Chroma bez sub-basu i talerzy (tanszy zamiennik HPSS)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=proc.n_fft)
    band = ((freqs >= 60) & (freqs <= 5000)).astype(np.float32)[:, None]

    return FrameFeatures(
        sr=sr, hop=hop, n_frames=T, duration=len(y) / sr,
        mel_db=mel_db,
        rms=_fit_len(librosa.feature.rms(S=s_mag, frame_length=proc.n_fft)[0], T),
        centroid=_fit_len(librosa.feature.spectral_centroid(S=s_mag, sr=sr)[0], T),
        tempo=_fit_len(tempo, T, fill=float(np.median(tempo)) if len(tempo) else 0.0),
        tempogram=tempogram[:, :T],
        chroma=librosa.feature.chroma_stft(S=s_pow * band, sr=sr)[:, :T],
        onset=_fit_len(0.5 * _norm(onset_full) + 0.5 * _norm(onset_low), T),
        # Prog bezwzgledny (normalize=False): domyslna normalizacja do maksimum sygnalu dawala
        # w 6-s buforze 2x wiecej onsetow niz w calym utworze
        onset_frames=librosa.onset.onset_detect(onset_envelope=onset_full, sr=sr, hop_length=hop,
                                                normalize=False, delta=load_config()["rule_model"]["onset_delta"]),
        hilbert=_fit_len(hil, T),
        bass_onset_hr=_bass_onsets(env_hr),
        bands=_band_rms(s_pow, freqs, T),
        roughness=_roughness(y, sr, hop, T),
        **dict(zip(("surprisal", "entropy"),
                   _harmonic_expectation(librosa.feature.chroma_stft(S=s_pow * band, sr=sr)[:, :T], sr / hop, T))),
    )

# Siatka beatow i BPM utworu
def fit_grid(o, rate, bpms, phase_step_s, phase_center=None, phase_span_s=None):
    """
    Dopasowanie siatki beatow: dla kazdego kandydata BPM i fazy liczy srednia
    krzywej onsetow `o` (probkowanej z czestotliwoscia `rate`) w momentach beatow.
    Zwraca (bpm, faza_s, wynik, kontrast) albo None. Kontrast = wynik / srednia po fazach.
    """
    n = len(o)
    x = np.arange(n)
    best = None
    for bpm in np.atleast_1d(bpms):
        P = rate * 60.0 / bpm
        step = max(phase_step_s * rate, 1e-3)
        if phase_center is None:
            ph = np.arange(0, P, step)
        else:
            c, span = phase_center * rate, phase_span_s * rate
            ph = np.arange(c - span, c + span + 1e-9, step) % P
        K = int((n - 1 - P) // P) + 1
        if K < 2:
            continue
        s = np.interp(ph[:, None] + np.arange(K)[None, :] * P, x, o).mean(axis=1)
        j = int(np.argmax(s))
        if best is None or s[j] > best[2]:
            best = (float(bpm), float(ph[j] / rate), float(s[j]), float(s[j] / (s.mean() + 1e-9)))
    return best


def _tempo_candidates(ff, n=3):
    """Najsilniejsze okresowosci tempogramu w zakresie bpm_range + estymata librosy."""
    lo, hi = bpm_range()
    fr = ff.frame_rate
    tg = ff.tempogram.mean(axis=1)
    lags = np.arange(len(tg))
    with np.errstate(divide="ignore"):
        bpm_at = np.where(lags > 0, 60.0 * fr / np.maximum(lags, 1), 0)
    peaks = [i for i in find_peaks(tg)[0] if lo <= bpm_at[i] <= hi]
    cands = [float(bpm_at[i]) for i in sorted(peaks, key=lambda i: -tg[i])[:n]]
    cands.append(fold_bpm(float(np.median(ff.tempo)), lo, hi))
    out = []
    for c in cands:  # bez duplikatow (+-2%)
        if c > 0 and all(abs(c - o) / o > 0.02 for o in out):
            out.append(c)
    return out


def _grid_drift(ff, o, rate, bpm, phase, refined, seg_s=30.0):
    """Rozrzut fazy siatki (ms) miedzy fragmentami seg_s z wyraznym beatem."""
    period = 60.0 / bpm
    offsets = []
    for s0 in np.arange(0, max(0.0, ff.duration - seg_s / 3), seg_s):
        a, b = int(s0 * rate), int(min(ff.duration, s0 + seg_s) * rate)
        r = fit_grid(o[a:b], rate, [bpm], 0.002 if refined else 0.25 / ff.frame_rate)
        if r is None or r[3] < 1.15:  # brak wyraznego beatu (np. breakdown)
            continue
        rel = (((s0 + r[1] - phase) / period) + 0.5) % 1 - 0.5
        offsets.append(rel * period * 1000)
    return float(max(offsets) - min(offsets)) if len(offsets) >= 2 else 0.0


def estimate_grid(ff, check_drift=True, seg_s=30.0):
    """
    BPM utworu z dopasowana siatka beatow (stale tempo, jak w programach DJ):
    1) kandydaci: najsilniejsze okresowosci tempogramu w zakresie bpm_range,
    2) dla kazdego siatka na krzywej onsetow (ramki ~23 ms): BPM +-4%, potem +-0.06, i faza,
    3) dostrojenie na onsetach basu 1 kHz (faza tylko +-30 ms, zeby offbeatowy
       bas nie przesunal siatki o pol beatu); przyjete tylko gdy bas lezy na beatach,
    4) dryf: faza siatki w 30-s fragmentach. Wygrywa kandydat ze stabilna siatka
       (prawdziwe tempo nie "plywa"), a wsrod nich - najlepiej trafiajacy w uderzenia.
       Rytmy 3:2 potrafia dac lepsze trafienie dla zlego tempa, ale siatka sie rozjezdza.
    seg_s: dlugosc fragmentow do sprawdzania dryfu (utwor 30 s, historia na zywo 8 s).
    """
    fr = ff.frame_rate
    tol = load_config()["analysis"]["grid_drift_tolerance_ms"]
    results = []
    for bpm0 in _tempo_candidates(ff):
        r = _fit_candidate(ff, bpm0)
        if r is None:
            continue
        o, rate = r.pop("_o"), r.pop("_rate")
        r["drift_ms"] = round(_grid_drift(ff, o, rate, r["bpm"], r["first_beat"], r["refined_on_bass"], seg_s),
                              1) if check_drift else 0.0
        r["stable"] = r["drift_ms"] <= tol
        results.append(r)
    if not results:
        return None
    best = max(results, key=lambda r: (r["stable"], r["_score"]))
    best.pop("_score")
    period = 60.0 / best["bpm"]
    best["first_beat"] = round(best["first_beat"] % period, 3)
    best["bpm"] = round(best["bpm"], 2)
    return best


def _fit_candidate(ff, bpm0):
    fr = ff.frame_rate
    r1 = fit_grid(ff.onset, fr, np.arange(bpm0 * 0.96, bpm0 * 1.04, 0.05), 0.25 / fr)
    if r1 is None:
        return None
    r1 = fit_grid(ff.onset, fr, np.arange(r1[0] - 0.06, r1[0] + 0.06, 0.01), 0.25 / fr) or r1
    bpm, phase, score, contrast = r1

    o, rate, refined = ff.onset, fr, False
    r2 = fit_grid(ff.bass_onset_hr, HR_RATE, np.arange(bpm - 0.15, bpm + 0.15 + 1e-9, 0.005), 0.001,
                  phase_center=phase, phase_span_s=0.03)
    if r2:
        off = fit_grid(ff.bass_onset_hr, HR_RATE, [r2[0]], 0.001,
                       phase_center=r2[1] + 30.0 / r2[0], phase_span_s=0.0)
        if off and r2[2] > 1.2 * off[2]:
            bpm, phase = r2[0], r2[1]
            o, rate, refined = ff.bass_onset_hr, HR_RATE, True
    return {
        "bpm": bpm,
        "first_beat": phase,  # s - pierwszy beat siatki
        "contrast": round(contrast, 2),
        "refined_on_bass": refined,
        "_score": score,
        "_o": o,
        "_rate": rate,
    }


def isochrony(ff, a_s, b_s, bpm):
    """
    Izochronia: jak blisko siatki leza prawdziwe uderzenia basu/stopy w oknie.
    Siatka dopasowana lokalnie (tylko faza), mediana odchylenia uderzen lezacych
    przy beatach (+-25% okresu), w % okresu, wzgledem progu percepcji ~4%.
    Zwraca (0..1, odchylenie_ms | None, faza_siatki_s | None) - faza wzgledem poczatku okna.
    """
    cfg = load_config()
    o = ff.bass_onset_hr
    a, b = int(a_s * HR_RATE), min(len(o), int(b_s * HR_RATE))
    seg = o[a:b]
    if bpm <= 0 or len(seg) < 2 * HR_RATE or seg.max() <= 0:
        return 0.5, None, None
    r = fit_grid(seg, HR_RATE, [bpm], 0.002)
    if r is None:
        return 0.5, None, None
    period = 60.0 / bpm
    peaks = find_peaks(seg, height=max(0.25 * seg.max(), 0.05), distance=int(0.15 * HR_RATE))[0] / HR_RATE
    rel = ((peaks - r[1]) / period + 0.5) % 1 - 0.5
    near = np.abs(rel) < 0.25
    if near.sum() < 3:
        return 0.5, None, r[1]
    dev = float(np.median(np.abs(rel[near])))
    thr = cfg["isochrony"]["detection_threshold_pct"] / 100
    span = cfg["rule_model"]["isochrony_span_pct"] / 100
    return _clip01(1 - (dev - thr) / span), round(dev * period * 1000, 1), r[1]

# Tonacja
def lhl_syncopation(times, strengths, phase, period, rel_threshold=0.3):
    """
    Indeks synkopy Longuet-Higginsa i Lee (1984), jak u Witek i in. (2014), na siatce szesnastek.

    Wagi metryczne pozycji w beacie (16-tki): beat 0, osemka -1, szesnastki -2.
    Synkopa = nuta na slabszej pozycji, po ktorej na NASTEPNEJ mocniejszej pozycji jest pauza.
    Wartosc pary = waga(pauza) - waga(nuta) > 0. Suma po oknie, normalizacja do 0..1
    przez (2 * liczba beatow) - maksimum przy szesnastce przed kazdym beatem i pauzie na beacie.

    times: czasy onsetow wzgledem poczatku okna [s]; phase: faza siatki beatow [s]; period: okres beatu [s].
    Liczone sa tylko onsety >= rel_threshold * najsilniejszy (odrzuca drobne uderzenia).
    """
    times = np.asarray(times, float)
    strengths = np.asarray(strengths, float)
    if period <= 0 or len(times) < 2 or strengths.max() <= 0:
        return None
    keep = strengths >= rel_threshold * strengths.max()
    pos = np.round((times[keep] - phase) / period * 4).astype(int)   # indeks szesnastki
    if len(pos) < 2:
        return None
    onset = set(pos.tolist())
    weight = lambda k: 0 if k % 4 == 0 else (-1 if k % 4 == 2 else -2)
    total = 0
    for n in sorted(onset):
        wn = weight(n)
        if wn == 0:
            continue
        r = n + 1 if wn == -2 else n + 2          # nastepna mocniejsza pozycja
        if r > pos.max():                          # za koncem okna - nie wiadomo, czy pauza
            continue
        if r not in onset:                         # pauza na mocniejszej pozycji -> synkopa
            total += weight(r) - wn
    n_beats = max(1.0, (pos.max() - pos.min()) / 4 + 1)
    return _clip01(total / (2.0 * n_beats))


def camelot(tonic, minor):
    """Klucz Camelot: liczba 1-12 (kolo kwintowe), A = moll, B = dur. C = 8B, Am = 8A."""
    major_pc = (tonic + 3) % 12 if minor else tonic  # moll -> rownolegla dur
    return f"{(8 + 7 * major_pc - 1) % 12 + 1}{'A' if minor else 'B'}"


def estimate_key(ff, a=0, b=None):
    ch = ff.chroma[:, a:b]
    energy = ch.sum(axis=0)
    keep = energy > max(1e-9, np.percentile(energy, 20))
    if keep.sum() < 4:
        return None
    prof = (ch[:, keep] / (ch[:, keep].max(axis=0, keepdims=True) + 1e-9)).mean(axis=1)
    scores = np.array([np.corrcoef(prof, np.roll(_MAJOR, k))[0, 1] for k in range(12)]
                      + [np.corrcoef(prof, np.roll(_MINOR, k))[0, 1] for k in range(12)])
    order = np.argsort(scores)[::-1]
    best = int(order[0])
    minor, tonic = best >= 12, best % 12
    margin = float(scores[order[0]] - scores[order[1]])
    return {
        "name": _MINOR_NAMES[tonic] if minor else _MAJOR_NAMES[tonic],
        "camelot": camelot(tonic, minor),
        "mode": "moll" if minor else "dur",
        "tonic": tonic,
        "strength": round(float(scores[best]), 3),
        "margin": round(margin, 3),
        "confidence": "wysoka" if margin >= 0.08 else "srednia" if margin >= 0.03 else "niska",
    }

# Cechy okna i model regulowy
def window_features(ff, a, b, bpm=None):
    """Surowe cechy okna ramek [a, b). bpm=None -> lokalne tempo (w zakresie bpm_range)."""
    rc = load_config()["rule_model"]
    a, b = max(0, a), min(ff.n_frames, b)
    if b - a < 8:
        a = max(0, b - 8)
    dur = max(1e-3, (b - a) / ff.frame_rate)

    power = float(np.mean(ff.rms[a:b] ** 2))
    rms_db = 10 * np.log10(power + 1e-12)  # = RMS sygnalu w oknie (jak raw_db w trybie na zywo)
    onset_rate = np.count_nonzero((ff.onset_frames >= a) & (ff.onset_frames < b)) / dur
    centroid = float(np.median(ff.centroid[a:b]))
    if bpm is None:
        bpm = fold_bpm(float(np.median(ff.tempo[a:b])), *bpm_range())

    # Klarownosc pulsu: szczyt autokorelacji tempogramu w zakresie 50-200 BPM
    tg = ff.tempogram[:, a:b].mean(axis=1)
    lags = np.arange(len(tg))
    with np.errstate(divide="ignore"):
        bpm_at_lag = np.where(lags > 0, 60.0 * ff.frame_rate / np.maximum(lags, 1), np.inf)
    mask = (bpm_at_lag >= 50) & (bpm_at_lag <= 200)
    pulse = _clip01(float(tg[mask].max())) if mask.any() else 0.0

    iso, iso_dev_ms, grid_phase = isochrony(ff, a / ff.frame_rate, b / ff.frame_rate, bpm)

    # Synkopa (LHL) na dwoch strumieniach wzgledem lokalnej siatki beatow:
    # bas/stopa (onsety obwiedni Hilberta, 1 ms) i pelne pasmo (hi-hat, werbel, wokal).
    syncopation = None
    if grid_phase is not None and bpm > 0:
        period = 60.0 / bpm
        on = ff.onset_frames[(ff.onset_frames >= a) & (ff.onset_frames < b)]
        s_full = lhl_syncopation((on - a) / ff.frame_rate, ff.onset[on], grid_phase, period) if len(on) else None
        ha, hb = int(a / ff.frame_rate * HR_RATE), int(b / ff.frame_rate * HR_RATE)
        seg = ff.bass_onset_hr[ha:hb]
        s_low = None
        if len(seg) and seg.max() > 0:
            pk = find_peaks(seg, height=max(0.25 * seg.max(), 0.05), distance=int(0.08 * HR_RATE))[0]
            s_low = lhl_syncopation(pk / HR_RATE, seg[pk], grid_phase, period)
        sw = rc["groove"]["syncopation_streams"]
        parts = [(sw["bass"], s_low), (sw["full"], s_full)]
        parts = [(w_, v) for w_, v in parts if v is not None]
        if parts:
            syncopation = sum(w_ * v for w_, v in parts) / sum(w_ for w_, _ in parts)
    else:
        s_low = s_full = None
    beats_in_window = dur * (bpm / 60.0) if bpm > 0 else 0.0

    # Tryb dur/moll i dopasowanie do tonacji (niskie dopasowanie = dysonans/niejednoznacznosc)
    ch = ff.chroma[:, a:b].mean(axis=1)
    if ch.sum() > 0:
        maj = max(np.corrcoef(ch, np.roll(_MAJOR, k))[0, 1] for k in range(12))
        mnr = max(np.corrcoef(ch, np.roll(_MINOR, k))[0, 1] for k in range(12))
        mode = float(np.clip((maj - mnr) * 3, -1, 1))
        key_corr = float(max(maj, mnr))
    else:
        mode, key_corr = 0.0, 0.0
    dissonance = _scale(1 - key_corr, *rc["dissonance_corr"])

    # zmiana profilu barwy miedzy polowkami okna (dB)
    mid = (a + b) // 2
    surprise_db = float(np.mean(np.abs(ff.mel_db[:, a:mid].mean(axis=1) - ff.mel_db[:, mid:b].mean(axis=1))))
    # Narastanie: wzrost glosnosci w drugiej polowce okna
    r1 = float(np.mean(ff.rms[a:mid] ** 2)) + 1e-12
    r2 = float(np.mean(ff.rms[mid:b] ** 2)) + 1e-12
    buildup = _clip01(10 * np.log10(r2 / r1) / 6)
    # Skok glosnosci: ostatnie 1.5 s wzgledem reszty okna (dB, moze byc ujemny)
    jb = max(a + 1, b - ff.frame(1.5))
    jump_db = float(10 * np.log10((np.mean(ff.rms[jb:b] ** 2) + 1e-12) / (np.mean(ff.rms[a:jb] ** 2) + 1e-12)))
    # Rozjasnianie: wzrost srodka ciezkosci widma w drugiej polowce (oktawy)
    c1 = float(np.median(ff.centroid[a:mid])) + 1.0
    c2 = float(np.median(ff.centroid[mid:b])) + 1.0
    brightening = _clip01(np.log2(c2 / c1))

    # Widmo modulacji obwiedni (Ding i in. 2017): szczyt 0,1-10 Hz i udzial pasma delta (0,5-4 Hz)
    env = ff.rms[a:b] - ff.rms[a:b].mean()
    spec = np.abs(np.fft.rfft(env * np.hanning(len(env)))) ** 2
    fq = np.fft.rfftfreq(len(env), d=1.0 / ff.frame_rate)
    band_m = (fq >= 0.1) & (fq <= 10)
    if band_m.any() and spec[band_m].sum() > 0:
        mod_peak_hz = float(fq[band_m][np.argmax(spec[band_m])])
        mod_delta_share = float(spec[(fq >= 0.5) & (fq <= 4)].sum() / spec[band_m].sum())
    else:
        mod_peak_hz, mod_delta_share = 0.0, 0.0
    # Zaskoczenie / niepewnosc harmoniczna z ostatnich 2 s okna
    sa = max(a, b - ff.frame(2.0))
    surprisal = float(np.mean(ff.surprisal[sa:b]))
    entropy = float(np.mean(ff.entropy[sa:b]))

    return {
        "rms_db": rms_db,
        "silent": rms_db < rc["silence_db"],
        "roughness": float(np.mean(ff.roughness[a:b])),
        "mod_peak_hz": mod_peak_hz,
        "mod_delta_share": mod_delta_share,
        "surprisal": surprisal,
        "entropy": entropy,
        "loud_rel_db": 0.0,   # ustawiane przez wywolujacego (wzgledem historii)
        "onset_rate": onset_rate,
        "centroid": centroid,
        "tempo": bpm,
        "pulse": pulse,
        "isochrony": iso,
        "iso_dev_ms": iso_dev_ms,
        "mode": mode,
        "key_corr": key_corr,
        "dissonance": dissonance,
        "syncopation": syncopation,           # None = brak siatki beatow (synkopa niezdefiniowana)
        "syncopation_bass": s_low,
        "syncopation_full": s_full,
        "events_per_beat": (np.count_nonzero((ff.onset_frames >= a) & (ff.onset_frames < b)) / beats_in_window
                            if beats_in_window > 0 else 0.0),
        "surprise_db": surprise_db,
        "buildup": buildup,
        "jump_db": jump_db,
        "brightening": brightening,
        # Udzial basu: obwiednia 20-150 Hz wzgledem RMS calego pasma (niezalezne od normalizacji)
        "bass": float(np.mean(ff.hilbert[a:b])) / (np.sqrt(power) + 1e-9),
    }


def adler_lock(bpm, pulse, bass):
    """
    Oscylator Adlera w stanie ustalonym: dphi/dt = d_omega - K sin(phi).
    K = k_max * naped (puls, bas); d_omega = 2*pi*(f_beat*ratio - f0).
    |d_omega| <= K -> blokada fazy, R = 1, faza phi* = arcsin(d_omega/K).
    Inaczej poslizg fazy z czestotliwoscia sqrt(d_omega^2 - K^2)/(2*pi) i
    usrednionym parametrem porzadku R = (|d_omega| - sqrt(d_omega^2 - K^2)) / K.
    Sprawdzane sa blokady 1:1, 2:1 (oscylator co drugi beat) i 1:2 (dwa cykle na beat).
    """
    a = load_config()["rule_model"]["adler"]
    drive = _clip01(a["drive"]["pulse"] * pulse + a["drive"]["bass"] * bass)
    K = a["k_max"] * drive
    best = None
    for ratio, label, kscale in ((1.0, "1:1", 1.0), (0.5, "2:1", a["harmonic_k"]), (2.0, "1:2", a["harmonic_k"])):
        d = 2 * np.pi * (bpm / 60.0 * ratio - a["f0_hz"])
        Kx = K * kscale
        if bpm <= 0 or Kx <= 1e-6:
            R, locked, slip, phi = 0.0, False, abs(d) / (2 * np.pi), None
        elif abs(d) <= Kx:
            R, locked, slip, phi = 1.0, True, 0.0, float(np.arcsin(d / Kx))
        else:
            root = np.sqrt(d * d - Kx * Kx)
            R, locked, slip, phi = float((abs(d) - root) / Kx), False, float(root / (2 * np.pi)), None
        cand = {"R": round(R, 3), "locked": locked, "ratio": label, "K": round(float(Kx), 3),
                "d_omega": round(float(d), 3), "slip_hz": round(float(slip), 3),
                "phi": None if phi is None else round(phi, 3), "drive": round(drive, 3)}
        if best is None or cand["R"] > best["R"] + 1e-9:
            best = cand
    return best


def _bump(x, center, width):
    return float(np.exp(-(((x - center) / width) ** 2)))


SILENT_METRICS = {k: 0.0 for k in metric_ids()}


def groove_score(pulse, syncopation, bass, events_per_beat, tempo):
    """
    Groove (0..1) = klarownosc pulsu + odwrocone U synkopy + energia basu + odwrocone U gestosci
    (+ tempo). Wspolne dla okien (rule_metrics) i analizy po taktach (groove.py).
    Zwraca (groove, U(synkopa), U(gestosc), U(tempo)). syncopation=None -> neutralnie 0.5.
    """
    g = load_config()["rule_model"]["groove"]
    gw = g["weights"]
    sync_u = _bump(syncopation, g["syncopation_optimum"], g["syncopation_width"]) if syncopation is not None else 0.5
    dens_u = _bump(events_per_beat, g["density_optimum"], g["density_width"])
    tempo_u = _bump(tempo, g["tempo_center_bpm"], g["tempo_width_bpm"])
    groove = (gw["pulse"] * pulse + gw["syncopation"] * sync_u + gw["bass"] * bass
              + gw["density"] * dens_u + gw["tempo"] * tempo_u)
    return _clip01(groove), sync_u, dens_u, tempo_u


def rule_metrics(f, anticipation_hint=None, chills_prior=None):
    """
    Model regulowy: cechy okna -> 19 wskaznikow 0-100 (rdzen, kontekst, GEMS).
    anticipation_hint: narastanie przed szczytem z wyprzedzeniem (tylko analiza pliku).
    chills_prior: oczekiwanie z poprzednich sekund (0..1) - dreszcze po narastaniu.
    Ustawia tez f["adler"] (stan oscylatora Adlera dla synchronizacji).
    """
    if f["silent"]:
        f["adler"] = None
        return dict(SILENT_METRICS)
    rc = load_config()["rule_model"]
    loud = _scale(f["loud_rel_db"], *rc["loudness_rel_db"])
    onset = _clip01(f["onset_rate"] / rc["onset_rate_max"])
    lo, hi = rc["centroid_hz"]
    bright = _scale(np.log(max(f["centroid"], 1.0)), np.log(lo), np.log(hi))
    tempo_n = _scale(f["tempo"], *rc["tempo_range_bpm"])
    bass = _clip01(f["bass"] / rc["bass_ref"])

    # --- RDZEN ---
    pulse = _clip01(0.7 * f["pulse"] + 0.3 * f["isochrony"])  # wyrazistosc + regularnosc
    ad = adler_lock(f["tempo"], pulse, bass)
    f["adler"] = ad
    entrainment = ad["R"]

    # Groove = klarownosc pulsu + odwrocone U synkopy + energia basu + odwrocone U gestosci (+ tempo)
    groove, sync_u, dens_u, tempo_u = groove_score(pulse, f.get("syncopation"), bass, f["events_per_beat"], f["tempo"])
    # Skladowe groove zwracane w oknie (przejrzystosc: skad wzial sie wynik)
    r3 = lambda v: None if v is None else round(float(v), 3)
    f["groove_parts"] = {
        "S": r3(f.get("syncopation")), "S_bass": r3(f.get("syncopation_bass")), "S_full": r3(f.get("syncopation_full")),
        "U_S": r3(sync_u), "P": r3(pulse), "B": r3(bass), "D": r3(f["events_per_beat"]), "U_D": r3(dens_u),
        "U_tempo": r3(tempo_u),
    }

    aw = rc["anticipation"]["weights"]
    bu = f["buildup"] if anticipation_hint is None else max(f["buildup"], anticipation_hint)
    anticipation = aw["base"] + aw["buildup"] * bu + aw["brightening"] * f["brightening"]

    rough = _scale(f["roughness"], *rc["roughness"]["range"])
    tw = rc["tension"]["weights"]
    tension = (tw["loudness"] * loud + tw["onset_rate"] * onset + tw["brightness"] * bright
               + tw["dissonance"] * f["dissonance"] + tw["roughness"] * rough + tw["buildup"] * f["buildup"])

    c = rc["chills"]
    jump = _clip01(f["jump_db"] / c["jump_ref_db"])
    # Zmiana barwy + zaskoczenie harmoniczne (nieoczekiwana harmonia wyzwala dreszcze)
    surprise = _clip01(0.6 * f["surprise_db"] / c["surprise_ref_db"] + 0.4 * f["surprisal"])
    prior = anticipation if chills_prior is None else chills_prior
    cw = c["weights"]
    # Dreszcze to zdarzenia: bez naglego wzrostu glosnosci zostaja nisko
    chills = (cw["jump"] * jump + cw["surprise"] * surprise + cw["anticipation"] * prior) * (0.25 + 0.75 * jump)

    # --- KONTEKST ---
    w = rc["energy"]
    energy = (w["loudness"] * loud + w["onset_rate"] * onset + w["brightness"] * bright
              + w["tempo"] * tempo_n + w["bass"] * bass)
    w = rc["valence"]
    valence = (w["base"] + w["mode"] * f["mode"] / 2 + w["brightness"] * (bright - 0.5)
               + w["tempo"] * (tempo_n - 0.5))
    w = rc["tense"]
    tense = (w["loudness"] * loud + w["dissonance"] * f["dissonance"] + w["roughness"] * rough
             + w["uncertainty"] * f["entropy"] + w["minor"] * max(0.0, -f["mode"]) + w["brightness"] * bright)

    out = {
        "entrainment": entrainment, "pulse": pulse, "bass": bass, "groove": groove,
        "anticipation": anticipation, "tension": tension, "chills": chills,
        "energy": energy, "tense": tense, "valence": valence,
    }
    out = {k: _clip01(v) for k, v in out.items()}

    # --- GEMS: bliskosc do prototypow w przestrzeni (energia, nastroj, napiecie afektywne) ---
    gm = rc["gems"]
    E, V, T = out["energy"], out["valence"], out["tense"]
    mods = {"power": 0.7 + 0.3 * bass, "joyful_activation": 0.7 + 0.3 * out["groove"],
            "transcendence": 0.7 + 0.3 * (1 - onset)}
    for name, (e, v, t) in gm["prototypes"].items():
        d2 = (E - e) ** 2 + (V - v) ** 2 + (T - t) ** 2
        out["gems_" + name] = _clip01(np.exp(-d2 / (2 * gm["width"] ** 2)) * mods.get(name, 1.0))

    return {k: round(100 * out[k], 1) for k in metric_ids()}


def apply_relative_loudness(feats, times):
    """Glosnosc okna wzgledem mediany poprzednich (nie cichych) okien z ostatnich loudness_ref_s."""
    ref_s = load_config()["rule_model"]["loudness_ref_s"]
    hist = []  # (t, rms_db)
    for f, t in zip(feats, times):
        prev = [db for tt, db in hist if t - tt <= ref_s]
        f["loud_rel_db"] = f["rms_db"] - float(np.median(prev)) if prev else 0.0
        if not f["silent"]:
            hist.append((t, f["rms_db"]))

# Siec neuronowa (jedynie, gdy istnieje wytrenowany model)
def nn_inputs(ff, end_frame):
    """
    Wejscia sieci dla okna konczacego sie na end_frame (dlugosc = nn_window_frames()).
    Normalizacja wzgledem samego okna, wiec plik i bufor z mikrofonu daja to samo.
    """
    W = nn_window_frames()
    bass_ref = load_config()["rule_model"]["bass_ref"]
    a = max(0, end_frame - W)
    mel = ff.mel_db[:, a:end_frame]
    mel = np.clip((mel - mel.max() + 80.0) / 80.0, 0, 1)
    rms = np.sqrt(np.mean(ff.rms[a:end_frame] ** 2)) + 1e-9
    hil = np.clip(ff.hilbert[a:end_frame] / rms / (2 * bass_ref), 0, 1)
    if mel.shape[1] < W:  # dopelnij cisza z lewej
        pad = W - mel.shape[1]
        mel = np.concatenate([np.zeros((mel.shape[0], pad)), mel], axis=1)
        hil = np.concatenate([np.zeros(pad), hil])
    return mel[..., None].astype(np.float32), hil[:, None].astype(np.float32)


def beat_hz_for_pinn(f):
    """Czestotliwosc beatu dla glowicy PINN, z proporcja blokady (1:1, 2:1, 1:2) wybrana przez Adlera."""
    ad = f.get("adler") or {}
    ratio = {"1:1": 1.0, "2:1": 0.5, "1:2": 2.0}.get(ad.get("ratio"), 1.0)
    return float(f["tempo"]) / 60.0 * ratio


class NeuralModel:
    """Wytrenowana siec AdlerPINN (wagi + .json obok). Wskazniki z glowicy, K i R z glowicy Adlera."""

    def __init__(self, model, meta):
        self.model = model
        self.meta = meta
        self.lock = threading.Lock()
        self.outputs = meta["outputs"]

    @classmethod
    def try_load(cls):
        path = project_path(load_config()["model"]["path"])
        if not path.exists():
            return None
        from .brain_models import AdlerPINN  # TensorFlow tylko gdy model istnieje (wolny start)
        print(f"[analysis] Laduje siec AdlerPINN: {path}")
        model, meta = AdlerPINN.load_pinn(path)
        if meta["outputs"] != metric_ids() or meta["time_steps"] != nn_window_frames():
            print("[analysis] UWAGA: siec wytrenowana dla innych wskaznikow lub okna - uzywam regul."
                  " Wytrenuj ponownie: python -m src.pipeline build-dataset && python -m src.pipeline train")
            return None
        return cls(model, meta)

    def predict(self, mels, hils, beat_hz):
        """-> lista (wskazniki 0-100, {K, R, omega0}) dla kazdego okna."""
        with self.lock:
            y, K, R = self.model.predict_batch(np.stack(mels), np.stack(hils), np.asarray(beat_hz, np.float32))
        omega0 = float(self.model.omega0().numpy())
        out = []
        for row, k, r in zip(y, K, R):
            m = {name: round(float(np.clip(row[i], 0, 1)) * 100, 1) for i, name in enumerate(self.outputs)}
            out.append((m, {"K": round(float(k), 3), "R": round(float(r), 3), "omega0": round(omega0, 3)}))
        return out

# Analizator
def _finish_window(t, m, f):
    silent = bool(f["silent"])
    return {
        "t": round(float(t), 2),
        **m,
        "bpm": round(float(f["tempo"]), 2),
        "silent": silent,
        # Cisza nie jest zadnym stanem - nie wchodzi do statystyk stanow
        "state": None if silent else classify_state(m["energy"], m["valence"]),
        "confidence": "brak sygnalu" if silent else confidence(m["energy"], m["valence"]),
        # Stan oscylatora Adlera (synchronizacja): blokada fazy / poslizg
        "adler": f.get("adler"),
        # Skladowe groove: S (synkopa LHL), P (puls), B (bas), D (zdarzenia/beat) i odwrocone U
        "groove_parts": None if silent else f.get("groove_parts"),
        # Cechy do kart wyjasnien (Dlaczego?)
        "feat": None if silent else _explain_features(f),
    }


def _explain_features(f):
    rc = load_config()["rule_model"]
    r3 = lambda v: None if v is None else round(float(v), 3)
    return {
        "pulse_clarity": r3(f.get("pulse")), "iso_dev_ms": f.get("iso_dev_ms"),
        "bass_share": r3(_clip01(f.get("bass", 0) / rc["bass_ref"])),
        "mod_peak_hz": r3(f.get("mod_peak_hz")), "mod_delta_share": r3(f.get("mod_delta_share")),
        "roughness": r3(_scale(f.get("roughness", 0), *rc["roughness"]["range"])),
        "dissonance": r3(f.get("dissonance")), "surprisal": r3(f.get("surprisal")), "entropy": r3(f.get("entropy")),
        "jump_db": r3(f.get("jump_db")), "loud_rel_db": r3(f.get("loud_rel_db")),
        "brightening": r3(f.get("brightening")), "onset_rate": r3(f.get("onset_rate")), "mode": r3(f.get("mode")),
    }


def track_structure(ff, windows):
    """
    Os czasu utworu: granice sekcji z krzywej nowosci (Foote: macierz samopodobienstwa barwy
    + jadro szachownicy) z oznaczeniem drop / breakdown, oraz znaczniki prawdopodobnych dreszczy.
    """
    sc = load_config()["rule_model"]["structure"]
    fr = ff.frame_rate
    step = max(1, ff.frame(1.0))
    feats = np.array([ff.mel_db[:, a:a + step].mean(axis=1) for a in range(0, ff.n_frames - step + 1, step)])
    sections, markers = [], []
    if len(feats) >= 2 * sc["kernel_s"] + 2:
        x = feats - feats.mean(axis=1, keepdims=True)
        x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-9
        ssm = x @ x.T
        L = int(sc["kernel_s"])
        sign = np.sign(np.arange(-L, L) + 0.5)
        kern = np.outer(sign, sign) * np.exp(-((np.arange(-L, L) + 0.5) / L) ** 2)[:, None] \
            * np.exp(-((np.arange(-L, L) + 0.5) / L) ** 2)[None, :]
        nov = np.zeros(len(feats))
        for i in range(L, len(feats) - L):
            nov[i] = (ssm[i - L:i + L, i - L:i + L] * kern).sum()
        nov = np.maximum(nov, 0)
        if nov.max() > 0:
            nov /= nov.max()
            peaks, _ = find_peaks(nov, prominence=sc["novelty_prominence"], distance=int(sc["min_section_s"]))
            ws = [w for w in windows if not w["silent"]]
            for pk in peaks:
                t = float(pk * step / fr)
                before = [w["energy"] for w in ws if t - sc["compare_s"] <= w["t"] < t]
                after = [w["energy"] for w in ws if t <= w["t"] < t + sc["compare_s"]]
                d = (np.mean(after) - np.mean(before)) if before and after else 0.0
                kind = "drop" if d >= sc["drop_delta"] else "breakdown" if d <= -sc["drop_delta"] else "section"
                sections.append({"t": round(t, 1), "kind": kind, "energy_delta": round(float(d), 1),
                                 "novelty": round(float(nov[pk]), 2)})
    ch = np.array([w["chills"] if not w["silent"] else 0 for w in windows])
    if len(ch) >= 3:
        pk, _ = find_peaks(ch, height=sc["chills_threshold"], distance=int(sc["chills_min_gap_s"]))
        markers = [{"t": windows[i]["t"], "p": round(float(ch[i]) / 100, 2)} for i in pk]
    return {"sections": sections, "chills": markers}


def label_windows(ff, ends, bpm=None):
    """
    Etykiety regulowe trybu pliku dla okien konczacych sie w ramkach `ends`.
    Oczekiwanie korzysta tu z wyprzedzenia (narastanie przed szczytem energii), a dreszcze
    z oczekiwania w poprzednich sekundach - tryb na zywo i etykiety treningowe tego nie robia.
    """
    acfg = load_config()["analysis"]
    pcfg = load_config()["rule_model"]["anticipation"]
    ctx = ff.frame(acfg["context_s"])
    feats = [window_features(ff, e - ctx, e, bpm) for e in ends]
    apply_relative_loudness(feats, [e / ff.frame_rate for e in ends])
    prelim = np.array([rule_metrics(f)["energy"] for f in feats])

    n = len(feats)
    hint = np.array([f["buildup"] for f in feats])
    step_s = (ends[1] - ends[0]) / ff.frame_rate if n > 1 else 1.0
    antic = max(1, int(round(pcfg["anticipation_s"] / step_s)))
    if n >= 3:
        peaks, _ = find_peaks(prelim, prominence=pcfg["peak_prominence"])
        for p in peaks:
            for k in range(max(0, p - antic), p):
                if prelim[k] < prelim[p]:
                    hint[k] = max(hint[k], 1 - (p - k) / (antic + 1))
    first = [rule_metrics(f, anticipation_hint=hint[i]) for i, f in enumerate(feats)]
    ant = np.array([m["anticipation"] / 100 for m in first])
    prior = [float(ant[max(0, i - antic):i].max()) if i > 0 else float(ant[0]) for i in range(n)]
    return feats, [rule_metrics(f, anticipation_hint=hint[i], chills_prior=prior[i]) for i, f in enumerate(feats)]


class LiveTempoTracker:
    """
    Tempo na zywo z historii: krzywe uderzen z kolejnych buforow sa sklejane w ostatnie
    history_s sekund (osobno dla kazdego sluchania - sid), a BPM liczony jest jak dla pliku,
    ze sprawdzeniem dryfu siatki w 8-s fragmentach. Ponizej min_s sekund historii - None.
    """

    def __init__(self, history_s=30.0, min_s=12.0, ttl_s=120.0, recompute_every=3):
        self.history_s, self.min_s, self.ttl_s = history_s, min_s, ttl_s
        self.recompute_every = recompute_every
        self.sessions = {}
        self.lock = threading.Lock()

    def update(self, sid, t, ff):
        now = time.time()
        fr = ff.frame_rate
        with self.lock:
            for k in [k for k, s in self.sessions.items() if now - s["seen"] > self.ttl_s]:
                del self.sessions[k]
            s = self.sessions.get(sid)
            if s is None or t <= s["t"]:  # nowe sluchanie albo cofniecie czasu
                s = {"t": t - ff.duration, "onset": np.zeros(0, np.float32), "bass": np.zeros(0, np.float32)}
            dt = min(ff.duration, t - s["t"])  # nowy fragment = koniec bufora
            n_fr, n_hr = int(round(dt * fr)), int(round(dt * HR_RATE))
            onset = np.concatenate([s["onset"], ff.onset[len(ff.onset) - n_fr:] if n_fr else ff.onset[:0]])
            bass = np.concatenate([s["bass"], ff.bass_onset_hr[len(ff.bass_onset_hr) - n_hr:] if n_hr
                                   else ff.bass_onset_hr[:0]])
            onset = onset[-int(self.history_s * fr):]
            bass = bass[-int(self.history_s * HR_RATE):]
            n = s.get("n", 0) + 1
            cached = s.get("bpm")
            self.sessions[sid] = {"t": t, "onset": onset, "bass": bass, "seen": now, "n": n, "bpm": cached}
        dur = len(onset) / fr
        if dur < self.min_s:
            return None
        # Tempo nie zmienia sie szybko - przeliczaj co recompute_every buforow (~4.5 s)
        if cached is not None and n % self.recompute_every:
            return cached
        grid = estimate_grid(_History(onset, bass, fr, dur, ff.sr), check_drift=True, seg_s=8.0)
        bpm = grid["bpm"] if grid else None
        with self.lock:
            if sid in self.sessions:
                self.sessions[sid]["bpm"] = bpm
        return bpm


class _History:
    """Minimalny odpowiednik FrameFeatures dla estimate_grid (historia na zywo)."""

    def __init__(self, onset, bass, fr, duration, sr):
        self.onset, self.bass_onset_hr, self.frame_rate, self.duration = onset, bass, fr, duration
        hop = int(round(sr / fr))
        ac = float(min(8.0, duration))
        self.tempogram = librosa.feature.tempogram(onset_envelope=onset, sr=sr, hop_length=hop,
                                                   win_length=max(16, int(ac * fr)))
        self.tempo = librosa.feature.tempo(onset_envelope=onset, sr=sr, hop_length=hop, aggregate=None, ac_size=ac)


class Analyzer:
    def __init__(self):
        self.proc = make_processor()
        self.nn = NeuralModel.try_load()
        self.tempo = LiveTempoTracker()

    @property
    def predictor_name(self):
        return "siec" if self.nn else "reguly"

    def analyze_file(self, path, progress=None):
        progress = progress or (lambda p: None)
        acfg = load_config()["analysis"]
        y = self.proc.load_audio(str(path))
        duration = len(y) / self.proc.sr
        progress(0.1)
        ff = compute_features(y, self.proc)
        progress(0.5)
        grid = estimate_grid(ff)
        key = estimate_key(ff)
        progress(0.6)

        times = np.arange(acfg["hop_s"], duration + 1e-6, acfg["hop_s"])
        if len(times) == 0:
            times = np.array([duration])
        ends = [min(ff.n_frames, ff.frame(t)) for t in times]
        # Stale tempo -> BPM z siatki; tempo zmienne -> lokalne BPM okna
        window_bpm = grid["bpm"] if grid and grid["stable"] else None
        feats, metrics = label_windows(ff, ends, window_bpm)
        progress(0.85)

        if self.nn:
            mels, hils = zip(*[nn_inputs(ff, e) for e in ends])
            preds = self.nn.predict(mels, hils, [beat_hz_for_pinn(f) for f in feats])
            for f, (_, pinn) in zip(feats, preds):
                if f.get("adler"):
                    f["adler"] = {**f["adler"], "pinn": pinn}
            metrics = [{**m, **p[0]} if not f["silent"] else m for m, p, f in zip(metrics, preds, feats)]
        metrics = smooth_metrics(metrics, acfg.get("smooth_windows", 1), [f["silent"] for f in feats])

        windows = [_finish_window(t, m, f) for t, m, f in zip(times, metrics, feats)]
        structure = track_structure(ff, windows)
        groove = _groove_detail(y, self.proc, ff, grid, windows, structure)
        progress(1.0)
        return {
            "version": ANALYZER_VERSION,
            "predictor": self.predictor_name,
            "duration": round(duration, 2),
            "bpm": grid["bpm"] if grid else round(fold_bpm(float(np.median(ff.tempo)), *bpm_range()), 2),
            "grid": grid,
            "key": key,
            "hop_s": acfg["hop_s"],
            "waveform": waveform(ff),
            "structure": structure,
            "groove": groove,
            "windows": windows,
            "summary": summarize(windows),
        }

    def buffer_analysis(self, y, sr_in, ref_db=None, use_nn=True, sid=None, t=None):
        """
        Bufor (float32 mono) -> (okno, FrameFeatures | None). ref_db = mediana raw_db
        z poprzednich buforow (glosnosc wzgledna); brak = pierwszy bufor.
        sid/t: identyfikator sluchania i czas konca bufora (s) - wlaczaja historie tempa
        (LiveTempoTracker), bo z samych 6 s nie da sie odroznic tempa od rytmu 3:2.
        """
        y = np.nan_to_num(np.asarray(y, dtype=np.float32))
        if sr_in != self.proc.sr:
            y = librosa.resample(y, orig_sr=sr_in, target_sr=self.proc.sr)
        raw_db = 10 * np.log10(float(np.mean(y ** 2)) + 1e-12)
        silent = raw_db < load_config()["rule_model"]["silence_db"] or len(y) < 2 * self.proc.sr
        dur = len(y) / self.proc.sr
        if silent:
            w = _finish_window(dur, dict(SILENT_METRICS), {"silent": True, "tempo": 0})
            w["raw_db"] = round(raw_db, 2)
            return w, None
        y = y / max(float(np.max(np.abs(y))), 1e-9)
        ff = compute_features(y, self.proc)
        bpm = self.tempo.update(sid, t, ff) if sid and t is not None else None
        if bpm is None:
            grid = estimate_grid(ff, check_drift=False)
            bpm = grid["bpm"] if grid else None
        f = window_features(ff, 0, ff.n_frames, bpm)
        f["silent"] = False  # o ciszy decyduje poziom przed normalizacja
        f["loud_rel_db"] = raw_db - ref_db if ref_db is not None else 0.0
        m = rule_metrics(f)
        if use_nn and self.nn:
            mel, hil = nn_inputs(ff, ff.n_frames)
            nm, pinn = self.nn.predict([mel], [hil], [beat_hz_for_pinn(f)])[0]
            m = {**m, **nm}
            if f.get("adler"):
                f["adler"] = {**f["adler"], "pinn": pinn}
        w = _finish_window(dur, m, f)
        w["raw_db"] = round(raw_db, 2)
        return w, ff

    def analyze_buffer(self, y, sr_in, ref_db=None, sid=None, t=None):
        return self.buffer_analysis(y, sr_in, ref_db, sid=sid, t=t)[0]


def _groove_detail(y, proc, ff, grid, windows, structure=None):
    """Poglebiona analiza groove (groove.py); blad nie psuje reszty analizy."""
    from .groove import analyze_groove
    try:
        return analyze_groove(y, proc, ff, grid, windows, structure)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "reason": "error", "error": str(e)}


def _band_rms(s_pow, freqs, T):
    """RMS trzech pasm na ramke (granice: config.yaml -> waveform.bands_hz)."""
    lo_hz, hi_hz = load_config()["waveform"]["bands_hz"]
    out = []
    for a, b in ((20, lo_hz), (lo_hz, hi_hz), (hi_hz, freqs[-1] + 1)):
        m = (freqs >= a) & (freqs < b)
        out.append(_fit_len(np.sqrt(s_pow[m].mean(axis=0)), T))
    return np.stack(out)


def waveform(ff):
    """
    Kolorowa fala jak w programach DJ (tryb 3-pasmowy): dla kazdego pasma maksimum
    w przedzialach 1/rate s, skala do 99. percentyla utworu, kompresja pierwiastkiem,
    zapis jako liczby 0-255.
    """
    rate = load_config()["waveform"]["rate"]
    n = max(1, int(np.ceil(ff.duration * rate)))
    edges = np.minimum((np.arange(n) * ff.frame_rate / rate).astype(int), ff.n_frames - 1)
    out = {"rate": rate}
    for name, band in zip(("low", "mid", "high"), ff.bands):
        v = np.maximum.reduceat(band, edges)
        v = np.sqrt(np.clip(v / (np.percentile(band, 99) + 1e-9), 0, 1))
        out[name] = (v * 255).round().astype(int).tolist()
    return out


def smooth_metrics(metrics, k, silent=None):
    """Wysrodkowana srednia ruchoma kazdego wskaznika (k okien), z pominieciem okien ciszy."""
    if k <= 1 or len(metrics) < k:
        return metrics
    mask = np.array([0.0 if s else 1.0 for s in silent]) if silent else np.ones(len(metrics))
    pad = (k // 2, k - 1 - k // 2)
    kern = np.ones(k)
    den = np.convolve(np.pad(mask, pad, mode="edge"), kern, mode="valid")
    out = [dict(m) for m in metrics]
    for key in metrics[0]:
        v = np.array([m[key] for m in metrics], dtype=float) * mask
        num = np.convolve(np.pad(v, pad, mode="edge"), kern, mode="valid")
        for i, m in enumerate(out):
            if mask[i] and den[i] > 0:
                m[key] = round(float(num[i] / den[i]), 1)
    return out


def summarize(windows):
    keys = metric_ids()
    voiced = [w for w in windows if not w.get("silent")]
    if not voiced:
        return {}
    avg = {k: round(float(np.mean([w[k] for w in voiced])), 1) for k in keys}
    share = {}
    for w in voiced:
        share[w["state"]] = share.get(w["state"], 0) + 1
    share = {k: round(100 * v / len(voiced)) for k, v in share.items()}
    state = classify_state(avg["energy"], avg["valence"])
    return {**avg, "state": state, "confidence": confidence(avg["energy"], avg["valence"]), "state_share": share}
