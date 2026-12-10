"""
Poglebiona analiza groove utworu: siatka takt x 16 szesnastek x instrument.

Kroki:
1) Instrumenty bez separacji sciezek: HPSS dzieli utwor na czesc perkusyjna i harmoniczna,
   potem pasma czestotliwosci (config.yaml -> groove_detail.instruments): stopa, werbel,
   hi-hat z czesci perkusyjnej, bas z harmonicznej. Uderzenia = piki narastania obwiedni
   Hilberta w rozdzielczosci 1 ms. To przyblizenie: Demucs (separacja) to pozniejszy etap.
2) Siatka: BPM i faza z estimate_grid (stale tempo), kazdy beat dzielony na 4 szesnastki.
   Pierwsze uderzenie taktu (downbeat): heurystyka bez madmom - stopa i bas na "raz",
   werbel na 2 i 4, granice sekcji (krzywa nowosci) zaczynaja sie na "raz".
3) Macierz takt x instrument x 16 = sila uderzenia (0..1), mikrotiming = odchylenie od siatki.
4) Na takt: synkopa LHL (bas + wszystkie instrumenty razem), gestosc uderzen, a klarownosc
   pulsu i energia basu z okien analizy; groove tym samym wzorem co w oknach (groove_score).
5) Momenty: zmiany sredniego groove miedzy frazami 8-taktowymi + przyczyna z macierzy
   (instrument wszedl / zniknal / zmienil wzor / zmiana poziomu podzialu).
6) Poziom podzialu (cwierci / osemki / szesnastki) i swing.
"""
import librosa
import numpy as np
from scipy.signal import find_peaks

from .config import load_config

HR = 1000  # Hz - rozdzielczosc obwiedni (1 ms), jak HR_RATE w analysis.py


def _cfg():
    return load_config()["groove_detail"]


def _weight(k):
    """Waga metryczna pozycji szesnastki w beacie (LHL): beat 0, osemka -1, szesnastka -2."""
    return 0 if k % 4 == 0 else (-1 if k % 4 == 2 else -2)


def _next_strong(n):
    return n + 1 if _weight(n) == -2 else n + 2


def lhl_cells(row, nxt0=False):
    """
    Synkopa LHL na jednym takcie (16 komorek, True = uderzenie). nxt0: czy na "raz" nastepnego
    taktu jest uderzenie (pauza na nim tez daje synkope). Zwraca (indeks 0..1, lista komorek synkopy).
    Normalizacja jak w analysis.lhl_syncopation: 2 * liczba beatow (4).
    """
    total, cells = 0, []
    for n in range(16):
        if not row[n] or _weight(n) == 0:
            continue
        r = _next_strong(n)
        rest = (not nxt0) if r >= 16 else (not row[r])
        if rest:
            total += _weight(r % 16) - _weight(n)
            cells.append(n)
    return min(1.0, total / 8.0), cells


def _subdiv(active_counts):
    """Poziom podzialu z liczby uderzen na pozycjach: [beaty, osemki, szesnastki]."""
    share = _cfg()["subdiv_share"]
    tot = max(1, sum(active_counts))
    if active_counts[2] / tot >= share:
        return "16"
    if active_counts[1] / tot >= share:
        return "8"
    return "4"


def _positions(mat_bin):
    """mat_bin (..., 16) -> liczba uderzen [na beatach, na osemkach, na szesnastkach]."""
    idx = np.arange(16)
    return [int(mat_bin[..., idx % 4 == 0].sum()), int(mat_bin[..., idx % 4 == 2].sum()),
            int(mat_bin[..., idx % 2 == 1].sum())]


def instrument_onsets(y, proc):
    """
    Uderzenia instrumentow: {nazwa: (czasy_s, sily 0..1)}.
    Czas uderzenia = poczatek narastania obwiedni (cofniecie od piku do 30% jego wysokosci),
    a nie jego szczyt: niskie pasma narastaja wolniej, wiec szczyt dawalby stopie i basowi
    sztuczne opoznienie wzgledem talerzy.
    """
    from .analysis import _bass_onsets
    c = _cfg()
    # HPSS na zgrubniejszym widmie (n_fft 1024, jadro 17): ~5x szybciej, maski wystarczaja
    S = librosa.stft(y, n_fft=1024, hop_length=512)
    H, P = librosa.decompose.hpss(S, kernel_size=17)
    src = {
        "perc": librosa.istft(P, hop_length=512, length=len(y)),
        "harm": librosa.istft(H, hop_length=512, length=len(y)),
    }
    out = {}
    nyq = 0.5 * proc.sr
    back = int(0.04 * HR)
    # Szerokopasmowe transjenty czesci perkusyjnej: wspolne odniesienie czasu dla wszystkich
    # instrumentow perkusji (pasmo mowi KTO gra, transjent - KIEDY). Bez tego niskie pasma
    # (dol stopy narasta ~20-30 ms) wypadaja systematycznie pozniej niz talerze.
    bb = _bass_onsets(proc.extract_hilbert_envelope(src["perc"], 30, 0.95 * nyq, target_rate=HR))
    bb_t = find_peaks(bb, height=0.05, distance=int(0.02 * HR))[0]
    for name, spec in c["instruments"].items():
        lo, hi = spec["band_hz"]
        hi = min(hi, 0.95 * nyq)
        env = proc.extract_hilbert_envelope(src[spec["source"]], lo, hi, target_rate=HR)
        o = _bass_onsets(env)
        pk, pr = find_peaks(o, height=0.05, prominence=0.05, distance=max(1, int(c["min_gap_s"] * HR)))
        h = pr["peak_heights"]
        if len(h) == 0:
            out[name] = (np.zeros(0), np.zeros(0))
            continue
        ref = np.percentile(h, 95) + 1e-9
        keep = (h >= c["peak_rel"] * ref) & (pr["prominences"] >= 0.5 * h)
        times = []
        for i, hh in zip(pk[keep], h[keep]):
            j = i
            while j > 0 and i - j < back and o[j - 1] > 0.3 * hh:
                j -= 1
            times.append(j)
        times = np.array(times, int)
        if spec["source"] == "perc" and len(bb_t):
            # najblizszy transjent szerokopasmowy w [-35 ms, +10 ms]
            j = np.clip(np.searchsorted(bb_t, times), 1, len(bb_t) - 1)
            cand = np.stack([bb_t[j - 1], bb_t[j]])
            dlt = cand - times
            ok = (dlt >= -35) & (dlt <= 10)
            dist = np.where(ok, np.abs(dlt), 10 ** 6)
            pick = np.argmin(dist, axis=0)
            best = cand[pick, np.arange(len(times))]
            times = np.where(dist.min(axis=0) < 10 ** 6, best, times)
        out[name] = (times / HR, np.clip(h[keep] / ref, 0, 1))
    return out


def track_beats(onsets, grid, duration, active):
    """
    Beaty utworu. Siatka stabilna -> stale tempo z estimate_grid. Niestabilna (dryf, mashup)
    -> petla fazowa: kazdy beat przewidziany z poprzedniego i korygowany o srednie odchylenie
    pobliskich uderzen stopy i basu (wzmocnienie 0.3), wiec siatka podaza za dryfem.
    """
    period = 60.0 / grid["bpm"]
    fb = grid["first_beat"]
    n = int((duration - fb) / period) + 1
    if grid.get("stable"):
        return fb + period * np.arange(n), False
    t = np.concatenate([onsets[k][0][onsets[k][1] >= active] for k in ("kick", "bass") if k in onsets] or [np.zeros(0)])
    s = np.concatenate([onsets[k][1][onsets[k][1] >= active] for k in ("kick", "bass") if k in onsets] or [np.zeros(0)])
    order = np.argsort(t)
    t, s = t[order], s[order]
    beats = [fb]
    while beats[-1] + period < duration:
        pred = beats[-1] + period
        a, b = np.searchsorted(t, [pred - 0.15 * period, pred + 0.15 * period])
        if b > a:
            corr = float(np.average(t[a:b] - pred, weights=s[a:b]))
            pred += 0.3 * corr
        beats.append(pred)
    return np.array(beats), True


def quantize(t, beats):
    """Czasy -> (indeks szesnastki od beatu 0, odchylenie od siatki w s). Poza siatka: -1."""
    t = np.asarray(t, float)
    k = np.searchsorted(beats, t, side="right") - 1
    ok = (k >= 0) & (k < len(beats) - 1)
    kk = np.clip(k, 0, len(beats) - 2)
    span = beats[kk + 1] - beats[kk]
    frac = (t - beats[kk]) / span
    pos = np.round(frac * 4).astype(int)
    g = np.where(ok, kk * 4 + pos, -1)
    dev = t - (beats[kk] + pos / 4 * span)
    return g, dev


def _downbeat(onsets, beats, sections):
    """Ktory beat (0..3) jest "raz" taktu: stopa i bas na raz, werbel na 2 i 4, sekcje od raz."""
    acc = {k: np.zeros(4) for k in ("kick", "snare", "bass")}
    for name in acc:
        if name not in onsets:
            continue
        t, s = onsets[name]
        g, _ = quantize(t, beats)
        on = (g >= 0) & (g % 4 == 0)
        np.add.at(acc[name], (g[on] // 4) % 4, s[on])
    norm = {k: v / (v.sum() + 1e-9) for k, v in acc.items()}
    sec = np.zeros(4)
    for x in sections:
        b = int(np.argmin(np.abs(beats - x["t"])))
        sec[b % 4] += 1
    sec = sec / (sec.sum() + 1e-9)
    score = [norm["kick"][d] + norm["bass"][d]
             + 0.5 * (norm["snare"][(d + 1) % 4] + norm["snare"][(d + 3) % 4] - norm["snare"][d] - norm["snare"][(d + 2) % 4])
             + 1.0 * sec[d] for d in range(4)]
    return int(np.argmax(score))


def analyze_groove(y, proc, ff, grid, windows, structure=None):
    from .analysis import groove_score, track_structure
    c = _cfg()
    if not grid:
        return {"ok": False, "reason": "no_grid"}
    insts = list(c["instruments"])
    bpm, period = grid["bpm"], 60.0 / grid["bpm"]
    if (ff.duration - grid["first_beat"]) / period < 16:
        return {"ok": False, "reason": "too_short"}

    onsets = instrument_onsets(y, proc)
    beats, tracked = track_beats(onsets, grid, ff.duration, c["active"])
    # Stopa wyraznie czesciej na "i" niz na beatach -> siatka przesunieta o osemke
    if "kick" in onsets:
        g, _ = quantize(onsets["kick"][0], beats)
        w = onsets["kick"][1]
        on_b, off_b = w[(g >= 0) & (g % 4 == 0)].sum(), w[(g >= 0) & (g % 4 == 2)].sum()
        if off_b > 1.5 * on_b:
            beats = beats + period / 2
            beats = beats[beats < ff.duration]
    sections = (structure or track_structure(ff, windows))["sections"]
    d = _downbeat(onsets, beats, sections)
    n_bars = (len(beats) - 1 - d) // 4
    if n_bars < 4:
        return {"ok": False, "reason": "too_short"}
    bar_t = beats[d::4][:n_bars + 1]
    bar_s = float(np.median(np.diff(bar_t)))
    s16 = period / 4

    # --- macierz takt x instrument x 16 + odchylenia od siatki ---
    M = np.zeros((n_bars, len(insts), 16), np.float32)
    devs = {}
    for i, name in enumerate(insts):
        t, s = onsets[name]
        g, dev = quantize(t, beats)
        g = g - 4 * d
        b, p = g // 16, g % 16
        ok = (g >= 0) & (b < n_bars)
        np.maximum.at(M[:, i, :], (b[ok], p[ok]), s[ok].astype(np.float32))
        devs[name] = (p[ok], dev[ok], s[ok])
    A = M >= c["active"]
    sw = load_config()["rule_model"]["groove"]["syncopation_streams"]

    def sync_mix(rows, nxt0):
        """Synkopa: bas osobno + perkusja (srednia instrumentow wazona liczba uderzen)."""
        per = {}
        for i, name in enumerate(insts):
            if rows[i].sum() >= 2:
                per[name] = (lhl_cells(rows[i], bool(nxt0[i]))[0], int(rows[i].sum()))
        drums = [(v, n) for k, (v, n) in per.items() if k != "bass"]
        S_d = sum(v * n for v, n in drums) / sum(n for _, n in drums) if drums else None
        S_b = per["bass"][0] if "bass" in per else None
        if S_d is None and S_b is None:
            return None
        if S_b is None:
            return S_d
        if S_d is None:
            return S_b
        return sw["bass"] * S_b + sw["full"] * S_d

    # --- cechy i groove na takt ---
    wt = np.array([w["t"] for w in windows])
    bars = []
    for b in range(n_bars):
        t0, t1 = float(bar_t[b]), float(bar_t[b + 1])
        # okno analizy pokrywa [t-6 s, t]: srodek ~ t-3 s -> okna konczace sie ok. srodek taktu + 3 s
        mid = (t0 + t1) / 2 + 3.0
        sel = [windows[j] for j in np.nonzero(np.abs(wt - mid) <= max(1.0, bar_s / 2))[0] if not windows[j]["silent"]]
        P = float(np.mean([w["pulse"] for w in sel])) / 100 if sel else 0.0
        B = float(np.mean([w["bass"] for w in sel])) / 100 if sel else 0.0
        nxt0 = A[b + 1, :, 0] if b + 1 < n_bars else np.zeros(len(insts), bool)
        S = sync_mix(A[b], nxt0)
        n_on = int(A[b].any(axis=0).sum())
        D = n_on / 4.0
        silent = not sel and n_on == 0
        g, _, _, _ = groove_score(P, S, B, D, bpm)
        bars.append({"t": round(t0, 3), "groove": 0.0 if silent else round(100 * g, 1),
                     "S": None if S is None else round(S, 3), "P": round(P, 3), "B": round(B, 3), "D": round(D, 2)})
    gv = np.array([x["groove"] for x in bars])

    # --- frazy: wzory 16-krokowe, synkopy, poziom podzialu ---
    L = int(c["phrase_bars"])
    phrases = []
    for p0 in range(0, n_bars, L):
        p1 = min(n_bars, p0 + L)
        if p1 - p0 < max(2, L // 2):
            break
        pat = M[p0:p1].mean(axis=0)
        on = A[p0:p1].mean(axis=0) >= 0.5          # wzor = komorki grane w >= polowie taktow frazy
        nxt0 = on[:, 0]                             # wzor sie powtarza -> nastepny "raz" jak w tym wzorze
        sync = {name: lhl_cells(on[i], bool(nxt0[i]))[1] for i, name in enumerate(insts)}
        S_pat = sync_mix(on, nxt0)
        phrases.append({
            "bar0": p0, "bar1": p1, "t0": bars[p0]["t"], "t1": round(float(bar_t[p1]), 3),
            "groove": round(float(gv[p0:p1].mean()), 1),
            "pattern": {name: [round(float(v), 2) for v in pat[i]] for i, name in enumerate(insts)},
            "sync": sync,
            "S": None if S_pat is None else round(S_pat, 3),
            "subdiv": _subdiv(_positions(on)),
            "activity": {name: round(float(A[p0:p1, i].mean()), 3) for i, name in enumerate(insts)},
        })

    # --- momenty: zmiany groove miedzy frazami + przyczyna ---
    moments = []
    for k in range(1, len(phrases)):
        a, b = phrases[k - 1], phrases[k]
        causes = _causes(a, b, insts, c)
        # skladowa groove o najwiekszym wkladzie w zmiane (gdy macierz nic nie pokazuje)
        comp = _component_change(bars[a["bar0"]:a["bar1"]], bars[b["bar0"]:b["bar1"]], b["groove"] - a["groove"])
        moments.append({"bar": b["bar0"], "t": b["t0"], "delta": round(b["groove"] - a["groove"], 1),
                        "phrase": k, "causes": causes, "component": comp})
    pk = int(np.argmax([p["groove"] for p in phrases])) if phrases else 0
    for m in moments:
        m["peak"] = m["phrase"] == pk
    moments = [m for m in moments if abs(m["delta"]) >= c["moment_delta"] or m["peak"]
               or any(x["kind"] in ("enter", "exit") for x in m["causes"])]

    # --- mikrotiming (wzgledem stopy = siatki) i swing (kazdy instrument wzgledem siebie) ---
    def med(x):
        return float(np.median(x)) if len(x) >= 8 else None

    lim = 0.45 * s16
    raw = {}
    for name in insts:
        p, dv, s = devs[name]
        m = (s >= c["active"]) & (np.abs(dv) < lim)
        raw[name] = (p[m], dv[m])
    ref = med(raw["kick"][1]) if "kick" in raw else 0.0
    ref = ref or 0.0
    micro = {name: {"ms": None if med(dv) is None else round(1000 * (med(dv) - ref), 1), "n": int(len(dv))}
             for name, (p, dv) in raw.items()}

    def swing(names, odd, even, unit):
        vals = []
        for nm in names:
            p, dv = raw[nm]
            o, e = dv[odd(p)], dv[even(p)]
            if len(o) >= 8 and len(e) >= 8:
                vals.append((50 + 50 * (np.median(o) - np.median(e)) / unit, len(o)))
        if not vals:
            return None
        return round(float(np.average([v for v, _ in vals], weights=[n for _, n in vals])), 1)

    hats = [k for k in ("hihat",) if k in insts]
    sw16 = swing(hats, lambda p: p % 2 == 1, lambda p: p % 2 == 0, s16) or \
        swing(insts, lambda p: p % 2 == 1, lambda p: p % 2 == 0, s16)
    sw8 = swing(insts, lambda p: p % 4 == 2, lambda p: p % 4 == 0, 2 * s16)

    return {
        "ok": True,
        "method": "hpss_bands",             # bez separacji sciezek (Demucs - pozniejszy etap)
        "tracked": tracked,                 # siatka sledzona (tempo niestabilne)
        "instruments": insts,
        "bpm": bpm, "bar_s": round(bar_s, 4), "downbeat_offset": d,
        "bar_t": [round(float(x), 3) for x in bar_t],
        "phrase_bars": L,
        "bars": bars,
        "matrix": (np.round(M * 9).astype(int)).tolist(),    # takt x instrument x 16, sila 0-9
        "active9": round(float(c["active"]) * 9, 2),          # prog uderzenia w skali macierzy
        "phrases": phrases,
        "peak_phrase": pk,
        "moments": moments,
        "subdiv": _subdiv(_positions(A)),
        "microtiming": micro,
        "swing16": sw16, "swing8": sw8,
    }


def _component_change(xa, xb, delta=0.0):
    """Ktora skladowa groove (puls P, bas B, synkopa S, gestosc D) najbardziej sie zmienila (w pkt groove)."""
    from .analysis import groove_score
    def mean(xs, k, default):
        v = [x[k] for x in xs if x[k] is not None]
        return float(np.mean(v)) if v else default
    base = {k: mean(xa, k, None) for k in ("P", "B", "S", "D")}
    new = {k: mean(xb, k, None) for k in ("P", "B", "S", "D")}
    bpm = 120.0  # tempo stale w utworze - nie wplywa na roznice
    def g(v):
        return 100 * groove_score(v["P"] or 0, v["S"], v["B"] or 0, v["D"] or 0, bpm)[0]
    g0 = g(base)
    best = None
    for k in ("P", "B", "S", "D"):
        v = dict(base)
        v[k] = new[k]
        dg = g(v) - g0
        # preferuj skladowa zgodna z kierunkiem zmiany groove
        key = (np.sign(dg) == np.sign(delta) or delta == 0, abs(dg))
        if best is None or key > best["_k"]:
            best = {"part": k, "dg": round(dg, 1), "from": None if base[k] is None else round(base[k], 2),
                    "to": None if new[k] is None else round(new[k], 2), "_k": key}
    best.pop("_k")
    return best


def _causes(a, b, insts, c):
    """Co zmienilo sie miedzy frazami a -> b (wedlug macierzy)."""
    out = []
    for name in insts:
        x, y = a["activity"][name], b["activity"][name]
        if x <= c["exit_level"] and y >= c["enter_level"]:
            out.append({"kind": "enter", "inst": name, "w": y - x})
        elif x >= c["enter_level"] and y <= c["exit_level"]:
            out.append({"kind": "exit", "inst": name, "w": x - y})
        elif x >= c["enter_level"] and y >= c["enter_level"]:
            u, v = np.array(a["pattern"][name]), np.array(b["pattern"][name])
            dist = 1 - float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))
            if dist >= c["pattern_change"]:
                out.append({"kind": "pattern", "inst": name, "w": dist})
    if a["subdiv"] != b["subdiv"]:
        out.append({"kind": "subdiv", "level": b["subdiv"], "w": 0.5})
    out.sort(key=lambda x: -x["w"])
    for x in out:
        x["w"] = round(float(x["w"]), 2)
    return out[:3]
