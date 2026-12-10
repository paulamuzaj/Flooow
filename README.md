# Flooow

Synchronizing brain waves to a common pulse. Predicting neural beat synchronization from music audio.

Aplikacja edukacyjna (NeuroListen), która pokazuje, co dzieje się w mózgu podczas słuchania ulubionego utworu:
synchronizację z rytmem, groove, oczekiwanie, napięcie i dreszcze. Wyniki są **przewidywaniem na podstawie dźwięku
i badań naukowych**, nie pomiarem mózgu. Aplikacja tylko informuje: nie jest terapią i nie ustala celów.
Ma też tryb DJ, który dobiera kolejny utwór i podpowiada przejście.

**Technologie:** Python (FastAPI, librosa, SciPy, TensorFlow/Keras z głowicą PINN opartą na oscylatorze Adlera),
interfejs w React + Vite.

**Szybki start:** `pip install -r requirements.txt`, `cd web && npm install && npm run build`,
a potem `python -m src.pipeline serve` i adres http://127.0.0.1:8000 (szczegóły w sekcji [Uruchomienie](#uruchomienie)).

Oparte na literaturze (`config.yaml`, `references/papers/`).

## Wskaźniki

| Grupa | Wskaźnik | Jak liczony |
|---|---|---|
| **Rdzeń** | Synchronizacja z rytmem | parametr porządku R oscylatora Adlera (niżej) |
| | Puls | klarowność pulsu (tempogram) + regularność uderzeń względem siatki |
| | Bas | energia basu: obwiednia Hilberta 20–150 Hz względem RMS całego pasma |
| | Groove | wzór niżej (Janata 2012, Madison 2011, Witek 2014) |
| | Oczekiwanie | narastanie głośności i jasności przed szczytem (Huron, Salimpoor 2011) |
| | Napięcie muzyczne | głośność, gęstość, jasność, dysonans, narastanie (Farbood 2012) |
| | Dreszcze | nagły skok głośności i zmiana barwy po narastaniu (Sloboda 1991, Grewe 2007) |
| **Kontekst** | Energia, Napięcie (afektywne), Nastrój | model 3D (Eerola i Vuoskoski 2011) |
| | GEMS (9 wymiarów) | bliskość do prototypów w przestrzeni energia/nastrój/napięcie (heurystyka) |

### Groove

```
G = w_p·P + w_s·U(S) + w_b·B + w_d·U(D) + w_t·U(tempo),   U(x) = exp(−((x − x*)/σ)²)
```

- **P (klarowność pulsu):** szczyt autokorelacji krzywej onsetów w zakresie 50–200 BPM.
- **S (indeks synkopy LHL, 0..1):** onsety na siatce szesnastek (z siatki beatów). Wagi pozycji w beacie:
  beat 0, ósemka −1, szesnastka −2. Synkopa to nuta na słabszej pozycji, po której na następnej
  mocniejszej pozycji jest pauza. Wartość pary = waga(pauza) − waga(nuta). Suma po oknie podzielona
  przez 2 × liczba beatów. Liczona osobno dla basu/stopy (onsety obwiedni Hilberta) i pełnego pasma.
- **B (energia basu)** i **D (zdarzenia na beat)**.
- **Odwrócone U** dla S, D i tempa: za mało = nudno, za dużo = chaos (Witek i in. 2014).
  Optima x* i szerokości σ są w `config.yaml → rule_model.groove` i wymagają kalibracji.

### Oscylator Adlera (synchronizacja)

```
dφ/dt = Δω − K·sin φ,    Δω = 2π·(f_beat − f0),    K = k_max·(waga·puls + waga·bas)
```

- φ to różnica faz między beatem a wewnętrznym oscylatorem słuchacza.
- Gdy |Δω| ≤ K, następuje **blokada fazy** (R = 1).
- Gdy |Δω| > K, faza ucieka z częstotliwością √(Δω² − K²)/2π, a R = (|Δω| − √(Δω² − K²))/K.
- Sprawdzane są proporcje 1:1, 2:1 i 1:2. f0 = 1,8 Hz (108 BPM) odpowiada szczytowi synchronizacji
  99–120 BPM z `tempo_bands`.

## Uruchomienie

```bash
pip install -r requirements.txt
python -m src.pipeline serve            # http://127.0.0.1:8000
python -m src.pipeline serve --host 0.0.0.0   # dostęp z telefonu w tej samej sieci
```

Mikrofon w przeglądarce działa tylko na `localhost` albo przez HTTPS.

### Interfejs (React + Vite, katalog `web/`)

Wymaga Node.js 20+ (testowane na 22.11).

```bash
cd web
npm install
npm run build        # -> web/dist, serwowane przez serwer Pythona pod http://127.0.0.1:8000
```

Po każdej zmianie w `web/src` trzeba ponownie uruchomić `npm run build`; restart serwera Pythona nie jest potrzebny.
Podczas pracy nad interfejsem wygodniej jest uruchomić serwer Pythona (port 8000) oraz `npm run dev` w `web/`, a potem otworzyć http://localhost:5173. Zmiany pojawiają się wtedy od razu, a zapytania `/api` trafiają do serwera Pythona przez proxy.

Bez `web/dist` serwer zamiast aplikacji pokazuje instrukcję zbudowania interfejsu.

## Dodawanie utworów

Pliki (`.wav .mp3 .flac .ogg .m4a`) do `data/raw_audio/` albo **DODAJ PLIK** w aplikacji.
Nowe pliki są wykrywane i analizowane w tle (wynik w `data/processed_features/<id>.json`).
Metadane biorą się z nazwy pliku `Wykonawca - Tytuł.wav`, z tagów (jeśli zainstalowano `mutagen`)
albo z `data/raw_audio/tracks.yaml`:

```yaml
"plik.wav": { title: "Tytuł", artist: "Wykonawca" }
```

```bash
python -m src.pipeline analyze [--force]   # analiza wszystkich utworów z wiersza poleceń
```

## Źródła dźwięku w aplikacji

| Źródło | Co się dzieje |
|---|---|
| Plik | odtwarzanie z serwera; wskaźniki z gotowej analizy utworu, bas na żywo z Web Audio |
| Mikrofon | co 1,5 s ostatnie 6 s dźwięku idzie do `/api/live/analyze` |
| Cechy utworu | średnie z analizy całego utworu, bez analizy na żywo |

Pomiary w trakcie słuchania trafiają do sesji (`data/sessions/*.jsonl`). Przerwa > 30 min zaczyna nową sesję.

## BPM i tonacja

- **BPM utworu** to stałe tempo z dopasowaną siatką beatów. Kandydaci tempa
  są dopasowywani do uderzeń, a wygrywa ten, którego siatka nie „pływa” w 30-s fragmentach
  (rytmy 3:2 potrafią dać lepsze trafienie dla złego tempa, ale siatka się rozjeżdża).
  Siatkę dostraja obwiednia basu w rozdzielczości 1 ms. Zakres BPM: `config.yaml → analysis.bpm_range`.
  Utwór o zmiennym tempie (dryf > `grid_drift_tolerance_ms`) dostaje BPM lokalne, liczone okno po oknie.
- **Na żywo** tempo liczy się z ostatnich 30 s (serwer skleja kolejne bufory jednego słuchania),
  bo z samych 6 s nie da się sprawdzić stabilności siatki.
- **Tonacja i klucz Camelot** (np. `8A` = Am, `8B` = C) pochodzą z chromy 60–5000 Hz porównanej
  z profilami Krumhansla. Pewność wynika z przewagi najlepszej tonacji nad drugą.

## Kolorowa fala

Tryb 3-pasmowy: 
**niebieski** to niskie (< 200 Hz), 
**pomarańczowy** średnie,
**biały** wysokie (> 2000 Hz). 
Granice są w `config.yaml → waveform`. Na ekranie „Teraz” są:
- przegląd całego utworu jako pasek postępu (kliknięcie przewija),
- przybliżenie ±4 s z siatką beatów w sekcji PULS,
- na mikrofonie te same pasma liczone na żywo z Web Audio.

## DJ USE

Utwory z biblioteki ułożone od najlepiej pasujących do bieżącego (`src/dj.py`, wagi w `config.yaml → dj`):
tempo (pitch do ±8%, z połową/podwojeniem), harmonia kluczy Camelot, zmiana energii zależna od kierunku
seta (płynnie / podkręć / wycisz), bas w outro → intro i klimat. Każdy wynik ma wskazówki do przejścia
(pitch, zamiana basów EQ, długość przejścia). To heurystyki z praktyki DJ-skiej, nie gwarancja.

## Groove po taktach (kafelek GROOVE na ekranie TERAZ → szczegóły)

Pogłębiona analiza groove liczona przy analizie pliku (`src/groove.py`, ustawienia w `config.yaml` → `groove_detail`):

1. **Instrumenty bez separacji ścieżek**: HPSS dzieli utwór na część perkusyjną i harmoniczną. Potem pasma: stopa 30–120 Hz, werbel 180–2500 Hz, hi-hat 6–10,5 kHz (część perkusyjna), bas 40–250 Hz (część harmoniczna). Czas uderzenia perkusji bierze się z szerokopasmowego transjentu, żeby niskie pasma nie wypadały sztucznie później.
2. **Siatka**: BPM i faza z siatki beatów. Przy niestabilnym tempie (mashup, dryf) działa pętla fazowa, która podąża za stopą i basem. „Raz” taktu jest wyznaczany heurystycznie (stopa i bas na raz, werbel na 2 i 4, granice sekcji).
3. **Macierz** takt × instrument × 16 szesnastek: siła uderzenia 0–9.
4. **Groove na takt** liczony tym samym wzorem co w oknach (`groove_score`). Synkopa LHL: bas osobno + perkusja. Do tego gęstość uderzeń, a puls i bas z okien analizy.
5. **Momenty**: zmiany średniego groove między frazami 8-taktowymi. Przyczyna pochodzi z macierzy (wejście lub zniknięcie instrumentu, nowy wzór, zmiana poziomu podziału), a gdy macierz nic nie pokazuje, ze składowej groove, która zmieniła się najbardziej.
6. **Poziom podziału** (ćwierćnuty / ósemki / szesnastki), **mikrotiming** względem siatki wyrównanej do stopy oraz **swing** (każdy instrument względem własnych uderzeń na parzystych pozycjach).

Ograniczenia: bez Demucsa instrumenty to przybliżenie z pasm (np. stopa 808 i bas się mieszają). Mikrotiming przy basie 808 i śledzonej siatce bywa przesunięty. Udział instrumentów (test wyciszania) wymaga separacji ścieżek i jest kolejnym etapem.

## Sieć neuronowa z głowicą PINN

```bash
python -m src.pipeline build-dataset          # okna mel + Hilbert -> 19 pseudo-etykiet + tempo i K Adlera
python -m src.pipeline train                  # zapisuje models/exported/adler_pinn.weights.h5 (+ .json)
python -m src.pipeline train --epochs 5 --out models/experiments/test.weights.h5   # próba bez włączania
```

Architektura (`src/brain_models.py`, klasa `AdlerPINN`):

1. **Trzon CNN-LSTM:** spektrogram melowy i obwiednia Hilberta basu → wektor cech.
2. **Głowica wskaźników:** 19 wartości 0..1 (sigmoid).
3. **Głowica PINN:** K (sprzężenie, softplus), trajektoria fazy φ(τ) w oknie 6 s (sieć φ(z, τ))
   i ω0 (częstotliwość własna, jeden parametr uczony).

Funkcja straty:

```
L = MSE(wskaźniki) + λ_ode·mean((dφ/dt − (Δω − K·sin φ))²) + λ_r·(synchronizacja − R)² + λ_k·(K − K_reguły)²
```

dφ/dt liczy automatyczne różniczkowanie w punktach kolokacji okna, a R = |średnia e^{iφ}| z trajektorii.
Wagi λ są w `config.yaml → model.pinn`. Gdy plik wag istnieje, serwer używa sieci zamiast reguł,
a na ekranie „Teraz” widać też R z głowicy PINN. Po zmianie zestawu wskaźników trzeba ponownie
zbudować zbiór i wytrenować sieć.

## Struktura

- `src/audio_dsp.py`: spektrogram melowy, obwiednia Hilberta basu
- `src/analysis.py`: cechy okien, model regułowy, opcjonalna sieć
- `src/brain_models.py`: CNN + LSTM
- `src/library.py`: biblioteka utworów, kolejka analizy, cache
- `src/sessions.py`: sesje słuchania i podsumowania
- `src/states.py`: stany (ćwiartki), pewność, cele sesji
- `src/server.py`: API (FastAPI) + serwowanie `web/dist` (React)
- `src/pipeline.py`: CLI
- `web/`: interfejs React (Vite)
  - `src/engine.js`: stan aplikacji, audio, analiza na żywo, sesja (poza Reactem; komponenty subskrybują go przez `useApp()`)
  - `src/hooks.js`: `useApp`, `useHash` (routing `#/…`), `useWidth`, `useRaf`, `useInterval`
  - `src/screens/`: Teraz, Utwór, Groove, Sesja, Źródło, DJ
  - `src/lib/`: moduły bez Reacta: api, audio, i18n, fala, sieć 3D, karty, util

Wszystkie progi, wagi, stany i cele sesji są w `config.yaml`.
Po zmianie reguł podbij `ANALYZER_VERSION` w `src/analysis.py`, żeby cache się przeliczył.
