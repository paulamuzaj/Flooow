"""
Linia polecen projektu.

  python -m src.pipeline serve [--host 0.0.0.0] [--port 8000]
      Serwer API + aplikacja NeuroListen.

  python -m src.pipeline analyze [--force]
      Analizuje wszystkie utwory z data/raw_audio (cache w data/processed_features).

  python -m src.pipeline build-dataset
      Buduje zbior treningowy: okna (mel + Hilbert) -> pseudo-etykiety z modelu regulowego.

  python -m src.pipeline train
      Trenuje siec CNN-LSTM na zbiorze z build-dataset i zapisuje model.path.
      Od tej chwili aplikacja uzywa sieci zamiast regul.
"""
import argparse
import json
import time

import numpy as np

from .config import load_config, metric_ids, project_path


def cmd_analyze(args):
    from .analysis import Analyzer
    from .library import Library

    lib = Library(Analyzer())
    lib.auto = False
    tracks = lib.scan()
    if not tracks:
        print(f"Brak utworow w {lib.audio_dir}")
        return
    for tid, t in tracks.items():
        if not args.force and lib.status(tid)["status"] == "ready":
            print(f"[ok]   {t['file']}")
            continue
        lib.request_analysis(tid, force=args.force)
    while any(lib.status(tid)["status"] in ("queued", "analyzing") for tid in tracks):
        time.sleep(1)
    for tid, t in tracks.items():
        st = lib.status(tid)
        print(f"[{st['status']}] {t['file']}" + (f" - {st.get('error')}" if st.get("error") else ""))


def _dataset_path():
    return project_path(load_config()["analysis"]["cache_dir"]) / "dataset.npz"


def cmd_build_dataset(args):
    """
    Etykiety = dokladnie ta sama sciezka co tryb na zywo (Analyzer.buffer_analysis)
    na kolejnych 6-s fragmentach utworu: bez wyprzedzenia i bez wygladzania, z glosnoscia
    wzgledna liczona tak jak w przegladarce. Wejscie sieci = ten sam fragment.
    Dzieki temu siec widzi wszystko, z czego policzono etykiete.
    """
    from .analysis import Analyzer, nn_inputs

    cfg = load_config()
    an = Analyzer()
    sr = an.proc.sr
    ctx, hop = cfg["analysis"]["context_s"], cfg["analysis"]["hop_s"]
    ref_s = cfg["rule_model"]["loudness_ref_s"]
    audio_dir = project_path(cfg["analysis"]["audio_dir"])
    exts = {e.lower() for e in cfg["analysis"]["audio_extensions"]}
    files = sorted(p for p in audio_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    mels, hils, ys, groups, beats, ks = [], [], [], [], [], []
    keys = metric_ids()
    ratio_of = {"1:1": 1.0, "2:1": 0.5, "1:2": 2.0}
    for i, path in enumerate(files):
        t0 = time.time()
        y = an.proc.load_audio(str(path))
        raws = []  # (t, raw_db) poprzednich nie-cichych fragmentow
        n = 0
        for t in np.arange(ctx, len(y) / sr + 1e-6, hop):
            seg = y[int((t - ctx) * sr):int(t * sr)]
            prev = [r for tt, r in raws if t - tt <= ref_s]
            # sid/t = historia tempa jak w przegladarce (kolejne bufory jednego sluchania)
            w, ff = an.buffer_analysis(seg, sr, ref_db=float(np.median(prev)) if prev else None, use_nn=False,
                                       sid=f"dataset-{i}", t=float(t))
            if w["silent"] or ff is None:
                continue
            raws.append((t, w["raw_db"]))
            m, h = nn_inputs(ff, ff.n_frames)
            mels.append(m)
            hils.append(h)
            ys.append([w[k] / 100.0 for k in keys])
            groups.append(i)
            # Wejscie fizyczne glowicy PINN: beat z proporcja blokady Adlera + K z modelu regulowego
            ad = w.get("adler") or {}
            beats.append(w["bpm"] / 60.0 * ratio_of.get(ad.get("ratio"), 1.0))
            ks.append(ad.get("K", 0.0))
            n += 1
        print(f"[dataset] {path.name}: {n} okien ({time.time() - t0:.0f} s)")
    if not ys:
        print("Brak danych - dodaj utwory do data/raw_audio")
        return
    out = _dataset_path()
    np.savez_compressed(out, mel=np.stack(mels), hilbert=np.stack(hils), y=np.array(ys, np.float32),
                        group=np.array(groups), outputs=np.array(keys),
                        beat_hz=np.array(beats, np.float32), k_rule=np.array(ks, np.float32))
    print(f"[dataset] {len(ys)} okien z {len(files)} utworow -> {out}")


def cmd_train(args):
    """Trening AdlerPINN: dane (MSE wskaznikow) + fizyka (residuum Adlera, zgodnosc R, priorytet K)."""
    import keras
    from .analysis import nn_window_frames
    from .brain_models import AdlerPINN, RWarmup

    cfg = load_config()
    path = _dataset_path()
    if not path.exists():
        print("Najpierw: python -m src.pipeline build-dataset")
        return
    d = np.load(path)
    if "beat_hz" not in d or list(d["outputs"]) != metric_ids():
        print("Zbior zbudowany dla starego zestawu wskaznikow - uruchom ponownie build-dataset")
        return
    X_mel, X_hil, y, group = d["mel"], d["hilbert"], d["y"], d["group"]
    beat, k_rule = d["beat_hz"][:, None], d["k_rule"]
    if X_mel.shape[2] != nn_window_frames():
        print("Zbior zbudowany dla innego okna - uruchom ponownie build-dataset")
        return

    # Walidacja po utworach (nie po oknach) - inaczej sasiednie okna przeciekaja
    uniq = np.unique(group)
    rng = np.random.default_rng(42)
    val_groups = rng.choice(uniq, size=max(1, len(uniq) // 5), replace=False) if len(uniq) > 1 else []
    val = np.isin(group, val_groups)
    if not val.any():
        val = rng.random(len(y)) < 0.2
        print("[train] UWAGA: tylko 1 utwor - walidacja na losowych oknach tego samego utworu")

    pc = cfg["model"]["pinn"]
    model = AdlerPINN(time_steps=nn_window_frames(), n_mels=cfg["dsp"]["n_mels"], outputs=metric_ids(),
                      window_s=cfg["analysis"]["context_s"], entrainment_index=metric_ids().index("entrainment"),
                      f0_hz=cfg["rule_model"]["adler"]["f0_hz"], n_colloc=pc["collocation_points"],
                      lambda_ode=pc["lambda_ode"], lambda_r=pc["lambda_r"], lambda_k=pc["lambda_k"])
    model.compile(optimizer=keras.optimizers.Adam(1e-3))
    model.build_by_call()

    def split(mask):
        return (X_mel[mask], X_hil[mask], beat[mask]), {"metrics": y[mask], "K": k_rule[mask]}

    xt, yt = split(~val)
    xv, yv = split(val)
    out = project_path(args.out or cfg["model"]["path"])   # --out: zapis obok, bez wlaczania w aplikacji
    out.parent.mkdir(parents=True, exist_ok=True)
    epochs = args.epochs or cfg["model"]["epochs"]
    warmup = int(round(epochs * pc["warmup_fraction"]))
    print(f"[train] {epochs} epok, rozgrzewka bez skladnika zgodnosci R: {warmup}")
    # EarlyStopping dopiero po rozgrzewce (wczesniej strata ma inny sklad)
    model.fit(xt, yt, validation_data=(xv, yv), epochs=epochs, batch_size=cfg["model"]["batch_size"], verbose=2,
              callbacks=[RWarmup(warmup),
                         keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True,
                                                       start_from_epoch=warmup)])
    model.meta.update({"n_windows": int(len(y)), "n_tracks": int(len(uniq))})
    model.save_pinn(out)
    print(f"[train] Zapisano {out} (+ .json). omega0 = {float(model.omega0().numpy()):.3f} rad/s "
          f"(f0 = {float(model.omega0().numpy()) / (2 * np.pi):.3f} Hz). Usun pliki, by wrocic do regul.")


def cmd_serve(args):
    import uvicorn

    uvicorn.run("src.server:app", host=args.host, port=args.port)


def main():
    p = argparse.ArgumentParser(prog="python -m src.pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=cmd_serve)
    a = sub.add_parser("analyze")
    a.add_argument("--force", action="store_true")
    a.set_defaults(fn=cmd_analyze)
    sub.add_parser("build-dataset").set_defaults(fn=cmd_build_dataset)
    tr = sub.add_parser("train")
    tr.add_argument("--epochs", type=int, default=None)
    tr.add_argument("--out", default=None, help="sciezka wag (domyslnie model.path z config.yaml)")
    tr.set_defaults(fn=cmd_train)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
