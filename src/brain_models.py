"""
Siec neuronowa: trzon CNN-LSTM (spektrogram melowy + obwiednia Hilberta basu)
z dwiema glowicami:

1) glowica wskaznikow - 19 wskaznikow 0..1 (rdzen, kontekst, GEMS; config.yaml -> metrics),
2) glowica PINN - oscylator Adlera, ktory opisuje synchronizacje sluchacza z rytmem:

       dphi/dt = d_omega - K * sin(phi),     d_omega = 2*pi*f_beat - omega0

   phi(t)  - roznica faz: beat utworu - wewnetrzny oscylator sluchacza (siec phi(z, tau)),
   K       - sila sprzezenia, przewidywana z dzwieku (glowica K, softplus),
   omega0  - czestotliwosc wlasna sluchacza, jeden parametr uczony razem z siecia.

Funkcja straty (physics-informed):
   L = MSE(wskazniki)
     + lambda_ode * mean(residuum^2) / (d_omega^2 + K^2)   <- residuum Adlera, znormalizowane, autodiff
     + lambda_r(t) * (synchronizacja - sg(R))^2             <- R = |srednia exp(i*phi)| z trajektorii fazy
     + lambda_k   * (K - K_reguly)^2                       <- slaby priorytet z modelu regulowego

sg() = zatrzymanie gradientu: wskaznik synchronizacji uczy sie od fizyki, ale fizyka nie moze sie
"poddac" wskaznikowi (inaczej siec wybiera rozwiazanie trywialne: stala faza -> R = 1 zawsze).
lambda_r(t) = 0 przez rozgrzewke (warmup), az trajektoria fazy zacznie spelniac rownanie Adlera.
"""
import json

import numpy as np
import tensorflow as tf
import keras
from keras import layers


def build_trunk(time_steps, n_mels):
    """Wspolny trzon CNN-LSTM. Zwraca (wejscia, wektor cech 32-d)."""
    # --- WEJSCIE 1: okno spektrogramu melowego (pasma, ramki, 1 kanal) ---
    spectrogram_input = layers.Input(shape=(n_mels, time_steps, 1), name="spectrogram_input")
    # Konwolucje 2D: barwa, transjenty, wokal
    x1 = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(spectrogram_input)
    x1 = layers.MaxPooling2D((2, 1))(x1)  # mniejsza rozdzielczosc czestotliwosci, czas bez zmian
    x1 = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x1)
    x1 = layers.MaxPooling2D((2, 1))(x1)
    # Os czasu na poczatek, potem (pasma x kanaly) -> wektor na krok czasu dla LSTM
    x1 = layers.Permute((2, 1, 3))(x1)
    x1 = layers.Reshape(target_shape=(x1.shape[1], x1.shape[2] * x1.shape[3]))(x1)

    # --- WEJSCIE 2: obwiednia Hilberta basu (ramki, 1) ---
    hilbert_input = layers.Input(shape=(time_steps, 1), name="hilbert_input")
    x2 = layers.Dense(16, activation="relu")(hilbert_input)

    # --- FUZJA: barwa + fizyczna obwiednia basu, potem pamiec czasowa (LSTM) ---
    fused = layers.Concatenate(axis=-1)([x1, x2])
    rnn_out = layers.LSTM(64, return_sequences=False)(fused)
    rnn_out = layers.Dropout(0.3)(rnn_out)
    z = layers.Dense(32, activation="relu", name="embedding")(rnn_out)
    return [spectrogram_input, hilbert_input], z


class AudioToNeuralNetwork:
    """Pierwotna siec (sama glowica wskaznikow, MSE). Zostaje dla porownania z wersja PINN."""

    def __init__(self, time_steps=128, n_mels=128, n_outputs=3):
        self.time_steps = time_steps
        self.n_mels = n_mels
        self.n_outputs = n_outputs

    def build_predictive_model(self):
        inputs, z = build_trunk(self.time_steps, self.n_mels)
        out = layers.Dense(self.n_outputs, activation="linear", name="brain_biometrics")(z)
        model = keras.Model(inputs=inputs, outputs=out)
        model.compile(optimizer="adam", loss="mse", metrics=["mae"])
        return model


class AdlerPINN(keras.Model):
    """CNN-LSTM + glowica wskaznikow + glowica PINN oscylatora Adlera."""

    def __init__(self, time_steps, n_mels, outputs, window_s, entrainment_index,
                 f0_hz=1.8, n_colloc=64, lambda_ode=0.1, lambda_r=1.0, lambda_k=0.05, **kwargs):
        super().__init__(**kwargs)
        self.meta = {
            "time_steps": int(time_steps), "n_mels": int(n_mels), "outputs": list(outputs),
            "window_s": float(window_s), "entrainment_index": int(entrainment_index),
            "f0_hz": float(f0_hz), "n_colloc": int(n_colloc),
            "lambda_ode": float(lambda_ode), "lambda_r": float(lambda_r), "lambda_k": float(lambda_k),
        }
        inputs, z = build_trunk(time_steps, n_mels)
        self.trunk = keras.Model(inputs, z, name="trunk")
        self.metric_head = layers.Dense(len(outputs), activation="sigmoid", name="metrics")
        self.k_head = layers.Dense(1, activation="softplus", name="coupling_K")
        # Siec fazy phi(z, tau): gladka (tanh), zeby pochodna po czasie miala sens
        self.phi_net = keras.Sequential([
            layers.Dense(64, activation="tanh"), layers.Dense(64, activation="tanh"), layers.Dense(1),
        ], name="phase_net")
        self.log_omega0 = self.add_weight(
            name="log_omega0", shape=(), trainable=True,
            initializer=keras.initializers.Constant(float(np.log(2 * np.pi * f0_hz))))
        self.window_s = float(window_s)
        self.ent_idx = int(entrainment_index)
        self.tau = tf.constant(np.linspace(0.0, 1.0, n_colloc), dtype=tf.float32)  # czas okna / window_s
        self.lam = (float(lambda_ode), float(lambda_r), float(lambda_k))
        # Biezaca waga zgodnosci R (rozgrzewka ustawia ja z callbacku RWarmup)
        self.lambda_r_now = tf.Variable(float(lambda_r), trainable=False, dtype=tf.float32, name="lambda_r_now")
        self.trackers = {k: keras.metrics.Mean(name=k) for k in ("loss", "data", "ode", "r", "k")}

    # ------------------------------------------------------------------ czesci
    def build(self, input_shape=None):
        """Jawne budowanie glowic (trzon funkcyjny jest juz zbudowany)."""
        d = self.trunk.output.shape[-1]
        self.metric_head.build((None, d))
        self.k_head.build((None, d))
        self.phi_net.build((None, None, d + 3))
        self.built = True

    @property
    def metrics(self):
        return list(self.trackers.values())

    def omega0(self):
        return tf.exp(self.log_omega0)

    def heads(self, spec, hil, training=False):
        z = self.trunk([spec, hil], training=training)
        return z, self.metric_head(z), self.k_head(z)[:, 0]

    def call(self, inputs, training=False):
        spec, hil, _beat = inputs
        _, y, K = self.heads(spec, hil, training)
        return {"metrics": y, "K": K}

    def _phase(self, z, tau_b, d_omega, K):
        """
        phi(tau) = S * net(z, tau, d_omega, K),  S = T * (|d_omega| + K + 0.1).
        Siec dostaje parametry rownania (bez nich nie umie wytworzyc trajektorii zaleznej od tempa),
        a skala S sprawia, ze przy poslizgu fazy siec uczy sie nachylenia ~1, a nie ~25 rad.
        """
        c = tf.shape(tau_b)[1]
        zz = tf.repeat(z[:, None, :], repeats=c, axis=1)
        par = tf.stack([d_omega / 10.0, K / 3.0], axis=-1)                 # (B, 2)
        pp = tf.repeat(par[:, None, :], repeats=c, axis=1)
        raw = self.phi_net(tf.concat([zz, tau_b[..., None], pp], axis=-1))[..., 0]
        S = tf.stop_gradient(self.window_s * (tf.abs(d_omega) + K + 0.1))[:, None]
        return raw * S

    def physics(self, z, K, beat_hz, residual=True):
        """Trajektoria fazy w oknie, residuum rownania Adlera i parametr porzadku R."""
        tau_b = tf.tile(self.tau[None, :], [tf.shape(z)[0], 1])
        d_omega = 2.0 * np.pi * beat_hz - self.omega0()
        if residual:
            with tf.GradientTape() as g:
                g.watch(tau_b)
                phi = self._phase(z, tau_b, d_omega, K)
            dphi_dt = g.gradient(phi, tau_b) / self.window_s   # phi[b,c] zalezy tylko od tau[b,c]
        else:
            phi, dphi_dt = self._phase(z, tau_b, d_omega, K), None
        R = tf.sqrt(tf.reduce_mean(tf.cos(phi), axis=1) ** 2 + tf.reduce_mean(tf.sin(phi), axis=1) ** 2)
        res = None if dphi_dt is None else dphi_dt - (d_omega[:, None] - K[:, None] * tf.sin(phi))
        return phi, res, R

    def _pinn_losses(self, x, y, training):
        spec, hil, beat = x
        beat_hz = tf.reshape(tf.cast(beat, tf.float32), [-1])
        z, pred, K = self.heads(spec, hil, training)
        _, res, R = self.physics(z, K, beat_hz, residual=True)
        l_data = tf.reduce_mean(tf.square(y["metrics"] - pred))
        d_omega = 2.0 * np.pi * beat_hz - self.omega0()
        scale = tf.stop_gradient(tf.square(d_omega) + tf.square(K) + 1.0)[:, None]
        l_ode = tf.reduce_mean(tf.square(res) / scale)
        l_r = tf.reduce_mean(tf.square(pred[:, self.ent_idx] - tf.stop_gradient(R)))
        l_k = tf.reduce_mean(tf.square(K - tf.reshape(tf.cast(y["K"], tf.float32), [-1])))
        lo, _, lk = self.lam
        total = l_data + lo * l_ode + self.lambda_r_now * l_r + lk * l_k
        return total, {"data": l_data, "ode": l_ode, "r": l_r, "k": l_k}

    def _track(self, total, parts):
        self.trackers["loss"].update_state(total)
        for k, v in parts.items():
            self.trackers[k].update_state(v)
        return {k: t.result() for k, t in self.trackers.items()}

    # --------------------------------------------------------------- trening
    def train_step(self, data):
        x, y = data[0], data[1]
        with tf.GradientTape() as tape:
            total, parts = self._pinn_losses(x, y, training=True)
        grads = tape.gradient(total, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        return self._track(total, parts)

    def test_step(self, data):
        x, y = data[0], data[1]
        total, parts = self._pinn_losses(x, y, training=False)
        return self._track(total, parts)

    # ------------------------------------------------------------- inferencja
    def predict_batch(self, mel, hil, beat_hz, batch=64):
        """-> (wskazniki (N, n) 0..1, K (N,), R (N,)) bez liczenia gradientow."""
        ys, ks, rs = [], [], []
        for i in range(0, len(mel), batch):
            z, y, K = self.heads(tf.constant(mel[i:i + batch]), tf.constant(hil[i:i + batch]), False)
            _, _, R = self.physics(z, K, tf.constant(beat_hz[i:i + batch], dtype=tf.float32), residual=False)
            ys.append(y.numpy())
            ks.append(K.numpy())
            rs.append(R.numpy())
        return np.concatenate(ys), np.concatenate(ks), np.concatenate(rs)

    # ------------------------------------------------------ zapis / odczyt
    def save_pinn(self, weights_path):
        self.save_weights(str(weights_path))
        meta = dict(self.meta, omega0=float(self.omega0().numpy()))
        with open(meta_path(weights_path), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    @classmethod
    def load_pinn(cls, weights_path):
        with open(meta_path(weights_path), encoding="utf-8") as f:
            meta = json.load(f)
        keys = ("time_steps", "n_mels", "outputs", "window_s", "entrainment_index", "f0_hz",
                "n_colloc", "lambda_ode", "lambda_r", "lambda_k")
        model = cls(**{k: meta[k] for k in keys})
        model.build_by_call()
        model.load_weights(str(weights_path))
        return model, meta

    def build_by_call(self):
        m = self.meta
        self((tf.zeros((1, m["n_mels"], m["time_steps"], 1)), tf.zeros((1, m["time_steps"], 1)), tf.zeros((1, 1))))


class RWarmup(keras.callbacks.Callback):
    """Rozgrzewka: lambda_r = 0 przez pierwsze `warmup` epok, potem docelowa wartosc."""

    def __init__(self, warmup):
        super().__init__()
        self.warmup = int(warmup)

    def on_epoch_begin(self, epoch, logs=None):
        target = self.model.lam[1]
        self.model.lambda_r_now.assign(0.0 if epoch < self.warmup else target)


def meta_path(weights_path):
    """models/exported/adler_pinn.weights.h5 -> models/exported/adler_pinn.json"""
    p = str(weights_path)
    return p[: -len(".weights.h5")] + ".json" if p.endswith(".weights.h5") else p + ".json"


if __name__ == "__main__":
    m = AdlerPINN(time_steps=258, n_mels=128, outputs=[f"m{i}" for i in range(19)], window_s=6.0, entrainment_index=0)
    m.build_by_call()
    m.trunk.summary()
    print("omega0 =", float(m.omega0().numpy()), "rad/s")
