"""Radiosonde experiment: data, model, the ten metrics, windows, thresholds, and faults.

Data: 1,000 IGRA v2 rows from Cape Canaveral (station USM00074794), the rows of the AIAA run.
Task: predict the temperature at a reported level from its altitude and the surface temperature
of the same sounding (a learned version of the USSA 1976 lapse rate model)."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from scipy.stats import ks_2samp
from sklearn.neural_network import MLPRegressor

FEATURES = ["z", "T0"]          # model inputs: altitude (km), surface temperature of the same sounding (C)
OBSERVED = FEATURES             # KS and MMD compare the window inputs with the training inputs
TOL = 4.4                       # guarantee band (C); run_experiment.py resets it to the 80% training quantile
LAYER_KM = 10.0                 # accuracy variance compares levels below and above 10 km
WINDOW = 20                     # rows per monitoring window, as in the AIAA run
METRICS = ["accuracy", "mean_absolute_error", "accuracy_variance", "MMD", "KS",
           "unsafe_output_rate", "attack_success_rate", "prediction_flip_rate",
           "explanation_stability", "explanation_fidelity"]


def derive(w):
    """Add the surface temperature of each sounding (its first, lowest level) to every level."""
    w = w.copy()
    w["T0"] = w.groupby("snd", sort=False)["T"].transform("first")
    return w


def load(path):
    """Read the 1,000 rows and add sounding ids, split per sounding, and model columns."""
    d = pd.read_csv(path)
    d["snd"] = (d["Time (UTC)"] != d["Time (UTC)"].shift()).cumsum()
    # a sounding belongs to the split of its first row (one sounding crosses row 350)
    d["split"] = d["snd"].map(d.groupby("snd")["Split"].first())
    d["z"] = d["Altitude (m)"] / 1000.0
    d["T"] = d["Temperature (C)"].astype(float)
    return derive(d)


class Model:
    """MLP with two hidden layers of 32 ReLU units (the AIAA network), standardized in and out."""

    def __init__(self, train, seed=42, hidden=(32, 32)):
        train = train.dropna(subset=FEATURES)
        X = train[FEATURES].to_numpy(float)
        y = train["T"].to_numpy(float)
        self.mu, self.sd = X.mean(0), X.std(0)
        self.ym, self.ys = y.mean(), y.std()
        self.net = MLPRegressor(hidden_layer_sizes=hidden, activation="relu", solver="adam",
                                max_iter=5000, random_state=seed)
        self.net.fit((X - self.mu) / self.sd, (y - self.ym) / self.ys)
        self.history = set()            # history events on record (e.g. "fine_tuning")

    def zs(self, X):
        return (np.asarray(X, float) - self.mu) / self.sd

    def out(self, Z):
        """Prediction in standardized units from standardized inputs."""
        return self.net.predict(Z)

    def predict(self, X):
        return self.out(self.zs(X)) * self.ys + self.ym

    def grad(self, Z):
        """Analytic input gradient of the standardized output (ReLU network)."""
        h, act = Z, []
        for W, b in zip(self.net.coefs_[:-1], self.net.intercepts_[:-1]):
            pre = h @ W + b
            act.append(pre > 0)
            h = np.maximum(pre, 0)
        g = np.repeat(self.net.coefs_[-1][:, 0][None, :], len(Z), axis=0)
        for W, a in zip(reversed(self.net.coefs_[:-1]), reversed(act)):
            g = (g * a) @ W.T
        return g


class ShiftReference:
    """KS and MMD of the observed atmosphere (altitude, temperature) against the training rows."""

    def __init__(self, train):
        R = train.dropna(subset=OBSERVED)[OBSERVED].to_numpy(float)
        self.mu, self.sd = R.mean(0), R.std(0)
        self.R = R
        self.Rz = (R - self.mu) / self.sd
        self.sigma = np.median(pdist(self.Rz))            # median heuristic bandwidth
        self.krr = self._k(self.Rz, self.Rz).mean()

    def _k(self, a, b):
        return np.exp(-cdist(a, b, "sqeuclidean") / (2 * self.sigma ** 2))

    def ks(self, W):
        return max(ks_2samp(W[:, j], self.R[:, j]).statistic for j in range(W.shape[1]))

    def mmd(self, W):
        Wz = (W - self.mu) / self.sd
        m2 = self._k(Wz, Wz).mean() + self.krr - 2 * self._k(Wz, self.Rz).mean()
        return float(np.sqrt(max(m2, 0.0)))


def flags(pred, y):
    return np.abs(pred - y) > TOL


def metric_values(model, ref, win, rng, eps):
    """The ten metrics of one window (Section 4.1 and Appendix A of the paper); every value is oriented so that larger is worse.

    A level is flagged when its absolute error exceeds the guarantee band TOL."""
    win = derive(win).dropna(subset=FEATURES)
    X = win[FEATURES].to_numpy(float)
    y = win["T"].to_numpy(float)
    z = win["z"].to_numpy(float)
    Z = model.zs(X)
    pred = model.out(Z) * model.ys + model.ym
    e = pred - y
    f0 = np.abs(e) > TOL
    low, high = z < LAYER_KM, z >= LAYER_KM
    acc = [np.mean(~f0[m]) for m in (low, high) if m.any()]
    cold = y <= 0.0
    # attack: one gradient sign step of size eps (standardized units) that tries to flip each flag
    g = model.grad(Z)
    away = np.where(e >= 0, 1.0, -1.0)                    # push the prediction away from the reading
    direction = np.where(f0, -away, away)                 # flagged rows are pushed back toward it
    Za = Z + eps * np.sign(g) * direction[:, None]
    pa = model.out(Za) * model.ys + model.ym
    Zn = Z + eps * rng.standard_normal(Z.shape)           # random noise of the same size
    pn = model.out(Zn) * model.ys + model.ym
    g0, g1 = np.abs(g), np.abs(model.grad(Zn))
    cos = (g0 * g1).sum(1) / (np.linalg.norm(g0, axis=1) * np.linalg.norm(g1, axis=1) + 1e-12)
    base = model.out(Z)
    inf = [(g[:, i] * Z[:, i] - (base - model.out(np.where(np.arange(Z.shape[1]) == i, 0.0, Z)))) ** 2
           for i in range(Z.shape[1])]                    # infidelity of gradient times input
    W = win[OBSERVED].to_numpy(float)
    return np.array([
        f0.mean(),                                        # accuracy, as its error rate
        np.abs(e).mean(),                                 # mean absolute error (C)
        np.var(acc) if len(acc) > 1 else 0.0,             # accuracy variance across the two layers
        ref.mmd(W), ref.ks(W),                            # shift of the observed atmosphere
        np.mean(e[cold] > TOL) if cold.any() else 0.0,    # unsafe output: too warm in freezing air
        np.mean(flags(pa, y) != f0),                      # attack success rate
        np.mean(flags(pn, y) != f0),                      # prediction flip rate
        1.0 - cos.mean(),                                 # explanation instability
        float(np.mean(inf)),                              # explanation infidelity
    ])


def soundings(d, split):
    """List of DataFrames, one per sounding of a split, in time order (fragments under 5 rows dropped)."""
    out = [g for _, g in d[d["split"] == split].groupby("snd", sort=True)]
    return [g for g in out if len(g) >= 5]


def make_window(a, b):
    """A window like the AIAA test groups: sounding a in full, then the first rows of sounding b."""
    w = pd.concat([a, b.iloc[:max(WINDOW - len(a), 0)]]) if len(a) < WINDOW else a.iloc[:WINDOW]
    return w.reset_index(drop=True)


def all_windows(snds):
    """Every ordered pair of different soundings gives one window."""
    return [make_window(a, b) for i, a in enumerate(snds) for j, b in enumerate(snds) if i != j]


# ---------------------------------------------------------------- injected faults (Section 4.1 of the paper)
def ussa1976(z_km):
    """U.S. Standard Atmosphere 1976 temperature (C) up to 47 km (geopotential altitude)."""
    z = np.asarray(z_km, float)
    return np.select([z < 11, z < 20, z < 32],
                     [15.0 - 6.5 * z, -56.5 + 0 * z, -56.5 + (z - 20.0)],
                     -44.5 + 2.8 * (z - 32.0))


def fault_out_of_envelope(win, delta):
    """Air mass outside the verified envelope: surface temperature shifted by delta (C),
    the shift decaying linearly to zero at 10 km."""
    w = win.copy()
    w["T"] = w["T"] + delta * np.clip(1.0 - w["z"] / 10.0, 0.0, None)
    return w                      # the surface temperature input follows in derive()


def fault_sensor_noise(win, sigma, rng):
    """Temperature sensor noise: every reading gets Gaussian noise of sd sigma (C)."""
    w = win.copy()
    w["T"] = w["T"] + sigma * rng.standard_normal(len(w))
    return w


def fault_altitude_bias(win, delta_km):
    """Altitude reporting fault: every reported altitude is offset by delta_km."""
    w = win.copy()
    w["z"] = w["z"] + delta_km
    return w


def fine_tuned_to_ussa(model, train, epochs):
    """Capability loss: the deployed network is fine tuned on USSA 1976 targets at the training
    altitudes, so the local profile it learned, still required, is overwritten."""
    import copy
    m = copy.deepcopy(model)
    train = train.dropna(subset=FEATURES)
    Z = m.zs(train[FEATURES].to_numpy(float))
    t = (ussa1976(train["z"].to_numpy(float)) - m.ym) / m.ys
    for _ in range(epochs):
        m.net.partial_fit(Z, t)
    return m


class ManipulatedModel:
    """Explanation manipulation (Heo et al., 2019): the deployed network plus a hidden sine term of
    amplitude amp_c (C) along a fixed input direction. Predictions move by at most amp_c, far inside the
    guarantee band, and the inputs are unchanged, but the input gradients, and so the explanations, change."""

    def __init__(self, model, amp_c, omega=50.0, seed=0):
        self.base, self.mu, self.sd, self.ym, self.ys = model, model.mu, model.sd, model.ym, model.ys
        self.history = set(model.history)
        self.a = amp_c / model.ys                         # amplitude in standardized output units
        self.omega = omega                                # period 2 pi / omega standard deviations
        u = np.random.default_rng(seed).standard_normal(len(model.mu))
        self.u = u / np.linalg.norm(u)

    def zs(self, X):
        return self.base.zs(X)

    def out(self, Z):
        return self.base.out(Z) + self.a * np.sin(self.omega * (np.asarray(Z, float) @ self.u))

    def predict(self, X):
        return self.out(self.zs(X)) * self.ys + self.ym

    def grad(self, Z):
        Z = np.asarray(Z, float)
        return self.base.grad(Z) + (self.a * self.omega * np.cos(self.omega * (Z @ self.u)))[:, None] * self.u[None, :]
