"""Shared set-up for the sparse-surrogate uncertainty scan (H1, M = 60 Msun, q/tc/phase only)."""
import warnings

import astropy.units as u
import numpy as np
from scipy.linalg import solve_triangular

from heron.detector import antenna_patterns
from heron.evaluation.psd import aligo_design_psd
from heron.inference.projection import variance_window
from heron.models.gp.demod import DemodGPSurrogate
from heron.noise import noise_covariance
from heron.train import _get_approximant

warnings.filterwarnings("ignore")

FS, DUR, F_LOW = 1024.0, 1.0, 20.0
N = int(FS * DUR)
T = (np.arange(N) - int(0.75 * N)) / FS  # seconds relative to merger
TREF = 1187008882.43
FP, FC = antenna_patterns(3.446, -0.408, 0.0, TREF, "H1")
MASK = np.fft.rfftfreq(N, 1 / FS) >= F_LOW
FREQ = np.fft.rfftfreq(N, 1 / FS)


def hp(x):
    """High-pass along axis 0."""
    X = np.fft.rfft(x, axis=0)
    X[~MASK] = 0
    return np.fft.irfft(X, n=N, axis=0)


C = noise_covariance(TREF + T, aligo_design_psd, f_low=F_LOW, jitter_rel=1e-8)
LC = np.linalg.cholesky(C)


def white(x):
    return solve_triangular(LC, x, lower=True)


_APPROXIMANT = _get_approximant("IMRPhenomD")


def waveform(q, dist):
    """Native IMRPhenomD polarisations on the analysis times."""
    w = _APPROXIMANT.time_domain(
        {"mass_ratio": float(q), "total_mass": 60 * u.solMass,
         "luminosity_distance": dist * u.Mpc, "f_min": F_LOW * u.Hertz,
         "delta_t": (1 / 4096) * u.second},
        times=T)
    return np.asarray(w["plus"].data), np.asarray(w["cross"].data)


def rotate(phase):
    """Antenna weights after a coalescence-phase rotation (22 mode, face-on)."""
    c, s = np.cos(2 * phase), np.sin(2 * phase)
    return FP * c + FC * s, -FP * s + FC * c


def truth(q, dist, phase=0.0):
    plus, cross = waveform(q, dist)
    fp, fc = rotate(phase)
    return hp(fp * plus + fc * cross)


def distance_for(snr):
    """Distance giving optimal H1 SNR `snr` at q = 0.6."""
    return 100.0 * np.linalg.norm(white(truth(0.6, 100.0))) / snr


def surrogate_parts(sur, q, dist):
    """h+, hx, Re/Im covariances and heterodyne cos/sin (cf. DemodGPSurrogate.predict)."""
    wf = sur._gp.predict({"mass_ratio": float(q), "times": T}, covariance="full")
    times = wf["plus"].times
    qa = np.full(N, q)
    h_plus, h_cross, cos, sin = sur._reference(qa, times)
    amp = sur._amplitude(qa, times)
    r = sur.distance_factor / dist
    re, im = wf["plus"].data * amp, wf["cross"].data * amp
    bounds = sur.training_time_bounds({"mass_ratio": float(q)})
    window = variance_window(times, bounds, 0.02) if bounds is not None else np.ones(N)
    scale = np.outer(amp * window**0.5, amp * window**0.5) * r * r
    return dict(hp=(h_plus + re * cos + im * sin) * r, hc=(h_cross + re * sin - im * cos) * r,
                Sre=wf["plus"].covariance * scale, Sim=wf["cross"].covariance * scale,
                c=cos, s=sin)


def project(parts, phase=0.0):
    """Band-limited detector mean, correlated covariance, and raw covariance."""
    fp, fc = rotate(phase)
    mu = hp(fp * parts["hp"] + fc * parts["hc"])
    a = fp * parts["c"] + fc * parts["s"]
    b = fp * parts["s"] - fc * parts["c"]
    K = np.outer(a, a) * parts["Sre"] + np.outer(b, b) * parts["Sim"]
    return mu, hp(hp(K).T).T, K


def load(name, models="."):
    return DemodGPSurrogate.load(f"{models}/sparse{name}.pt")
