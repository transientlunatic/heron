"""Put waveforms from different families into one time and phase convention.

Each family places its own time origin and reference phase, and the offset
between two families winds through many radians as the mass ratio changes, so
no single constant can remove it. :class:`AlignedApproximant` wraps a waveform
generator and, for every set of intrinsic parameters, shifts and rotates its
dominant (2,2) mode to the best match with a reference generator. The result
can be used anywhere an approximant is expected: as the oracle for training a
surrogate, or as the signal of an injection.

Only non-precessing, (2,2)-only waveforms are handled. Alignment is done face
on; inclination is then applied analytically.
"""
from __future__ import annotations

import numpy as np
from astropy import units as u
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

from ..evaluation.psd import aligo_design_psd
from ..types import Waveform, WaveformDict

_MTSUN_SI = 4.925490947641267e-6


def align(reference, other, total_mass, mass_ratio, f_low=20.0,
          dt=1.0 / 4096, psd_fn=aligo_design_psd):
    """Time lag and rotation that best map ``other`` onto ``reference``.

    Parameters
    ----------
    reference, other : tuple of (times, h_plus, h_cross)
        Face-on waveforms, each on its own uniformly or densely sampled times.
    total_mass, mass_ratio : float
        Source parameters, used to choose the comparison window.
    f_low : float
        Lower frequency of the match; start-up transients below
        ``1.2 * f_low`` are windowed away.

    Returns
    -------
    lag, rotation, mismatch : float
        ``(h_plus - i h_cross)(t + lag) * exp(i * rotation)`` of ``other``
        matches ``reference`` at time ``t``.
    """
    f_min = 1.2 * f_low
    q = float(mass_ratio)
    chirp_mass = total_mass * _MTSUN_SI * q**0.6 / (1.0 + q) ** 1.2
    inspiral = (5.0 / 256.0) * (np.pi * f_min) ** (-8.0 / 3.0) * chirp_mass ** (-5.0 / 3.0)

    t_start = max(-0.9 * inspiral, reference[0][0], other[0][0])
    t_end = min(reference[0][-1], other[0][-1], 0.06)
    pad = 0.1  # room for the lag search
    n = int(2 ** np.ceil(np.log2((t_end - t_start + 2 * pad) / dt)))
    grid = t_start - pad + dt * np.arange(n)

    def resample(times, values):
        out = np.zeros(n)
        inside = (grid >= times[0]) & (grid <= times[-1])
        out[inside] = CubicSpline(times, values)(grid[inside])
        return out

    taper = np.clip((grid - t_start) / 0.1, 0, 1) * np.clip((t_end - grid) / 0.01, 0, 1)
    window = np.sin(0.5 * np.pi * taper) ** 2

    freqs = np.fft.rfftfreq(n, dt)
    band = (freqs >= f_min) & (freqs < 0.45 / dt)
    weight = 1.0 / psd_fn(freqs[band])
    fb = freqs[band]

    # h_plus alone: a rotation of h_plus - i h_cross by psi multiplies its
    # positive-frequency part by exp(-i psi) for a face-on (2,2) signal.
    ref_f = np.fft.rfft(resample(reference[0], reference[1]) * window)[band]
    oth_f = np.fft.rfft(resample(other[0], other[1]) * window)[band]
    cross = np.conj(oth_f) * ref_f * weight

    spectrum = np.zeros(n, complex)
    spectrum[np.flatnonzero(band)] = cross
    # z(lag) = <other(t + lag), reference(t)>
    z = np.fft.fft(spectrum)
    lags = np.fft.fftfreq(n, 1.0 / (n * dt))
    z = np.where(np.abs(lags) <= pad, z, 0.0)
    coarse = lags[np.argmax(np.abs(z))]

    def overlap(lag):
        return np.sum(cross * np.exp(-2j * np.pi * fb * lag))

    result = minimize_scalar(lambda lag: -np.abs(overlap(lag)),
                             bounds=(coarse - dt, coarse + dt), method="bounded",
                             options={"xatol": 1e-9})
    lag = float(result.x)
    best = overlap(lag)
    norm = np.sqrt(np.sum(np.abs(ref_f) ** 2 * weight) * np.sum(np.abs(oth_f) ** 2 * weight))
    return lag, float(-np.angle(best)), float(1.0 - np.abs(best) / norm)


class AlignedApproximant:
    """``approximant``, expressed in ``reference``'s time and phase convention.

    Parameters
    ----------
    approximant, reference : objects with ``time_domain(parameters)``
    f_low : float
        Used when ``parameters`` carry no ``f_min``.

    Notes
    -----
    ``alignments`` records ``(lag, rotation, mismatch)`` for every
    ``(mass_ratio, total_mass)`` generated.
    """

    _MAX_CACHE = 256

    def __init__(self, approximant, reference, f_low=20.0):
        self.approximant = approximant
        self.reference = reference
        self.f_low = f_low
        self.alignments: dict[tuple, tuple] = {}
        self._cache: dict[tuple, tuple] = {}

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_cache"] = {}
        return state

    @staticmethod
    def _value(x, unit):
        return float(x.to_value(unit)) if isinstance(x, u.Quantity) else float(x)

    def _native(self, q, total_mass, distance, f_low, dt):
        key = (q, total_mass, distance, f_low, dt)
        if key not in self._cache:
            params = {
                "mass_ratio": q,
                "total_mass": total_mass * u.solMass,
                "luminosity_distance": distance * u.Mpc,
                "f_min": f_low * u.Hertz,
                "delta_t": dt * u.second,
                "inclination": 0.0,
            }
            waves = []
            for source in (self.reference, self.approximant):
                wf = source.time_domain(dict(params))
                waves.append(tuple(np.asarray(a, dtype=np.float64) for a in
                                   (wf["plus"].times, wf["plus"].data, wf["cross"].data)))
            reference, other = waves
            lag, rotation, mismatch = align(reference, other, total_mass, q,
                                            f_low=f_low, dt=dt)
            self.alignments[(q, total_mass)] = (lag, rotation, mismatch)
            times, hp, hc = other
            h = (hp - 1j * hc) * np.exp(1j * rotation)
            if len(self._cache) >= self._MAX_CACHE:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = (times - lag, h.real, -h.imag)
        return self._cache[key]

    def time_domain(self, parameters, times=None):
        q = float(parameters["mass_ratio"])
        total_mass = self._value(parameters.get("total_mass", 60.0), u.solMass)
        distance = self._value(parameters.get("luminosity_distance", 100.0), u.Mpc)
        f_low = self._value(parameters.get("f_min", self.f_low), u.Hertz)
        dt = self._value(parameters.get("delta_t", 1.0 / 4096), u.second)
        inclination = float(parameters.get("inclination", 0.0))

        native, hp, hc = self._native(q, total_mass, distance, f_low, dt)
        cos_i = np.cos(inclination)
        hp = hp * 0.5 * (1.0 + cos_i**2)
        hc = hc * cos_i

        if times is not None:
            epoch = parameters.get("gpstime", parameters.get("epoch", 0))
            shifted = native + epoch
            out_times = np.asarray(times, dtype=np.float64)
            hp, hc = (np.nan_to_num(CubicSpline(shifted, h, extrapolate=False)(out_times))
                      for h in (hp, hc))
        else:
            out_times = native

        return WaveformDict(
            parameters=parameters,
            plus=Waveform(data=hp, times=out_times),
            cross=Waveform(data=hc, times=out_times),
        )
