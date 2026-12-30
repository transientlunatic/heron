"""Non-LAL waveform families with the same ``time_domain`` interface.

Non-spinning (or equal aligned spin zero), dominant (2,2) mode only, face on
unless ``inclination`` is given. The time origin and reference phase are each
model's own: wrap these in :class:`heron.models.aligned.AlignedApproximant`
before comparing or injecting them. Each needs its own optional package
(``gwsurrogate``, ``teobresums``).
"""
from __future__ import annotations

import numpy as np
from astropy import units as u
from scipy.interpolate import CubicSpline

from ..types import Waveform, WaveformDict


class _ExternalApproximant:
    def _face_on(self, q, total_mass, distance, f_low, dt):
        """Return ``(times, h_plus, h_cross)``, peak near t = 0."""
        raise NotImplementedError

    def time_domain(self, parameters, times=None):
        def value(name, default, unit):
            x = parameters.get(name, default)
            return float(x.to_value(unit)) if isinstance(x, u.Quantity) else float(x)

        native, hp, hc = self._face_on(
            float(parameters["mass_ratio"]),
            value("total_mass", 60.0, u.solMass),
            value("luminosity_distance", 100.0, u.Mpc),
            value("f_min", 20.0, u.Hertz),
            value("delta_t", 1.0 / 4096, u.second),
        )
        cos_i = np.cos(float(parameters.get("inclination", 0.0)))
        hp = hp * 0.5 * (1.0 + cos_i**2)
        hc = hc * cos_i
        if times is not None:
            shifted = native + parameters.get("gpstime", parameters.get("epoch", 0))
            native = np.asarray(times, dtype=np.float64)
            hp, hc = (np.nan_to_num(CubicSpline(shifted, h, extrapolate=False)(native))
                      for h in (hp, hc))
        return WaveformDict(parameters=parameters,
                            plus=Waveform(data=hp, times=native),
                            cross=Waveform(data=hc, times=native))


class NRHybSur3dq8(_ExternalApproximant):
    """Hybridised numerical-relativity surrogate (mass ratios down to 1/8)."""

    _model = None

    def _face_on(self, q, total_mass, distance, f_low, dt):
        import gwsurrogate

        if NRHybSur3dq8._model is None:
            NRHybSur3dq8._model = gwsurrogate.LoadSurrogate("NRHybSur3dq8")
        times, modes, _ = NRHybSur3dq8._model(
            1.0 / q, [0, 0, 0], [0, 0, 0], M=total_mass, dist_mpc=distance,
            dt=dt, f_low=f_low, mode_list=[(2, 2)], units="mks")
        # face on, only (2,2) contributes: Y_{-2,22}(0, 0) = sqrt(5 / 4 pi)
        h = modes[(2, 2)] * np.sqrt(5.0 / (4.0 * np.pi))
        return np.asarray(times), h.real, -h.imag


class TEOBResumS(_ExternalApproximant):
    """TEOBResumS effective-one-body model."""

    def _face_on(self, q, total_mass, distance, f_low, dt):
        import EOBRun_module

        times, hp, hc = EOBRun_module.EOBRunPy({
            "M": float(total_mass), "q": float(1.0 / q), "chi1": 0.0, "chi2": 0.0,
            "LambdaAl2": 0.0, "LambdaBl2": 0.0, "distance": float(distance),
            "initial_frequency": float(f_low), "use_geometric_units": "no",
            "interp_uniform_grid": "yes", "domain": 0, "srate_interp": 1.0 / dt,
            "inclination": 0.0, "coalescence_angle": 0.0, "arg_out": "no",
            "output_hpc": "no", "use_mode_lm": [1],
        })[:3]
        times, hp, hc = (np.asarray(a, dtype=np.float64) for a in (times, hp, hc))
        return times - times[np.argmax(hp**2 + hc**2)], hp, hc
