"""Per-source time and phase alignment between waveform families."""
import numpy as np
import pytest
from astropy import units as u

from heron.inference.injection import Injection
from heron.inference.projection import project_polarisations
from heron.models.aligned import AlignedApproximant, align
from heron.types import Waveform, WaveformDict


class _Chirp:
    """Toy (2,2) chirp with a chosen time origin and reference phase."""

    def __init__(self, shift=0.0, phase=0.0):
        self.shift, self.phase = shift, phase

    def time_domain(self, parameters, times=None):
        q = float(parameters["mass_ratio"])
        native = np.arange(-3.0, 0.05, 1.0 / 4096) + self.shift
        t = native - self.shift if times is None else np.asarray(times) - self.shift
        # smooth through merger, and still oscillating (~250 Hz) in ringdown
        tau = 0.004 * np.logaddexp(0.0, -t / 0.004) + 0.004
        amp = 1e-21 * tau**-0.25 * np.exp(-((np.maximum(t, 0) / 0.01) ** 2))
        phi = (-(350.0 + 100.0 * q) * tau**0.625
               + 1500.0 * 0.004 * np.logaddexp(0.0, t / 0.004) + self.phase)
        inc = float(parameters.get("inclination", 0.0))
        hp = amp * np.cos(phi) * 0.5 * (1 + np.cos(inc) ** 2)
        hc = amp * np.sin(phi) * np.cos(inc)
        out = native if times is None else np.asarray(times)
        return WaveformDict(parameters=parameters,
                            plus=Waveform(data=hp, times=out),
                            cross=Waveform(data=hc, times=out))


def _arrays(waveform):
    return waveform["plus"].times, waveform["plus"].data, waveform["cross"].data


@pytest.mark.parametrize("shift,phase", [(0.0, 0.0), (1.37e-3, 2.2), (-4.1e-4, -3.0)])
def test_align_recovers_known_offset(shift, phase):
    params = {"mass_ratio": 0.6}
    lag, rotation, mismatch = align(
        _arrays(_Chirp().time_domain(params)),
        _arrays(_Chirp(shift, phase).time_domain(params)), 60.0, 0.6)
    assert lag == pytest.approx(shift, abs=2e-6)
    # H = h+ - i hx = A exp(-i phi), so undoing +phase rotates by +phase
    assert np.angle(np.exp(1j * (rotation - phase))) == pytest.approx(0.0, abs=0.01)
    assert mismatch < 5e-5  # window edges do not shift with the signal


def test_aligned_approximant_matches_reference():
    params = {"mass_ratio": 0.7, "total_mass": 60 * u.solMass, "inclination": 0.8}
    times = np.linspace(-0.4, 0.02, 1500)
    aligned = AlignedApproximant(_Chirp(2.3e-3, 1.1), _Chirp())
    got = aligned.time_domain(dict(params), times=times)
    want = _Chirp().time_domain(dict(params), times=times)
    for pol in ("plus", "cross"):
        np.testing.assert_allclose(got[pol].data, want[pol].data,
                                   atol=2e-2 * np.abs(want[pol].data).max())
    assert (0.7, 60.0) in aligned.alignments


def test_approximant_injection_uses_likelihood_projection():
    """Phase and inclination must combine in the same order as in recovery."""
    parameters = {"mass_ratio": 0.6, "total_mass": 60.0, "tc": 0.0,
                  "ra": 1.0, "dec": 0.3, "psi": 0.2, "inclination": 1.2,
                  "coalescence_phase": 0.9}
    times = np.linspace(-0.3, 0.02, 600)
    injection = Injection(times=times, detectors=[], parameters=parameters)
    got = injection._approximant_signal(_Chirp(), times, 0.4, -0.7,
                                        injection._extrinsic())
    want, _ = project_polarisations(
        _Chirp().time_domain({"mass_ratio": 0.6}, times=times),
        f_plus=0.4, f_cross=-0.7, inclination=1.2, coalescence_phase=0.9)
    np.testing.assert_allclose(got, want, rtol=1e-12)


def test_align_to_must_be_the_reference():
    from heron.train import _aligned_phase_correction

    assert _aligned_phase_correction({"align_to": "IMRPhenomXAS"}) == 0.0
    assert _aligned_phase_correction({}) is None
    with pytest.raises(ValueError):
        _aligned_phase_correction({"align_to": "IMRPhenomD"})
