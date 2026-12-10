"""Training targets must be the oracle at the sampled times, not a warped-time chord."""
import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from heron.models.warping import get_warping
from heron.train import _sample_waveform_at_q
from heron.training.active import generate_waveform_at_params
from heron.training.sampling import sample_uniform_in_warped_time
from heron.types import Waveform, WaveformDict

FS = 4096.0


def _analytic(t):
    """A chirp reaching ~250 Hz at t = 0, with a Gaussian envelope."""
    amp = np.exp(-((t / 0.25) ** 2))
    phase = 2 * np.pi * (250.0 * t + 60.0 * t**3)
    return amp * np.cos(phase), amp * np.sin(phase)


class _Stub:
    def time_domain(self, parameters, times=None):
        t = np.arange(-int(1.5 * FS), int(0.09 * FS)) / FS
        hp, hc = _analytic(t)
        return WaveformDict(parameters={}, plus=Waveform(data=hp, times=t),
                            cross=Waveform(data=hc, times=t))


def _warping():
    return get_warping("chirp", alpha=0.625, t_ref=0.1)


def _from_train(n):
    return _sample_waveform_at_q(0.6, _Stub(), _warping(), 60.0, 100.0, n)


def _from_active(n):
    return generate_waveform_at_params(_Stub(), {"mass_ratio": 0.6}, n, _warping())


@pytest.mark.parametrize("sample", [_from_train, _from_active])
def test_targets_are_the_cubic_spline_at_the_returned_times(sample):
    t, hp, hc = sample(200)
    native = _Stub().time_domain({})
    nt = native["plus"].times
    at = np.clip(t.astype(np.float64), nt[0], nt[-1])
    np.testing.assert_allclose(hp, CubicSpline(nt, native["plus"].data)(at), atol=1e-12)
    np.testing.assert_allclose(hc, CubicSpline(nt, native["cross"].data)(at), atol=1e-12)


def test_targets_are_accurate_near_merger():
    warping = _warping()
    native = _Stub().time_domain({})
    nt, hp_n = native["plus"].times, native["plus"].data
    t, hp, hc = sample_uniform_in_warped_time(nt, hp_n, native["cross"].data, warping, 400)
    inside = (t >= nt[0]) & (t <= nt[-1])
    want_p, want_c = _analytic(t.astype(np.float64))
    assert np.max(np.abs(hp - want_p)[inside]) < 1e-3
    assert np.max(np.abs(hc - want_c)[inside]) < 1e-3

    # What was done before (linear in the warped coordinate) fails that by far.
    import torch
    wn = warping.warp(torch.tensor(nt, dtype=torch.float32)).numpy()
    wt = warping.warp(torch.tensor(t)).numpy()
    old = np.interp(wt, wn, hp_n)
    assert np.max(np.abs(old - want_p)[inside]) > 1e-2
