"""
Parameter space sampling strategies for training data generation.

Provides space-filling designs (Sobol, Latin Hypercube) that give
better coverage than grid sampling, especially in higher dimensions.
"""

from __future__ import annotations

import numpy as np
from scipy.stats.qmc import Sobol, LatinHypercube


def sobol_sample(
    bounds: dict[str, tuple[float, float]],
    n_samples: int,
    seed: int | None = None,
) -> dict[str, np.ndarray]:
    """Generate Sobol sequence samples in a parameter space.

    Parameters
    ----------
    bounds : dict
        Parameter names → (lower, upper) bounds.
    n_samples : int
        Number of samples. Rounded up to next power of 2 for Sobol.
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    dict
        Parameter names → arrays of sample values.
    """
    names = list(bounds.keys())
    d = len(names)
    lower = np.array([bounds[n][0] for n in names])
    upper = np.array([bounds[n][1] for n in names])

    # Sobol requires power-of-2 samples; generate at least n_samples
    sampler = Sobol(d, scramble=True, seed=seed)
    m = int(np.ceil(np.log2(max(n_samples, 2))))
    unit_samples = sampler.random_base2(m)[:n_samples]

    # Scale to parameter bounds
    samples = lower + unit_samples * (upper - lower)

    return {name: samples[:, i] for i, name in enumerate(names)}


def latin_hypercube_sample(
    bounds: dict[str, tuple[float, float]],
    n_samples: int,
    seed: int | None = None,
) -> dict[str, np.ndarray]:
    """Generate Latin Hypercube samples in a parameter space.

    Parameters
    ----------
    bounds : dict
        Parameter names → (lower, upper) bounds.
    n_samples : int
        Number of samples.
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    dict
        Parameter names → arrays of sample values.
    """
    names = list(bounds.keys())
    d = len(names)
    lower = np.array([bounds[n][0] for n in names])
    upper = np.array([bounds[n][1] for n in names])

    sampler = LatinHypercube(d, seed=seed)
    unit_samples = sampler.random(n_samples)

    samples = lower + unit_samples * (upper - lower)

    return {name: samples[:, i] for i, name in enumerate(names)}


def jittered_grid_sample(
    bounds: dict[str, tuple[float, float]],
    n_samples: int,
    seed: int | None = None,
) -> dict[str, np.ndarray]:
    """Generate a stratified ("jittered grid") sample in a parameter space.

    Each dimension independently is split into ``n_samples`` equal-width
    cells and one uniform-random point is drawn per cell. This guarantees
    no clumps and no voids (unlike pure random sampling) while remaining
    irregular (unlike a fixed grid) — the important property when the aim
    is to break a tensor-product training grid without introducing new,
    *irregular* posterior-variance spikes where the sampler happens to
    leave a gap.

    For a single dimension this is exactly one-dimensional stratified
    sampling; for several dimensions the per-dimension marginals are each
    stratified (the cells are shuffled independently per dimension, so the
    joint design is Latin-hypercube-like rather than a full tensor grid).

    Parameters
    ----------
    bounds : dict
        Parameter names → (lower, upper) bounds.
    n_samples : int
        Number of samples (= number of strata per dimension).
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    dict
        Parameter names → arrays of sample values.
    """
    names = list(bounds.keys())
    rng = np.random.default_rng(seed)

    out = {}
    for name in names:
        lower, upper = bounds[name]
        edges = np.linspace(lower, upper, n_samples + 1)
        # One uniform draw inside each [edges[i], edges[i+1]) cell.
        jitter = rng.uniform(size=n_samples)
        values = edges[:-1] + jitter * (edges[1:] - edges[:-1])
        # Independent per-dimension shuffle so that, in >1D, dimensions do
        # not stay co-sorted (which would collapse the design back onto the
        # grid diagonal).
        rng.shuffle(values)
        out[name] = values
    return out


def sample_uniform_in_warped_time(times, plus, cross, warping, n_samples: int,
                                  mass_ratio: float | None = None):
    """Resample a waveform at ``n_samples`` points uniform in warped time.

    The sample *times* are uniform in the warped coordinate; the strain at
    those times is the cubic spline of the native samples in physical time, as
    used by ``LALSimulationApproximant.time_domain(..., times=...)``.

    Do not interpolate linearly in the warped coordinate: the warp is strongly
    curved at merger, and doing so put errors of typically 0.3% (up to ~5%)
    into the training targets there, shrinking the surrogate's amplitude.

    Parameters
    ----------
    times, plus, cross : array_like
        Native, increasing time samples and the two polarisations.
    warping : TimeWarping
    n_samples : int
    mass_ratio : float or None
        Passed to mass-ratio-dependent warpings.

    Returns
    -------
    physical_times : ndarray, float32 precision, shape (n_samples,)
    plus_sampled, cross_sampled : ndarray, shape (n_samples,)
        Strain evaluated at exactly the returned times.
    """
    import torch
    from scipy.interpolate import CubicSpline

    times = np.asarray(times, dtype=np.float64)
    warped = warping.warp(
        torch.tensor(times, dtype=torch.float32), mass_ratio=mass_ratio
    ).numpy()
    uniform = np.linspace(warped[0], warped[-1], n_samples)
    physical = warping.unwarp(
        torch.tensor(uniform, dtype=torch.float32), mass_ratio=mass_ratio
    ).numpy()
    # float32 round-off can put the end points a hair outside the native span.
    at = np.clip(physical.astype(np.float64), times[0], times[-1])
    plus_sampled = CubicSpline(times, np.asarray(plus, dtype=np.float64))(at)
    cross_sampled = CubicSpline(times, np.asarray(cross, dtype=np.float64))(at)
    return physical, plus_sampled, cross_sampled

