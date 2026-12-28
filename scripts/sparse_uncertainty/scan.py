"""Likelihood grid over (q, tc, phase) with no K, diagonal K and full K.

Four data realisations per injection: noise-free (seed0) and noise seeds 1-3.
K is held at phase 0 while the mean is rotated over the phase grid.

SNR 24: python scan.py 2w 0.48
SNR 72: python scan.py 2w 0.48 --snr 72 --dq 0.002 --dt 2e-5 --tc-half 3e-3
"""
import argparse

import numpy as np
from common import C, FREQ, LC, N, distance_for, hp, load, project, surrogate_parts, truth
from scipy.linalg import solve_triangular
from scipy.special import logsumexp

PHI = np.arange(128) * np.pi / 128
KEYS = ("noK", "diagK", "fullK")


def data_bank(q_inj, dist, tau, seeds=(None, 1, 2, 3)):
    """(N, nseed, ntau) data advanced by tau, equivalent to delaying the template."""
    cols = []
    signal = truth(q_inj, dist)
    for seed in seeds:
        d = signal
        if seed is not None:
            d = signal + hp(LC @ np.random.default_rng(seed).standard_normal(N))
        shifted = np.fft.rfft(d)[None, :] * np.exp(2j * np.pi * FREQ[None, :] * tau[:, None])
        cols.append(np.fft.irfft(shifted, n=N, axis=1).T)
    return np.stack(cols, axis=1)


def run(sur, q_grid, data, dist):
    ns, nt = data.shape[1:]
    flat = data.reshape(N, -1)
    out = {k: np.empty((len(q_grid), len(PHI), ns, nt)) for k in KEYS}
    cs = np.stack([np.cos(2 * PHI), np.sin(2 * PHI)], 1)
    for i, q in enumerate(q_grid):
        parts = surrogate_parts(sur, q, dist)
        mu0, K_full, K_raw = project(parts, 0.0)
        M = np.stack([mu0, project(parts, np.pi / 4)[0]], 1)
        B = hp(np.diag(np.sqrt(K_raw.diagonal().clip(0))))
        for name, K in zip(KEYS, (0, B @ B.T, K_full)):
            L = LC if name == "noK" else np.linalg.cholesky(C + K)
            zd = solve_triangular(L, flat, lower=True)
            zm = solve_triangular(L, M, lower=True)
            logdet = 0.0
            if name != "noK":
                logdet = np.log(L.diagonal()).sum() - np.log(LC.diagonal()).sum()
            dm = cs @ (zm.T @ zd)
            mm = np.einsum("pa,ab,pb->p", cs, zm.T @ zm, cs)
            logl = -0.5 * ((zd**2).sum(0)[None] - 2 * dm + mm[:, None]) - logdet
            out[name][i] = logl.reshape(len(PHI), ns, nt)
    return out


def marginal_q(logl):
    lm = logsumexp(logl, axis=(1, 3))
    p = np.exp(lm - lm.max(0))
    return p / p.sum(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model")
    ap.add_argument("q_inj", type=float)
    ap.add_argument("--snr", type=float, default=24)
    ap.add_argument("--dq", type=float, default=0.004)
    ap.add_argument("--dt", type=float, default=4e-5)
    ap.add_argument("--tc-half", type=float, default=5e-3)
    a = ap.parse_args()

    q_grid = np.arange(0.30, 1.0001, a.dq)
    tau = np.arange(-a.tc_half, a.tc_half + a.dt / 2, a.dt)
    dist = distance_for(a.snr)
    out = run(load(a.model), q_grid, data_bank(a.q_inj, dist, tau), dist)
    post = {k: marginal_q(v) for k, v in out.items()}
    np.savez(f"scan_{a.model}_{a.q_inj}_snr{int(a.snr)}.npz", q=q_grid, q_inj=a.q_inj, **post)
    for name, p in post.items():
        for s in range(p.shape[1]):
            lo, med, hi = np.interp([0.05, 0.5, 0.95], np.cumsum(p[:, s]), q_grid)
            print(f"{a.model} q_inj={a.q_inj} {name:5s} seed{s}: "
                  f"median {med:.3f} 90% [{lo:.3f},{hi:.3f}]", flush=True)


if __name__ == "__main__":
    main()
