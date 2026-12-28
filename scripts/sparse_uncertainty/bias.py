"""No-K bias in q across many noise-free injections, for templates of increasing quality.

Compares bare IMRPhenomXAS (no GP correction), sparse surrogates, and exact
IMRPhenomD templates (the control).

    python bias.py --models 2w 3w 2
    python bias.py --models 2w --snr 72 --dq 0.001 --dt 2e-5 --q-inj 0.38 0.48 0.54
"""
import argparse

import numpy as np
from common import N, T, distance_for, hp, load, rotate, truth, white
from scan import PHI, data_bank
from scipy.special import logsumexp


def posterior(templates, q_grid, data, n_inj):
    flat = data.reshape(N, -1)
    zd = white(flat)
    dd = (zd**2).sum(0)
    cs = np.stack([np.cos(2 * PHI), np.sin(2 * PHI)], 1)
    logl = np.empty((len(q_grid), n_inj))
    for i, pair in enumerate(templates):
        zm = white(np.stack(pair, 1))
        dm = cs @ (zm.T @ zd)
        mm = np.einsum("pa,ab,pb->p", cs, zm.T @ zm, cs)
        ll = -0.5 * (dd[None] - 2 * dm + mm[:, None])
        logl[i] = logsumexp(ll.reshape(len(PHI), n_inj, -1), axis=(0, 2))
    p = np.exp(logl - logl.max(0))
    return p / p.sum(0)


def mixed(plus, cross):
    """Detector templates at phases 0 and pi/4 from the two polarisations."""
    out = []
    for phase in (0.0, np.pi / 4):
        fp, fc = rotate(phase)
        out.append(hp(fp * plus + fc * cross))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="*", default=["2w", "3w", "2"])
    ap.add_argument("--q-inj", type=float, nargs="+",
                    default=[0.33, 0.38, 0.43, 0.48, 0.54, 0.62, 0.7, 0.8, 0.9])
    ap.add_argument("--snr", type=float, default=24)
    ap.add_argument("--dq", type=float, default=0.004)
    ap.add_argument("--dt", type=float, default=4e-5)
    ap.add_argument("--tc-half", type=float, default=3e-3)
    a = ap.parse_args()

    q_grid = np.arange(0.30, 1.0001, a.dq)
    tau = np.arange(-a.tc_half, a.tc_half + a.dt / 2, a.dt)
    dist = distance_for(a.snr)
    data = np.stack([data_bank(q, dist, tau, seeds=(None,))[:, 0] for q in a.q_inj], 1)
    reference = load(a.models[0])

    def xas():
        for q in q_grid:
            plus, cross, _, _ = reference._reference(np.full(N, q), T)
            yield mixed(plus * 100 / dist, cross * 100 / dist)

    def exact():
        for q in q_grid:
            yield [truth(q, dist, phase) for phase in (0.0, np.pi / 4)]

    def surrogate(name):
        sur = load(name)
        for q in q_grid:
            wf = sur.predict({"mass_ratio": float(q), "times": T,
                              "luminosity_distance": dist}, covariance="none")
            yield mixed(wf["plus"].data, wf["cross"].data)

    cases = {"XAS only": xas(), "IMRPhenomD templates": exact()}
    cases.update({f"sparse {m}": surrogate(m) for m in a.models})
    for name, templates in cases.items():
        post = posterior(templates, q_grid, data, len(a.q_inj))
        print(name)
        for k, q in enumerate(a.q_inj):
            lo, med, hi = np.interp([0.16, 0.5, 0.84], np.cumsum(post[:, k]), q_grid)
            half = (hi - lo) / 2
            print(f"   q_inj={q:.2f} median {med:.3f} sigma {half:.3f} "
                  f"bias {(med - q) / half:+.2f}", flush=True)


if __name__ == "__main__":
    main()
