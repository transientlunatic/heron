"""How loud must a (2,2) cross-family injection be before q is biased?

Settings of the planned runs: non-spinning, total mass fixed at 60 Msun, only
mass ratio free (time, phase and amplitude maximised over), injections at
mass ratios midway between the dense30 training nodes. For each injected
family and template family, reports the noise-free best-fit mass-ratio bias
and the SNR at which it equals the Fisher width. IMRPhenomD and IMRPhenomXAS
templates stand in for surrogates trained on them. The noise curve is the one
the likelihood uses, over 22-512 Hz.

    OMP_NUM_THREADS=1 python scripts/design_cross_family_injections.py
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

import map_cross_family_bias as bias_map

# Stop at the Nyquist frequency of 1024 Hz data.
bias_map.band = (bias_map.f >= bias_map.FLOW) & (bias_map.f < 512.0)
bias_map.fb = bias_map.f[bias_map.band]
bias_map.sqW = (np.sqrt(4 * bias_map.DT / bias_map.N)
                / np.sqrt(bias_map.aligo_design_psd(bias_map.fb)))

Template, chirp_time, harmonics, white, window, fb = (
    bias_map.Template, bias_map.chirp_time, bias_map.harmonics,
    bias_map.white, bias_map.window, bias_map.fb)

M = 60.0
Q_TRUE = [0.505, 0.625, 0.745, 0.865, 0.955]
Q_LO, Q_HI = 0.45, 1.0
PAIRS = [(data, tem) for data in ["NR", "v4", "TEOB"] for tem in ["XAS", "D", "v4"]
         if data != tem]


def templ(name, q, w):
    return Template(*harmonics(name, float(q), M, 0.0, 0.0, False), w)


def signal_data(name, q, w, phi0):
    """Unit-norm whitened h+ of family `name` at reference phase phi0."""
    ms, c = harmonics(name, q, M, 0.0, 0.0, False)
    d = white((c * np.exp(1j * ms * phi0)[:, None]).sum(0).real * w)
    return d / np.linalg.norm(d)


def fit_q(name, d, w):
    def cost(q):
        return float(np.sum(np.abs(d - templ(name, q, w).best(d)[0]) ** 2))

    grid = np.linspace(Q_LO, Q_HI, 23)
    i = int(np.argmin([cost(q) for q in grid]))
    bounds = (grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)])
    result = minimize_scalar(cost, bounds=bounds, method="bounded",
                             options={"xatol": 1e-6})
    return float(result.x), float(result.fun)


def sigma_unit(name, q, w, step=1e-3):
    """Fisher width of q at SNR 1; lag, phase and amplitude free."""
    t = templ(name, q, w)
    _, lag, phi, amp = t.best(signal_data(name, q, w, 0.0))

    def signal(q_, lag_, a0, a1):
        tt = templ(name, q_, w)
        h = (np.array([a0, a1]) @ tt.coeff(phi) @ tt.B) * np.exp(-2j * np.pi * fb * lag_ * 1e-3)
        return np.r_[h.real, h.imag]

    v0 = np.array([q, lag * 1e3, *amp])
    steps = [step, 0.02, 1e-3 * np.linalg.norm(amp), 1e-3 * np.linalg.norm(amp)]
    J = []
    for i, s in enumerate(steps):
        a, b = v0.copy(), v0.copy()
        a[i] += s
        b[i] -= s
        J.append((signal(*a) - signal(*b)) / (2 * s))
    J = np.array(J).T / np.linalg.norm(signal(*v0))
    scale = np.linalg.norm(J, axis=0)
    cov = np.linalg.inv((J / scale).T @ (J / scale)) / np.outer(scale, scale)
    return float(np.sqrt(cov[0, 0]))


def run(case):
    data_name, tem, q = case
    w = window(-0.9 * chirp_time(q, M, 24.0))
    d = signal_data(data_name, q, w, 0.2)
    q_fit, residual = fit_q(tem, d, w)
    sigma = sigma_unit(tem, q, w)
    bias = q_fit - q
    return dict(data=data_name, template=tem, q=q, mm=float(1 - np.sqrt(max(0, 1 - residual))),
                bias=bias, sigma_unit=sigma, snr_1sigma=sigma / max(abs(bias), 1e-12),
                at_bound=bool(min(q_fit - Q_LO, Q_HI - q_fit) < 1e-3))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--processes", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    cases = [(d, t, q) for d, t in PAIRS for q in Q_TRUE]
    cases += [(n, n, q) for n in ["XAS", "NR"] for q in Q_TRUE]   # self-recovery check
    with mp.get_context("spawn").Pool(args.processes) as pool:
        results = pool.map(run, cases, chunksize=1)
    with open(args.out / "cross_family_injection_design.json", "w") as handle:
        json.dump(results, handle, indent=1)
    print("data <- template   q      mismatch   bias(q)    sigma@100  SNR at 1 sigma")
    for r in results:
        flag = "  at bound" if r["at_bound"] else ""
        print(f"{r['data']:>4} <- {r['template']:<4} {r['q']:.3f}  {r['mm']:.1e}  "
              f"{r['bias']:+.4f}  {r['sigma_unit'] / 100:.4f}  {r['snr_1sigma']:8.0f}{flag}")


if __name__ == "__main__":
    main()
