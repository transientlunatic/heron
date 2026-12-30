"""Cross-family (q, tc) grid posteriors with the family difference in K.

The waveform error is modelled as ``h_true = h_centre + a * delta`` with
``a ~ N(0, 1)``, where ``delta`` comes from the difference of the Phenom and
SEOB surrogates at the same parameters. One amplitude is shared by the
detectors, so this is a fully correlated (rank-one) term in K, marginalised
analytically. Coalescence phase is integrated on a fine grid.

Models: ``phenom``/``seob`` (no K), ``phenom+K``/``seob+K`` (centred on that
surrogate, delta = other - centre) and ``mixed`` (centred on the mean of the
two, delta = half their difference).

    CROSS_FAMILY_DIR=... PYTHONPATH=.:scripts python scripts/run_family_difference_k.py [Q_TRUE ...]
"""
import json
import os
import sys
import time
import warnings

import numpy as np
from scipy.special import logsumexp

from heron.inference.projection import project_polarisations
from heron.noise import noise_covariance
from run_cross_family_grid import (Cached, F_LOW, HERE, Q_BOUNDS, Q_TRUE, TC,
                                   TC_HALF, load, setup)

warnings.filterwarnings("ignore")

MODELS = ["phenom", "seob", "phenom+K", "seob+K", "mixed"]
PHI = np.linspace(0, 2 * np.pi, 4096, endpoint=False)
# (c, s) products of the template and error at each coalescence phase
C, S = np.cos(PHI), np.sin(PHI)


class Problem:
    def __init__(self, data_name, snr, surrogates, q_true=Q_TRUE):
        self.sur = surrogates
        _, like, self.truth, self.snr = setup(
            data_name, surrogates["phenom"].s, snr, False, q_true)
        model = like(surrogates["phenom"])
        self.times = np.asarray(model.times, float)
        self.net = [ch.detector for ch in model._channels]
        strain = {ch.detector.prefix: ch.data for ch in model._channels}
        n = len(self.times)
        self.freqs = np.fft.rfftfreq(n, self.times[1] - self.times[0])
        self.data, self.weight, self.geometry = {}, {}, {}
        for det in self.net:
            cov = noise_covariance(self.times, det.psd_fn, f_low=F_LOW,
                                   jitter_rel=1e-8)
            lam = np.fft.rfft(cov[0]).real
            count = np.full(len(lam), 2.0)
            count[0] = count[-1] = 1.0
            keep = self.freqs >= F_LOW
            self.weight[det.prefix] = np.sqrt(
                np.where(keep, count / (n * np.where(keep, lam, 1.0)), 0.0))
            self.data[det.prefix] = self.white(strain[det.prefix],
                                               det.prefix)
            delay = det.time_delay_from_geocentre(
                self.truth["ra"], self.truth["dec"], TC)
            pattern = det.antenna_patterns(
                self.truth["ra"], self.truth["dec"], self.truth["psi"], TC)
            self.geometry[det.prefix] = (delay, pattern)

    def white(self, x, prefix):
        """Real vector whose dot products are noise-weighted inner products."""
        f = np.fft.rfft(x) * self.weight[prefix]
        return np.concatenate([f.real, f.imag])

    def templates(self, q, dt):
        """Whitened signal at coalescence phase 0 and 45 degrees.

        The (2,2) signal is h(0) cos(2 phi) + h(45) sin(2 phi), so PHI below
        stands for twice the coalescence phase.
        """
        out = {name: ([], []) for name in self.sur}
        for det in self.net:
            delay, (fp, fc) = self.geometry[det.prefix]
            t_rel = self.times - (TC + dt + delay)
            for name, sur in self.sur.items():
                wf = sur.predict(
                    {"mass_ratio": float(q),
                     "total_mass": self.truth["total_mass"], "times": t_rel},
                    covariance="none")
                for k, phase in enumerate((0.0, 0.25 * np.pi)):
                    mu, _ = project_polarisations(
                        wf, f_plus=fp, f_cross=fc,
                        distance=self.truth["luminosity_distance"],
                        distance_ref=getattr(sur.s, "distance_factor", None),
                        inclination=self.truth["inclination"],
                        coalescence_phase=phase)
                    out[name][k].append(self.white(mu, det.prefix))
        return {name: np.array([np.concatenate(v[0]), np.concatenate(v[1])])
                for name, v in out.items()}

    def logl(self, q, dt):
        """Phase-marginalised log likelihood (up to -<d|d>/2) per model."""
        h = self.templates(q, dt)
        d = np.concatenate([self.data[det.prefix] for det in self.net])
        p, s = h["phenom"], h["seob"]
        pairs = {"phenom": (p, None), "seob": (s, None),
                 "phenom+K": (p, s - p), "seob+K": (s, p - s),
                 "mixed": (0.5 * (p + s), 0.5 * (s - p))}
        cs = np.array([C, S])
        out, info = {}, {}
        for name, (m, delta) in pairs.items():
            logl = (m @ d) @ cs - 0.5 * np.sum(cs * ((m @ m.T) @ cs), axis=0)
            if delta is not None:
                rd = (delta @ d) @ cs - np.sum(cs * ((delta @ m.T) @ cs), axis=0)
                dd = np.sum(cs * ((delta @ delta.T) @ cs), axis=0)
                logl += 0.5 * rd**2 / (1 + dd) - 0.5 * np.log1p(dd)
                k = np.argmax(logl)
                info[name] = (rd[k] / (1 + dd[k]), np.sqrt(dd[k]))
            out[name] = logsumexp(logl) - np.log(len(PHI))
        return out, info


def marginals(q, dt, logl):
    norm = logsumexp(logl)
    return (np.exp(logsumexp(logl, axis=1) - norm),
            np.exp(logsumexp(logl, axis=0) - norm))


def spread(x, p):
    return np.sqrt(max(np.sum(p * x**2) - np.sum(p * x)**2, 0.0))


def run(data_name, snr, surrogates, q_true=Q_TRUE):
    problem = Problem(data_name, snr, surrogates, q_true)
    lattice = 0.00125 if snr > 50 else 0.005
    q = np.round(np.arange(Q_BOUNDS[0], Q_BOUNDS[1] + 1e-9, 0.01), 5)
    dt = np.linspace(-TC_HALF, TC_HALF, 49)
    for stage in range(3):
        grids = {m: np.zeros((len(q), len(dt))) for m in MODELS}
        for i, qi in enumerate(q):
            for j, tj in enumerate(dt):
                values, _ = problem.logl(qi, tj)
                for m in MODELS:
                    grids[m][i, j] = values[m]
        sq, st = np.diff(q).max(), dt[1] - dt[0]
        keep_q = np.concatenate(
            [q[g.max(1) > g.max() - 18] for g in grids.values()])
        keep_t = np.concatenate(
            [dt[g.max(0) > g.max() - 18] for g in grids.values()])
        stds = [(spread(q, pq), spread(dt, pt)) for pq, pt in
                (marginals(q, dt, g) for g in grids.values())]
        min_q, min_t = (min(v) for v in zip(*stds))
        print(f"  stage {stage}: min std_q {min_q:.2e} step {sq:.2e}; "
              f"min std_t {min_t:.2e} step {st:.2e}", flush=True)
        if stage and min_q > 3 * sq and min_t > 2 * st:
            break
        lo = np.floor(max(keep_q.min() - sq, Q_BOUNDS[0]) / lattice)
        hi = np.ceil(min(keep_q.max() + sq, Q_BOUNDS[1]) / lattice)
        q = np.round(np.arange(lo, hi + 1) * lattice, 5)
        q = q[(q >= Q_BOUNDS[0]) & (q <= Q_BOUNDS[1])]
        dt = np.linspace(keep_t.min() - st, keep_t.max() + st, 61)

    results = {}
    for m, g in grids.items():
        pq, pt = marginals(q, dt, g)
        cdf = np.cumsum(pq) - 0.5 * pq
        med, lo, hi = np.interp([0.5, 0.05, 0.95], cdf, q)
        mean = float(np.sum(q * pq))
        std = float(spread(q, pq))
        i, j = np.unravel_index(np.argmax(g), g.shape)
        _, info = problem.logl(q[i], dt[j])
        results[m] = dict(
            median=med, lo90=lo, hi90=hi, mean=mean, std=std,
            offset_sigma=(mean - q_true) / std,
            cdf_at_truth=float(np.interp(q_true, q, cdf)),
            max_logl=float(g.max()),
            at_bound=bool(max(pq[0] if q[0] == Q_BOUNDS[0] else 0,
                              pq[-1] if q[-1] == Q_BOUNDS[1] else 0)
                          > 0.01 * pq.max()),
            a_hat=float(info[m][0]) if m in info else None,
            delta_norm=float(info[m][1]) if m in info else None,
            q=q.tolist(), p=(pq / np.gradient(q)).tolist())
        print(f"  {m:9s} median {med:.3f} [{lo:.3f}, {hi:.3f}] "
              f"offset {results[m]['offset_sigma']:+.2f} "
              f"a_hat {results[m]['a_hat']} "
              f"|delta| {results[m]['delta_norm']}", flush=True)
    return results


def main():
    surrogates = {t: Cached(load(t)) for t in ("phenom", "seob")}
    os.makedirs(f"{HERE}/family_k", exist_ok=True)
    for q_true in [float(x) for x in sys.argv[1:]] or [Q_TRUE]:
        suffix = "" if q_true == Q_TRUE else f"_q{q_true:.3f}"
        for snr in (20, 100):
            for data_name in ("SEOBNRv4", "NRHybSur3dq8"):
                start = time.time()
                print(data_name, q_true, snr, flush=True)
                results = run(data_name, snr, surrogates, q_true)
                stem = f"{HERE}/family_k/{data_name}_snr{snr}{suffix}"
                with open(stem + ".json", "w") as f:
                    json.dump(results, f)
                print(f"  took {(time.time() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
