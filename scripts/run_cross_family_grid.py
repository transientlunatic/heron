"""Zero-noise (q, tc) posteriors for the first cross-family batch, on a grid.

Uniform priors in q [0.40, 0.97] and tc (+-6 ms), coalescence phase marginalised
analytically, everything else fixed at truth.  The surrogate is evaluated once
per q on a fine time grid and interpolated for each tc.

    PYTHONPATH=<heron repo>:<heron repo>/scripts python scripts/run_cross_family_grid.py TEMPLATE SNR [SNR ...]
"""
import json, os, sys, time, warnings
import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.special import logsumexp

from network_injection_ns import load_surrogate
from heron.inference import Detector, NetworkLikelihood, Injection
from heron.models.aligned import AlignedApproximant
from heron.train import _get_approximant
from heron.types import Waveform, WaveformDict

warnings.filterwarnings("ignore")
HERE = os.environ.get("CROSS_FAMILY_DIR", "checkpoints")
TC, Q_TRUE, F_LOW = 1187008882.43, 0.625, 25.0
Q_BOUNDS, TC_HALF = (0.40, 0.97), 6e-3


def window(t):
    """Taper applied alike to data and templates (t relative to merger).

    Before the oracle's 20 Hz start (about -0.89 s) the surrogate extrapolates,
    so both sides start here; 25 Hz is reached after about -0.6 s.
    """
    x = np.clip((t + 0.70) / 0.10, 0.0, 1.0)
    return np.sin(0.5 * np.pi * x)**2


class Cached:
    """Surrogate proxy: one predict() per q, interpolated to the requested times."""

    def __init__(self, surrogate):
        self.s, self.cache = surrogate, {}
        self.fine = np.arange(-1.52, 0.52, 1 / 4096)
        self.coarse = self.fine[::4]

    def __getattr__(self, name):
        return getattr(self.__dict__["s"], name)

    def predict(self, parameters, covariance="diagonal"):
        times = np.asarray(parameters["times"], float)
        base = {k: v for k, v in parameters.items() if k not in ("times", "time")}
        # Cache at 1000 Mpc so runs at different distances share it.
        scale = 1000.0 / base.pop("luminosity_distance", 1000.0)
        key = tuple(sorted(base.items()))
        entry = self.cache.get(key)
        if entry is None or (covariance != "none" and entry["plus"][1] is None):
            # In pieces: one predict() on the whole fine grid needs several GB.
            def pieces(t, cov, attr):
                with torch.no_grad():
                    w = [self.s.predict({**base, "times": c}, covariance=cov)
                         for c in np.array_split(t, len(t) // 512 + 1)]
                return {p: np.concatenate([np.asarray(getattr(x[p], attr)) for x in w])
                        for p in ("plus", "cross")}
            mean = pieces(self.fine, "none", "data")
            entry = {p: [CubicSpline(self.fine, mean[p]), None] for p in ("plus", "cross")}
            if covariance != "none":
                var = pieces(self.coarse, "diagonal", "variance")
                for p in entry:
                    entry[p][1] = var[p]
            self.cache[key] = entry
        entry = self.cache[key]
        lo, hi = self.fine[0], self.fine[-1]
        assert times[0] > lo - 0.02 and times[-1] < hi + 0.02, (times[0], times[-1])
        out = WaveformDict(parameters=base)
        for p, (mean, var) in entry.items():
            kw = {} if (var is None or covariance == "none") else {
                "variance": scale**2 * np.interp(times, self.coarse, var)}
            if "variance" in kw:
                kw["variance"] = kw["variance"] * window(times)**2
            out[p] = Waveform(data=scale * mean(times) * window(times), times=times, **kw)
        return out


class Windowed:
    """The surrogate with the same taper and no caching, for --check."""

    def __init__(self, surrogate):
        self.s = surrogate

    def __getattr__(self, name):
        return getattr(self.__dict__["s"], name)

    def predict(self, parameters, covariance="diagonal"):
        out = self.s.predict(parameters, covariance=covariance)
        for p in ("plus", "cross"):
            w = window(out[p].times)
            var = None if covariance == "none" else np.asarray(out[p].variance) * w**2
            out[p] = Waveform(data=np.asarray(out[p].data) * w, times=out[p].times,
                              **({} if var is None else {"variance": var}))
        return out


def setup(data_name, surrogate, snr, with_k, q_true=Q_TRUE):
    truth = dict(mass_ratio=q_true, total_mass=60.0, tc=TC, ra=1.95, dec=-1.27, psi=0.82,
                 luminosity_distance=1000.0, inclination=0.5, coalescence_phase=1.1)
    times = TC - 1.5 + np.arange(2048) / 1024
    net = [Detector.from_name(d) for d in ("H1", "L1")]
    source = AlignedApproximant(_get_approximant(data_name), _get_approximant("IMRPhenomXAS"))
    make = lambda: Injection(times=times, detectors=net, parameters=truth, f_low=F_LOW,
                             generation_f_min=20.0).generate(source, rng=np.random.default_rng(42))
    truth["luminosity_distance"] *= make().network_snr / snr
    inj = make()
    for det in net:
        delay = det.time_delay_from_geocentre(truth["ra"], truth["dec"], TC)
        inj.signals[det.prefix] = inj.signals[det.prefix] * window(times - TC - delay)
    fixed = {k: v for k, v in truth.items() if k not in ("mass_ratio", "tc", "coalescence_phase")}

    def like(model):
        return NetworkLikelihood(data=dict(inj.signals), times=times, detectors=net,
                                 surrogate=model, f_low=F_LOW,
                                 use_waveform_uncertainty=with_k, marginalize_phase=True)
    return surrogate, like, fixed, inj.network_snr


def load(template):
    return load_surrogate(f"{HERE}/crossfamily_{template}_demod.pt", "cpu")


def run(data_name, template, snr, with_k, shared, check=False):
    surrogate, like, fixed, got_snr = setup(data_name, shared.s, snr, with_k)
    cached = like(shared)
    f = lambda q, dt: cached({**fixed, "mass_ratio": float(q), "tc": TC + float(dt)})
    if check:
        direct = like(Windowed(surrogate))
        ref = [f(0.625, 0.0), direct({**fixed, "mass_ratio": 0.625, "tc": TC})]
        for q, dt in [(0.625, 1e-3), (0.66, -5e-4), (0.56, 2e-3)]:
            a = f(q, dt) - ref[0]
            t = time.time(); f(q, dt + 1e-5); t = time.time() - t
            b = direct({**fixed, "mass_ratio": q, "tc": TC + dt}) - ref[1]
            print(f"q={q} dt={dt}: cached {a:.4f} direct {b:.4f} cached call {t:.3f} s")
        return

    q = np.linspace(*Q_BOUNDS, 58)
    dt = np.linspace(-TC_HALF, TC_HALF, 49)
    history = []
    for stage in range(4):
        logl = np.full((len(q), len(dt)), -np.inf)
        for i, qi in enumerate(q):
            # tc: every fourth point, then fill in around the best one
            idx = set(range(0, len(dt), 4))
            for j in idx:
                logl[i, j] = f(qi, dt[j])
            while True:
                near = np.flatnonzero(logl[i] > logl[i].max() - 25)
                new = {k for j in near for k in range(max(j - 4, 0), min(j + 5, len(dt)))
                       if not np.isfinite(logl[i, k])}
                if not new:
                    break
                for j in new:
                    logl[i, j] = f(qi, dt[j])
        history.append((q, dt, logl))
        keep_q = q[logl.max(1) > logl.max() - 18]
        keep_t = dt[logl.max(0) > logl.max() - 18]
        sq, st = q[1] - q[0], dt[1] - dt[0]
        pq = np.exp(logsumexp(logl, axis=1) - logsumexp(logl))
        pt = np.exp(logsumexp(logl, axis=0) - logsumexp(logl))
        std = lambda x, p: np.sqrt(np.sum(p * x**2) - np.sum(p * x)**2)
        print(f"stage {stage}: std_q {std(q, pq):.2e} step {sq:.2e}; std_t {std(dt, pt):.2e} step {st:.2e}", flush=True)
        if std(q, pq) > 3 * sq and std(dt, pt) > 2 * st:
            break
        q = np.linspace(max(keep_q.min() - sq, Q_BOUNDS[0]), min(keep_q.max() + sq, Q_BOUNDS[1]), 61)
        dt = np.linspace(max(keep_t.min() - st, -TC_HALF), min(keep_t.max() + st, TC_HALF), 41)

    q, dt, logl = history[-1]
    pq = np.exp(logsumexp(logl, axis=1) - logsumexp(logl)); cdf = np.cumsum(pq) - 0.5 * pq
    pt = np.exp(logsumexp(logl, axis=0) - logsumexp(logl))
    med, lo, hi = np.interp([0.5, 0.05, 0.95], cdf, q)
    mean = float(np.sum(q * pq)); std = float(np.sqrt(np.sum(pq * (q - mean)**2)))
    out = dict(data=data_name, template=template, snr=got_snr, with_K=with_k, median=med, lo90=lo, hi90=hi,
               mean=mean, std=std, offset_sigma=(mean - Q_TRUE) / std, cdf_at_truth=float(np.interp(Q_TRUE, q, cdf)),
               tc_mean_ms=float(1e3 * np.sum(dt * pt)), max_logl=float(logl.max()),
               at_bound=bool(pq[0] > 0.01 * pq.max() or pq[-1] > 0.01 * pq.max()))
    os.makedirs(f"{HERE}/batch1", exist_ok=True)
    stem = f"{HERE}/batch1/{data_name}_{template}_snr{snr:.0f}_{'withK' if with_k else 'noK'}"
    json.dump(out, open(stem + ".json", "w"), indent=2)
    np.savez_compressed(stem + ".npz", q=q, dt=dt, logl=logl)
    print(json.dumps(out))


def main():
    """run_cross_family_grid.py TEMPLATE SNR [SNR ...]  (both data families, with and without K)."""
    template = sys.argv[1]
    shared = Cached(load(template))
    if "--check" in sys.argv:
        return run("SEOBNRv4", template, float(sys.argv[2]), True, shared, check=True)
    for snr, with_k, data_name in ((float(x), k, d) for x in sys.argv[2:] for k in (True, False)
                                   for d in ("SEOBNRv4", "NRHybSur3dq8")):
            t = time.time()
            run(data_name, template, snr, with_k, shared)
            print(f"took {(time.time() - t) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
