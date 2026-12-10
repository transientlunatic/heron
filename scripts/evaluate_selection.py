"""Held-out criteria for choosing the inference paper's surrogate (docs/selection_rule_v2.md).

    python scripts/evaluate_selection.py CHECKPOINT --output result.json

The held-out mass ratios are fixed here: N_Q uniform draws on [0.45, 1.0] with
seed SEED. ``--q`` overrides them (for testing this script, not for selection).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import warnings

import numpy as np

SEED, N_Q = 20261201, 40
T_LO, T_HI, FS = -1.0, 0.05, 1024.0
MASS, DISTANCE, F_LOW = 60.0, 100.0, 20.0
DIRECTIONS = ("signal", "quadrature", "time", "mass_ratio")
CHI2_MEDIAN = 0.4549  # median of z^2 for a calibrated Gaussian
MISMATCH_MAX = 5e-5   # 1 / (2 * 100^2)
FRAC_2SIGMA_MIN = 0.90
MEDIAN_Z2_FACTOR = 4.0   # i.e. sigma within a factor 2, by the median
PROJECTED_MAX = 4.0      # mean of (w'e)^2 / w'Kw; sigma not more than 2x too small


def held_out_q():
    return np.sort(np.random.default_rng(SEED).uniform(0.45, 1.0, N_Q))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--q", type=float, nargs="+", default=None)
    a = ap.parse_args()
    warnings.filterwarnings("ignore")

    from astropy import units as u

    from heron.evaluation.mismatch import compute_mismatch
    from heron.evaluation.psd import aligo_design_psd
    from heron.models.gp.demod import DemodGPSurrogate
    from heron.train import _get_approximant

    surrogate = DemodGPSurrogate.load(a.checkpoint, device=a.device)
    oracle_name = surrogate._oracle_name
    oracle = _get_approximant(oracle_name)
    qs = held_out_q() if a.q is None else np.asarray(a.q)

    n = int(round((T_HI - T_LO) * FS))
    t = np.linspace(T_LO, T_HI, n, endpoint=False)
    dt = t[1] - t[0]
    psd = aligo_design_psd(np.fft.rfftfreq(n, d=dt))
    f = np.abs(np.fft.fftfreq(n, d=dt))
    spec = np.interp(f, np.fft.rfftfreq(n, d=dt), psd)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.where(np.isfinite(spec) & (spec > 0) & (f > 0), 2 * dt / spec, 0.0)  # 1 / eigenvalue of C
    inv_hp = np.where(f >= F_LOW, inv, 0.0)

    def truth(q):
        w = oracle.time_domain({"mass_ratio": float(q), "total_mass": MASS * u.solMass,
                                "luminosity_distance": DISTANCE * u.Mpc}, times=t)
        return np.array([w["plus"].data, w["cross"].data])

    windows = {"inspiral": t < -0.3, "merger": t >= -0.1, "whole": np.ones(n, bool)}
    mismatch, z2 = [], []
    ratios = {d: [] for d in DIRECTIONS}
    rw = {k: [] for k in windows}
    for q in qs:
        h = truth(q)
        q_lo, q_hi = q - 0.002, min(q + 0.002, 1.0)
        dh_dq = (truth(q_hi) - truth(q_lo)) / (q_hi - q_lo)
        pred = surrogate.predict({"mass_ratio": float(q), "times": t, "total_mass": MASS,
                                  "luminosity_distance": DISTANCE}, covariance="diagonal")
        e = np.array([pred[c].data for c in ("plus", "cross")]) - h
        v = np.array([pred[c].variance for c in ("plus", "cross")])
        mismatch.append(compute_mismatch(pred["plus"].data, h[0], dt, psd))
        z2.append(e**2 / v)
        for c in range(2):
            directions = (h[c], h[1 - c], np.gradient(h[c], dt), dh_dq[c])
            for name, d in zip(DIRECTIONS, directions):
                w = np.fft.ifft(np.fft.fft(d) * inv_hp).real
                ratios[name].append(float(w @ e[c]) ** 2 / float(np.sum(v[c] * w**2)))
        for name, m in windows.items():
            em, vm = np.where(m, e, 0.0), np.where(m, v, 0.0)
            num = np.sum(np.abs(np.fft.fft(em, axis=-1)) ** 2 / n * inv)
            rw[name].append(float(num / (vm.sum() * inv.mean())))
    z2 = np.array(z2)  # (q, pol, time)

    sample = {}
    for name, m in windows.items():
        x = z2[:, :, m].ravel()
        sample[name] = {"frac_below_1sigma": float(np.mean(x < 1)), "frac_below_2sigma": float(np.mean(x < 4)),
                        "median_z2": float(np.median(x)), "mean_z2": float(np.mean(x))}
    projected = {k: {"mean": float(np.mean(v)), "median": float(np.median(v))} for k, v in ratios.items()}

    c1 = bool(max(mismatch) <= MISMATCH_MAX)
    lo, hi = CHI2_MEDIAN / MEDIAN_Z2_FACTOR, CHI2_MEDIAN * MEDIAN_Z2_FACTOR
    c2 = all(s["frac_below_2sigma"] >= FRAC_2SIGMA_MIN and lo <= s["median_z2"] <= hi for s in sample.values())
    c3 = all(p["mean"] <= PROJECTED_MAX for p in projected.values())

    result = {
        "checkpoint": a.checkpoint,
        "sha256": hashlib.sha256(open(a.checkpoint, "rb").read()).hexdigest(),
        "oracle": oracle_name, "held_out_set": a.q is None, "q": qs.tolist(),
        "mismatch": {"worst": float(max(mismatch)), "median": float(np.median(mismatch)),
                     "q_worst": float(qs[int(np.argmax(mismatch))])},
        "sample": sample, "projected": projected,
        "report_only_R_w": {k: [min(v), max(v)] for k, v in rw.items()},
        "criteria": {"1_accuracy": c1, "2_sample_calibration": c2, "3_projected_calibration": c3},
        "passes": bool(c1 and c2 and c3),
    }
    with open(a.output, "w") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps({k: v for k, v in result.items() if k not in ("q",)}, indent=1))


if __name__ == "__main__":
    main()
