"""Cross-family (and NR) alignment, mismatch and bias probe.

Non-spinning, (2,2) mode, iota = 0, so each waveform is the complex series
h+ - i hx. Needs only lalsuite, numpy, scipy; the NR comparison also needs
gwsurrogate with the NRHybSur3dq8 data::

    python -c "import gwsurrogate as g; g.catalog.pull('NRHybSur3dq8')"

Every pair is compared on one common, tapered window (so start-of-waveform
conditioning does not enter), maximised over a sub-sample time lag and a
phase. Reports:

1. SEOBNRv4 vs IMRPhenomXAS alignment on a dense q grid. The best-fit phase
   is smooth but winds through many cycles, so a coarse q grid aliases it.
2. Mismatches between families and against NRHybSur3dq8.
3. The (q, M) bias from recovering one family with another, in units of the
   Fisher width at SNR 24 (bias/sigma scales linearly with SNR).

Usage: python scripts/probe_cross_family_alignment.py [--out results]
"""
import argparse
import warnings
from pathlib import Path

import lal
import lalsimulation as ls
import numpy as np
from scipy.optimize import least_squares

M_REF = 60.0
FS = 4096.0
DT = 1.0 / FS
N = 2**14
F_MAX = 1000.0
LAL_NAMES = {"XAS": "IMRPhenomXAS", "D": "IMRPhenomD", "SEOB": "SEOBNRv4"}

f = np.fft.fftfreq(N, DT)
grid_times = (np.arange(N) - N // 2) * DT

_nr_model = None


def nr_available():
    global _nr_model
    try:
        import gwsurrogate

        _nr_model = gwsurrogate.LoadSurrogate("NRHybSur3dq8")
    except Exception as error:  # optional dependency or missing data file
        print(f"NRHybSur3dq8 unavailable, skipping NR rows: {error}")
        return False
    return True


def waveform(family, q, total_mass=M_REF):
    """Times and complex strain h+ - i hx at 100 Mpc, q = m2/m1 <= 1."""
    if family == "NR":
        t, h, _ = _nr_model(
            1 / q, [0, 0, 0], [0, 0, 0], M=total_mass, dist_mpc=100, dt=DT,
            f_low=18.0, mode_list=[(2, 2)], units="mks",
        )
        return t, h[(2, 2)] * np.sqrt(5 / (4 * np.pi))
    m1 = total_mass / (1 + q)
    m2 = q * total_mass / (1 + q)
    hp, hc = ls.SimInspiralChooseTDWaveform(
        m1 * lal.MSUN_SI, m2 * lal.MSUN_SI, 0, 0, 0, 0, 0, 0,
        100e6 * lal.PC_SI, 0, 0, 0, 0, 0, DT, 20.0, 20.0, lal.CreateDict(),
        ls.GetApproximantFromString(LAL_NAMES[family]),
    )
    epoch = hp.epoch.gpsSeconds + hp.epoch.gpsNanoSeconds * 1e-9
    t = epoch + DT * np.arange(hp.data.length)
    return t, hp.data.data - 1j * hc.data.data


def aligo_psd(freqs):
    """Analytic approximation to the aLIGO design curve."""
    x = np.abs(freqs) / 215.0
    with np.errstate(all="ignore"):
        return 1e-49 * (x**-4.14 - 5 * x**-2
                        + 111 * (1 - x**2 + x**4 / 2) / (1 + x**2 / 2))


def weights(f_min):
    band = (np.abs(f) >= f_min) & (np.abs(f) < F_MAX)
    return band, np.where(band, 1 / np.where(band, aligo_psd(f), 1), 0)


def on_grid(t, h, t0=-0.82, t1=0.05):
    """Resample onto the common buffer and apply the common window."""
    y = (np.interp(grid_times, t, h.real, left=0, right=0)
         + 1j * np.interp(grid_times, t, h.imag, left=0, right=0))
    w = np.clip((grid_times - t0) / 0.1, 0, 1) * np.clip(
        (t1 - grid_times) / 0.01, 0, 1)
    return y * np.sin(w * np.pi / 2) ** 2


def align(a, b, f_min=22.0):
    """Lag, phase and mismatch maximising <a, b(t - lag) exp(i phase)>."""
    band, w = weights(f_min)
    fa, fb = np.fft.fft(a), np.fft.fft(b)
    x = fa * np.conj(fb) * w
    k = np.argmax(np.abs(np.fft.ifft(x)))
    lag = (k if k < N // 2 else k - N) * DT
    freqs, xb = f[band], x[band]

    def overlap(tau):
        return np.sum(xb * np.exp(2j * np.pi * freqs * tau))

    lo, hi = lag - DT, lag + DT
    golden = (5**0.5 - 1) / 2
    for _ in range(40):
        c, d = hi - golden * (hi - lo), lo + golden * (hi - lo)
        if abs(overlap(c)) > abs(overlap(d)):
            hi = d
        else:
            lo = c
    tau = (lo + hi) / 2
    z = overlap(tau)
    norm = np.sqrt(np.sum(np.abs(fa) ** 2 * w) * np.sum(np.abs(fb) ** 2 * w))
    return tau, np.angle(z), 1 - abs(z) / norm


def shift(h, tau, phase):
    return np.fft.ifft(np.fft.fft(h) * np.exp(-2j * np.pi * f * tau)) * np.exp(
        1j * phase)


def alignment_scan(out):
    q = np.linspace(0.25, 1.0, 151)
    lag, phase, mismatch = np.array([
        align(on_grid(*waveform("XAS", x), t0=-0.6),
              on_grid(*waveform("SEOB", x), t0=-0.6), f_min=25.0)
        for x in q]).T
    unwrapped = np.unwrap(phase)
    print("\n1. SEOBNRv4 aligned to IMRPhenomXAS, 151 mass ratios")
    print(f"   lag {lag.max() * 1e3:.2f} to {lag.min() * 1e3:.2f} ms")
    print(f"   unwrapped phase spans {np.ptp(unwrapped):.1f} rad; "
          f"median step {np.median(np.abs(np.diff(unwrapped))):.2f} rad, "
          f"median |2nd difference| "
          f"{np.median(np.abs(np.diff(unwrapped, 2))):.4f} rad")
    np.savez(out / "cross_family_alignment.npz", q=q, lag=lag, phase=phase,
             mismatch=mismatch)


def mismatch_table(pairs):
    print("\n2. Mismatch, common window from -0.82 s, 22 Hz")
    print("   q   " + "".join(f"{a + '-' + b:>12}" for a, b in pairs))
    for q in [0.25, 0.35, 0.5, 0.65, 0.8, 0.95, 1.0]:
        cache = {k: on_grid(*waveform(k, q)) for pair in pairs for k in pair}
        print(f"{q:5.2f}  " + "".join(
            f"{align(cache[a], cache[b])[2]:12.1e}" for a, b in pairs))


def bias_table(pairs, snr=24.0):
    band, w = weights(22.0)

    def white(h):
        return (np.fft.fft(h) * np.sqrt(w))[band]

    def model(family, q, total_mass):
        return on_grid(*waveform(family, q, total_mass))

    def residual(p, data, family):
        h = model(family, *p)
        tau, phase, _ = align(data, h)
        a, b = white(data), white(shift(h, tau, phase))
        amplitude = np.vdot(b, a).real / np.vdot(b, b).real
        r = (a - amplitude * b) / np.linalg.norm(a)
        return np.r_[r.real, r.imag]

    def fisher_sigma(family, q):
        """sigma(q), sigma(M) at SNR 1 with time, phase, amplitude free."""
        h = model(family, q, M_REF)
        a = white(h)
        derivatives = [
            a, 1j * a, white(np.fft.ifft(np.fft.fft(h) * (-2j * np.pi * f))),
            (white(model(family, q + 4e-3, M_REF))
             - white(model(family, q - 4e-3, M_REF))) / 8e-3,
            (white(model(family, q, M_REF + 0.2))
             - white(model(family, q, M_REF - 0.2))) / 0.4,
        ]
        jac = np.array([np.r_[d.real, d.imag] for d in derivatives]).T
        jac /= np.linalg.norm(a)
        scale = np.linalg.norm(jac, axis=0)
        cov = np.linalg.inv((jac / scale).T @ (jac / scale))
        return np.sqrt(np.diag(cov / np.outer(scale, scale)))[3:]

    print(f"\n3. Bias at SNR {snr:g}: data <- template")
    for data_family, template in pairs:
        for q in [0.35, 0.5, 0.8]:
            data = model(data_family, q, M_REF)
            fit = least_squares(
                residual, [q, M_REF], args=(data, template),
                diff_step=[2e-3, 1e-3], x_scale=[0.02, 0.5],
                bounds=([0.2, 55], [1.0, 65]), max_nfev=40)
            sigma_q, sigma_m = fisher_sigma(template, q) / snr
            dq, dm = fit.x[0] - q, fit.x[1] - M_REF
            print(f"   {data_family:>4} <- {template:<4} q={q:.2f} "
                  f"dq={dq:+.3f} ({dq / sigma_q:+.2f} sigma) "
                  f"dM={dm:+.2f} ({dm / sigma_m:+.2f} sigma)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    warnings.filterwarnings("ignore")

    alignment_scan(args.out)
    pairs = [("XAS", "SEOB"), ("D", "XAS")]
    biases = [("SEOB", "XAS")]
    if nr_available():
        pairs = [("XAS", "NR"), ("SEOB", "NR"), ("D", "NR")] + pairs
        biases += [("NR", "XAS"), ("NR", "D"), ("NR", "SEOB")]
    mismatch_table(pairs)
    bias_table(biases)


if __name__ == "__main__":
    main()
