"""Where do waveform families (and NR) differ enough to bias an analysis?

Noise-free data from one model are fitted with another, varying mass ratio,
total mass, aligned spin chi (= chi1z = chi2z) and, with higher modes,
inclination; time, reference phase, polarisation and amplitude are maximised
over. Biases are quoted in units of the Fisher width at SNR 24, computed from
IMRPhenomXAS ((2,2) cases) or IMRPhenomXHM (higher modes). bias/width scales
linearly with SNR.

Noise is weighted by the likelihood's curve (LAL zero-detuned high power).

Needs heron, lalsuite, gwsurrogate (with the NRHybSur3dq8 data), pyseobnr and
teobresums. About 25 minutes on 4 cores::

    OMP_NUM_THREADS=1 python scripts/map_cross_family_bias.py --out results
"""
import argparse
import functools
import itertools
import json
import multiprocessing as mp
import warnings
from pathlib import Path

import lal
import lalsimulation as ls
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares, minimize

from heron.evaluation.psd import aligo_design_psd

warnings.filterwarnings("ignore")

FS_GEN, DT_GEN, FS, DT, N = 4096., 1/4096, 2048., 1/2048, 2**14
FGEN, FLOW, FHI, DIST = 15., 22., 1000., 100.
f = np.fft.rfftfreq(N, DT)
g = (np.arange(N) - N*3//4)*DT              # peak at g=0, 6 s before, 2 s after
band = (f >= FLOW) & (f < FHI)
sqW = np.sqrt(4*DT/N)/np.sqrt(aligo_design_psd(f[band]))   # the likelihood's curve
def white(s):                                # |white(s)|^2 = SNR^2
    return np.fft.rfft(s, axis=-1)[..., band]*sqW
fb = f[band]

@functools.lru_cache(1)
def nr_model():
    import gwsurrogate
    return gwsurrogate.LoadSurrogate('NRHybSur3dq8')

def lal_dict(name):
    d = lal.CreateDict()
    if name == 'IMRPhenomXHM':               # multibanding makes q-derivatives noisy
        ls.SimInspiralWaveformParamsInsertPhenomXHMThresholdMband(d, 0.)
    return d

def lal_pol(name, q, M, chi, iota, phi):
    m1, m2 = M/(1+q), q*M/(1+q)
    hp, hc = ls.SimInspiralChooseTDWaveform(m1*lal.MSUN_SI, m2*lal.MSUN_SI, 0, 0, chi, 0, 0, chi,
        DIST*1e6*lal.PC_SI, iota, phi, 0, 0, 0, DT_GEN, FGEN, FGEN, lal_dict(name), ls.GetApproximantFromString(name))
    t0 = hp.epoch.gpsSeconds + hp.epoch.gpsNanoSeconds*1e-9
    return t0 + DT_GEN*np.arange(hp.data.length), hp.data.data - 1j*hc.data.data

def peak_time(t, H):
    a = np.abs(H); k = int(np.argmax(a)); s = slice(max(k-8, 0), min(k+9, len(a)))
    p = np.polyfit(t[s]-t[k], np.log(a[s]), 4); d = np.polyder(p)
    r = np.roots(d); r = r[(np.abs(r.imag) < 1e-12) & (np.abs(r.real) < 8/FS_GEN)].real
    return t[k] + (r[np.argmin(np.abs(r))] if len(r) else 0.)

def place(t, H, tpk):
    """cubic-spline resample with the sub-sample peak at g = 0"""
    t = t - tpk
    out = np.zeros(len(g), complex); sel = (g >= t[0]) & (g <= t[-1])
    out[sel] = CubicSpline(t, H)(g[sel])
    return out

def from_modes(t, modes, iota):
    """dict {(l,m): h_lm} -> {m: c_m} with H(phi) = sum c_m exp(i m phi)"""
    c = {}
    for (l, m), h in modes.items():
        c[m] = c.get(m, 0) + h*lal.SpinWeightedSphericalHarmonic(iota, 0., -2, l, m)
    tpk = peak_time(t, np.sqrt(np.abs(c[2])**2 + np.abs(c[-2])**2))
    ms = sorted(c)
    return np.array(ms), np.array([place(t, c[m], tpk) for m in ms])

@functools.lru_cache(maxsize=40)
def harmonics(name, q, M, chi, iota, hm):
    """(m values, c_m(t) on the common grid) at inclination iota"""
    m1, m2 = M/(1+q), q*M/(1+q)
    if name == 'NR':
        modes = None if hm else [(2, 2)]
        t, h, _ = nr_model()(1/q, [0, 0, chi], [0, 0, chi], M=M, dist_mpc=DIST, dt=DT_GEN, f_low=FGEN, mode_list=modes, units='mks')
        full = {}
        for (l, m), v in h.items():
            if m == 0: continue
            full[l, m] = v; full[l, -m] = (-1)**l*np.conj(v)
        return from_modes(t, full, iota)
    if name == 'v5':
        from pyseobnr.generate_waveform import GenerateWaveform
        p = dict(mass1=m1, mass2=m2, spin1z=chi, spin2z=chi, distance=DIST, deltaT=DT_GEN, f22_start=FGEN, f_ref=FGEN, approximant='SEOBNRv5HM')
        p['mode_array'] = [(2, 2), (2, 1), (3, 3), (3, 2), (4, 4), (4, 3), (5, 5)] if hm else [(2, 2)]
        t, h = GenerateWaveform(p).generate_td_modes()
        return from_modes(t, {k: v for k, v in h.items() if hm or abs(k[1]) == 2 and k[0] == 2}, iota)
    if name == 'TEOB':
        import EOBRun_module
        p = {'M': float(M), 'q': float(1/q), 'chi1': float(chi), 'chi2': float(chi), 'LambdaAl2': 0., 'LambdaBl2': 0., 'distance': DIST,
             'initial_frequency': FGEN, 'use_geometric_units': 'no', 'interp_uniform_grid': 'yes', 'domain': 0, 'srate_interp': FS_GEN,
             'inclination': float(iota), 'coalescence_angle': 0., 'arg_out': 'no', 'output_hpc': 'no', 'use_mode_lm': [1]}
        t, hp, hc = EOBRun_module.EOBRunPy(p)[:3]
        H = hp - 1j*hc; tpk = peak_time(t, H)
        return np.array([0]), place(t, H, tpk)[None]
    if not hm:
        t, H = lal_pol({'XAS': 'IMRPhenomXAS', 'D': 'IMRPhenomD', 'v4': 'SEOBNRv4'}[name], q, M, chi, iota, 0.)
        return np.array([0]), place(t, H, peak_time(t, H))[None]
    K = 11                                    # XHM: Fourier decompose in phiRef
    out = [lal_pol('IMRPhenomXHM', q, M, chi, iota, 2*np.pi*k/K) for k in range(K)]
    t = out[0][0]
    c = np.fft.fft(np.array([H for _, H in out]), axis=0)/K
    ms = np.fft.fftfreq(K, 1/K).astype(int)
    tpk = peak_time(t, np.sqrt((np.abs(c[np.abs(ms) == 2])**2).sum(0)))
    return ms, np.array([place(t, v, tpk) for v in c])

def window(t0):
    w = np.clip((g - t0)/0.1, 0, 1)*np.clip((0.06 - g)/0.01, 0, 1)
    return np.sin(w*np.pi/2)**2

def chirp_time(q, M, fl):
    Mc = M*q**0.6/(1+q)**1.2*4.925491e-6
    return 5/256*(np.pi*fl)**(-8/3)*Mc**(-5/3)

class Template:
    """basis of whitened Re c_m, Im c_m; maximise over lag, phi, psi, amplitude"""
    def __init__(self, ms, c, w):
        self.ms = ms
        self.B = np.concatenate([white(c.real*w), white(c.imag*w)])
        self.G = (self.B @ self.B.conj().T).real
    def coeff(self, phi):                     # rows: (Re H, Im H) in the basis
        co, si = np.cos(np.multiply.outer(phi, self.ms)), np.sin(np.multiply.outer(phi, self.ms))
        return np.stack([np.concatenate([co, -si], -1), np.concatenate([si, co], -1)], -2)
    def best(self, d):
        cr = np.fft.irfft(self._spec(d*self.B.conj()), N)*N/2  # <d, basis(t - lag)>
        nl = int(0.04*FS); cr = np.concatenate([cr[:, -nl:], cr[:, :nl+1]], 1)
        lags = np.arange(-nl, nl+1)*DT
        phis = np.linspace(0, 2*np.pi, 64, endpoint=False) if len(self.ms) > 1 else np.array([0.])
        A = self.coeff(phis)                  # (nphi, 2, nb)
        Gi = np.linalg.inv(A @ self.G @ A.transpose(0, 2, 1))
        z = np.einsum('pab,bl->pal', A, cr)
        val = np.einsum('pal,pab,pbl->pl', z, Gi, z)
        ip, il = np.unravel_index(np.argmax(val), val.shape)
        def neg(v):
            lag, phi = v[0]*1e-3, v[1]
            a = self.coeff(phi); zz = a @ (self.B.conj() @ (d*np.exp(2j*np.pi*fb*lag))).real
            return -zz @ np.linalg.solve(a @ self.G @ a.T, zz)
        start = [lags[il]*1e3, phis[ip]]
        if len(self.ms) > 1:
            r = minimize(neg, start, method='Nelder-Mead', options=dict(initial_simplex=[start, [start[0]+.3, start[1]], [start[0], start[1]+.05]], xatol=1e-6, fatol=0, maxiter=300))
        else:
            r = minimize(lambda v: neg([v[0], 0]), start[:1], method='Nelder-Mead', options=dict(initial_simplex=[[start[0]], [start[0]+.3]], xatol=1e-6, fatol=0, maxiter=100))
        lag, phi = r.x[0]*1e-3, (r.x[1] if len(r.x) > 1 else 0.)
        a = self.coeff(phi); zz = a @ (self.B.conj() @ (d*np.exp(2j*np.pi*fb*lag))).real
        amp = np.linalg.solve(a @ self.G @ a.T, zz)
        h = (amp @ a @ self.B)*np.exp(-2j*np.pi*fb*lag)
        return h, lag, phi, amp
    def _spec(self, y):
        full = np.zeros((len(y), len(f)), complex); full[:, band] = y
        return full

def run(case):
    """Fit `template` to noise-free `data`; with kind="ref" also return widths."""
    data_name, tem, q, M, chi, iota, hm, kind, step_scale = case
    t0 = -0.9*chirp_time(q, M, 24.)
    w = window(t0)
    ms, c = harmonics(data_name, q, M, chi, iota, hm)
    H = (c*np.exp(1j*ms*0.7)[:, None]).sum(0)
    d = white((np.exp(0.4j)*H).real*w)
    norm = np.linalg.norm(d); d = d/norm
    names = ['q', 'M', 'chi'] + (['iota'] if hm else [])
    truth = np.array([q, M, chi] + ([iota] if hm else []))
    def templ(p):
        io = float(p[3]) if hm else iota
        return Template(*harmonics(tem, float(p[0]), float(p[1]), float(p[2]), io, hm), w)
    def resid(p):
        r = d - templ(p).best(d)[0]
        return np.r_[r.real, r.imag]
    lo = [0.15, M*0.85, -0.8] + ([0.05] if hm else [])
    hi = [1.0, M*1.15, 0.8] + ([np.pi/2] if hm else [])
    step = step_scale*np.array([2e-3, 2e-3*M/2, 4e-3] + ([1e-2] if hm else []))
    def jac_fd(fun, p):
        cols = []
        for i, s in enumerate(step):
            a, b = p.copy(), p.copy()
            a[i] = min(p[i]+s, hi[i]); b[i] = max(p[i]-s, lo[i])
            cols.append((fun(a)-fun(b))/(a[i]-b[i]))
        return np.array(cols).T
    start = np.clip(truth, lo, hi)
    fit = least_squares(resid, start, jac=lambda p: jac_fd(resid, p), bounds=(lo, hi), x_scale=[0.02, 0.5, 0.05] + ([0.1] if hm else []), max_nfev=25, ftol=1e-7, xtol=1e-7)
    # Fisher widths at unit SNR, lag / phi / psi / amplitude free
    if kind == 'fit':
        return dict(data=data_name, template=tem, q=q, M=M, chi=chi, iota=iota, hm=hm, mm=float(1-np.sqrt(max(0, 1-np.sum(fit.fun**2)))),
                    bias=dict(zip(names, (fit.x-truth).tolist())), converged=bool(fit.status > 0),
                    at_bound=[n for n, v, a, b in zip(names, fit.x, lo, hi) if v - a < 1e-3*(b-a) or b - v < 1e-3*(b-a)])
    t = templ(truth)
    _, lag, phi, amp = t.best(d)
    def signal(v):
        p, (lag_, phi_, a0, a1) = v[:-4], v[-4:]
        tt = templ(p)
        h = (np.array([a0, a1]) @ tt.coeff(phi_) @ tt.B)*np.exp(-2j*np.pi*fb*lag_*1e-3)
        return np.r_[h.real, h.imag]
    v0 = np.r_[truth, lag*1e3, phi, amp]
    steps = np.r_[step, 0.02, 0.01, 1e-3*np.linalg.norm(amp), 1e-3*np.linalg.norm(amp)]
    J = []
    for i, s in enumerate(steps):
        if not hm and i == len(truth)+1: continue   # phi degenerate with psi
        a, b = v0.copy(), v0.copy(); a[i] += s; b[i] -= s
        d1 = (signal(a)-signal(b))/(a[i]-b[i])
        if i < len(truth):                    # Richardson, 4th-order accurate
            a[i] = v0[i]+s/2; b[i] = v0[i]-s/2
            d1 = (4*(signal(a)-signal(b))/s - d1)/3
        J.append(d1)
    J = np.array(J).T/np.linalg.norm(signal(v0))
    sc = np.linalg.norm(J, axis=0); C = np.linalg.inv((J/sc).T @ (J/sc))/np.outer(sc, sc)
    sig = np.sqrt(np.diag(C))[:len(truth)]
    bias = fit.x - truth
    at_bound = [n for n, v, a, b in zip(names, fit.x, lo, hi) if v - a < 1e-3*(b-a) or b - v < 1e-3*(b-a)]
    return dict(data=data_name, template=tem, q=q, M=M, chi=chi, iota=iota, hm=hm, mm=float(1-np.sqrt(max(0, 1-np.sum(fit.fun**2)))),
                bias=dict(zip(names, bias.tolist())), sigma24=dict(zip(names, (sig/24).tolist())),
                z24=dict(zip(names, (bias/(sig/24)).tolist())), at_bound=at_bound, step_scale=step_scale)


def build_cases():
    cases = []
    grid = ([0.25, 0.35, 0.5, 0.8], [40.0, 65.0, 100.0])
    for q, M, chi in itertools.product(*grid, [-0.5, 0.0, 0.5]):
        cases.append(("XAS", "XAS", q, M, chi, 0.0, False, "ref", 0.5))
        for data, tem in [("NR", "XAS"), ("NR", "D"), ("NR", "v5"),
                          ("NR", "TEOB"), ("v5", "XAS"), ("TEOB", "XAS")]:
            cases.append((data, tem, q, M, chi, 0.0, False, "fit", 1.0))
    for q, M, chi in itertools.product(*grid, [0.0, 0.5]):
        # XHM derivatives are step-sensitive at low mass: take the widest
        for step in [0.1, 1.0, 2.0]:
            cases.append(("XHM", "XHM", q, M, chi, np.pi / 3, True, "ref", step))
        for data, tem in [("NR", "XHM"), ("NR", "v5"), ("v5", "XHM")]:
            cases.append((data, tem, q, M, chi, np.pi / 3, True, "fit", 1.0))
    return cases


def summarise(results):
    widths = {}
    for r in results:
        if "sigma24" in r:
            key = (r["hm"], r["q"], r["M"], r["chi"])
            old = widths.setdefault(key, dict(r["sigma24"]))
            for name, value in r["sigma24"].items():
                old[name] = max(old[name], value)
    fits = [r for r in results if "sigma24" not in r]
    for r in fits:
        width = widths[r["hm"], r["q"], r["M"], r["chi"]]
        r["z24"] = {k: r["bias"][k] / width[k] for k in ("q", "M", "chi")}
        r["zmax24"] = max(abs(v) for v in r["z24"].values())
    print("data<-template hm: mismatch median/max, max bias/width at SNR 24, "
          "fraction of cases over 1 sigma at SNR 24/80/200")
    for key in dict.fromkeys((r["data"], r["template"], r["hm"]) for r in fits):
        x = [r for r in fits if (r["data"], r["template"], r["hm"]) == key]
        mm = np.array([r["mm"] for r in x])
        z = np.array([r["zmax24"] for r in x])
        fractions = " ".join(
            f"{np.mean(z * snr / 24 >= 1):.2f}" for snr in (24, 80, 200))
        print(f"{key[0]:>5}<-{key[1]:<5} {int(key[2])}: {np.median(mm):.1e} "
              f"{mm.max():.1e}  {z.max():.2f}  {fractions}")
    return fits


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--processes", type=int, default=4)
    parser.add_argument("--no-hm", action="store_true", help="(2,2) cases only")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    cases = [c for c in build_cases() if not (args.no_hm and c[6])]
    print(f"{len(cases)} cases", flush=True)
    with mp.get_context("spawn").Pool(args.processes) as pool:
        results = list(pool.imap(run, cases, chunksize=1))
    fits = summarise(results)
    with open(args.out / "cross_family_bias_map.json", "w") as handle:
        json.dump(fits, handle)


if __name__ == "__main__":
    main()
