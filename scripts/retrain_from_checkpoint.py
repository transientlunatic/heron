"""Retrain a DemodGPSurrogate from the data and settings embedded in a checkpoint (heron #798/#799)."""
import argparse, json, time, warnings
import numpy as np, torch
from heron.models.gp.demod import DemodGPSurrogate
from heron.models.warping import get_warping

ap = argparse.ArgumentParser()
ap.add_argument("source"); ap.add_argument("output")
ap.add_argument("--envelope-noise", choices=("scaled", "flat"), required=True)
ap.add_argument("--iterations", type=int, default=200)
ap.add_argument("--targets", choices=("stored", "cubic"), default="stored",
                help="'stored': the checkpoint's targets (reproduces it). 'cubic': re-evaluate the oracle at the "
                     "stored training times with a cubic spline of its native samples (the stored targets were "
                     "interpolated linearly in warped time).")
ap.add_argument("--add-q", type=float, nargs="*", default=[], help="extra training mass ratios (cubic targets only)")
ap.add_argument("--noise-floor-rel", type=float, default=None, help="override the stored value")
ap.add_argument("--residual-profile", type=int, default=0, metavar="N_BINS",
                help="calibrate the residual-variance profile with this many bins before saving (0 = none)")
ap.add_argument("--device", default="cuda")
a = ap.parse_args()
ck = torch.load(a.source, map_location="cpu", weights_only=False)
warp = dict(ck["warping"]); warping = get_warping(warp.pop("type"), **warp)
keys = ("nu", "output_scale", "f_low", "ls_min_time", "ls_min_q", "noise_floor_rel", "cholesky_size",
        "covariance_inflation", "amplitude_normalise", "amp_floor_rel", "envelope_knots", "q_envelope_knots", "q_warping")
settings = {k: ck[k] for k in keys}
if a.noise_floor_rel is not None:
    settings["noise_floor_rel"] = a.noise_floor_rel


def oracle_targets():
    """Training coordinates and oracle strain, interpolated as in validation."""
    from astropy import units as u
    from scipy.interpolate import CubicSpline

    from heron.train import _get_approximant
    from heron.training.sampling import sample_uniform_in_warped_time

    approx = _get_approximant(ck["oracle_approximant"])
    x = ck["train_x"].numpy().astype(np.float64)
    y = {c: np.empty(len(x)) for c in ("plus", "cross")}

    def native(q):
        w = approx.time_domain({
            "mass_ratio": float(q), "total_mass": ck["mass_factor"] * u.solMass,
            "luminosity_distance": ck["distance_factor"] * u.Mpc,
            "f_min": ck["f_low"] * u.Hertz, "delta_t": (1.0 / 4096) * u.second})
        return np.asarray(w["plus"].times), np.asarray(w["plus"].data), np.asarray(w["cross"].data)

    nodes = np.unique(x[:, 0])
    for q in nodes:
        m = x[:, 0] == q
        t, hp, hc = native(q)
        at = np.clip(x[m, 1], t[0], t[-1])
        y["plus"][m] = CubicSpline(t, hp)(at)
        y["cross"][m] = CubicSpline(t, hc)(at)
    n_per_q = int(np.sum(x[:, 0] == nodes[0]))
    for q in a.add_q:
        assert not np.any(np.isclose(nodes, q)), f"q={q} is already a training node"
        t, hp, hc = native(q)
        tt, yp, yc = sample_uniform_in_warped_time(t, hp, hc, warping, n_per_q, mass_ratio=q)
        x = np.vstack([x, np.column_stack([np.full(n_per_q, q), tt])])
        y["plus"] = np.concatenate([y["plus"], yp])
        y["cross"] = np.concatenate([y["cross"], yc])
    return torch.tensor(x), torch.tensor(y["plus"]), torch.tensor(y["cross"])


if a.targets == "cubic":
    train_x, y_plus, y_cross = oracle_targets()
    for name, new in (("plus", y_plus), ("cross", y_cross)):
        old = ck[f"train_y_{name}"].double()
        d = (new[: len(old)] - old).abs().max() / old.abs().max()
        print(f"cubic targets: {name} max change from stored / peak = {float(d):.3g}", flush=True)
else:
    assert not a.add_q, "--add-q needs --targets cubic"
    train_x, y_plus, y_cross = ck["train_x"], ck["train_y_plus"], ck["train_y_cross"]
print(f"training points: {len(train_x)}", flush=True)
# Above cholesky_size gpytorch falls back to inexact iterative solves; keep the
# factorisation exact when extra nodes take N past the stored value.
settings["cholesky_size"] = max(settings["cholesky_size"], len(train_x))
print("settings:", settings, "| iterations", a.iterations, "| envelope_noise", a.envelope_noise,
      "| targets", a.targets, "| add_q", a.add_q, "| residual_profile", a.residual_profile, flush=True)
t0 = time.time()
s = DemodGPSurrogate(train_x=train_x, train_y_plus=y_plus, train_y_cross=y_cross,
    base_approximant=ck["base_approximant"], oracle_approximant=ck["oracle_approximant"],
    phase_correction=ck["phase_correction"], warping=warping, total_mass=ck["mass_factor"],
    distance=ck["distance_factor"], device=a.device, training_iterations=a.iterations,
    envelope_noise=a.envelope_noise, **settings)
print(f"trained in {time.time()-t0:.0f}s", flush=True)
if a.residual_profile:
    s.calibrate_residual_variance(n_bins=a.residual_profile)
    print(f"residual-variance profile calibrated ({a.residual_profile} bins)", flush=True)
s.save(a.output)
for name, m in s._gp.models.items():
    h = getattr(m, "loss_history", [float("nan")])  # absent with --iterations 0
    ls = [float(v) for _, mod in m.named_modules() if getattr(mod, "has_lengthscale", False) for v in np.ravel(mod.lengthscale.detach().cpu().numpy())]
    env = m.covar_module.base_kernel.envelope
    with torch.no_grad():
        sv = env(m.train_x[:, -1])
    print(f"{name}: evals {len(h)} loss {h[0]:.4f} -> {h[-1]:.4f} (min {min(h):.4f}); lengthscales {[round(v, 4) for v in ls]}; "
          f"outputscale {float(m.covar_module.outputscale):.4g}; noise {float(m.likelihood.noise):.4g}; envelope {float(sv.min()):.3g}..{float(sv.max()):.3g}")
