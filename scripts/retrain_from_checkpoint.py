"""Retrain a DemodGPSurrogate from the data and settings embedded in a checkpoint (heron #798/#799)."""
import argparse, json, time, warnings
import numpy as np, torch
from heron.models.gp.demod import DemodGPSurrogate
from heron.models.warping import get_warping

ap = argparse.ArgumentParser()
ap.add_argument("source"); ap.add_argument("output")
ap.add_argument("--envelope-noise", choices=("scaled", "flat"), required=True)
ap.add_argument("--iterations", type=int, default=200)
ap.add_argument("--device", default="cuda")
a = ap.parse_args()
ck = torch.load(a.source, map_location="cpu", weights_only=False)
warp = dict(ck["warping"]); warping = get_warping(warp.pop("type"), **warp)
keys = ("nu", "output_scale", "f_low", "ls_min_time", "ls_min_q", "noise_floor_rel", "cholesky_size",
        "covariance_inflation", "amplitude_normalise", "amp_floor_rel", "envelope_knots", "q_envelope_knots", "q_warping")
settings = {k: ck[k] for k in keys}
print("settings:", settings, "| iterations", a.iterations, "| envelope_noise", a.envelope_noise, flush=True)
t0 = time.time()
s = DemodGPSurrogate(train_x=ck["train_x"], train_y_plus=ck["train_y_plus"], train_y_cross=ck["train_y_cross"],
    base_approximant=ck["base_approximant"], oracle_approximant=ck["oracle_approximant"],
    phase_correction=ck["phase_correction"], warping=warping, total_mass=ck["mass_factor"],
    distance=ck["distance_factor"], device=a.device, training_iterations=a.iterations,
    envelope_noise=a.envelope_noise, **settings)
print(f"trained in {time.time()-t0:.0f}s", flush=True)
s.save(a.output)
for name, m in s._gp.models.items():
    h = m.loss_history
    ls = [float(v) for _, mod in m.named_modules() if getattr(mod, "has_lengthscale", False) for v in np.ravel(mod.lengthscale.detach().cpu().numpy())]
    env = m.covar_module.base_kernel.envelope
    with torch.no_grad():
        sv = env(m.train_x[:, -1])
    print(f"{name}: evals {len(h)} loss {h[0]:.4f} -> {h[-1]:.4f} (min {min(h):.4f}); lengthscales {[round(v, 4) for v in ls]}; "
          f"outputscale {float(m.covar_module.outputscale):.4g}; noise {float(m.likelihood.noise):.4g}; envelope {float(sv.min()):.3g}..{float(sv.max()):.3g}")
