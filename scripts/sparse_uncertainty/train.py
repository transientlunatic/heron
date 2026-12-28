"""Train sparse-in-q demod surrogates with the model B settings.

Usage: python train.py 2=0.45,1.0 2w=0.2,1.0 3w=0.2,0.6,1.0
"""
import sys

import numpy as np
import torch
from common import _APPROXIMANT, F_LOW, u

from heron.models.gp.demod import DemodGPSurrogate
from heron.models.warping import get_warping
from heron.training.sampling import sample_uniform_in_warped_time


def build(nodes, out):
    torch.manual_seed(0)
    warping = get_warping("chirp", alpha=0.625, t_ref=0.1)
    x, plus, cross = [], [], []
    for q in nodes:
        wf = _APPROXIMANT.time_domain(
            {"mass_ratio": float(q), "total_mass": 60 * u.solMass,
             "luminosity_distance": 100 * u.Mpc, "f_min": F_LOW * u.Hertz,
             "delta_t": (1 / 4096) * u.second})
        t, hp_, hc = sample_uniform_in_warped_time(
            np.asarray(wf["plus"].times), np.asarray(wf["plus"].data),
            np.asarray(wf["cross"].data), warping, 200, mass_ratio=q)
        x.append(np.column_stack([np.full(200, q), t]))
        plus.append(hp_)
        cross.append(hc)
    x = torch.tensor(np.vstack(x), dtype=torch.float32)
    sur = DemodGPSurrogate(
        x, torch.tensor(np.concatenate(plus)), torch.tensor(np.concatenate(cross)),
        warping=warping, total_mass=60.0, distance=100.0, f_low=F_LOW,
        training_iterations=200, ls_min_time=0.015, ls_min_q=0.02, noise_floor_rel=1e-3,
        cholesky_size=max(2000, len(x)), amplitude_normalise=True, amp_floor_rel=1e-3,
        envelope_knots=28, envelope_noise="scaled", q_warping="eta")
    sur.calibrate_residual_variance(n_bins=20)
    sur.save(out)


if __name__ == "__main__":
    for spec in sys.argv[1:]:
        name, nodes = spec.split("=")
        build(np.array([float(v) for v in nodes.split(",")]), f"sparse{name}.pt")
        print(name, nodes, "done", flush=True)
