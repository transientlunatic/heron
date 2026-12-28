"""Plot the noise-free q posteriors for the headline cases."""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

CASES = [("2w", 0.48, 24), ("2w", 0.48, 72), ("2w", 0.38, 72), ("2", 0.62, 24)]
STYLES = {"noK": ("C0", "no K"), "fullK": ("C1", "full K"), "diagK": ("C2", "diagonal K")}

fig, axes = plt.subplots(2, 2, figsize=(11, 7))
for ax, (model, q_inj, snr) in zip(axes.flat, CASES):
    d = np.load(f"scan_{model}_{q_inj}_snr{snr}.npz")
    q = d["q"]
    for key, (colour, label) in STYLES.items():
        ax.plot(q, d[key][:, 0] / (q[1] - q[0]), color=colour, label=label)
    ax.axvline(q_inj, color="k", ls="--", lw=1, label="injected")
    nodes = "0.2, 1.0" if model == "2w" else "0.45, 1.0"
    ax.set_title(f"nodes q = {nodes}; SNR {snr}")
    cdf = np.cumsum(d["noK"][:, 0])
    centre, half = np.interp(0.5, cdf, q), 0.1 if model == "2" else 0.04
    ax.set_xlim(centre - half / 2, centre + (2.5 * half if model == "2" else half))
    ax.set_xlabel("mass ratio q")
    ax.set_ylabel("posterior density")
axes[0, 0].legend()
fig.tight_layout()
fig.savefig("sparse_uncertainty.png", dpi=150)
