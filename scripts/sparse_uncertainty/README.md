# Can a sparse surrogate illustrate waveform uncertainty?

Cheap CPU test (no sampler): train `DemodGPSurrogate` on 2-3 mass ratios with the
model B settings, inject IMRPhenomD off-node into H1, and scan (q, tc, phase) on
a grid with no K, diagonal K and full (correlated) K. M = 60 Msun, distance and
inclination are fixed.

    python train.py 2=0.45,1.0 2w=0.2,1.0 3w=0.2,0.6,1.0
    python scan.py 2w 0.48
    python scan.py 2w 0.48 --snr 72 --dq 0.002 --dt 2e-5 --tc-half 3e-3
    python scan.py 2w 0.38 --snr 72 --dq 0.002 --dt 2e-5 --tc-half 3e-3
    python scan.py 2 0.62
    python plot.py
    python bias.py --models 2w 3w 2
    python bias.py --models 2w --snr 72 --dq 0.001 --dt 2e-5 --q-inj 0.38 0.48 0.54

## Findings (2026-12-28)

- At SNR 24 the effect is at most about 1 sigma in q, even with no GP correction
  at all (bare IMRPhenomXAS), so sparsifying the training set cannot produce a
  clear bias at that loudness.
- At SNR 72, nodes at q = 0.2 and 1.0 give a no-K bias of 1.3-2.3 sigma for
  q_inj = 0.38-0.54 (exact IMRPhenomD templates: below 0.25 sigma). With full K
  the 90% interval covers the injection in every case run.
- Diagonal K (what `NetworkLikelihood` uses for the demod model) is not reliable:
  with nodes at 0.45 and 1.0 it moves the posterior off a well-fitted injection.
- K is not calibrated for these sparse models: its expected noise-weighted size is
  more than ten times the actual error for the two-node models.
