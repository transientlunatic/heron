# Selection rule for the inference paper's surrogate, version 2

**Status: DRAFT, awaiting approval (2026-12-01).** No model has been evaluated on the held-out set below.

## Why a second rule
The first rule (manager #799) used only the noise-weighted ratio R_w. It accepted a model whose error bars are too narrow sample by sample, because the predicted variance is white while the error is not. All demod models so far were also trained on inaccurate targets (linear interpolation in warped time).

## Candidates
All start from the data design and settings of `env28u_eta`, with accurate (cubic) targets, scaled envelope noise, L-BFGS, 200 iterations and a 20-bin residual-variance profile:

    scripts/retrain_from_checkpoint.py <env28u_eta.pt> <out.pt> --envelope-noise scaled \
        --targets cubic --iterations 200 --residual-profile 20

| | Change from the command above | Run when |
|---|---|---|
| A | none (noise floor 1e-2) | first |
| B | `--noise-floor-rel 1e-3` | A does not pass |
| C | whichever of A and B fails fewer criteria, plus `--add-q 1.0` | neither passes |

The first candidate that passes all three criteria is selected. A candidate whose training fails numerically counts as not passing.

## Held-out set
40 mass ratios drawn uniformly on [0.45, 1.0] with seed 20261201 (fixed in `scripts/evaluate_selection.py`), at 60 solar masses, window -1.0 to 0.05 s at 1024 Hz, aLIGO design noise. None of these draws has been used before.

## Criteria
With e the surrogate minus IMRPhenomD, v the predicted variance, and z = e / sqrt(v):

1. **Accuracy.** Worst mismatch (h+) at most 5e-5, the indistinguishability value at network SNR 100.
2. **Sample-by-sample calibration.** In each window (t < -0.3 s; t >= -0.1 s; whole), over both polarisations: at least 90% of samples have abs(z) < 2 (Gaussian: 95%), and the median z^2 is within a factor 4 of 0.455 (error bars within a factor 2 by the median).
3. **Calibration along the directions inference uses.** With w = C^-1 d, high-passed at 20 Hz, for d = the signal, its quadrature, its time derivative and its mass-ratio derivative: the mean over q and polarisation of (w.e)^2 / sum(v w^2) is at most 4 for each direction (calibrated: 1).

R_w is reported but not used. Criteria 2 and 3 limit overconfidence; criterion 2's lower bound also stops a variance that is simply inflated.

## After selection
PP test, kept out of the selection: as in #799, passes if every with-K KS p-value (q and t_c, SNR ~20 and ~24) is at least 0.01.

## If nothing passes by 11 December
Take the accurate-target candidate that passes criterion 1 and fails the fewest of 2 and 3, and report the failures in the paper. Earlier models are not eligible, because of their targets.

## How the thresholds were set
They were chosen knowing how the earlier models behave, and those would fail: the scaled-noise model with the profile (inaccurate targets), on previously used q values, gives worst mismatch 5.3e-5, 81% of samples within 2 sigma, and projected means of 11.5 (signal) and 2.7-3.3 (other directions). The thresholds are judgement calls, open to change before approval and not after.
