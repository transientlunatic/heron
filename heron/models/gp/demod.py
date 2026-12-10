"""
Demodulated-residual GP surrogate.

Like `DeltaGPSurrogate`, the GP does not model the waveform itself: a
cheap, exactly-evaluable *reference approximant* (normally IMRPhenomXAS) is
generated at predict time, and two GPs fit only the residual between the
training oracle (e.g. IMRPhenomD) and that reference. The difference from
`DeltaGPSurrogate` is the *representation* of that residual.

`DeltaGPSurrogate` decomposes the residual into (delta-log-amplitude,
delta-phase) and reconstructs strain through exp/cos/sin, so its covariance
is only a first-order (delta-method) approximation. `DemodGPSurrogate`
instead **heterodynes** (demodulates) the complex strain residual by the
reference phase:

    z(t) = (h_D(t) - h_XAS(t)) * exp(+i Phi_ref(t))
         ~= A_XAS(t) * (delta(t) - i * deltaPhi(t))

Multiplying by e^{+i Phi_ref} rotates out the carrier oscillation, leaving
Re(z), Im(z) *smooth and non-oscillatory* -- and, unlike the phase-amplitude
decomposition, Cartesian and bounded (no log, no phase unwrapping). Two GPs
fit Re(z), Im(z); the strain is reconstructed as

    h_plus_res  = Re(z) * cos Phi_ref + Im(z) * sin Phi_ref
    h_cross_res = Re(z) * sin Phi_ref - Im(z) * cos Phi_ref
    h_plus  = h_XAS_plus  + h_plus_res
    h_cross = h_XAS_cross + h_cross_res

which is **linear** in the GP outputs, so the plus/cross covariance is an
*exact* congruence of the (independent) Re/Im GP covariances -- not the
delta-method approximation `DeltaGPSurrogate`/`PhaseAmplitudeGPSurrogate`
use. Phi_ref is the reference approximant's phase minus a constant
`phase_correction` (the phi_ref/f_ref convention offset between the
reference and oracle approximant families -- the same constant
`LALApproximantPlusMean`/`CrossMean` apply, see mean.py). This is the
standard relative-binning / heterodyned-likelihood transform, applied here
to the GP target rather than the likelihood.

Empirically (dense30, IMRPhenomD oracle / IMRPhenomXAS reference) this gives
the lowest mismatch of the three residual representations (~1e-5, vs
exact-XAS ~3e-3 and phase-amplitude ~8e-5), because de-oscillated targets let
the mass-ratio kernel train off its lengthscale floor. Caveat: because the
targets are so smooth, the GPs interpolate the training nodes very
confidently and the returned covariance K under-reports the true
between-node bias -- fine for point-estimate PE at realistic SNR (surrogate
error << statistical width) but not a calibrated uncertainty at high SNR.
See CLAUDE.md / the `exact_xas_mismatch_residual` memory.

Implementation: a `DemodGPSurrogate` composes one inner `ExactGPSurrogate`
whose "plus"/"cross" channels ARE the Re(z)/Im(z) GPs (ZeroMean), reusing
all of its training / float64-predict / Cholesky machinery, plus a reference
approximant evaluator (delta.py's `_ApproximantEvaluator`, which accepts a
registry name or any `time_domain` object and decomposes phase on the dense
native grid, immune to sparse-sample unwrap aliasing). Only mass_ratio and
time are modelled; total_mass/distance are handled by the same rescaling the
other surrogates use.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

from ..base import WaveformSurrogate
from ...types import Waveform, WaveformDict
from ..warping import (
    get_warping,
    SimpleWarping,
    ChirpTimeWarping,
    MassRatioChirpTimeWarping,
)
from .exact import ExactGPSurrogate
from .delta import _ApproximantEvaluator

from .checkpoint import (
    check_hyperparameters,
    environment_versions,
    hyperparameter_summary,
    load_gp_state,
)

logger = logging.getLogger("heron.models.gp.demod")


class DemodGPSurrogate(WaveformSurrogate):
    """Demodulated-residual GP waveform surrogate.

    Fits two GPs to the real/imaginary parts of the strain residual between
    an oracle approximant (the training data) and a reference approximant,
    heterodyned by the reference phase so the targets are smooth. The
    reference is evaluated exactly at predict time and the residual added
    back with exact (linear) covariance propagation. See the module
    docstring for the mathematics and motivation.

    Parameters mirror `ExactGPSurrogate` (the inner Re/Im engine), plus:

    base_approximant : str or approximant instance
        The reference model, generated exactly and heterodyned against.
        A string is resolved from `heron.models.lalsimulation`; any object
        with the ``time_domain`` interface is accepted directly. Normally
        ``"IMRPhenomXAS"``.
    oracle_approximant : str or None
        Name of the approximant that produced the training data. Used only
        to auto-compute ``phase_correction`` when it is not given (needs
        both this and ``base_approximant`` to be registry names). Metadata
        otherwise.
    phase_correction : float or None
        Constant phase offset (radians) subtracted from the reference phase
        before heterodyning, absorbing the phi_ref/f_ref convention
        difference between the reference and oracle approximant families
        (e.g. IMRPhenomXAS vs IMRPhenomD ~ -2.15 rad). If None, computed via
        `heron.models.gp.mean.compute_phase_correction` when both
        approximants are registry names, else 0.0.
    f_low : float
        Low-frequency cutoff for reference-waveform generation; match the
        training data's ``f_min``.
    covariance_inflation : float
        Scalar multiplier applied to the returned plus/cross covariance
        (default 1.0 = the bare GP posterior). The smooth demod targets make
        the raw K a severe under-estimate of the true surrogate error; set
        this (via `scripts/calibrate_demod_k.py`) to recalibrate K to a
        trustworthy uncertainty for coverage/PP-plot work. Never affects the
        mean.
    amplitude_normalise : bool
        Fit the GPs to the amplitude-normalised residual
        ``z / a(q, t) = delta - i*deltaPhi`` (relative amplitude and phase
        error) rather than ``z``, with ``a`` the reference amplitude floored at
        ``amp_floor_rel`` times its per-q peak. A stationary prior on ``z``
        asserts equal uncertainty at every time although the residual scales
        with the signal (~100x from early inspiral to merger), so the latent
        variance is far too large in the inspiral and too small at merger.
        Prediction multiplies the mean by ``a`` and the variance by ``a**2``
        (still an exact linear congruence). Changes the trained target.
    amp_floor_rel : float
        Floor on ``a`` relative to the per-q peak reference amplitude, so the
        division is well-behaved where the reference decays (ringdown).
    envelope_smoothness : float
        Weight of the second-difference roughness penalty on the envelope's
        log-scale knots in the training loss (training only, not persisted).
    objective : str
        ``"mll"`` (marginal likelihood) or ``"loo"`` (leave-one-mass-ratio-out
        predictive likelihood); training-only, not persisted.
    q_warping : str or None
        Fixed monotone warp of the mass-ratio kernel distance (``"eta"`` =
        symmetric mass ratio), so the q-lengthscale is shorter at low q.
    q_envelope_knots : int
        Knots of an optional learned outputscale Q(q) over the first input
        (needs ``envelope_knots``).
    envelope_knots : int
        If > 0, the inner GPs use a learned time envelope s(t) (piecewise-linear
        log s through this many knots) multiplying the kernel amplitude,
        fitted by marginal likelihood. This lets the prior variance follow how
        the residual actually varies in time (see
        :class:`~heron.models.gp.kernels.TimeEnvelope`). 0 = stationary.
    envelope_noise : {"scaled", "flat"}
        With an envelope: ``"scaled"`` (default) makes the observation noise
        sigma^2 s(t)^2 as well; ``"flat"`` keeps it constant, which is how
        checkpoints saved without this setting behave.
    """

    def __init__(
        self,
        train_x: torch.Tensor,
        train_y_plus: torch.Tensor,
        train_y_cross: torch.Tensor,
        base_approximant="IMRPhenomXAS",
        oracle_approximant: str | None = "IMRPhenomD",
        phase_correction: float | None = None,
        warping: str = "chirp",
        nu: float = 2.5,
        output_scale: float = 1e27,
        device: str = "cpu",
        total_mass: float = 60.0,
        distance: float = 100.0,
        f_low: float = 20.0,
        training_iterations: int = 200,
        optimizer: str = "lbfgs",
        lr: float | None = None,
        ls_min_time: float = 0.0005,
        ls_min_q: float = 0.0005,
        noise_floor_rel: float = 1e-6,
        cholesky_size: int = 2000,
        covariance_inflation: float = 1.0,
        amplitude_normalise: bool = False,
        amp_floor_rel: float = 1e-3,
        envelope_knots: int = 0,
        q_envelope_knots: int = 0,
        q_warping: str | None = None,
        envelope_smoothness: float = 1e-3,
        objective: str = "mll",
        envelope_noise: str = "scaled",
    ):
        self._device = torch.device(device)
        self.output_scale = output_scale
        self.amplitude_normalise = bool(amplitude_normalise)
        self.amp_floor_rel = float(amp_floor_rel)
        self._amp_peak_cache: dict[float, float] = {}
        self.nu = nu
        self.mass_factor = total_mass
        self.distance_factor = distance
        self.f_low = f_low
        self.ls_min_time = ls_min_time
        self.ls_min_q = ls_min_q
        self.noise_floor_rel = noise_floor_rel
        self.cholesky_size = cholesky_size
        # Scalar recalibration of the returned covariance. The demod GPs
        # interpolate the smooth Re/Im targets very confidently, so the raw
        # posterior K under-reports the true between-node surrogate error by
        # orders of magnitude (var/err^2 ~ 1e-17 on dense30). Left at 1.0 the
        # reported K is the bare GP posterior (tiny, K << C -- this is what
        # gives log-det-bias-free point-estimate PE); set >1 (via
        # scripts/calibrate_demod_k.py) to inflate K to a trustworthy
        # uncertainty for coverage/PP-plot work. Applied only to the returned
        # covariance, never to the mean.
        self.covariance_inflation = float(covariance_inflation)

        if isinstance(warping, str):
            self.warping = get_warping(warping)
        else:
            self.warping = warping

        # Reference approximant evaluator (native-grid logA/phase; accepts a
        # registry name or an instance stub).
        self._base_name = (
            base_approximant if isinstance(base_approximant, str)
            else type(base_approximant).__name__
        )
        self._oracle_name = oracle_approximant
        self._ref = _ApproximantEvaluator(
            base_approximant, total_mass=total_mass, distance=distance, f_low=f_low
        )

        self.phase_correction = self._resolve_phase_correction(
            phase_correction, base_approximant, oracle_approximant,
            total_mass, distance, f_low,
        )

        # Raw oracle strain retained for checkpointing; the demod targets are
        # re-derived deterministically on load (same pattern as the other GP
        # surrogates).
        self._train_x_raw = train_x.clone()
        self._train_y_plus_raw = train_y_plus.clone()
        self._train_y_cross_raw = train_y_cross.clone()

        # Demodulated targets at the (physical) training coordinates.
        q_np = train_x[:, 0].detach().cpu().numpy().astype(np.float64)
        t_np = train_x[:, -1].detach().cpu().numpy().astype(np.float64)
        Dp = train_y_plus.detach().cpu().numpy().astype(np.float64)
        Dc = train_y_cross.detach().cpu().numpy().astype(np.float64)
        hXp, hXc, cosP, sinP = self._reference(q_np, t_np)
        rp = Dp - hXp
        rc = Dc - hXc
        re_z = rp * cosP + rc * sinP
        im_z = rp * sinP - rc * cosP
        inner_scale = output_scale
        if self.amplitude_normalise:
            amp = self._amplitude(q_np, t_np)
            re_z = re_z / amp
            im_z = im_z / amp
            # z/a is dimensionless and ~1e-3; rescale so the inner GP sees O(1).
            inner_scale = 1.0 / float(np.std(np.concatenate([re_z, im_z])))
        logger.info(
            "Demod targets: |D-XAS_plus| median %.3g, Re(z) std %.3g, Im(z) std %.3g "
            "(reference=%s, phase_correction=%.4f rad)",
            float(np.median(np.abs(rp))), float(re_z.std()), float(im_z.std()),
            self._base_name, self.phase_correction,
        )

        # Inner engine: the "plus"/"cross" channels are Re(z)/Im(z). Fitting
        # small, smooth residuals -- ZeroMean, output_scale rescales them the
        # same way it rescales raw strain for ExactGPSurrogate.
        self._gp = ExactGPSurrogate(
            train_x=train_x,
            train_y_plus=torch.tensor(re_z, dtype=torch.float32),
            train_y_cross=torch.tensor(im_z, dtype=torch.float32),
            warping=self.warping,
            nu=nu,
            output_scale=inner_scale,
            device=device,
            mean_module=None,
            total_mass=total_mass,
            distance=distance,
            training_iterations=training_iterations,
            optimizer=optimizer,
            lr=lr,
            ls_min_time=ls_min_time,
            ls_min_q=ls_min_q,
            noise_floor_rel=noise_floor_rel,
            cholesky_size=cholesky_size,
            envelope_knots=envelope_knots,
            q_envelope_knots=q_envelope_knots,
            q_warping=q_warping,
            envelope_smoothness=envelope_smoothness,
            objective=objective,
            envelope_noise=envelope_noise,
        )

    # -- reference / phase-correction helpers ------------------------------

    def _resolve_phase_correction(
        self, phase_correction, base_approximant, oracle_approximant,
        total_mass, distance, f_low,
    ) -> float:
        if phase_correction is not None:
            return float(phase_correction)
        if isinstance(base_approximant, str) and isinstance(oracle_approximant, str):
            from .mean import compute_phase_correction

            c = compute_phase_correction(
                mean_approximant=base_approximant,
                target_approximant=oracle_approximant,
                total_mass=total_mass, distance=distance, f_low=f_low,
            )
            logger.info(
                "Computed phase_correction %.4f rad (reference=%s vs oracle=%s)",
                c, base_approximant, oracle_approximant,
            )
            return float(c)
        logger.warning(
            "phase_correction not given and base/oracle are not both registry "
            "names; defaulting to 0.0 rad."
        )
        return 0.0

    def _reference(self, q_col: np.ndarray, t_col: np.ndarray):
        """Reference plus/cross strain and heterodyne cos/sin at physical
        (mass_ratio, time) points, at the reference distance.

        cos/sin come straight from the reference phase (minus
        ``phase_correction``); strain is zeroed outside each mass ratio's
        native support (raw strain decays there, unlike the phase, which is
        only used to multiply the near-zero out-of-support residual).
        Returns ``(h_plus, h_cross, cos, sin)`` as float64 arrays.
        """
        q_col = np.asarray(q_col, dtype=np.float64)
        t_col = np.asarray(t_col, dtype=np.float64)
        hXp = np.zeros_like(t_col)
        hXc = np.zeros_like(t_col)
        cosP = np.ones_like(t_col)
        sinP = np.zeros_like(t_col)
        for qv in np.unique(q_col):
            m = q_col == qv
            log_amp, phase = self._ref.log_amplitude_phase(qv, t_col[m])
            t0, t1 = self._ref.support(qv)
            in_sup = (t_col[m] >= t0) & (t_col[m] <= t1)
            corrected = phase - self.phase_correction
            c = np.cos(corrected)
            s = np.sin(corrected)
            amp = np.exp(log_amp)
            cosP[m] = c
            sinP[m] = s
            hXp[m] = np.where(in_sup, amp * c, 0.0)
            hXc[m] = np.where(in_sup, amp * s, 0.0)
        return hXp, hXc, cosP, sinP

    def _amplitude(self, q_col: np.ndarray, t_col: np.ndarray) -> np.ndarray:
        """Floored reference amplitude a(q, t) at the reference mass/distance.

        The floor is ``amp_floor_rel`` times the per-q peak amplitude over the
        native support, so ``z / a`` stays bounded through the ringdown.
        """
        q_col = np.asarray(q_col, dtype=np.float64)
        t_col = np.asarray(t_col, dtype=np.float64)
        out = np.empty_like(t_col)
        for qv in np.unique(q_col):
            m = q_col == qv
            key = float(qv)
            if key not in self._amp_peak_cache:
                t0, t1 = self._ref.support(qv)
                log_amp, _ = self._ref.log_amplitude_phase(qv, np.linspace(t0, t1, 8192))
                self._amp_peak_cache[key] = float(np.exp(log_amp).max())
            log_amp, _ = self._ref.log_amplitude_phase(qv, t_col[m])
            out[m] = np.maximum(np.exp(log_amp), self.amp_floor_rel * self._amp_peak_cache[key])
        return out

    # -- prediction --------------------------------------------------------

    def predict(self, parameters: dict, covariance: str = "full") -> WaveformDict:
        """Generate waveform with (exact-linear) systematics uncertainty.

        Same interface as the other surrogates: ``parameters`` must contain
        'mass_ratio' and 'time' (dict with lower/upper/number) or 'times'
        (array). Optional: 'total_mass', 'luminosity_distance'.

        ``covariance`` selects how much of the predictive covariance to return
        (see :meth:`ExactGPSurrogate.predict`): ``"full"`` (dense N×N),
        ``"diagonal"`` (per-sample variance only — the diagonal congruence of
        the Re/Im variances, no N×N matrix or outer products formed) or
        ``"none"`` (mean only). The marginal likelihood uses only the diagonal,
        so ``"diagonal"`` is the cheap PE path.
        """
        if covariance not in ("full", "diagonal", "none"):
            raise ValueError(
                f"covariance must be 'full', 'diagonal' or 'none'; got {covariance!r}"
            )
        mass_ratio = float(parameters["mass_ratio"])
        distance = parameters.get("luminosity_distance", self.distance_factor)
        distance_factor = distance / self.distance_factor

        # Predict Re(z)/Im(z) at the reference distance (strip distance so the
        # inner surrogate does not also apply it -- distance is handled once,
        # below, uniformly across reference + residual).
        inner_params = {
            k: v for k, v in parameters.items() if k != "luminosity_distance"
        }
        wf = self._gp.predict(inner_params, covariance=covariance)
        re_z = wf["plus"].data
        im_z = wf["cross"].data
        times_np = wf["plus"].times

        # Reference at the same physical times.
        q_arr = np.full(len(times_np), mass_ratio, dtype=np.float64)
        hXp, hXc, cosP, sinP = self._reference(q_arr, times_np)
        amp = self._amplitude(q_arr, times_np) if self.amplitude_normalise else None
        if amp is not None:
            re_z = re_z * amp
            im_z = im_z * amp

        # The inner GP already scales Re/Im(z) (and their variances) by the
        # total-mass amplitude factor M/M_ref; the reference strain needs the
        # same factor (strain scales as M/D).
        m_amp = float(parameters.get("total_mass", self.mass_factor)) / self.mass_factor
        h_plus = (m_amp * hXp + re_z * cosP + im_z * sinP) / distance_factor
        h_cross = (m_amp * hXc + re_z * sinP - im_z * cosP) / distance_factor

        output = WaveformDict(
            parameters={
                k: v for k, v in parameters.items() if k not in ("time", "times")
            }
        )
        infl = self.covariance_inflation

        if covariance == "full":
            # Exact linear covariance propagation. Re(z), Im(z) are independent
            # GPs (zero cross-covariance), so only the auto-covariances appear:
            #   Cov(h_plus)  = C C^T . cov_re + S S^T . cov_im
            #   Cov(h_cross) = S S^T . cov_re + C C^T . cov_im
            # with C=cos, S=sin (outer products). The reference is exact and
            # adds no covariance.
            cov_re = wf["plus"].covariance
            cov_im = wf["cross"].covariance
            if amp is not None:
                aa = np.outer(amp, amp)
                cov_re = aa * cov_re
                cov_im = aa * cov_im
            cc = np.outer(cosP, cosP)
            ss = np.outer(sinP, sinP)
            cov_plus = infl * (cc * cov_re + ss * cov_im) / distance_factor**2
            cov_cross = infl * (ss * cov_re + cc * cov_im) / distance_factor**2
            output["plus"] = Waveform(data=h_plus, times=times_np, covariance=cov_plus)
            output["cross"] = Waveform(data=h_cross, times=times_np, covariance=cov_cross)
        elif covariance == "diagonal":
            # The diagonal of the exact congruence above: diag(C C^T . cov_re)
            # = cos² . diag(cov_re) = cos² . var_re, etc. — O(N), no N×N.
            var_re = wf["plus"].variance
            var_im = wf["cross"].variance
            if amp is not None:
                var_re = amp**2 * var_re
                var_im = amp**2 * var_im
            var_plus = infl * (cosP**2 * var_re + sinP**2 * var_im) / distance_factor**2
            var_cross = infl * (sinP**2 * var_re + cosP**2 * var_im) / distance_factor**2
            output["plus"] = Waveform(data=h_plus, times=times_np, variance=var_plus)
            output["cross"] = Waveform(data=h_cross, times=times_np, variance=var_cross)
        else:  # "none"
            output["plus"] = Waveform(data=h_plus, times=times_np)
            output["cross"] = Waveform(data=h_cross, times=times_np)
        return output

    def calibrate_residual_variance(self, n_bins: int = 20) -> dict:
        """Calibrate the inner Re/Im GP's residual-variance profile (see
        :meth:`ExactGPSurrogate.calibrate_residual_variance`). It propagates to
        the strain variance through the same cos/sin congruence as the latent
        variance."""
        return self._gp.calibrate_residual_variance(n_bins=n_bins)

    @property
    def variance_grid(self) -> int | None:
        """Coarse-grid size for the inner GP's diagonal variance (runtime only;
        see :meth:`ExactGPSurrogate._latent_variance`)."""
        return self._gp.variance_grid

    @variance_grid.setter
    def variance_grid(self, value: int | None) -> None:
        self._gp.variance_grid = value

    def training_time_bounds(self, parameters: dict) -> tuple[float, float]:
        """Training time window of the inner Re/Im GP (see
        :meth:`ExactGPSurrogate.training_time_bounds`)."""
        return self._gp.training_time_bounds(parameters)

    # -- diagonal-variance helpers (for the marginal likelihood) -----------

    def _strain_diag_from_inner(self, inner_var: dict, inner_params: dict,
                                mass_ratio: float) -> dict:
        """Congrue inner Re/Im diagonal variances to plus/cross strain variance.

        ``var_plus = cos²·var_re + sin²·var_im``, ``var_cross = sin²·var_re +
        cos²·var_im`` (the diagonal of the exact linear covariance congruence
        in :meth:`predict`), at the reference distance — projection applies the
        distance scaling, matching :meth:`ExactGPSurrogate.envelope_covariance_diagonal`.
        """
        var_re = inner_var["plus"]
        var_im = inner_var["cross"]
        _, times_np, _ = self._gp._build_eval_points(inner_params)
        q_arr = np.full(len(times_np), mass_ratio, dtype=np.float64)
        _, _, cosP, sinP = self._reference(q_arr, times_np)
        if self.amplitude_normalise:
            a2 = self._amplitude(q_arr, times_np) ** 2
            var_re = a2 * var_re
            var_im = a2 * var_im
        infl = self.covariance_inflation
        return {
            "plus": infl * (cosP**2 * var_re + sinP**2 * var_im),
            "cross": infl * (sinP**2 * var_re + cosP**2 * var_im),
        }

    def covariance_diagonal(self, parameters: dict) -> dict:
        """Per-polarisation diagonal predictive variance (reference distance).

        Returns ``{'plus': (N,), 'cross': (N,)}`` without forming any N×N
        matrix — the cheap variance the marginal likelihood actually consumes.
        """
        inner_params = {
            k: v for k, v in parameters.items() if k != "luminosity_distance"
        }
        inner_var = self._gp._covariance_diag(inner_params)
        return self._strain_diag_from_inner(
            inner_var, inner_params, float(parameters["mass_ratio"])
        )

    def envelope_covariance_diagonal(
        self, parameters: dict, offsets, offset_param: str = "mass_ratio",
    ) -> dict:
        """Grid-snap-suppressed diagonal variance for plus/cross.

        Envelopes the inner Re/Im GP variance over the ``offset_param`` offsets
        (where the training-grid-periodic dip lives) and congrues the result to
        strain variance with the query point's smooth reference cos/sin. See
        ``k_smoothing_offsets`` in :class:`heron.gw_likelihood.GWLikelihood`.
        """
        inner_params = {
            k: v for k, v in parameters.items() if k != "luminosity_distance"
        }
        inner_env = self._gp.envelope_covariance_diagonal(
            inner_params, offsets, offset_param,
        )
        return self._strain_diag_from_inner(
            inner_env, inner_params, float(parameters["mass_ratio"])
        )

    # -- persistence -------------------------------------------------------

    def _warping_config(self) -> dict:
        warping = self.warping
        if isinstance(warping, SimpleWarping):
            return {"type": "simple", "scale": warping.scale}
        if isinstance(warping, MassRatioChirpTimeWarping):
            return {
                "type": "chirp_adaptive",
                "alpha": warping.alpha,
                "t_ref": warping.t_ref,
                "ref_mass_ratio": warping.ref_mass_ratio,
            }
        if isinstance(warping, ChirpTimeWarping):
            return {"type": "chirp", "alpha": warping.alpha, "t_ref": warping.t_ref}
        return {"type": str(type(warping).__name__)}

    def _base_is_registry(self) -> bool:
        """Whether the reference approximant resolves from the LAL registry."""
        from heron.models import lalsimulation as lalsim_models

        return hasattr(lalsim_models, self._base_name)

    def __getstate__(self):
        """Pickle via the checkpoint format -- see
        ``ExactGPSurrogate.__getstate__`` for why (GPyTorch prior closures +
        the reference approximant's SWIG ``lal.Dict`` don't survive a normal
        pickle). Unblocks ``n_pool`` process parallelism for the recommended
        PE model.
        """
        import io

        buf = io.BytesIO()
        self.save(buf)
        state = {"_heron_checkpoint": buf.getvalue(), "_device": str(self._device)}
        # A non-registry reference (e.g. a test stub) is recorded by class name
        # in the checkpoint and load() can't re-resolve it -- carry the live
        # instance so __setstate__ can pass it back through load(). (A registry
        # reference is skipped: load() rebuilds it by name, and this also avoids
        # pickling the generator's lal.Dict.)
        gen = self._ref._generator
        if gen is not None and not self._base_is_registry():
            state["_base_instance"] = gen
        return state

    def __setstate__(self, state):
        import io

        obj = type(self).load(
            io.BytesIO(state["_heron_checkpoint"]),
            device=state.get("_device", "cpu"),
            base_approximant=state.get("_base_instance"),
        )
        self.__dict__.update(obj.__dict__)

    def fit_scale_fields_loo(self, iterations: int = 30):
        """Refit the amplitude fields against the leave-one-mass-ratio-out likelihood."""
        return self._gp.fit_scale_fields_loo(iterations)

    def save(self, path: str | Path) -> None:
        """Save checkpoint.

        The reference approximant is recorded by name; the demod targets are
        re-derived on load from the stored raw oracle strain and the rebuilt
        reference (with the stored ``phase_correction``, so no recompute).
        """
        import datetime
        from heron import __version__ as heron_version

        checkpoint = {
            "format_version": 1,
            "heron_version": heron_version,
            "model_class": type(self).__name__,
            "saved_at": datetime.datetime.utcnow().isoformat() + "Z",
            "parameter_names": self.parameter_names,
            "hyperparameters": {
                name: hyperparameter_summary(model)
                for name, model in self._gp.models.items()
            },
            "environment": environment_versions(),
            "model_states": {
                name: model.state_dict()
                for name, model in self._gp.models.items()
            },
            "residual_profile": self._gp.residual_profile,
            "base_approximant": self._base_name,
            "oracle_approximant": self._oracle_name,
            "phase_correction": self.phase_correction,
            "f_low": self.f_low,
            "train_x": self._train_x_raw.cpu(),
            "train_y_plus": self._train_y_plus_raw.cpu(),
            "train_y_cross": self._train_y_cross_raw.cpu(),
            "mass_factor": self.mass_factor,
            "distance_factor": self.distance_factor,
            "output_scale": self.output_scale,
            "nu": self.nu,
            "warping": self._warping_config(),
            "ls_min_time": self.ls_min_time,
            "ls_min_q": self.ls_min_q,
            "noise_floor_rel": self.noise_floor_rel,
            "cholesky_size": self.cholesky_size,
            "covariance_inflation": self.covariance_inflation,
            "amplitude_normalise": self.amplitude_normalise,
            "amp_floor_rel": self.amp_floor_rel,
            "envelope_knots": self._gp.envelope_knots,
            "q_envelope_knots": self._gp.q_envelope_knots,
            "envelope_noise": self._gp.envelope_noise,
            "q_warping": self._gp.q_warping,
        }
        torch.save(checkpoint, path)
        logger.info(f"Saved checkpoint to {path} (heron {heron_version})")

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: str = "cpu",
        base_approximant=None,
    ) -> "DemodGPSurrogate":
        """Load a pre-trained model from checkpoint.

        Parameters
        ----------
        base_approximant : optional
            Override for the checkpoint's recorded reference approximant
            name -- pass an instance when it is not resolvable from
            `heron.models.lalsimulation` (e.g. a test stub).
        """
        checkpoint = torch.load(path, map_location=device, weights_only=False)

        saved_class = checkpoint.get("model_class")
        if saved_class is not None and saved_class != cls.__name__:
            logger.warning(
                f"Checkpoint was saved by {saved_class} but is being loaded by {cls.__name__}"
            )
        saved_heron = checkpoint.get("heron_version")
        if saved_heron is not None:
            logger.info(
                f"Checkpoint saved with heron {saved_heron} "
                f"on {checkpoint.get('saved_at', 'unknown date')}"
            )

        warp_cfg = checkpoint["warping"]
        warping_obj = get_warping(
            warp_cfg["type"],
            **{k: v for k, v in warp_cfg.items() if k != "type"},
        )

        instance = cls(
            train_x=checkpoint["train_x"],
            train_y_plus=checkpoint["train_y_plus"],
            train_y_cross=checkpoint["train_y_cross"],
            base_approximant=(
                base_approximant if base_approximant is not None
                else checkpoint["base_approximant"]
            ),
            oracle_approximant=checkpoint.get("oracle_approximant"),
            phase_correction=checkpoint.get("phase_correction", 0.0),
            warping=warping_obj,
            nu=checkpoint["nu"],
            output_scale=checkpoint["output_scale"],
            device=device,
            total_mass=checkpoint["mass_factor"],
            distance=checkpoint["distance_factor"],
            f_low=checkpoint.get("f_low", 20.0),
            training_iterations=0,
            ls_min_time=checkpoint.get("ls_min_time", 0.0005),
            ls_min_q=checkpoint.get("ls_min_q", 0.0005),
            noise_floor_rel=checkpoint.get("noise_floor_rel", 1e-6),
            cholesky_size=checkpoint.get("cholesky_size", 2000),
            covariance_inflation=checkpoint.get("covariance_inflation", 1.0),
            amplitude_normalise=checkpoint.get("amplitude_normalise", False),
            amp_floor_rel=checkpoint.get("amp_floor_rel", 1e-3),
            envelope_knots=checkpoint.get("envelope_knots", 0),
            q_envelope_knots=checkpoint.get("q_envelope_knots", 0),
            # Absent in checkpoints trained before the noise was actually
            # scaled: they must keep predicting with flat noise.
            envelope_noise=checkpoint.get("envelope_noise", "flat"),
            q_warping=checkpoint.get("q_warping"),
        )

        for name, state in checkpoint["model_states"].items():
            load_gp_state(
                instance._gp.models[name], state, name=f"{cls.__name__}.{name}"
            )
            check_hyperparameters(
                instance._gp.models[name],
                (checkpoint.get("hyperparameters") or {}).get(name),
                name=f"{cls.__name__}.{name}",
            )
            instance._gp.models[name].eval()
            instance._gp.models[name].likelihood.eval()
        instance._gp._predict_models = None  # invalidate float64 predict cache
        instance._gp.residual_profile = checkpoint.get("residual_profile")

        logger.info(f"Loaded checkpoint from {path}")
        return instance

    # -- interface ---------------------------------------------------------

    @property
    def parameter_names(self) -> list[str]:
        return ["mass_ratio"]

    @property
    def parameter_bounds(self) -> dict[str, tuple[float, float]]:
        q_vals = self._train_x_raw[:, 0]
        return {"mass_ratio": (float(q_vals.min()), float(q_vals.max()))}
