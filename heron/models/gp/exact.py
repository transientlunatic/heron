"""
Exact Gaussian Process surrogate model with Matern kernels.

This is the core Heron surrogate: a GPyTorch ExactGP that interpolates
gravitational waveforms in (parameter, warped-time) space, returning
full covariance matrices alongside mean predictions.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
import gpytorch

from ..base import WaveformSurrogate
from ...types import Waveform, WaveformDict
from ..warping import get_warping, SimpleWarping, ChirpTimeWarping, MassRatioChirpTimeWarping
from .kernels import (
    NonstationaryMaternKernel,
    build_additive_floor_kernel,
    WarpedMaternKernel,
    Q_WARP_FUNCTIONS,
    TimeEnvelope,
    EnvelopeKernel,
    EnvelopeNoise,
)

from .checkpoint import (
    check_hyperparameters,
    environment_versions,
    hyperparameter_summary,
    load_gp_state,
)

logger = logging.getLogger("heron.models.gp.exact")


class _ExactGPModel(gpytorch.models.ExactGP):
    """Low-level GPyTorch ExactGP with product Matern kernel.

    Parameters
    ----------
    train_x : Tensor, shape (N, D)
    train_y : Tensor, shape (N,)
    mean_module : gpytorch.means.Mean
        Mean function (default: ZeroMean).
    nu : float
        Matern smoothness parameter (1.5 or 2.5).
    """

    def __init__(
        self,
        train_x: torch.Tensor,
        train_y: torch.Tensor,
        mean_module: gpytorch.means.Mean | None = None,
        nu: float = 2.5,
        ls_min_per_dim: list[float] | None = None,
        noise_floor_rel: float = 1e-6,
        merger_kernel: bool = False,
        ls_min_time_merger: float | None = None,
        merger_center: float = 0.0,
        merger_width_init: float | None = None,
        q_floor_kernel: bool = False,
        q_floor_lengthscale: float | None = None,
        q_floor_outputscale_min: float = 0.05,
        q_floor_outputscale_init: float | None = None,
        q_warping: str | None = None,
        envelope_knots: int = 0,
        q_envelope_knots: int = 0,
        envelope_noise: str = "scaled",
    ):
        import math
        from gpytorch.priors import LogNormalPrior

        # All data-driven scales (noise floor, outputscale/noise init) must
        # come from the variance of what the GP actually models: the
        # RESIDUAL y - mean(x), not the raw target. With an accurate mean
        # (e.g. a full-IMR approximant mean, residual ~0.1 rad on a ~140 rad
        # phase target) using var(y) put the noise floor ~5 orders of
        # magnitude above the entire residual, forcing the GP to explain
        # its whole signal as observation noise and predict ≈ the bare mean.
        if mean_module is not None:
            with torch.no_grad():
                y_var = float((train_y - mean_module(train_x)).var())
        else:
            y_var = float(train_y.var())
        # Hard floor on noise: prevents ill-conditioning when training points
        # are highly correlated (ls >> spacing). When ls_min_time > training
        # spacing the kernel matrix is nearly rank-deficient; noise_floor_rel
        # controls the minimum noise / y_var so CG converges. Using the latent
        # GP for K means this noise does NOT inflate the surrogate uncertainty.
        noise_floor = max(noise_floor_rel * y_var, 1e-10)
        likelihood = gpytorch.likelihoods.GaussianLikelihood(
            noise_constraint=gpytorch.constraints.GreaterThan(noise_floor),
        )
        super().__init__(train_x, train_y, likelihood)
        self.train_x = train_x
        self.train_y = train_y
        self.mean_module = mean_module or gpytorch.means.ZeroMean()

        n_dims = train_x.shape[1]
        time_dim = n_dims - 1
        kernels = []
        for dim in range(n_dims):
            ls_min = ls_min_per_dim[dim] if ls_min_per_dim is not None else 0.0005
            data_range = float(train_x[:, dim].max() - train_x[:, dim].min())
            init_ls = max(data_range / 4.0, ls_min) if data_range > 0 else 1.0

            if merger_kernel and dim == time_dim:
                # Merger/ringdown is a fast transient right after the long,
                # slowly-varying inspiral — a single stationary lengthscale
                # can't represent both (see CLAUDE.md merger/ringdown notes).
                # Let the time lengthscale itself shrink smoothly around
                # merger instead of relying on the time-warp shape alone.
                ls_min_near = ls_min_time_merger if ls_min_time_merger is not None else ls_min
                init_ls_near = max(ls_min_near * 4.0, ls_min_near)
                width_init = merger_width_init if merger_width_init is not None else max(init_ls_near, ls_min_near * 4.0)
                # `center` (the transition location) is fixed, not learned
                # — see NonstationaryMaternKernel's docstring for why: t=0
                # is the exact, known physical merger time for every
                # warping in this codebase, and letting L-BFGS learn it
                # instead was tried twice (bounded to the data range, then
                # to +-20*width with an informative prior) and both still
                # collapsed to the edge of whatever range was allowed,
                # confirmed on real N=2000 training data. `width` is
                # bounded on both sides for the same reason: floored
                # against collapsing to a hard step, capped against
                # expanding to cover the whole inspiral instead of just
                # merger/ringdown.
                min_width = max(width_init / 4.0, ls_min_near)
                max_width = width_init * 3.0
                k = NonstationaryMaternKernel(
                    nu=nu,
                    active_dims=[dim],
                    ls_min_far=ls_min,
                    ls_min_near=ls_min_near,
                    min_width=min_width,
                    max_width=max_width,
                    init_ls_far=init_ls,
                    init_ls_near=init_ls_near,
                    center=merger_center,
                    init_width=width_init,
                )
                k.register_prior(
                    "lengthscale_far_prior",
                    LogNormalPrior(loc=math.log(init_ls), scale=1.0),
                    "lengthscale_far",
                )
                k.register_prior(
                    "lengthscale_near_prior",
                    LogNormalPrior(loc=math.log(init_ls_near), scale=1.0),
                    "lengthscale_near",
                )
                k.register_prior(
                    "width_prior",
                    LogNormalPrior(loc=math.log(width_init), scale=1.0),
                    "width",
                )
                kernels.append(k)
                continue

            if q_warping is not None and dim != time_dim:
                # Fixed, monotonic warp applied only inside this kernel's
                # own distance computation (WarpedMaternKernel) -- the
                # shared `x` the mean function sees is untouched, so mean
                # functions needing the physical mass ratio (e.g. the
                # LAL-approximant means) need no changes. init_ls/data_range
                # must be computed in WARPED units here, same discipline as
                # ls_min_time being set from the real warped-time spacing
                # rather than the raw physical spacing.
                warp_fn = Q_WARP_FUNCTIONS[q_warping]
                warped_col = warp_fn(train_x[:, dim])
                data_range_w = float(warped_col.max() - warped_col.min())
                init_ls_w = max(data_range_w / 4.0, ls_min) if data_range_w > 0 else 1.0
                k = WarpedMaternKernel(
                    warp_fn=warp_fn,
                    nu=nu,
                    active_dims=[dim],
                    lengthscale_constraint=gpytorch.constraints.GreaterThan(ls_min),
                )
                k.lengthscale = init_ls_w
                k.register_prior(
                    "lengthscale_prior",
                    LogNormalPrior(loc=math.log(init_ls_w), scale=1.0),
                    "lengthscale",
                )
                kernels.append(k)
                continue

            if q_floor_kernel and dim != time_dim:
                # See build_additive_floor_kernel's docstring: the training-
                # grid-periodic collapse of posterior variance near a
                # training node (CLAUDE.md "Log-det bias" notes) is
                # addressed here by adding a fixed-lengthscale, long-range
                # kernel component alongside the usual short one, rather
                # than shortening/lengthening a single shared lengthscale.
                floor_ls = (
                    q_floor_lengthscale if q_floor_lengthscale is not None
                    else max(data_range, 1.0) * 3.0
                )
                k = build_additive_floor_kernel(
                    nu=nu,
                    active_dims=[dim],
                    ls_min=ls_min,
                    init_ls=init_ls,
                    floor_lengthscale=floor_ls,
                    floor_outputscale_min=q_floor_outputscale_min,
                    floor_outputscale_init=q_floor_outputscale_init,
                )
                # Prior on the short component's lengthscale only — same
                # rationale/shape as the plain-Matern case below. k.kernels
                # is the AdditiveKernel's [short, long_scaled] ModuleList.
                k.kernels[0].register_prior(
                    "lengthscale_prior",
                    LogNormalPrior(loc=math.log(init_ls), scale=1.0),
                    "lengthscale",
                )
                kernels.append(k)
                continue

            k = gpytorch.kernels.MaternKernel(
                nu=nu,
                active_dims=[dim],
                lengthscale_constraint=gpytorch.constraints.GreaterThan(ls_min),
            )
            k.lengthscale = init_ls
            # LogNormal prior centred on the initialised lengthscale with
            # σ=1 in log-space. Penalises collapse toward zero (overfitting
            # one mass-ratio grid) and runaway growth (underfitting).
            k.register_prior(
                "lengthscale_prior",
                LogNormalPrior(loc=math.log(init_ls), scale=1.0),
                "lengthscale",
            )
            kernels.append(k)

        product_kernel = kernels[0]
        for k in kernels[1:]:
            product_kernel = product_kernel * k
        if envelope_knots:
            # Learned amplitude envelope s(t): k = s(t)s(t')k0, and noise
            # sigma^2 s(t)^2 if envelope_noise == "scaled", else flat sigma^2.
            envelope = TimeEnvelope(train_x[:, -1], envelope_knots)
            q_envelope = (
                TimeEnvelope(train_x[:, 0], q_envelope_knots, max_log=3.0) if q_envelope_knots else None
            )
            product_kernel = EnvelopeKernel(product_kernel, envelope, q_envelope)
            self.likelihood.noise_covar = EnvelopeNoise(
                envelope, q_envelope, scale=envelope_noise == "scaled",
                noise_constraint=gpytorch.constraints.GreaterThan(noise_floor),
            )
        self.covar_module = gpytorch.kernels.ScaleKernel(product_kernel)

        # Initialise outputscale and noise from data statistics.
        if y_var > 0:
            self.covar_module.outputscale = y_var
            self.likelihood.noise = max(1e-4 * y_var, noise_floor)

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


class ExactGPSurrogate(WaveformSurrogate):
    """Exact GP waveform surrogate with Matern kernels.

    Trains separate GPs for plus and cross polarisations on
    (parameter, warped-time) input space. Returns waveforms with
    full covariance matrices from the GP posterior.

    Parameters
    ----------
    train_x : Tensor, shape (N, D)
        Training input coordinates. Last column is time, preceding
        columns are physical parameters (e.g. mass_ratio).
    train_y_plus, train_y_cross : Tensor, shape (N,)
        Training strain values for each polarisation.
    warping : str or TimeWarping
        Time warping strategy ('chirp', 'simple', or a warping object).
    nu : float
        Matern smoothness (default 2.5).
    output_scale : float
        Rescaling factor for numerical stability (default 1e27).
    device : str
        Torch device ('cpu' or 'cuda').
    mean_module : gpytorch.means.Mean or None
        Custom mean function shared between plus and cross (e.g. PN-based;
        a shared waveform mean is only physically valid for polarisation-
        agnostic means -- a full-approximant mean is NOT, see
        `mean_module_plus`/`mean_module_cross`). None → ZeroMean.
    mean_module_plus, mean_module_cross : gpytorch.means.Mean or None
        Polarisation-specific mean functions (e.g. `LALApproximantPlusMean`/
        `LALApproximantCrossMean`), overriding `mean_module` for that
        polarisation only. A waveform mean is inherently polarisation-
        specific (cross is 90 deg out of phase), unlike the PN means, which
        combine amplitude*cos(phase) identically for both and so can be
        shared via `mean_module`.
    total_mass : float
        Reference total mass used during training (solar masses).
    distance : float
        Reference luminosity distance used during training (Mpc).
    """

    def __init__(
        self,
        train_x: torch.Tensor,
        train_y_plus: torch.Tensor,
        train_y_cross: torch.Tensor,
        warping: str = "chirp",
        nu: float = 2.5,
        output_scale: float = 1e27,
        device: str = "cpu",
        mean_module: gpytorch.means.Mean | None = None,
        mean_module_plus: gpytorch.means.Mean | None = None,
        mean_module_cross: gpytorch.means.Mean | None = None,
        total_mass: float = 60.0,
        distance: float = 100.0,
        training_iterations: int = 400,
        optimizer: str = "lbfgs",
        lr: float | None = None,
        ls_min_time: float = 0.0005,
        ls_min_q: float = 0.0005,
        noise_floor_rel: float = 1e-6,
        cholesky_size: int = 2000,
        merger_kernel: bool = False,
        ls_min_time_merger: float | None = None,
        merger_center: float = 0.0,
        merger_width_init: float | None = None,
        q_floor_kernel: bool = False,
        q_floor_lengthscale: float | None = None,
        q_floor_outputscale_min: float = 0.05,
        q_floor_outputscale_init: float | None = None,
        q_warping: str | None = None,
        envelope_knots: int = 0,
        q_envelope_knots: int = 0,
        envelope_smoothness: float = 1e-3,
        objective: str = "mll",
        envelope_noise: str = "scaled",
    ):
        self._device = torch.device(device)
        self.output_scale = output_scale
        self.nu = nu
        self.mass_factor = total_mass
        self.distance_factor = distance
        self.ls_min_time = ls_min_time
        self.ls_min_q = ls_min_q
        self.noise_floor_rel = noise_floor_rel
        self.cholesky_size = cholesky_size
        # Runtime-only (never saved): evaluate the diagonal variance on this
        # many points and interpolate. See _latent_variance.
        self.variance_grid: int | None = None
        # Time-dependent fit-residual variance (see calibrate_residual_variance);
        # None = not calibrated (latent variance only, previous behaviour).
        self.residual_profile: dict | None = None
        self.merger_kernel = merger_kernel
        self.ls_min_time_merger = ls_min_time_merger
        self.merger_center = merger_center
        self.merger_width_init = merger_width_init
        self.q_floor_kernel = q_floor_kernel
        self.q_floor_lengthscale = q_floor_lengthscale
        self.q_floor_outputscale_min = q_floor_outputscale_min
        self.q_floor_outputscale_init = q_floor_outputscale_init
        self.q_warping = q_warping
        self.envelope_knots = int(envelope_knots)
        self.q_envelope_knots = int(q_envelope_knots)
        self.envelope_smoothness = float(envelope_smoothness)
        if envelope_noise not in ("scaled", "flat"):
            raise ValueError(
                f"envelope_noise must be 'scaled' or 'flat'; got {envelope_noise!r}"
            )
        self.envelope_noise = envelope_noise
        if objective not in ("mll", "loo"):
            raise ValueError("objective must be 'mll' or 'loo'")
        self.objective = objective

        # Set up warping
        if isinstance(warping, str):
            self.warping = get_warping(warping)
        else:
            self.warping = warping

        # Store unwarped training data for checkpointing
        self._train_x_raw = train_x.clone()

        # Warp the time column (last column). mass_ratio (column 0) is
        # passed through for mass-ratio-adaptive warpings (e.g.
        # MassRatioChirpTimeWarping); other warpings ignore it.
        train_x_warped = train_x.clone().to(self._device)
        train_x_warped[:, -1] = self.warping.warp(
            train_x_warped[:, -1], mass_ratio=train_x_warped[:, 0]
        )

        # Scale outputs
        train_y_plus_scaled = train_y_plus.to(self._device) * self.output_scale
        train_y_cross_scaled = train_y_cross.to(self._device) * self.output_scale

        # Build GP models for each polarisation.
        # ls_min_per_dim: per-dimension minimum lengthscale (in warped space).
        # The time dimension (last) uses ls_min_time; parameter dims use ls_min_q.
        n_dims = train_x_warped.shape[1]
        ls_min_per_dim = [ls_min_q] * (n_dims - 1) + [ls_min_time]

        mean_modules = {
            "plus": mean_module_plus if mean_module_plus is not None else mean_module,
            "cross": mean_module_cross if mean_module_cross is not None else mean_module,
        }

        self.models: dict[str, _ExactGPModel] = {}
        for name, y in [("plus", train_y_plus_scaled), ("cross", train_y_cross_scaled)]:
            model = _ExactGPModel(
                train_x_warped, y,
                mean_module=mean_modules[name],
                nu=nu,
                ls_min_per_dim=ls_min_per_dim,
                noise_floor_rel=noise_floor_rel,
                merger_kernel=merger_kernel,
                ls_min_time_merger=ls_min_time_merger,
                merger_center=merger_center,
                merger_width_init=merger_width_init,
                q_floor_kernel=q_floor_kernel,
                q_floor_lengthscale=q_floor_lengthscale,
                q_floor_outputscale_min=q_floor_outputscale_min,
                q_floor_outputscale_init=q_floor_outputscale_init,
                q_warping=q_warping,
                envelope_knots=self.envelope_knots,
                q_envelope_knots=self.q_envelope_knots,
                envelope_noise=self.envelope_noise,
            ).to(self._device)
            model.likelihood.to(self._device)
            self.models[name] = model

        # Lazily-built float64 clones of self.models, used only by predict().
        # Training stays float32 (matches the training data / existing
        # checkpoints); prediction needs float64 to avoid roundoff noise in
        # K_star @ alpha swamping the true signal at fine parameter
        # resolution (cond(K) ~1e5 combined with float32's ~7 digits leaves
        # only ~2-3 clean digits — see scripts/gp_precision_probe.py).
        # Invalidated (reset to None) whenever _train() runs.
        self._predict_models: dict[str, _ExactGPModel] | None = None

        if training_iterations > 0:
            self._train(training_iterations, optimizer_type=optimizer, lr=lr)

    @staticmethod
    def _block_loo_nll(model, output) -> torch.Tensor:
        """Leave-one-parameter-node-out predictive NLL per training point.

        Each block is all rows sharing the same non-time inputs (one mass
        ratio). With P = (K + noise)^-1 and alpha = P y, leaving block B out
        gives a Gaussian with mean y_B - P_BB^-1 alpha_B and covariance
        P_BB^-1, so the score is exact and needs no refits.
        """
        x = model.train_x
        y = model.train_y.double()
        Ky = model.likelihood(output, *model.train_inputs).covariance_matrix.double()
        Ky = Ky + 1e-6 * torch.diagonal(Ky).mean().detach() * torch.eye(
            Ky.shape[0], dtype=Ky.dtype, device=Ky.device)
        L = torch.linalg.cholesky(Ky)
        P = torch.cholesky_inverse(L)
        alpha = P @ y
        _, inverse = torch.unique(x[:, :-1], dim=0, return_inverse=True)
        nll = y.new_zeros(())
        for g in range(int(inverse.max()) + 1):
            idx = (inverse == g).nonzero(as_tuple=True)[0]
            Pbb = P[idx][:, idx]
            Lb = torch.linalg.cholesky(Pbb)
            z = torch.linalg.solve_triangular(Lb, alpha[idx, None], upper=False)
            nll = nll + 0.5 * (z.pow(2).sum() - 2.0 * torch.log(torch.diagonal(Lb)).sum())
        return nll / y.numel()

    def fit_scale_fields_loo(self, iterations: int = 30) -> dict[str, list[float]]:
        """Refit only the amplitude fields (time envelope, q envelope, outputscale)
        against the leave-one-parameter-node-out predictive likelihood.

        Lengthscales and noise stay at their marginal-likelihood values.
        Marginal likelihood only sees the fit at the nodes, so it cannot place
        variance where the between-node error is large; the LOO score can.
        """
        self._predict_models = None
        history = {}
        for name, model in self.models.items():
            free = []
            for pname, p in model.named_parameters():
                p.requires_grad_("envelope" in pname or "raw_outputscale" in pname)
                if p.requires_grad:
                    free.append(p)
            model.train()
            model.likelihood.train()
            opt = torch.optim.LBFGS(free, lr=1.0, line_search_fn="strong_wolfe", max_iter=20)
            losses = []
            cholesky_ctx = gpytorch.settings.max_cholesky_size(self.cholesky_size)

            def closure():
                opt.zero_grad()
                with cholesky_ctx:
                    loss = self._block_loo_nll(model, model(model.train_x))
                for module in model.modules():
                    if isinstance(module, TimeEnvelope):
                        loss = loss + self.envelope_smoothness * module.roughness()
                loss.backward()
                losses.append(float(loss.item()))
                return loss

            for _ in range(iterations):
                opt.step(closure)
            for p in model.parameters():
                p.requires_grad_(True)
            model.eval()
            model.likelihood.eval()
            history[name] = losses
            logger.info(f"  [{name}] LOO scale-field fit: {losses[0]:.4f} -> {losses[-1]:.4f}")
        return history

    def _train(
        self,
        iterations: int,
        optimizer_type: str = "lbfgs",
        lr: float | None = None,
    ):
        """Train all GP models via MLL optimisation.

        Parameters
        ----------
        iterations : int
            Number of optimiser steps (L-BFGS: ~100 is usually enough; Adam: ~1000).
        optimizer_type : str
            ``"lbfgs"`` (default) or ``"adam"``.
        lr : float or None
            Learning rate / initial step size. Defaults to 1.0 for L-BFGS, 0.05 for Adam.
        """
        try:
            from tqdm import tqdm
        except ImportError:
            tqdm = None

        self._predict_models = None  # invalidate float64 predict cache

        for name, model in self.models.items():
            model.train()
            model.likelihood.train()
            mll = gpytorch.mlls.ExactMarginalLogLikelihood(model.likelihood, model)
            loss_history = []

            # Force Cholesky up to cholesky_size: exact, no CG NaN risk.
            # Default 2000 matches the CPU-era "safe" ceiling; raise it (GPU
            # can afford a bigger N^3 factorisation) to train past N=2000.
            cholesky_ctx = gpytorch.settings.max_cholesky_size(self.cholesky_size)

            if optimizer_type == "lbfgs":
                _lr = lr if lr is not None else 1.0
                opt = torch.optim.LBFGS(
                    model.parameters(),
                    lr=_lr,
                    line_search_fn="strong_wolfe",
                )
                eval_count = 0
                bar = tqdm(total=iterations, desc=f"  {name}", unit="step") if tqdm else None

                def closure():
                    nonlocal eval_count
                    opt.zero_grad()
                    with cholesky_ctx:
                        output = model(model.train_x)
                        if self.objective == "loo":
                            loss = self._block_loo_nll(model, output)
                        else:
                            loss = -mll(output, model.train_y, *model.train_inputs)
                    for module in model.modules():
                        if isinstance(module, TimeEnvelope):
                            loss = loss + self.envelope_smoothness * module.roughness()
                    loss.backward()
                    loss_val = float(loss.item())
                    loss_history.append(loss_val)
                    eval_count += 1
                    if bar is not None:
                        bar.set_postfix(loss=f"{loss_val:.4f}", evals=eval_count)
                    logger.debug(f"  [{name}] eval {eval_count}: loss={loss_val:.4f}")
                    return loss

                for _ in range(iterations):
                    opt.step(closure)
                    if bar is not None:
                        bar.update(1)

                if bar is not None:
                    bar.close()

            else:  # adam
                _lr = lr if lr is not None else 0.05
                opt = torch.optim.Adam(model.parameters(), lr=_lr)
                iter_range = (
                    tqdm(range(iterations), desc=f"  {name}", unit="iter")
                    if tqdm else range(iterations)
                )
                for i in iter_range:
                    opt.zero_grad()
                    with cholesky_ctx:
                        output = model(model.train_x)
                        loss = -mll(output, model.train_y, *model.train_inputs)
                    loss.backward()
                    opt.step()
                    loss_val = float(loss.item())
                    loss_history.append(loss_val)
                    if tqdm:
                        iter_range.set_postfix(loss=f"{loss_val:.4f}")
                    logger.debug(f"  [{name}] iter {i + 1:4d}/{iterations}: loss={loss_val:.4f}")

            logger.info(
                f"  [{name}] training complete: "
                f"final loss={loss_history[-1]:.4f} over {len(loss_history)} evals"
            )
            model.eval()
            model.likelihood.eval()
            model.loss_history = loss_history

    def _get_predict_models(self) -> dict[str, _ExactGPModel]:
        """Float64 clones of self.models, built lazily and cached.

        The trained kernel matrix K is only mildly ill-conditioned
        (cond ~1e5), but combined with float32's ~7 decimal digits that
        leaves only ~2-3 clean digits in K_star @ alpha — enough for the
        predictive mean to look smooth at the training-grid scale but swamp
        the true (much smaller) signal at sub-lengthscale query resolution
        with pure roundoff noise. Casting the already-trained parameters to
        float64 fixes this with no retraining required (verified: relative
        finite-difference change for a 1e-6 mass-ratio step scales linearly
        with step size in float64 vs. plateauing ~1e-3 in float32 — see
        scripts/gp_precision_probe.py).
        """
        if self._predict_models is None:
            import copy

            self._predict_models = {}
            for name, model in self.models.items():
                pm = copy.deepcopy(model).double()
                pm.eval()
                pm.likelihood.eval()
                self._predict_models[name] = pm
        return self._predict_models

    def training_time_bounds(self, parameters: dict) -> tuple[float, float]:
        """Training time window at ``parameters['mass_ratio']``, in seconds.

        Each training mass ratio has its own time support; the bounds are
        interpolated linearly in mass ratio between the bracketing training
        nodes (clamped at the ends) and scaled by ``total_mass`` exactly as
        :meth:`_build_eval_points` scales the evaluation times.
        """
        nodes = getattr(self, "_time_bounds_by_q", None)
        if nodes is None:
            x = self._train_x_raw.detach().cpu().numpy()
            qs = np.unique(x[:, 0])
            t0 = np.array([x[x[:, 0] == q, -1].min() for q in qs])
            t1 = np.array([x[x[:, 0] == q, -1].max() for q in qs])
            nodes = self._time_bounds_by_q = (qs, t0, t1)
        qs, t0, t1 = nodes
        q = float(parameters["mass_ratio"])
        mass_factor = parameters.get("total_mass", self.mass_factor) / self.mass_factor
        return (float(np.interp(q, qs, t0)) * mass_factor,
                float(np.interp(q, qs, t1)) * mass_factor)

    def _build_eval_points(self, parameters: dict):
        """Build the warped (mass_ratio, time) evaluation grid.

        Shared by :meth:`predict` and the covariance-only paths used for
        k-smoothing so they agree exactly on times, warping and scaling.

        Returns
        -------
        points_warped : torch.Tensor, shape (N, D), float64, on self._device
        times_np : ndarray, shape (N,)
        amplitude_divisor : float
            ``(D / D_ref) / (M / M_ref)``: divide the reference-scale strain
            by this (and its variance by its square). Strain scales as M/D, so
            the time stretch for total mass M comes with an amplitude factor.
        """
        mass_ratio = parameters.get("mass_ratio")
        total_mass = parameters.get("total_mass", self.mass_factor)
        mass_factor = total_mass / self.mass_factor
        distance = parameters.get("luminosity_distance", self.distance_factor)
        distance_factor = distance / self.distance_factor

        # Evaluation happens in float64 (see _get_predict_models) — build in
        # float64 from the start.
        if "times" in parameters:
            times = torch.tensor(parameters["times"], dtype=torch.float64) / mass_factor
        elif "time" in parameters:
            t = parameters["time"]
            times = torch.linspace(
                t["lower"], t["upper"], t["number"], dtype=torch.float64
            ) / mass_factor
        else:
            raise ValueError("parameters must contain 'times' or 'time'")

        n_times = len(times)
        points = torch.column_stack([
            torch.full((n_times,), mass_ratio, dtype=torch.float64),
            times,
        ]).to(self._device)

        points_warped = points.clone()
        points_warped[:, -1] = self.warping.warp(
            points_warped[:, -1], mass_ratio=points_warped[:, 0]
        )
        return points_warped, times.numpy(), distance_factor / mass_factor

    def _uses_variance_grid(self, points_warped: torch.Tensor) -> bool:
        """True when :meth:`_latent_variance` will use the coarse grid."""
        grid = self.variance_grid
        if grid is None or points_warped.shape[0] <= grid:
            return False
        fixed = points_warped[:, :-1]
        return bool(torch.all(fixed == fixed[:1]))

    def _latent_variance(self, model, points_warped: torch.Tensor, evaluate=None) -> torch.Tensor:
        """Latent predictive variance at ``points_warped`` (unscaled).

        When ``self.variance_grid`` is set, the request is larger than it, and
        every point shares the same non-time inputs (one mass ratio — always the
        case for a waveform), the variance is evaluated on ``variance_grid``
        points uniform in *warped* time and cubic-interpolated back.  The GP
        variance is a smooth function of warped time, so a grid of a few
        thousand points reproduces it at any N while the exact cost is
        O(N · n_train²).  The mean is unaffected.

        ``evaluate(points) -> variance`` computes the exact latent variance
        (default: ``model(points).variance``); the grid wraps whichever
        evaluator is in use.
        """
        if evaluate is None:
            evaluate = lambda p: model(p).variance
        if not self._uses_variance_grid(points_warped):
            return evaluate(points_warped)
        grid = self.variance_grid
        fixed = points_warped[:, :-1]

        from scipy.interpolate import CubicSpline

        w = points_warped[:, -1]
        w_grid = torch.linspace(float(w.min()), float(w.max()), int(grid),
                                dtype=points_warped.dtype, device=points_warped.device)
        coarse = torch.column_stack([fixed[:1].expand(int(grid), -1), w_grid])
        var_grid = evaluate(coarse).cpu().numpy()
        spline = CubicSpline(w_grid.cpu().numpy(), var_grid)
        var = np.clip(spline(w.cpu().numpy()), 0.0, None)
        return torch.as_tensor(var, dtype=points_warped.dtype, device=points_warped.device)

    def calibrate_residual_variance(self, n_bins: int = 20) -> dict:
        """Estimate the GP's own fit error as a function of warped time.

        The predictive mean does not pass exactly through the training data:
        the observation-noise term regularises the fit, and the resulting
        misfit is concentrated where the target varies fastest (near merger).
        The latent variance omits it, and the fitted homoscedastic noise is a
        single constant, so neither describes it. Here the mean is evaluated
        at the training inputs, the squared residuals are pooled over mass
        ratio in ``n_bins`` quantile bins of warped time, and their mean is
        stored as a log-variance profile per output. When set, it is added to
        the predictive variance (a heteroscedastic, white term) by
        :meth:`predict` and :meth:`_covariance_diag`.

        Returns the profile, which is also stored as ``self.residual_profile``
        and saved with the checkpoint.
        """
        models = self._get_predict_models()
        profile = {}
        for name, model in models.items():
            x = model.train_inputs[0]
            y = model.train_targets
            with torch.no_grad(), gpytorch.settings.max_cholesky_size(self.cholesky_size):
                mu = model(x).mean
            w = x[:, -1].cpu().numpy()
            r2 = ((y - mu) ** 2).cpu().numpy()
            if not isinstance(n_bins, int) or isinstance(n_bins, bool) or not 1 <= n_bins <= len(w):
                raise ValueError(f"n_bins must be an integer in [1, {len(w)}]")
            bins = np.array_split(np.argsort(w, kind="stable"), n_bins)
            centres = np.array([np.median(w[b]) for b in bins])
            var = np.array([r2[b].mean() for b in bins])
            profile[name] = {"w": centres, "logvar": np.log(np.maximum(var, 1e-300))}
        self.residual_profile = profile
        return profile

    def _residual_variance(self, name: str, points_warped: torch.Tensor) -> torch.Tensor | None:
        """Residual-variance profile at ``points_warped`` (model units), or None."""
        prof = self.residual_profile
        if prof is None:
            return None
        w = points_warped[:, -1].detach().cpu().numpy()
        var = np.exp(np.interp(w, prof[name]["w"], prof[name]["logvar"]))
        return torch.as_tensor(var, dtype=points_warped.dtype, device=points_warped.device)

    def _covariance_diag(self, parameters: dict) -> dict:
        """Per-polarisation diagonal predictive variance, without the mean.

        The exact-GP posterior covariance ``k** - k_*ᵀ(K+σ²I)⁻¹k_*`` is
        independent of the mean module, so we temporarily swap in a
        ``ZeroMean`` to avoid evaluating an expensive (e.g. LAL-backed) mean
        that would otherwise be computed and discarded. Returns the same
        scaled variance as ``predict()[pol].covariance.diagonal()``.
        """
        points_warped, _, distance_factor = self._build_eval_points(parameters)
        predict_models = self._get_predict_models()
        zero_mean = gpytorch.means.ZeroMean().to(self._device)

        out = {}
        for pol_name in ("plus", "cross"):
            model = predict_models[pol_name]
            saved_mean = model.mean_module
            model.mean_module = zero_mean
            try:
                with torch.no_grad(), gpytorch.settings.fast_pred_var(), \
                        gpytorch.settings.max_cholesky_size(self.cholesky_size):
                    # `.variance` (LOVE, under fast_pred_var) computes only the
                    # diagonal — O(N·rank) — instead of forming the full N×N
                    # `.covariance_matrix` just to take its diagonal.
                    diag = self._latent_variance(model, points_warped)
                    extra = self._residual_variance(pol_name, points_warped)
                    if extra is not None:
                        diag = diag + extra
                    diag = diag.cpu().numpy()
            finally:
                model.mean_module = saved_mean
            out[pol_name] = diag / self.output_scale**2 / distance_factor**2
        return out

    def envelope_covariance_diagonal(
        self, parameters: dict, offsets, offset_param: str = "mass_ratio",
    ) -> dict:
        """Grid-snap-suppressed diagonal variance for plus/cross.

        Returns ``{'plus': (N,), 'cross': (N,)}`` — the elementwise-max
        ("upper envelope") of the diagonal predictive variance over the base
        point plus each ``offset_param`` offset. See ``k_smoothing_offsets`` in
        :class:`heron.gw_likelihood.GWLikelihood` for the rationale.

        The mean is never evaluated (see :meth:`_covariance_diag`), so the cost
        is independent of the (possibly expensive) mean function and grows only
        with the cheap kernel algebra — unlike calling ``predict()`` per offset.
        """
        base = float(parameters[offset_param])
        param_sets = [parameters]
        for off in offsets:
            p = dict(parameters)
            p[offset_param] = base + float(off)
            param_sets.append(p)

        diags_plus, diags_cross = [], []
        for p in param_sets:
            d = self._covariance_diag(p)
            diags_plus.append(d["plus"])
            diags_cross.append(d["cross"])
        return {
            "plus": np.maximum.reduce(diags_plus),
            "cross": np.maximum.reduce(diags_cross),
        }

    def predict(self, parameters: dict, covariance: str = "full") -> WaveformDict:
        """Generate waveform with uncertainty.

        Parameters
        ----------
        parameters : dict
            Must contain 'mass_ratio' and 'time' (dict with lower/upper/number)
            or 'times' (array). Optional: 'total_mass', 'luminosity_distance'.
        covariance : str
            How much of the predictive covariance to return:

            - ``"full"`` (default): the dense N×N ``Waveform.covariance``.
            - ``"diagonal"``: only the per-sample variance (``Waveform.variance``,
              ``covariance=None``), computed via ``.variance`` (LOVE) without ever
              forming the N×N matrix. The marginal likelihood uses only the
              diagonal, so this is the cheap path for PE.
            - ``"none"``: mean only (no covariance work at all) — for the
              matched-filter/no-K likelihood.
        """
        if covariance not in ("full", "diagonal", "none"):
            raise ValueError(
                f"covariance must be 'full', 'diagonal' or 'none'; got {covariance!r}"
            )
        points_warped, times_np, distance_factor = self._build_eval_points(parameters)

        # Predict
        output = WaveformDict(
            parameters={k: v for k, v in parameters.items() if k != "time" and k != "times"}
        )

        predict_models = self._get_predict_models()
        scale = self.output_scale * distance_factor
        var_scale = self.output_scale**2 * distance_factor**2

        for pol_name in ("plus", "cross"):
            model = predict_models[pol_name]
            # gpytorch's default max_cholesky_size is 800; above that it
            # silently falls back to CG, which can fail to converge (seen
            # directly: N=2000 with tight lengthscales left CG short of
            # tolerance, producing an inaccurate, inflated covariance).
            # _train() already raises this for training — predict() needs
            # the same override (self.cholesky_size) for consistent, exact
            # covariances at the same N.
            # GPyTorch eagerly builds the predictive covariance inside
            # ``model(x)`` — an (N, n_train)@(n_train, n_train) matmul even
            # when only the mean is read. Skip it (covariance becomes a zero
            # operator; the mean is untouched) unless the exact diagonal is
            # what we are about to read off ``latent``. The grid-variance path
            # evaluates its own coarse ``model(grid)`` call instead.
            need_latent_cov = covariance == "full" or (
                covariance == "diagonal"
                and not self._uses_variance_grid(points_warped))
            with torch.no_grad(), gpytorch.settings.fast_pred_var(), \
                    gpytorch.settings.max_cholesky_size(self.cholesky_size), \
                    gpytorch.settings.skip_posterior_variances(not need_latent_cov):
                # Use the LATENT distribution (no observation noise) for the
                # covariance. The training noise σ² is a regularisation artefact
                # (LALSuite training data is noiseless); the physical surrogate
                # uncertainty is the latent posterior covariance K_latent.
                latent = model(points_warped)
                mean = latent.mean.cpu()
                extra = (self._residual_variance(pol_name, points_warped)
                         if covariance != "none" else None)
                if covariance == "full":
                    cov = latent.covariance_matrix
                    if extra is not None:
                        cov = cov + torch.diag(extra)
                    cov = cov.cpu()
                elif covariance == "diagonal":
                    # Diagonal only — O(N·rank), no N×N matrix formed.
                    if need_latent_cov:
                        var = latent.variance
                    else:
                        # Re-enable posterior variances for the coarse grid
                        # call (we are inside the skip context above).
                        with gpytorch.settings.skip_posterior_variances(False):
                            var = self._latent_variance(model, points_warped)
                    if extra is not None:
                        var = var + extra
                    var = var.cpu()

            data = (mean / scale).numpy()
            if covariance == "full":
                output[pol_name] = Waveform(
                    data=data, times=times_np,
                    covariance=(cov / var_scale).numpy(),
                )
            elif covariance == "diagonal":
                output[pol_name] = Waveform(
                    data=data, times=times_np,
                    variance=(var / var_scale).numpy(),
                )
            else:  # "none"
                output[pol_name] = Waveform(data=data, times=times_np)

        return output

    def __getstate__(self):
        """Pickle via the checkpoint format, not the live GPyTorch modules.

        A normal pickle of a trained surrogate fails twice over: GPyTorch's
        ``register_prior`` stashes un-picklable *local closures* on every kernel
        submodule (and on the cached float64 predict clones), and LAL-backed
        mean functions hold a SWIG ``lal.Dict``. The checkpoint carries only
        tensors + config (means/approximants by name), so it round-trips
        cleanly and stays valid across GPyTorch versions. This is what lets the
        whole likelihood be sent to nessai/bilby ``n_pool`` workers.
        """
        import io

        buf = io.BytesIO()
        self.save(buf)
        return {"_heron_checkpoint": buf.getvalue(), "_device": str(self._device)}

    def __setstate__(self, state):
        import io

        obj = type(self).load(
            io.BytesIO(state["_heron_checkpoint"]),
            device=state.get("_device", "cpu"),
        )
        self.__dict__.update(obj.__dict__)

    def save(self, path: str | Path) -> None:
        """Save checkpoint."""
        import datetime
        from heron import __version__ as heron_version

        warping = self.warping
        if isinstance(warping, SimpleWarping):
            warping_config = {"type": "simple", "scale": warping.scale}
        elif isinstance(warping, MassRatioChirpTimeWarping):
            # Check before ChirpTimeWarping: MassRatioChirpTimeWarping is a
            # subclass, so the parent isinstance check would also match.
            warping_config = {
                "type": "chirp_adaptive",
                "alpha": warping.alpha,
                "t_ref": warping.t_ref,
                "ref_mass_ratio": warping.ref_mass_ratio,
            }
        elif isinstance(warping, ChirpTimeWarping):
            warping_config = {
                "type": "chirp",
                "alpha": warping.alpha,
                "t_ref": warping.t_ref,
            }
        else:
            warping_config = {"type": str(type(warping).__name__)}

        from .mean import mean_to_config

        checkpoint = {
            "format_version": 7,
            "heron_version": heron_version,
            "model_class": type(self).__name__,
            "saved_at": datetime.datetime.utcnow().isoformat() + "Z",
            "parameter_names": self.parameter_names,
            "hyperparameters": {
                name: hyperparameter_summary(model)
                for name, model in self.models.items()
            },
            "environment": environment_versions(),
            "model_states": {
                name: model.state_dict()
                for name, model in self.models.items()
            },
            "residual_profile": self.residual_profile,
            "train_x": self._train_x_raw.cpu(),
            "train_y": {
                name: model.train_y.cpu() for name, model in self.models.items()
            },
            # Mean functions have no trainable parameters, so state_dicts
            # cannot restore them -- record explicitly or load() silently
            # reverts to ZeroMean (format_version <= 5 bug; all known v<=5
            # checkpoints were trained with ZeroMean, so none are affected).
            # format_version 7: per-polarisation, since a waveform mean
            # (e.g. LALApproximantPlusMean/CrossMean) is not shareable
            # between plus/cross like the older PN means were -- v<=6
            # checkpoints (single shared "mean_function") still load, see
            # load() below.
            "mean_functions": {
                name: mean_to_config(model.mean_module)
                for name, model in self.models.items()
            },
            "mass_factor": self.mass_factor,
            "distance_factor": self.distance_factor,
            "output_scale": self.output_scale,
            "nu": self.nu,
            "warping": warping_config,
            "ls_min_time": self.ls_min_time,
            "ls_min_q": self.ls_min_q,
            "noise_floor_rel": self.noise_floor_rel,
            "cholesky_size": self.cholesky_size,
            "merger_kernel": self.merger_kernel,
            "ls_min_time_merger": self.ls_min_time_merger,
            "merger_center": self.merger_center,
            "merger_width_init": self.merger_width_init,
            "q_floor_kernel": self.q_floor_kernel,
            "q_floor_lengthscale": self.q_floor_lengthscale,
            "q_floor_outputscale_min": self.q_floor_outputscale_min,
            "q_floor_outputscale_init": self.q_floor_outputscale_init,
            "q_warping": self.q_warping,
            "envelope_knots": self.envelope_knots,
            "q_envelope_knots": self.q_envelope_knots,
            "envelope_noise": self.envelope_noise,
        }
        torch.save(checkpoint, path)
        logger.info(f"Saved checkpoint to {path} (heron {heron_version})")

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> ExactGPSurrogate:
        """Load a pre-trained model from checkpoint."""
        checkpoint = torch.load(path, map_location=device, weights_only=False)

        fmt = checkpoint.get("format_version", checkpoint.get("version"))

        saved_class = checkpoint.get("model_class")
        if saved_class is not None and saved_class != cls.__name__:
            logger.warning(
                f"Checkpoint was saved by {saved_class} but is being loaded by {cls.__name__}"
            )

        saved_heron = checkpoint.get("heron_version")
        if saved_heron is not None:
            logger.info(f"Checkpoint saved with heron {saved_heron} on {checkpoint.get('saved_at', 'unknown date')}")

        warp_cfg = checkpoint["warping"]
        warping_obj = get_warping(
            warp_cfg["type"],
            **{k: v for k, v in warp_cfg.items() if k != "type"},
        )

        # Handle v1 checkpoints (from old HeronNonSpinningApproximantMatern)
        if fmt is None:
            return cls._load_v1(checkpoint, warping_obj, device)

        from .mean import mean_from_config

        # format_version <= 6 checkpoints store a single shared
        # "mean_function"; format_version 7+ stores "mean_functions", a
        # dict keyed "plus"/"cross" (needed since a waveform mean is
        # polarisation-specific and can't be shared -- see save()).
        mean_cfgs = checkpoint.get("mean_functions")
        if mean_cfgs is None:
            shared_cfg = checkpoint.get("mean_function")
            mean_cfgs = {"plus": shared_cfg, "cross": shared_cfg}

        instance = cls(
            train_x=checkpoint["train_x"],
            train_y_plus=checkpoint["train_y"]["plus"] / checkpoint["output_scale"],
            train_y_cross=checkpoint["train_y"]["cross"] / checkpoint["output_scale"],
            warping=warping_obj,
            mean_module_plus=mean_from_config(
                mean_cfgs.get("plus"), warping=warping_obj
            ),
            mean_module_cross=mean_from_config(
                mean_cfgs.get("cross"), warping=warping_obj
            ),
            nu=checkpoint["nu"],
            output_scale=checkpoint["output_scale"],
            device=device,
            total_mass=checkpoint["mass_factor"],
            distance=checkpoint["distance_factor"],
            training_iterations=0,
            ls_min_time=checkpoint.get("ls_min_time", 0.0005),
            ls_min_q=checkpoint.get("ls_min_q", 0.0005),
            noise_floor_rel=checkpoint.get("noise_floor_rel", 1e-6),
            cholesky_size=checkpoint.get("cholesky_size", 2000),
            merger_kernel=checkpoint.get("merger_kernel", False),
            ls_min_time_merger=checkpoint.get("ls_min_time_merger"),
            merger_center=checkpoint.get("merger_center", 0.0),
            merger_width_init=checkpoint.get("merger_width_init"),
            q_floor_kernel=checkpoint.get("q_floor_kernel", False),
            q_floor_lengthscale=checkpoint.get("q_floor_lengthscale"),
            q_floor_outputscale_min=checkpoint.get("q_floor_outputscale_min", 0.05),
            q_floor_outputscale_init=checkpoint.get("q_floor_outputscale_init"),
            q_warping=checkpoint.get("q_warping"),
            envelope_knots=checkpoint.get("envelope_knots", 0),
            q_envelope_knots=checkpoint.get("q_envelope_knots", 0),
            # Checkpoints without the key were trained, and predicted, with
            # flat noise whatever their envelope.
            envelope_noise=checkpoint.get("envelope_noise", "flat"),
        )

        for name, state in checkpoint["model_states"].items():
            load_gp_state(
                instance.models[name], state, name=f"{cls.__name__}.{name}"
            )
            check_hyperparameters(
                instance.models[name],
                (checkpoint.get("hyperparameters") or {}).get(name),
                name=f"{cls.__name__}.{name}",
            )
            instance.models[name].eval()
            instance.models[name].likelihood.eval()
        instance.residual_profile = checkpoint.get("residual_profile")

        logger.info(f"Loaded checkpoint from {path}")
        return instance

    @classmethod
    def _load_v1(cls, checkpoint, warping_obj, device):
        """Load a v1 checkpoint (old HeronNonSpinningApproximantMatern format)."""
        # V1 saved warped+scaled data; unwarp before passing to __init__
        train_x_plus = checkpoint["train_x_plus"].clone()
        train_x_plus[:, 1] = warping_obj.unwarp(train_x_plus[:, 1])

        instance = cls(
            train_x=train_x_plus,
            train_y_plus=checkpoint["train_y_plus"] / checkpoint["output_scale"],
            train_y_cross=checkpoint["train_y_cross"] / checkpoint["output_scale"],
            warping=warping_obj,
            nu=checkpoint["nu"],
            output_scale=checkpoint["output_scale"],
            device=device,
            total_mass=checkpoint["mass_factor"],
            distance=checkpoint["distance_factor"],
            training_iterations=0,
        )

        instance.models["plus"].load_state_dict(checkpoint["model_plus_state"])
        instance.models["cross"].load_state_dict(checkpoint["model_cross_state"])
        for model in instance.models.values():
            model.eval()
            model.likelihood.eval()

        return instance

    @property
    def parameter_names(self) -> list[str]:
        return ["mass_ratio"]

    @property
    def parameter_bounds(self) -> dict[str, tuple[float, float]]:
        # Infer from training data (first column = mass_ratio)
        q_vals = self._train_x_raw[:, 0]
        return {
            "mass_ratio": (float(q_vals.min()), float(q_vals.max())),
        }
