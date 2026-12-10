import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DKAConfig
from .init import (inv_softplus_exact as inv_softplus, init_complex_matrix, init_complex_linear_,
                   init_rope, init_spectrally_coupled_rope, init_decay_per_head)
from .flex import flex_update, two_pass_update
from .fused_reference import blocked_update
from .kernels import (rotate, rotation_angles, pairwise_lags, robust_logits, temper_content, mixture_logits, inflation_terms, dka_covariance,
                      dka_residual_norm_sq, polar_residual_norm_sq, cosine_distance, dot_residual, calibrated_evidence, forcing_variance)


@torch.compiler.disable
def _graph_break(x):
    """Identity outside the compiled graph. With qk_norm, flat_precision or learn_decay, inductor's fused row-update kernel
    returns non-finite gradients (eager and aot_eager are finite; learn_decay: NaN from the first step); splitting the
    graph at the residual avoids it."""
    return x


class MultiheadIsotropicDKA(nn.Module):
    """
    Multi-head Isotropic Dynamical Kernel Attention (Algorithm 1 of Dynamical_Kernel_Attention.tex).

    Each head treats past tokens, transported to the query time by the dynamics lambda_k = -mu + i omega_k,
    as measurements of the current state conditioned under the stationary process: a token at lag dt observes
    the current state with coefficient h = E^2 and noise E^2 Sigma_n, Sigma_n = v_inf (1 - E^2) + eta^2.
    The layer takes one proximal robust estimation step from the current estimate V_i:

        dV_i = (Phi+_i * sum_j a_ij E_ij V~_j - S_i V_i) / (gamma^-2 + S_i),   S_i = sum_j a_ij h_ij,

    with unnormalized weights a_ij = w_ij / Sigma_n. The proximal prior acts as a null slot with logit
    -log gamma^2, which is included in the row maximum used to stabilize the exponentials. The output
    W_o dV is added to the residual stream.

    Parameters (per head):
        omega      rotation frequencies [H, head_dim/2] (buffer unless learn_rotations)
        mu         decay rate [H] (fixed buffer)
        sigma_raw  process noise; softplus gives sigma^2 or v_inf depending on config.process_noise
        eta_raw    measurement noise, eta^2 = softplus(eta_raw) + eps
        nu_raw     Student-t degrees of freedom, nu = d * softplus(nu_raw) + 2 + eps
        log_c      prior="tokens": gamma^-2 = exp(log_c) / eta^2; prior="window": gamma^-2 = exp(log_c) * S_bar
        gamma_raw  prior="direct": gamma^2 = softplus(gamma_raw) + eps (prior="none": no null slot, gamma^-2 = 0)
        theta      inflation zeta = sigmoid(theta) (only if config.inflation is not None)
        log_n_sat  evidence saturation, S_max = n_sat / eta^2 (only if config.saturation is not None)
    """

    def __init__(self, config: DKAConfig):
        super().__init__()
        self.config = c = config
        H, D = c.n_heads, c.head_dim
        width = H * D

        self.W_q = nn.Linear(c.d_model, 2 * width)
        self.W_k = nn.Linear(c.d_model, 2 * width)
        self.W_v = nn.Linear(c.d_model, 2 * width)
        self.W_o = nn.Linear(2 * width, c.d_model)

        # --- Dynamics (as in RFA) ---
        n_freqs = D // 2 if c.paired_frequencies else D          # (+omega, -omega) pairs, or one per coordinate
        omega_sc, mu = init_spectrally_coupled_rope(H, n_freqs, b=c.damping, zero_frac=c.zero_decay_frac,
                                                    base=c.rope_base)
        omega = omega_sc if c.frequency_init == "spectral" else init_rope(H, n_freqs, base=c.rope_base)
        if c.zero_rotations:
            omega = torch.zeros_like(omega)
        if c.prope_length is not None:               # slow heads: no frequencies below one cycle per prope_length
            slow = (mu * c.decay_scale * c.prope_length < 1)[:, None]                # horizon 1/mu > prope_length
            omega = torch.where(slow & (2 * math.pi / omega > c.prope_length), torch.zeros_like(omega), omega)
        if c.decay_init == "log_linear":
            mu = init_decay_per_head(H, min_decay=0.01, max_decay=0.95, zero_frac=c.zero_decay_frac)
        mu = mu * c.decay_scale
        if c.decay_cap is not None:
            mu = mu.clamp(max=c.decay_cap)
        mu_noise = mu                                # sets the initial forcing: sigma^2 = 2 mu v_inf
        if c.zero_decay:                             # mu = 0, with each head's forcing as at its coupled decay
            mu = torch.zeros_like(mu)
        static = torch.zeros(H, dtype=torch.bool)
        if c.static_heads:                           # the slowest heads become static: mu = 0, omega = 0 (NoPE)
            static[mu_noise.argsort()[:c.static_heads]] = True       # by the coupled decay (also under zero_decay)
            mu = torch.where(static, torch.zeros_like(mu), mu)
            omega = torch.where(static[:, None], torch.zeros_like(omega), omega)
        if c.learn_rotations:
            self.omega = nn.Parameter(omega)
        else:
            self.register_buffer("omega", omega)
        self.register_buffer("mu", mu)
        # --- Learned decay (learn_decay): mu_h = omega_max,h (b_floor,h + softplus(beta_h / 10)), or + exp(beta_h) with
        # learn_decay_param='log'; starting at mu (covered heads at b = learn_decay_init if given) ---
        if c.learn_decay:
            w = (c.omega_rescale * omega).abs()
            w_max = w.max(-1).values
            w_min = torch.where(w > 0, w, torch.full_like(w, float("inf"))).min(-1).values
            covered = 2 * math.pi / w_min <= c.calibration_length       # every phase of the head seen in training
            b0 = mu / w_max
            floor = torch.where(covered, 1 / (c.calibration_length * w_max), 0.999 * b0)
            if c.learn_decay_cap is not None:   # the others may slow down to horizon cap * L, if not already slower
                floor = torch.where(covered, floor,
                                    torch.minimum(floor, 1 / (c.learn_decay_cap * c.calibration_length * w_max)))
            if c.learn_decay_init is not None:  # covered heads start at b = learn_decay_init (inside their range)
                b0 = torch.where(covered, torch.full_like(b0, c.learn_decay_init), b0)
                if (b0 <= floor).any():
                    raise ValueError(f"learn_decay_init={c.learn_decay_init} is at or below a covered head's floor "
                                     f"(horizon {c.calibration_length}): floors {floor.tolist()}")
            self.register_buffer("decay_w_max", w_max)
            self.register_buffer("decay_b_floor", floor)
            self.decay_beta = nn.Parameter(torch.log(b0 - floor) if c.learn_decay_param == "log"
                                           else 10 * inv_softplus(b0 - floor))
        else:
            self.decay_beta = None

        # --- Noise: equal rho = v_inf / eta^2 across heads at initialization ---
        if c.process_noise == "variance":
            sigma_init = inv_softplus(torch.where(mu_noise > 0, 2 * mu_noise * c.init_steady_state_var,
                                                  torch.full_like(mu, c.init_steady_state_var)))
        else:
            sigma_init = inv_softplus(torch.full((H,), c.init_steady_state_var))
        self.sigma_raw = nn.Parameter(sigma_init)
        # Forcing per head: none in a static head (Sigma_n = eta^2) unless brownian_static, none in a rotating head under
        # pure_rotation; None = every head keeps its forcing
        keep = torch.where(static, torch.full((H,), float(c.brownian_static)), torch.full((H,), float(not c.pure_rotation)))
        self.register_buffer("forcing_mask", keep if (keep != 1).any() else None)
        # test_scale='split': the test's own forcing, parameterized as sigma_raw and starting equal to it
        self.sigma_test_raw = nn.Parameter(sigma_init.clone()) if c.test_scale == "split" else None
        self.eta_raw = nn.Parameter(inv_softplus(torch.full((H,), c.init_measurement_var)))
        self.nu_raw = nn.Parameter(torch.full((H,), c.init_nu_over_d))
        if c.lean_params:   # unused or absorbed into tau: fixed buffers under the same names (checkpoints still load)
            for name in ("eta_raw", "nu_raw") + (() if c.brownian_static else ("sigma_raw",)):
                value = getattr(self, name).data
                delattr(self, name)
                self.register_buffer(name, value)
        # rho^2: measurement noise in proportion to the magnitude (polar_obs), sigma_t^2 = eta^2 + rho^2 m^2
        self.rho_raw = (nn.Parameter(inv_softplus(torch.full((H,), c.init_rho_sq)))
                        if c.residual == "polar_obs" else None)
        # polar_magnitude='constant': a learned m_h^2 per head in place of each key's m_j^2; 'information': the same
        # m_h^2 in the test only (a common test scale), the key's own m_j^2 in the information and the null slot
        self.log_m_sq = (nn.Parameter(torch.full((H,), math.log(c.head_dim)))
                         if c.residual == "polar_obs" and c.polar_magnitude != "token" else None)

        # --- Proximal prior ---
        if c.prior in ("tokens", "window"):
            self.log_c = nn.Parameter(torch.full((H,), math.log(c.init_prior_weight)))
        elif c.prior == "direct":
            self.gamma_raw = nn.Parameter(inv_softplus(torch.full((H,), c.init_prior_var)))

        # --- Variance inflation ---
        if c.inflation is not None:
            zeta = min(max(c.inflation, 1e-4), 1 - 1e-4)
            theta = torch.full((H,), math.log(zeta / (1 - zeta)))
            if c.learn_inflation:
                self.theta = nn.Parameter(theta)
            else:
                self.register_buffer("theta", theta)
        else:
            self.theta = None

        # --- Evidence saturation (shared measurement error) ---
        if c.saturation is not None:
            log_n_sat = torch.full((H,), math.log(c.saturation))
            if c.learn_saturation:
                self.log_n_sat = nn.Parameter(log_n_sat)
            else:
                self.register_buffer("log_n_sat", log_n_sat)
        else:
            self.log_n_sat = None
        # --- Far-field evidence bound: running per-head v_inf, the per-component mean square of V (0 = not yet set) ---
        if c.far_evidence:
            self.register_buffer("v_inf_run", torch.zeros(H))

        # --- Inverse temperature on the content term of the logits (not on -log Sigma or the null slot) ---
        self.log_tau = nn.Parameter(torch.zeros(H)) if c.temperature else None
        # --- Length tempering: slope s_h = softplus(raw) > 0 (from 0.01, so it can recover) of tau_h(i) = tau_h + s_h log m_eff,i ---
        if c.length_temper is not None:
            self.temper_slope = nn.Parameter(torch.full((H,), math.log(math.expm1(0.01))))
            self.register_buffer("temper_mask", static.float() if c.length_temper == "static" else torch.ones(H))
        else:
            self.temper_slope = None
        # --- Step gain alpha_h on dV (output="innovation" and "estimate" alike) ---
        self.step_gain = nn.Parameter(torch.ones(H)) if c.step_gain else None
        # --- Linear transition: learned time step dt of this layer, initialized at transition_dt ---
        self.transition_dt = nn.Parameter(torch.tensor(float(c.transition_dt))) if c.transition_dt is not None else None

        # --- Key evidence: a_h = e^{alpha_h} - 1 scales the previous layer's evidence share into each key's noise ---
        self.key_evidence_alpha = nn.Parameter(torch.zeros(H)) if c.key_evidence else None
        # --- Key gain (key_gain_cap): log g_j = cap * sigmoid(u_h . K_j + b_h), starting near zero (b = -6) ---
        if c.key_gain_cap is not None:
            self.gain_u = nn.Parameter(torch.zeros(H, c.head_dim, 2))
            self.gain_b = nn.Parameter(torch.full((H,), -6.0))
        else:
            self.gain_u = self.gain_b = None
        # --- Token-dependent scalars, floor + softplus(.), zero weights and the bias at the parent's value ---
        eta0 = c.init_measurement_var + c.epsilon
        self.register_buffer("eta_min_sq", torch.full((H,), math.exp(-5.0) * eta0) if c.key_noise else None)
        b_eta = inv_softplus(torch.full((H,), eta0 - math.exp(-5.0) * eta0))       # eta_j^2 = eta^2 at the start
        self.key_noise_proj = self._scalar_proj(b_eta) if c.key_noise == "token" else None
        if c.key_noise == "magnitude":           # u_j = a_h + b_h m_j, b_h free in sign
            self.key_noise_a = nn.Parameter(b_eta.clone())
            self.key_noise_b = nn.Parameter(torch.zeros(H))
        self.prior_proj = (self._scalar_proj(inv_softplus(torch.full((H,), c.init_prior_weight - 1e-3)))
                           if c.query_prior else None)
        if c.query_prior:                        # c_h is unused: a fixed buffer under the same name
            value = self.log_c.data
            del self.log_c
            self.register_buffer("log_c", value)
        self.step_proj = self._scalar_proj(inv_softplus(torch.ones(H))) if c.token_step else None

        # --- Contamination model: beta_h = logit of the prior probability of relevance ---
        self.beta = nn.Parameter(torch.full((H,), c.init_relevance_logit)) if c.weight == "mixture" else None

        # --- Evaluation memory: process the queries in blocks of this size (None = all at once) ---
        self.query_chunk = None
        self._window_cache = {}      # kernel="triton_window": N -> per-head windows (fixed decay only)

        # --- QK normalization: |Q_i| = |K_j| = s_h ---
        self.log_qk_scale = (nn.Parameter(torch.full((H,), 0.5 * math.log(c.init_qk_scale_sq * D)))
                             if c.qk_norm else None)

        init_complex_linear_(self.W_q, init_complex_matrix(c.d_model, width), "in")
        init_complex_linear_(self.W_k, init_complex_matrix(c.d_model, width), "in")
        init_complex_linear_(self.W_v, init_complex_matrix(c.d_model, width), "in")
        init_complex_linear_(self.W_o, init_complex_matrix(width, c.d_model), "out")

    def _scalar_proj(self, bias):
        """A per-head scalar from the token: z -> w_h . z + b_h [.., H], zero weights and bias `bias` [H]."""
        proj = nn.Linear(self.config.d_model, self.config.n_heads)
        nn.init.zeros_(proj.weight)
        with torch.no_grad():
            proj.bias.copy_(bias)
        return proj

    # ------------------------------------------------------------------

    def sde_params(self):
        """
        Constrained per-head parameters: dict of [H] tensors (omega is [H, head_dim]). sigma_sq is always the
        forcing per unit time, whichever quantity is learned; log_prior_precision is log gamma^-2;
        log_saturation is log S_max (None without saturation).
        """
        c = self.config
        if self.decay_beta is None:
            mu = self.mu
        else:
            above = (torch.exp(self.decay_beta) if c.learn_decay_param == "log"
                     else F.softplus(self.decay_beta / 10))
            mu = self.decay_w_max * (self.decay_b_floor + above)
        omega = c.omega_rescale * (torch.stack([self.omega, -self.omega], dim=-1).flatten(-2) if c.paired_frequencies
                                   else self.omega)
        forcing = lambda raw: (F.softplus(raw) if c.process_noise == "variance"
                               else torch.where(mu > 0, 2 * mu * F.softplus(raw), F.softplus(raw)))
        sigma_sq = forcing(self.sigma_raw)
        sigma_sq_test = None if self.sigma_test_raw is None else forcing(self.sigma_test_raw)
        if self.forcing_mask is not None:
            sigma_sq = sigma_sq * self.forcing_mask
            sigma_sq_test = None if sigma_sq_test is None else sigma_sq_test * self.forcing_mask
        eta_sq = F.softplus(self.eta_raw) + c.epsilon
        nu = c.head_dim * F.softplus(self.nu_raw) + 2.0 + c.epsilon
        if c.prior == "tokens":
            log_prior_precision = self.log_c - torch.log(eta_sq)     # c_h I(0), I(0) = h(0) / Sigma_n(0) = 1 / eta^2
        elif c.prior == "window":
            S_bar = calibrated_evidence(mu, sigma_sq, eta_sq, c.calibration_length, self.theta)
            log_prior_precision = self.log_c + torch.log(S_bar)
        elif c.prior == "none":
            log_prior_precision = torch.full_like(eta_sq, float("-inf"))   # null slot weight exp(-inf) = 0
        else:
            log_prior_precision = -torch.log(F.softplus(self.gamma_raw) + c.epsilon)
        log_saturation = None if self.log_n_sat is None else self.log_n_sat - torch.log(eta_sq)
        rho_sq = None if self.rho_raw is None else F.softplus(self.rho_raw)
        return dict(mu=mu, omega=omega, sigma_sq=sigma_sq, eta_sq=eta_sq, nu=nu, theta=self.theta, rho_sq=rho_sq,
                    log_prior_precision=log_prior_precision, log_saturation=log_saturation,
                    sigma_sq_test=sigma_sq_test)

    def _project_in(self, W, Z):
        B, N, _ = Z.shape
        return W(Z).view(B, N, 2, self.config.n_heads, self.config.head_dim).permute(0, 1, 3, 4, 2)

    def _frame(self, p, Z_q, Z_k, Z_v, t):
        """Project and rotate into the stationary frame (Phi^-): (cos, sin, Q, K, V, V_rot), shared by forward and
        the decoding step (polar_transformer/decode.py). t: [B|1, N] positions in p's dtype."""
        c = self.config
        cos, sin = rotation_angles(p["omega"], t)
        Q = rotate(self._project_in(self.W_q, Z_q), cos, -sin)
        K = rotate(self._project_in(self.W_k, Z_k), cos, -sin)
        if self.log_qk_scale is not None:            # rotations preserve the norm
            s = torch.exp(self.log_qk_scale)[:, None, None]
            Q = s * Q / Q.pow(2).sum(dim=(-1, -2), keepdim=True).add(c.epsilon).sqrt()
            K = s * K / K.pow(2).sum(dim=(-1, -2), keepdim=True).add(c.epsilon).sqrt()
        V = self._project_in(self.W_v, Z_v)          # current estimate, in its own frame
        V_rot = rotate(V, cos, -sin) if c.rotate_values else V
        return cos, sin, Q, K, V, V_rot

    def _windows(self, p, N):
        """kernel="triton_window": per-head windows (a tuple of H ints), ceil(window_horizons / mu_h) capped at
        window_cap (polar_transformer/fused_window_reference.py, horizon_windows). With a fixed decay (a buffer) they are
        computed once per length; a learned decay is read back every call (a device synchronization)."""
        from .fused_window_reference import horizon_windows
        c = self.config
        top = 2 ** 30               # not N: with irregular positions a lag (in time units) can exceed N
        if self.decay_beta is not None:
            return tuple(horizon_windows(p["mu"], c.window_horizons, top, cap=c.window_cap).tolist())
        if N not in self._window_cache:
            self._window_cache[N] = tuple(horizon_windows(p["mu"], c.window_horizons, top,
                                                          cap=c.window_cap).tolist())
        return self._window_cache[N]

    def forward(self, Z_q, Z_k=None, Z_v=None, t_measure=None, causal=True, return_metadata=False, key_share=None):
        """
        Args:
            Z_q, Z_k, Z_v: real inputs [B, N, d_model] (Z_k, Z_v default to Z_q).
            t_measure:     observation times [B, N]; None means regular positions 0..N-1.
            causal:        restrict attention to j <= i.
            return_metadata: also return attention weights, evidence and other diagnostics.
            key_share:     the previous layer's evidence share [B, N, H] (config.key_evidence; None = zero).

        Returns:
            out [B, N, d_model] = W_o dV (to be added to the residual stream), and a dict with the per-head
            parameters (plus diagnostics if return_metadata; with key_evidence, "share" [B, N, H] for the next layer).
        """
        c = self.config
        Z_k = Z_q if Z_k is None else Z_k
        Z_v = Z_q if Z_v is None else Z_v
        B, N, _ = Z_q.shape
        p = self.sde_params()

        if t_measure is None:
            t = torch.arange(N, device=Z_q.device, dtype=p["mu"].dtype)[None]
        else:
            t = t_measure.to(p["mu"].dtype)

        cos, sin, Q, K, V, V_rot = self._frame(p, Z_q, Z_k, Z_v, t)

        # --- Key gain: log g_j = cap * sigmoid(u_h . K_j + b_h), from the unrotated key (content, not position) ---
        log_gain = None
        if self.gain_u is not None:
            z = torch.einsum("bnhdc,hdc->bnh", self._project_in(self.W_k, Z_k), self.gain_u) + self.gain_b
            log_gain = (c.key_gain_cap * torch.sigmoid(z))[:, None]          # [B, 1, N, H]

        # --- Key evidence: eta_j^2 = eta^2 / (1 + a_h s_j), added to Sigma_n as its change from eta^2 ---
        d_eta = None
        if self.key_evidence_alpha is not None and key_share is not None:
            a = torch.expm1(self.key_evidence_alpha)
            d_eta = (p["eta_sq"] / (1 + a * key_share) - p["eta_sq"])[:, None]   # [B, 1, N, H]
        # --- Key noise: eta_j^2 = eta_min^2 + softplus(u_j), entering Sigma_n as its change from eta^2 ---
        if c.key_noise:
            if c.key_noise == "token":
                u = self.key_noise_proj(Z_k)                                    # [B, N, H]
            else:                                # m_j = |K_j| / sqrt(2 head_dim), rotation-invariant
                m_j = K.pow(2).mean(dim=(-1, -2)).add(c.epsilon).sqrt()
                u = self.key_noise_a + self.key_noise_b * m_j
            eta_j_sq = self.eta_min_sq + F.softplus(u.to(p["eta_sq"].dtype))
            d_eta = (eta_j_sq - p["eta_sq"])[:, None]                           # [B, 1, N, H]
        # --- Query prior: log gamma_i^-2 = log(c_min + softplus(w . z_i + b)) - log eta^2 [B, N, H] ---
        null_q = None
        if self.prior_proj is not None:
            c_i = 1e-3 + F.softplus(self.prior_proj(Z_q).to(p["eta_sq"].dtype))
            null_q = torch.log(c_i) - torch.log(p["eta_sq"])

        if c.kernel != "explicit":          # two softmax passes (polar_transformer/flex.py); no per-pair diagnostics
            if return_metadata:
                raise ValueError("return_metadata needs kernel='explicit'")
            tau = self._tau(p, t, 0, N)                             # [H], or [B|1, N, H] with length tempering
            if c.kernel == "triton":
                from .fused import triton_update                    # imports Triton only when used
                update = triton_update
            elif c.kernel == "triton_window":
                from functools import partial
                from .fused_window import triton_window_update
                update = partial(triton_window_update, window=self._windows(p, N), regular=t_measure is None)
            else:
                update = {"flex": flex_update, "blocked": blocked_update}.get(c.kernel, two_pass_update)
            dV, step = update(p, t, Q, K, V, V_rot, cos, sin, c, tau, causal)
        else:
            if c.far_evidence:      # v_inf from the running mean (updated in training), so no position sees the batch
                with torch.no_grad():
                    v_batch = V.float().pow(2).mean(dim=(0, 1, 3, 4))                    # [H]
                    if self.training:
                        self.v_inf_run.copy_(torch.where(self.v_inf_run > 0, 0.99 * self.v_inf_run + 0.01 * v_batch,
                                                         v_batch))
                    p["log_v_inf"] = torch.log(torch.where(self.v_inf_run > 0, self.v_inf_run, v_batch))
            # --- Update, over blocks of queries when query_chunk is set (rows are independent; same result) ---
            chunk = self.query_chunk if self.query_chunk and not return_metadata and N > self.query_chunk else N
            if self.query_chunk and not return_metadata:   # and at most ~2^26 pairs per [B, chunk, N, H] tensor
                chunk = min(chunk, max(64, (1 << 26) // (B * N * c.n_heads)))
            rows = []
            for i0 in range(0, N, chunk):    # keep the per-pair weights only for the metadata (one block then)
                r = self._rows(p, t, Q, K, V, V_rot, cos, sin, i0, min(i0 + chunk, N), causal, d_eta, log_gain,
                               null_q)
                rows.append(r if return_metadata else (r[0], None, None, None, r[4], None, r[6]))
            dV = torch.cat([r[0] for r in rows], dim=1)
            S_eff = torch.cat([r[4] for r in rows], dim=1)
            denom = torch.cat([r[6] for r in rows], dim=1)
            step = S_eff / denom

        if self.step_gain is not None:
            dV = dV * self.step_gain[:, None, None].to(dV.dtype)                # dV [B, N, H, D, 2]
        if self.step_proj is not None:                                          # alpha_i per query [B, N, H]
            dV = dV * F.softplus(self.step_proj(Z_q)).to(dV.dtype)[..., None, None]
        if self.transition_dt is not None:   # advance the new estimate by Phi(dt) = e^{i omega dt}: Phi (V + dV) - V
            theta = p["omega"] * self.transition_dt                             # [H, D]
            dV = rotate(V + dV, torch.cos(theta).to(dV.dtype), torch.sin(theta).to(dV.dtype)) - V
        X = dV + V if c.output == "estimate" else dV                            # new estimate, or innovation
        out = self.W_o(X.permute(0, 1, 4, 2, 3).reshape(B, N, -1))     # [re heads..., im heads...]

        info = self._param_summary(p)
        info["step_mean"] = step.detach().mean(dim=(0, 1))   # per-head mean step over batch and positions
        if c.key_evidence:
            info["share"] = step                                                # for the next layer's keys
        if return_metadata:
            _, A_hat, null, S, _, m, _ = rows[0]
            info.update(self._metadata(p, A_hat, null, S, S_eff, m, denom, dV))
        return out, info

    def _tau(self, p, t, i0, i1):
        """The inverse temperature of query rows i0..i1-1: tau_h [H] (None without temperature), or with length
        tempering tau_h(i) = tau_h + s_h log m_eff,i [B|1, nq, H], m_eff,i = sum_{j <= i} E_ij^2 (i + 1 in a static
        head, saturating at 1 / (1 - e^{-2 mu}) in a decaying one; unit spacing)."""
        tau = torch.exp(self.log_tau) if self.log_tau is not None else None
        if self.temper_slope is None:
            return tau
        n = (t[:, i0:i1] - t[:, :1] + 1)[..., None]                             # keys up to query i [B|1, nq, 1]
        two_mu = 2 * p["mu"]
        m_eff = torch.where(two_mu > 0, torch.expm1(-two_mu * n) / torch.expm1(-two_mu).clamp_max(-1e-12), n)
        return tau + F.softplus(self.temper_slope) * self.temper_mask * torch.log(m_eff)

    def _rows(self, p, t, Q, K, V, V_rot, cos, sin, i0, i1, causal, d_eta=None, log_gain=None, null_q=None):
        """The update of queries i0..i1-1 against all keys: (dV, A_hat, null, S, S_eff, m, denom), rows i0..i1-1.
        d_eta [B, 1, N, H]: each key's change of measurement noise (key_evidence, key_noise), or None.
        log_gain [B, 1, N, H]: each key's log gain (key_gain_cap), added to its logit, or None.
        null_q [B, N, H]: each query's null logit log gamma_i^-2 (query_prior), or None (the head's)."""
        c = self.config
        N = K.shape[1]

        # --- Dynamics and conditioned measurement model (all [B|1, nq, N, H]) ---
        lags = (t[:, i0:i1, None] - t[:, None, :]).abs()[..., None]
        E = torch.exp(-p["mu"] * lags)
        log_h, c_noise = inflation_terms(p["theta"], p["mu"], lags)
        h = E * E if p["theta"] is None else torch.exp(log_h)
        if c.flat_precision and c.brownian_static:   # Sigma_n = eta^2, plus sigma^2 dt in the static heads
            Sigma = p["eta_sq"] + (p["mu"] == 0) * p["sigma_sq"] * lags
        elif c.flat_precision:                                                  # Sigma_n = eta^2 at every lag
            Sigma = p["eta_sq"].expand_as(E)
        else:
            Sigma = dka_covariance(p["mu"], p["sigma_sq"], p["eta_sq"], lags, c_noise)
        if d_eta is not None:                                                   # key evidence: per-key eta_j^2
            Sigma = Sigma + d_eta

        if c.residual == "polar_obs":            # tangential noise Sigma_{n,t} = eta^2 + rho^2 m_j^2 + forcing
            if c.polar_magnitude == "constant":                                 # learned m_h^2 [H]
                k_sq = torch.exp(self.log_m_sq)
            else:                                                               # m_j^2 [B, 1, N, H]
                k_sq = K.pow(2).sum(dim=(-1, -2))[:, None]
            force = lambda m2: (m2 * (1 - E * E) / (2 * c.head_dim) if c.polar_forcing == "magnitude"
                                else forcing_variance(p["mu"], p["sigma_sq"], lags))   # m^2 (1 - E^2) / 2d or v_inf (1 - E^2)
            sigma_t = p["eta_sq"] + p["rho_sq"] * k_sq                          # measurement noise sigma_t^2
            Sigma = sigma_t + force(k_sq)                                       # the information's scale
            if c.polar_magnitude == "information":   # the test at a common scale: m_h^2 in place of m_j^2
                m2_test = torch.exp(self.log_m_sq)
                sigma_test = p["eta_sq"] + p["rho_sq"] * m2_test
                if c.polar_test == "total":
                    sigma_test = sigma_test + force(m2_test)

        # --- Robust logits L = -log Sigma_n - kappa log(1 + d^2 / nu) ---
        if c.residual == "polar":                                                # direction vs direction
            R_sq = polar_residual_norm_sq(Q[:, i0:i1], K, E, c.epsilon)
        elif c.residual == "polar_obs":          # 2 m_j^2 (1 - c): the test in the key's own units, no E
            if c.polar_magnitude == "token":
                R_sq = polar_residual_norm_sq(Q[:, i0:i1], K, 1.0, c.epsilon)
            else:                                # 2 m_h^2 (1 - c): the direction alone
                R_sq = 2 * torch.exp(self.log_m_sq) * cosine_distance(Q[:, i0:i1], K, c.epsilon)
        elif c.residual == "dot":                                                # cross term only
            R_sq = dot_residual(Q[:, i0:i1], K, E)
        elif c.residual == "dot_noE":                                            # cross term, not attenuated
            R_sq = dot_residual(Q[:, i0:i1], K, 1.0)
        else:
            R_sq = dka_residual_norm_sq(Q[:, i0:i1], K, E, h, c_noise)
        R_sq = _graph_break(R_sq)     # always: other variants (static heads, no lift, gates) hit the same NaN
        tau = self._tau(p, t, i0, i1)
        if tau is not None and tau.dim() == 3:
            tau = _graph_break(tau[:, :, None, :])                              # [B|1, nq, 1, H]
        if c.weight == "mixture":                                              # w = P(relevant | key)
            Sigma_inf = p["sigma_sq"] / (2 * p["mu"]) + p["eta_sq"]
            K_sq = K.pow(2).sum(dim=(-1, -2))[:, None]
            logits = mixture_logits(R_sq, K_sq, Sigma, Sigma_inf, c.head_dim, self.beta, tau)
        elif c.test_scale != "sigma_n":      # match tested at its own scale, influence from 1/Sigma_n
            if c.test_scale == "measurement":                                   # Sigma_test = eta^2
                Sigma_test = p["eta_sq"].expand_as(Sigma)
            else:                                                               # its own forcing
                Sigma_test = dka_covariance(p["mu"], p["sigma_sq_test"], p["eta_sq"], lags)
            if d_eta is not None:
                Sigma_test = Sigma_test + d_eta
            content = robust_logits(R_sq, Sigma_test, p["nu"], c.head_dim, c.robust_weight) + torch.log(Sigma_test)
            logits = (content if tau is None else tau * content) - torch.log(Sigma)
        elif c.residual == "polar_obs" and c.polar_magnitude == "information":
            # the test at the common scale m_h^2 / sigma_test, the information m_j^2 / Sigma_{n,t}: swap the test's
            # -log sigma_test for -log Sigma_{n,t} (the key's own magnitude enters below, through log m_j^2)
            logits = robust_logits(R_sq, sigma_test, p["nu"], c.head_dim, c.robust_weight)
            if tau is not None:
                logits = temper_content(logits, sigma_test, tau)
            logits = logits + torch.log(sigma_test) - torch.log(Sigma)
        elif c.residual == "polar_obs" and c.polar_test == "measurement":
            # the test at the measurement scale sigma_t^2, the information from Sigma_{n,t}: swap the -log sigma_t^2
            # of the test's logits for -log Sigma_{n,t}
            logits = robust_logits(R_sq, sigma_t, p["nu"], c.head_dim, c.robust_weight)
            if tau is not None:
                logits = temper_content(logits, sigma_t, tau)
            logits = logits + torch.log(sigma_t) - torch.log(Sigma)
        else:
            logits = robust_logits(R_sq, Sigma, p["nu"], c.head_dim, c.robust_weight)
            if tau is not None:                                                 # content term only (Pearson VII)
                logits = temper_content(logits, Sigma, tau)
        if c.residual == "polar":            # kappa = E^2 |K|^2 / Sigma_n: key length as confidence (E^2 enters via h)
            logits = logits + torch.log(K.pow(2).mean(dim=(-1, -2)) + c.epsilon)[:, None]
        elif c.residual == "polar_obs":      # log kappa^obs + log w, kappa^obs = m_j^2 / Sigma_{n,t} (E^2 enters via h)
            logits = logits + torch.log(k_sq + c.epsilon)
        if log_gain is not None:             # the key's gain multiplies its information (numerator and S), not the test
            logits = logits + log_gain
        if causal:
            mask = torch.arange(N, device=K.device)[None, :] <= torch.arange(i0, i1, device=K.device)[:, None]
            logits = logits.masked_fill(~mask[None, :, :, None], float("-inf"))

        # --- Stabilized weights: subtract the max over the keys and the null slot (logit -log gamma^2) ---
        null_logit = p["log_prior_precision"]                                  # [H]
        if c.residual == "polar_obs" and c.prior == "tokens":   # gamma_i^-2 = c_h kappa_ii, the token's own precision
            kq = (torch.exp(self.log_m_sq) if c.polar_magnitude == "constant"    # m_i^2 [B, nq, H]
                  else K[:, i0:i1].pow(2).sum(dim=(-1, -2)))
            null_logit = self.log_c + torch.log(kq + c.epsilon) - torch.log(p["eta_sq"] + p["rho_sq"] * kq)
        if null_q is not None:                                                  # gamma_i^-2 = c_i / eta^2
            null_logit = null_q[:, i0:i1]
        m = torch.maximum(logits.amax(dim=2), null_logit)                       # [B, nq, H]
        A = torch.exp(logits - m[:, :, None, :])
        null = torch.exp(null_logit - m)                                        # gamma^-2 e^{-m}
        S = (A * h).sum(dim=2)                                                  # information e^{-m} S_i
        if p["log_saturation"] is None:
            S_eff = S
        else:                                                                   # S / (1 + S / S_max), scaled by e^{-m}
            S_eff = S / (1 + S * torch.exp(m - p["log_saturation"]))
        if c.far_evidence:                       # S_eff / (1 + v_inf T), T = sum_j a_j (1 - E_j^2), scaled by e^{-m}
            T = (A * (1 - h)).sum(dim=2)
            S_eff = S_eff / (1 + T * torch.exp(m + p["log_v_inf"]))

        # --- Aggregate decayed values, counter-rotate (Phi^+), proximal innovation ---
        # Euclidean: the measurement E U v_j of h x_i is attenuated, so each key's estimate is U v_j / E (weight A E^2).
        # Polar: the transported direction is unbiased for u_i, so each key's estimate is U v_j itself (weight A E^2).
        A_hat = A * (h if c.plain_values or c.residual in ("polar", "polar_obs") else E)
        M = torch.einsum("bijh,bjhdc->bihdc", A_hat, V_rot)
        if c.rotate_values:
            M = rotate(M, cos[:, i0:i1], sin[:, i0:i1])
        if S_eff is not S:                                                      # same estimate M / S, discounted step
            A_hat = A_hat * (S_eff / S)[:, :, None, :]
            M = M * (S_eff / S)[..., None, None]
        denom = null + S_eff                                                    # e^{-m} (gamma^-2 + S_eff_i)
        dV = (M - S_eff[..., None, None] * V[:, i0:i1]) / denom[..., None, None]
        return dV, A_hat, null, S, S_eff, m, denom

    # ------------------------------------------------------------------

    def _param_summary(self, p):
        """Per-head physical parameters (keys as in RFA where they mean the same thing; prior_weight is c_h)."""
        mu = p["mu"]
        v_inf = torch.where(mu > 0, p["sigma_sq"] / (2 * mu).clamp_min(1e-12), torch.full_like(mu, float("inf")))
        summary = {
            "mu_v": mu, "sigma_sq_v": p["sigma_sq"], "sigma_tilde_sq_v": v_inf, "eta_sq_v": p["eta_sq"],
            "gamma_sq_v": torch.exp(-p["log_prior_precision"]), "nu_over_d": p["nu"] / self.config.head_dim,
        }
        if self.decay_beta is not None:             # learned decay in units of the coupling, every block
            summary["b_all"] = mu / self.decay_w_max
        if p["sigma_sq_test"] is not None:          # both forcings, logged for every block during training
            summary["v_inf_all"] = v_inf
            summary["v_inf_test_all"] = p["sigma_sq_test"] / (2 * mu).clamp_min(1e-12)
        if self.config.prior in ("tokens", "window"):
            summary["prior_weight"] = torch.exp(self.log_c)
        if p["theta"] is not None:
            summary["zeta"] = torch.sigmoid(p["theta"])
        if p["rho_sq"] is not None:
            summary["rho_sq"] = p["rho_sq"]
        if self.log_n_sat is not None:
            summary["saturation"] = torch.exp(self.log_n_sat)
        if self.beta is not None:
            summary["relevance_prior"] = torch.sigmoid(self.beta)
        return summary

    def _metadata(self, p, A_hat, null, S, S_eff, m, denom, dV):
        """
        Diagnostics. The update is dV_i = sum_j attn[i, j] Phi+_i V~_j - step_i V_i with attn = A_hat / denom
        and step = S_eff / denom; 1 - step is the share of the null slot (abstention). Without saturation S_eff = S.
        """
        D = self.config.head_dim
        H = p["mu"].shape[0]
        eigenvals = torch.stack([-p["mu"][:, None].expand(H, D), p["omega"]]).reshape(2, 1, H * D, 1)
        return {
            "attn_mat": A_hat / denom[:, :, None, :],  # weight of each (counter-rotated) value [B, N, N, H]
            "step": S_eff / denom,                   # S_eff_i / (gamma^-2 + S_eff_i), the gain [B, N, H]
            "null_share": null / denom,              # 1 - step
            "log_evidence": torch.log(S) + m,        # log S_i, the information from the context [B, N, H]
            "P_tot": torch.log(S) + m,               # (same, under RFA's key for the plotting code)
            "log_evidence_eff": torch.log(S_eff) + m,  # log S_eff_i, after saturation (= log_evidence without it)
            "posterior_var": torch.exp(-m) / denom,  # 1 / (gamma^-2 + S_eff_i)
            "dV": dV,                                # innovation in the eigenbasis [B, N, H, D, 2]
            "eigenvals": eigenvals,
        }
