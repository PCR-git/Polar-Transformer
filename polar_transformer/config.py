from dataclasses import dataclass
from typing import Literal, Optional


def _rfa_kernel(args):
    """RFA's kernel from args.dka_kernel: 'triton' means the fused kernel for the lean RFA (flat precision, exponential
    weight) and FlexAttention for any other RFA."""
    kernel = getattr(args, "dka_kernel", "explicit")
    if kernel == "triton":
        lean = getattr(args, "rfa_flat_precision", False) and not args.use_robust_weight
        return "triton" if lean else "flex"
    return kernel


@dataclass(frozen=True)
class RFAConfig:
    """
    Configuration of a multi-head Isotropic RFA layer.

    Shapes: d_model is the real input/output width. Each head works in a complex
    space of dimension head_dim (stored as head_dim real/imaginary pairs), i.e. the
    projections map d_model -> 2 * n_heads * head_dim.
    """

    d_model: int
    n_heads: int
    head_dim: int

    # --- Dynamics: eigenvalues lambda_k = -mu + i*omega_k (per head) ---
    frequency_init: Literal["rope", "spectral"] = "rope"  # "spectral" = SC-RFA: spectrum partitioned across heads
    decay_init: Literal["spectral", "log_linear"] = "spectral"  # "spectral": mu_h = damping * omega_h,max
    damping: float = 0.05            # SC-RFA damping coefficient b
    zero_decay_frac: float = 0.25    # Fraction of (lowest-frequency) heads with mu = 0
    decay_scale: float = 1.0         # Multiplies the initial decay rates
    omega_rescale: float = 1.0       # Multiplies all rotation frequencies
    rope_base: float = 10000.0       # base of the RoPE spectrum the frequencies are taken from
    # True: the head's head_dim complex coordinates use head_dim / 2 frequencies, each twice as (+omega, -omega) (the
    # lifted layout, d -> 2d projections); False: one frequency per complex coordinate, head_dim distinct frequencies
    # (no lift: d -> d projections, a head's d channels read as d / 2 complex coordinates, as RoPE stores one of each
    # conjugate pair). From args.no_lift
    paired_frequencies: bool = True
    learn_rotations: bool = False

    # --- Noise model ---
    # "variance":     learn the process noise variance sigma^2 (paper experiments)
    # "steady_state": learn the steady-state variance sigma^2 / (2 mu) (better conditioned)
    process_noise: Literal["variance", "steady_state"] = "variance"
    init_steady_state_var: float = 0.1
    init_measurement_var: float = 1.0
    init_nu_over_d: float = 4.0
    # flat precision: Sigma = eta^2 + gamma^2 + cov_eps (its lag-0 value) at every lag, so the DLE bias is constant and
    # the residual is scaled the same at every lag (the lean RFA with robust_weight=False)
    flat_precision: bool = False

    # --- Attention weights ---
    robust_weight: bool = True       # Student-t (power-law) weight; False = exponential weight
    # "robust": w from robust_weight (scale mixture). "mixture": w = P(relevant | key) in a contamination model whose
    # background is the stationary distribution of a key, N(0, Sigma_inf), Sigma_inf = v_inf + eta^2 (Gaussian
    # components): w = sigmoid(lambda + beta_h), lambda = log(Sigma_inf / Sigma_n) + (|K|^2 / Sigma_inf - R^2 / Sigma_n) / d,
    # beta_h = logit pi_h learned. Far keys (E -> 0) get w -> pi_h whatever their content. temperature=True multiplies
    # the content term (|K|^2 / Sigma_inf - R^2 / Sigma_n) by tau_h.
    weight: Literal["robust", "mixture"] = "robust"
    init_relevance_logit: float = 0.0  # initial beta_h (weight="mixture")

    # --- Ablations ---
    dle_bias: bool = True            # Additive log-precision bias log(P_dt); False = no bias
    dle_gate: bool = True            # Multiplicative precision in the Mahalanobis distance; False = 1/sqrt(d)
    full_residual_norm: bool = True  # False = use only the cross term (dot-product attention)
    rotate_values: bool = True       # False = aggregate values without rotation or counter-rotation (M2.4)

    # --- Output: "innovation" = W_o (V_bar - V), as in the paper's Algorithm 1 (comparable with DKA);
    # "estimate" = W_o V_bar, as in the paper's experiments and all checkpoints trained before DKA ---
    output: Literal["innovation", "estimate"] = "innovation"
    # --- Prior on the current state: "flat" = maximum likelihood (the paper's RFA); "tokens" = DKA's proximal prior,
    # a null slot gamma^-2 worth c_h agreeing lag-0 tokens, giving dV = (M - S V) / (gamma^-2 + S) with S = sum a ---
    prior: Literal["flat", "tokens"] = "flat"
    init_prior_weight: float = 1.0
    zero_rotations: bool = False
    zero_decay: bool = False
    zero_process_noise: bool = False
    zero_key_measurement_noise: bool = False

    # --- Numerics ---
    epsilon: float = 1e-5
    cov_epsilon: float = 1e-2
    min_exponent: float = -10.0
    max_exponent: float = 0.0

    # --- Computation: "explicit" (weights materialized, chunked over queries), "two_pass" (the two softmax passes
    # of polar_transformer.flex, the form of the fused kernel; weights still materialized), "flex" (the two passes through
    # FlexAttention, memory linear in the length; mu > 0 in every head) or "blocked" (the fused kernel's reference
    # for the lean RFA, polar_transformer/fused_reference.py: flat precision and the exponential weight) or "triton" (the lean RFA
    # through the fused kernel, polar_transformer/fused.py) ---
    kernel: Literal["explicit", "two_pass", "flex", "blocked", "triton"] = "explicit"

    def __post_init__(self):
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even (conjugate frequency pairs), got {self.head_dim}")
        if self.kernel not in ("explicit", "two_pass", "flex", "blocked", "triton"):
            raise ValueError(f"kernel must be 'explicit', 'two_pass', 'flex', 'blocked' or 'triton', got {self.kernel!r}")
        if self.kernel in ("two_pass", "flex") and (self.zero_decay or self.zero_decay_frac > 0 or self.flat_precision):
            raise ValueError(f"kernel={self.kernel!r} needs mu > 0 in every head (no zero_decay, zero_decay_frac = 0) "
                             "and the lag-dependent precision")
        if self.kernel in ("blocked", "triton") and (not self.flat_precision or self.robust_weight or not self.dle_bias
                                         or not self.dle_gate or not self.full_residual_norm):
            raise ValueError(f"kernel={self.kernel!r} computes the lean RFA: flat_precision=True, robust_weight=False, "
                             "with the DLE bias and gate and the full residual norm")

    @classmethod
    def from_args(cls, args, d_model, n_heads, head_dim):
        """Build a config from the argparse-style `args` used by the training notebooks."""
        removed = {
            "learn_t_shift": True, "learn_decay": True, "sep_params": True, "use_colored_prior": True,
            "use_inner_residual": True, "add_gaussian_noise": True, "use_complex_conj_constraint": False,
            "compute_pulled_forward_estimates": True,
        }
        for name, bad in removed.items():
            if getattr(args, name, not bad) == bad:
                raise ValueError(f"args.{name}={bad} is no longer supported (feature removed in the refactor).")
        if getattr(args, "use_complex_input_norm", 0) or getattr(args, "use_complex_output_norm", False):
            raise ValueError("args.use_complex_input_norm / use_complex_output_norm are no longer supported (feature removed).")
        if getattr(args, "additive_bias_type", 1) not in (0, 1) or getattr(args, "multiplicative_bias_type", 1) not in (0, 1):
            raise ValueError("Only additive/multiplicative_bias_type 0 (off) or 1 (DLE) are supported.")

        if getattr(args, "scale_decay_by_time_interval", False):
            decay_scale = args.max_fixed_decay / (args.seq_len - 1)
        else:
            decay_scale = 1.0

        use_sc = args.use_SC_RoPE
        return cls(
            d_model=d_model, n_heads=n_heads, head_dim=head_dim,
            frequency_init="spectral" if use_sc else "rope",
            decay_init="log_linear" if (args.use_log_linear_decay and not use_sc) else "spectral",
            damping=args.damping,
            zero_decay_frac=args.zero_frac,
            decay_scale=decay_scale,
            omega_rescale=args.omega_rescale,
            rope_base=getattr(args, "rope_base", 10000.0),
            paired_frequencies=not getattr(args, "no_lift", False),
            learn_rotations=args.learn_rotations,
            process_noise="steady_state" if args.use_ss_process_noise else "variance",
            init_steady_state_var=args.target_ss_process_var,
            init_measurement_var=args.target_measurement_var,
            robust_weight=args.use_robust_weight,
            weight=getattr(args, "dka_weight", "robust"),
            init_relevance_logit=getattr(args, "dka_init_relevance_logit", 0.0),
            dle_bias=args.additive_bias_type == 1,
            dle_gate=args.multiplicative_bias_type == 1,
            full_residual_norm=bool(args.use_full_residual_norm),
            rotate_values=args.rotate_values,
            output=getattr(args, "rfa_output", "estimate"),
            prior=getattr(args, "rfa_prior", "flat"),
            init_prior_weight=getattr(args, "rfa_init_prior_weight", 1.0),
            zero_rotations=args.zero_rotations,
            zero_decay=args.lambda_real_zero,
            zero_process_noise=args.zero_process_noise,
            zero_key_measurement_noise=args.zero_key_measurement_noise,
            epsilon=args.epsilon,
            min_exponent=args.min_exponent,
            max_exponent=args.max_exponent,
            flat_precision=getattr(args, "rfa_flat_precision", False),
            kernel=_rfa_kernel(args),
        )


@dataclass(frozen=True)
class DKAConfig:
    """
    Configuration of a multi-head Isotropic DKA layer (Dynamical_Kernel_Attention.tex, Algorithm 1).

    Shapes as in RFAConfig: each head works in a complex space of dimension head_dim, so the projections
    map d_model -> 2 * n_heads * head_dim.
    """

    d_model: int
    n_heads: int
    head_dim: int

    # --- Dynamics: eigenvalues lambda_k = -mu + i*omega_k (per head); as in RFAConfig ---
    frequency_init: Literal["rope", "spectral"] = "spectral"  # "spectral" = SC-DKA
    decay_init: Literal["spectral", "log_linear"] = "spectral"  # "spectral": mu_h = damping * omega_h,max
    damping: float = 0.05
    zero_decay_frac: float = 0.0     # DKA uses slow heads rather than mu = 0 (the mu = 0 path is supported)
    decay_scale: float = 1.0
    omega_rescale: float = 1.0
    rope_base: float = 10000.0
    # True: head_dim / 2 frequencies, each on two coordinates (+omega, -omega) (the lifted layout); False: one per
    # complex coordinate (no lift, args.no_lift; see RFAConfig.paired_frequencies)
    paired_frequencies: bool = True
    learn_rotations: bool = False

    # --- Noise model ---
    # "variance":     learn the forcing per unit time sigma^2 (v_inf = sigma^2 / (2 mu))
    # "steady_state": learn the stationary variance v_inf (sigma^2 for mu = 0 heads), as in Algorithm 1
    process_noise: Literal["variance", "steady_state"] = "variance"
    init_steady_state_var: float = 0.1   # initial v_inf (in "variance" mode sigma^2 = 2 mu v_inf, equal rho across heads)
    init_measurement_var: float = 1.0
    init_nu_over_d: float = 4.0

    # --- Attention weights ---
    robust_weight: bool = True       # Student-t (power-law) weight; False = exponential weight
    # "robust": w from robust_weight (scale mixture). "mixture": w = P(relevant | key) in a contamination model whose
    # background is the stationary distribution of a key, N(0, Sigma_inf), Sigma_inf = v_inf + eta^2 (Gaussian
    # components): w = sigmoid(lambda + beta_h), lambda = log(Sigma_inf / Sigma_n) + (|K|^2 / Sigma_inf - R^2 / Sigma_n) / d,
    # beta_h = logit pi_h learned. Far keys (E -> 0) get w -> pi_h whatever their content. temperature=True multiplies
    # the content term (|K|^2 / Sigma_inf - R^2 / Sigma_n) by tau_h.
    weight: Literal["robust", "mixture"] = "robust"
    init_relevance_logit: float = 0.0  # initial beta_h (weight="mixture")

    # --- Proximal prior on the current estimate (the null slot) ---
    # "tokens": gamma^-2 = c_h I(0) = c_h / eta^2, the prior is worth c_h agreeing tokens at lag 0, so a single
    #           agreeing token takes the step 1 / (1 + c_h) in every head, whatever its noise and decay
    # "window": gamma^-2 = c_h S_bar_h, S_bar_h the information of a whole context of agreeing tokens (Appendix G);
    #           slow heads then need many agreeing tokens to update (kept for comparison)
    # "direct": learn gamma^2
    # "none":   no null slot (gamma^-2 = 0): every step is a full step to the context's estimate. Ablation that keeps the
    #           stationary measurement model (h = E^2); with inflation zeta -> 1 as well it is RFA (innovation output)
    prior: Literal["tokens", "window", "direct", "none"] = "tokens"
    init_prior_weight: float = 1.0   # initial c_h ("tokens", "window"); c_h = 1 with "tokens" is softmax-plus-one-like
    calibration_length: int = 512    # prior="window": context length over which S_bar is summed (the training length)
    init_prior_var: float = 1.0      # initial gamma^2 for prior="direct"

    # --- Variance inflation (Appendix F): None = DKA's stationary prior; zeta in [0, 1) = initial inflation ---
    inflation: Optional[float] = None
    learn_inflation: bool = True

    # --- Evidence saturation (R12): None = tokens are independent measurements, S_i = sum_j a_ij h_ij ---
    # A float n_sat > 0 models a measurement error shared by all tokens (equicorrelation rho ~ 1 / n_sat), so the
    # information saturates, S_eff = S / (1 + S / S_max) with S_max = n_sat / eta^2 (n_sat agreeing tokens at lag 0).
    # The estimate M / S is unchanged; the step tends to n_sat / (c_h + n_sat) instead of 1 as evidence piles up.
    saturation: Optional[float] = None
    learn_saturation: bool = True
    # --- Far-field evidence bound (notes/far_evidence_notes.tex): keys within one horizon share the forcing, so their
    # pooled precision is at most S_eff = S / (1 + v_inf T), T = sum_j a_j (1 - E_j^2). v_inf is tied to the data: the
    # per-component mean square of the head's values, a running average over training batches (no gradient). The
    # estimate M / S is unchanged; only the step is discounted, as with saturation. Explicit kernel only ---
    far_evidence: bool = False

    # --- Inverse temperature: False = none; True = a learned tau_h > 0 per head (initialized at 1) multiplies the
    # content term of the logits, -kappa log(1 + R^2 / (nu Sigma)), i.e. frees the exponent kappa from nu (a Pearson
    # type VII likelihood). -log Sigma and the null slot are not tempered, so S stays the information, a <= 1/Sigma,
    # and one agreeing token still takes the step 1 / (1 + c_h).
    temperature: bool = False
    # --- Static heads (paper, Appendix "Static Heads"): the static_heads slowest heads get mu = 0, omega = 0 and no
    # forcing (sigma^2 = 0: NoPE, E = 1 and Sigma_n = eta^2 at every lag) ---
    static_heads: int = 0
    # Brownian static heads (KERPLE-like, the (0, 0, +) regime): the static heads keep the forcing of their coupled
    # decay, sigma^2 = 2 mu v_inf, so Sigma_n = eta^2 + sigma^2 dt grows linearly with lag even under flat precision
    # (a recency bias -log Sigma_n and a looser test at long lags). Needs static_heads >= 1 and kernel='explicit'
    brownian_static: bool = False
    # --- Length tempering (eq:tempering): tau_h(i) = delta_h + s_h log m_eff,i, m_eff,i = sum_{j <= i} E_ij^2 (i + 1 in
    # a static head, saturating at the memory length in a decaying one), delta_h = the learned tau_h, s_h = softplus(raw)
    # from 0.01 (softplus, not weight-decayed). "static": s_h in the static heads only; "all": in every head; None: off.
    # "default" (DKA-S): "static" when there are static heads and temperature=True, else None; tempering every head
    # costs ~10% in the fused kernel and is not expected to help the decaying heads. Needs temperature=True and kernel
    # 'explicit' or 'triton' (per-row kappa in polar_transformer/fused.py) ---
    length_temper: Optional[Literal["static", "all", "default"]] = "default"

    # --- Output: "innovation" = W_o dV (the paper); "estimate" = W_o (V + dV), the new estimate itself, as in RFA's
    # published runs (an abstaining head then passes its own value through) ---
    output: Literal["innovation", "estimate"] = "innovation"
    # --- Step gain: True = a learned unconstrained scalar alpha_h per head (initialized at 1, not weight-decayed)
    # multiplies dV before W_o, so the step is not tied to the scale of W_o (which weight decay shrinks) ---
    step_gain: bool = False
    # --- Lean parameters: with flat precision and the exponential weight, sigma^2 is unused and eta^2, nu enter only
    # through kappa = tau / (nu eta^2) (the -log eta^2 on every key and on the null slot cancels in the step), so
    # True keeps sigma_raw, eta_raw, nu_raw as fixed buffers at their initial values (same state_dict keys) and tau_h
    # carries kappa alone. The live per-head scalars are then c_h, tau_h (and alpha_h with step_gain). Brownian
    # static heads keep sigma_raw learned ---
    lean_params: bool = False
    # --- Linear transition (Polar paper, coupled estimation and prediction): advance the post-attention estimate
    # V + dV by the rotation e^{i omega dt} (decay not applied), so the output is Phi(dt)(V + dV) - V. dt is a learned
    # scalar per layer (not weight-decayed) initialized at transition_dt (1 / n_blocks); None = off ---
    transition_dt: Optional[float] = None

    # --- Ablations (as RFA's M2.4 / M2.5) and QK normalization ---
    rotate_values: bool = True       # False: aggregate the values in their own frames (no Phi^- / Phi^+ on V)
    zero_rotations: bool = False     # True: omega = 0 (decay only; mu keeps its spectral initialization)
    qk_norm: bool = False            # True: Q and K normalized per head to a learned length s_h (shared by Q and K)
    # p-RoPE (Barbero et al.): in heads whose horizon 1/mu exceeds this length (the training length), zero the
    # frequencies too low to complete a cycle within it (period 2 pi / omega > length): position-free channels
    prope_length: Optional[float] = None
    # Decay ceiling: mu_h = min(mu_h, decay_cap). With decay_cap = c / L the fast SC heads keep their high frequencies
    # alive over the training length L (E(L) = e^-c) instead of dying within a few tokens; slower heads are unchanged
    decay_cap: Optional[float] = None
    init_qk_scale_sq: float = 4.0    # initial s_h^2 / head_dim
    # Content residual: "euclidean" = ||K~ - E Q~||^2 (the paper); "polar" = the polar model's directional residual
    # E^2 |K|^2 2 (1 - cos(Q~, K~)): the key against the query direction, lag-invariant match (with qk_norm, |K| = s_h
    # and the weight stays <= 1 / Sigma_n, so the eviction bound holds); "dot" = the cross term -2 E Re<Q~, K~> alone
    # (the |K|^2 and E^2 |Q|^2 terms dropped: dot-product content, needs the exponential weight); "dot_noE" = the
    # same without the attenuation, -2 Re<Q~, K~>: the content term keeps its strength at every lag
    # "polar_obs" = the polar appendix with the test and the information separated: d^2 = 2 kappa^obs (1 - cos), with
    # kappa^obs = m_j^2 / Sigma_{n,t} in the key's own units (no E), information E^2 kappa^obs, null c_h kappa_ii
    residual: Literal["euclidean", "polar", "dot", "dot_noE", "polar_obs"] = "euclidean"
    # polar_obs forcing in Sigma_{n,t}: "constant" v_inf (1 - E^2) as in DKA, or "magnitude" m_j^2 (1 - E^2) / 2d
    polar_forcing: Literal["constant", "magnitude"] = "constant"
    init_rho_sq: float = 1e-3        # polar_obs: initial rho^2 (measurement noise rho^2 m^2 next to eta^2)
    # polar_obs magnitude: "token" m_j^2 = |K_j|^2 (magnitude as confidence), or "constant" a learned m_h^2 per head
    # (initialized at head_dim, |K|^2 at initialization) in place of every m_j^2: the keys' magnitudes then enter
    # only through their directions (the ablation of the magnitude-dependent precision); or "information": m_j^2 in
    # the information E^2 m_j^2 / Sigma_{n,t} and the null slot, the learned m_h^2 in the test, a common test scale
    # per head (an M-estimator with case weights and a common scale, notes/mm_derivation.tex)
    polar_magnitude: Literal["token", "constant", "information"] = "token"
    # polar_obs test scale: "total" Sigma_{n,t} (the appendix), or "measurement" sigma_t^2 = eta^2 + rho^2 m_j^2 alone,
    # so the test does not relax with lag and the forcing enters only the information E^2 m_j^2 / Sigma_{n,t}
    # (candidate A of notes/polar_notes.tex: each key's weight is then non-increasing in the lag for every key)
    polar_test: Literal["total", "measurement"] = "total"
    # Flat precision (as RFA's flat-prior ablation): Sigma_n = eta^2 at every lag, no accumulated forcing, so the
    # -log Sigma_n bias is constant and the residual is scaled the same at every lag; decay still enters through E
    flat_precision: bool = False
    # Zero decay: mu = 0 in every head (rotation only, E = h = 1), keeping the forcing sigma^2 = 2 mu_h v_inf of each
    # head's coupled decay, so Sigma_n = eta^2 + sigma^2 dt grows linearly with lag (a random walk, not stationary)
    zero_decay: bool = False
    # Pure rotation (with zero_decay): no forcing in the rotating (non-static) heads either, so their Sigma_n = eta^2
    # at every lag (rotation alone, no damping by lag); static heads keep theirs
    pure_rotation: bool = False
    # Plain values: each key's estimate is U v_j itself instead of the unbiased U v_j / E (weight A E^2 on U v_j
    # instead of A E), so the weights on the values sum to at most one, as in softmax attention (the polar value path)
    plain_values: bool = False
    # Key evidence: each key's measurement noise takes the previous layer's evidence share s_j = S_j / (gamma^-2 +
    # S_j) of the head with the same index (same horizon), eta_j^2 = eta^2 / (1 + a_h s_j), a_h = e^{alpha_h} - 1
    # learned from alpha_h = 0 (exactly DKA at the start; a_h > -1 keeps the noise positive). First layer: s = 0
    key_evidence: bool = False
    # Key gain: each key's information is multiplied by g_j, log g_j = key_gain_cap * sigmoid(u_h . K_j + b_h) (nats),
    # computed from the unrotated key when it is written; the robust test and the null slot are unchanged. A capped
    # case weight of the M-estimator (notes/mm_derivation.tex): a strong key can raise its own evidence above the null
    # slot (far recall), and the eviction bound still holds with a <= g_max / Sigma_n per key. None: no gain
    key_gain_cap: Optional[float] = None
    # Token-dependent scalars per head, each floor + softplus(...) and starting at the parent's value (zero weights):
    # key_noise: each key's measurement noise eta_j^2 = e^-5 eta_0^2 + softplus(u_j) in Sigma_n (the -log Sigma_n bias
    # and the test; the null slot keeps gamma^-2 = c_h / eta^2 with the head's eta), u_j = w_h . z_j + b_h from the
    # key's token ("token") or a_h + b_h m_j from its magnitude m_j = |K_j| / sqrt(2 head_dim) ("magnitude"); None:
    # the head's eta^2
    key_noise: Optional[Literal["token", "magnitude"]] = None
    # query_prior: each query's prior strength c_i = 1e-3 + softplus(w_h . z_i + b_h), gamma_i^-2 = c_i / eta^2, in
    # place of c_h (prior="tokens")
    query_prior: bool = False
    # token_step: each query's step alpha_i = softplus(w_h . z_i + b_h) on dV (from 1), in place of a per-head gain
    token_step: bool = False
    # Test scale: "sigma_n" tests the residual against its full variance Sigma_n (the paper); "measurement" tests it
    # against the measurement noise eta^2 alone, w(R^2 / (nu eta^2)), while the influence keeps 1/Sigma_n; "split"
    # tests it against Sigma_test = v_inf,test (1 - E^2) + eta^2 with its own forcing, initialized equal to the
    # influence's (exactly DKA at the start; v_inf,test = 0 is "measurement"). A selective (redescending) weight with a
    # test scale that grows with lag favors distant keys with large residuals
    test_scale: Literal["sigma_n", "measurement", "split"] = "sigma_n"
    # Learned decay: mu_h = omega_max,h (b_floor,h + softplus(beta_h / 10)), starting at the coupled mu. Heads whose
    # slowest period fits in calibration_length (every phase seen in training) may only keep horizon <= that length;
    # the others may only decay faster than the coupling (b >= its initial value), since slower decay helps in the
    # window at a cost beyond it that training cannot see. The /10 slows beta's steps under Adam
    learn_decay: bool = False
    # learn_decay with a horizon cap for the heads whose phases the window does not cover: they may also slow down,
    # until their horizon reaches learn_decay_cap * calibration_length (their weight at lag L then still decays to
    # E(L) <= e^(-1/cap)); heads already slower than the cap keep b >= its initial value. None: no slowing (above)
    learn_decay_cap: Optional[float] = None
    # learn_decay's parameterization of b above its floor: "softplus" softplus(beta / 10) (.lmu), or "log" exp(beta),
    # so each Adam step changes it by about the same ratio at any level (softplus responds ~8x less at b = 0.1 than
    # at 1, and barely at all on its flat tail, where .lmu's uncovered heads started)
    learn_decay_param: Literal["softplus", "log"] = "softplus"
    # learn_decay: the covered heads' starting b (default: the coupled value), e.g. 0.1 to start them weak and see
    # whether they strengthen
    learn_decay_init: Optional[float] = None
    # How the update is computed: "explicit" materializes every pair's weight (the reference, with diagnostics);
    # "two_pass" writes it as two softmax passes (polar_transformer/flex.py), the form a fused kernel computes; "flex" computes
    # those passes with FlexAttention (GPU; memory linear in the length; no per-pair diagnostics); "blocked" is the
    # fused kernel's reference (polar_transformer/fused_reference.py: one pass, tile by tile, hand-written backward; slow);
    # "triton" is the fused kernel (polar_transformer/fused.py; so far the lean variant: flat precision and the exponential weight);
    # "triton_window" is its per-head windowed copy (polar_transformer/fused_window.py): head h keeps the lags below its window
    kernel: Literal["explicit", "two_pass", "flex", "blocked", "triton", "triton_window"] = "explicit"
    # kernel="triton_window": each head keeps the lags below ceil(window_horizons / mu_h), window_horizons of its
    # horizons (a dropped key weighs at most e^{-window_horizons} times an agreeing key at lag 0, for any input),
    # capped at window_cap keys (e.g. the training length; None: no cap)
    window_horizons: float = 5.0
    window_cap: Optional[int] = None

    # --- Numerics ---
    epsilon: float = 1e-5

    def __post_init__(self):
        if self.length_temper == "default":
            object.__setattr__(self, "length_temper", "static" if self.static_heads and self.temperature else None)
        if self.saturation is not None and not self.saturation > 0:
            raise ValueError(f"saturation must be positive, got {self.saturation}")
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even (conjugate frequency pairs), got {self.head_dim}")
        if self.weight == "mixture" and (self.inflation is not None or self.zero_decay_frac > 0):
            raise ValueError("weight='mixture' needs the stationary prior (no inflation) and mu > 0 in every head")
        if self.inflation is not None and not 0.0 <= self.inflation < 1.0:
            raise ValueError(f"inflation must be in [0, 1), got {self.inflation}")
        if self.residual == "polar" and (self.inflation is not None or self.weight != "robust"):
            raise ValueError("residual='polar' needs h = E^2 (no inflation) and weight='robust'")
        if self.kernel in ("triton", "triton_window") and (not self.flat_precision or self.robust_weight):
            raise ValueError(f"kernel={self.kernel!r} supports the lean variant so far: flat_precision=True, "
                             "robust_weight=False")
        if self.kernel == "triton_window" and (not self.window_horizons > 0 or (self.window_cap is not None
                                                                              and self.window_cap < 1)):
            raise ValueError(f"window_horizons must be positive and window_cap >= 1, got {self.window_horizons}, "
                             f"{self.window_cap}")
        if (self.kernel in ("flex", "blocked") and not self.flat_precision
                and (self.zero_decay or self.zero_decay_frac > 0)):
            raise ValueError(f"kernel={self.kernel!r} needs mu > 0 in every head (it uses Sigma_n = v_inf (1 - E^2) "
                             "+ eta^2)")
        if self.kernel != "explicit" and (self.weight != "robust" or self.residual != "euclidean"
                                          or self.inflation is not None or self.saturation is not None
                                          or (self.flat_precision
                                              and self.kernel not in ("blocked", "triton", "triton_window"))
                                          or self.test_scale != "sigma_n"
                                          or self.key_evidence or self.plain_values):
            raise ValueError(f"kernel={self.kernel!r} supports the Student-t or exponential weight with the Euclidean "
                             "residual, without inflation, saturation, test_scale, key_evidence or plain values, and "
                             "flat precision only with 'blocked' and 'triton' (so far)")
        if self.learn_decay and (self.zero_decay or self.zero_rotations or self.decay_init != "spectral"):
            raise ValueError("learn_decay needs the coupled decay (no zero_decay, zero_rotations or log-linear init)")
        if self.length_temper is not None and (not self.temperature or self.kernel not in ("explicit", "triton")):
            raise ValueError("length_temper needs temperature=True and kernel 'explicit' or 'triton' (tau varies by "
                             "query)")
        if self.length_temper == "static" and self.static_heads < 1:
            raise ValueError("length_temper='static' needs static_heads >= 1")
        if self.pure_rotation and not self.zero_decay:
            raise ValueError("pure_rotation removes the forcing of rotating heads under zero_decay; set zero_decay")
        if self.brownian_static and (self.static_heads < 1 or self.kernel != "explicit"):
            raise ValueError("brownian_static needs static_heads >= 1 and kernel='explicit'")
        if self.lean_params and (not self.flat_precision or self.robust_weight or not self.temperature
                                 or self.key_evidence or self.residual != "euclidean"):
            raise ValueError("lean_params needs flat_precision, the exponential weight, temperature=True, the "
                             "Euclidean residual and no key_evidence (else eta^2 or nu matter beyond kappa)")
        if self.far_evidence and self.kernel != "explicit":
            raise ValueError("far_evidence needs kernel='explicit' (the fused kernels have no T accumulator)")
        if self.key_gain_cap is not None and (self.key_gain_cap <= 0 or self.kernel != "explicit"):
            raise ValueError("key_gain_cap needs a positive cap and kernel='explicit' (the fused kernels have no gain)")
        if (self.key_noise or self.query_prior) and self.kernel != "explicit":
            raise ValueError("key_noise and query_prior need kernel='explicit' (the fused kernels have no per-token "
                             "noise or prior)")
        if self.key_noise and (self.key_evidence or self.inflation is not None or self.residual == "polar_obs"
                               or self.test_scale != "sigma_n" or self.lean_params):
            raise ValueError("key_noise needs Sigma_n = forcing + eta^2 tested at Sigma_n (no key_evidence, inflation, "
                             "polar_obs, test_scale or lean_params)")
        if self.query_prior and (self.prior != "tokens" or self.residual == "polar_obs"):
            raise ValueError("query_prior needs prior='tokens' (and not polar_obs)")
        if self.token_step and self.step_gain:
            raise ValueError("token_step replaces step_gain; set one")
        if self.learn_decay_cap is not None and (not self.learn_decay or self.learn_decay_cap <= 0):
            raise ValueError("learn_decay_cap needs learn_decay and a positive cap")
        if (self.learn_decay_param != "softplus" or self.learn_decay_init is not None) and not self.learn_decay:
            raise ValueError("learn_decay_param and learn_decay_init need learn_decay")
        if self.test_scale != "sigma_n" and (self.weight != "robust" or self.residual in ("polar", "polar_obs")
                                             or self.inflation is not None or self.flat_precision):
            raise ValueError(f"test_scale={self.test_scale!r} needs weight='robust', a Euclidean or dot-product "
                             "residual, no inflation and no flat precision")
        if self.key_evidence and (self.residual == "polar_obs" or self.inflation is not None):
            raise ValueError("key_evidence needs Sigma_n = forcing + eta^2 (no polar_obs, no inflation)")
        if self.residual == "polar_obs" and (self.inflation is not None or self.weight != "robust"
                                             or self.prior not in ("tokens", "none")):
            raise ValueError("residual='polar_obs' needs no inflation, weight='robust' and prior 'tokens' or 'none'")
        if (self.polar_magnitude != "token" or self.polar_test != "total") and self.residual != "polar_obs":
            raise ValueError("polar_magnitude and polar_test apply to residual='polar_obs' only")
        if self.residual in ("dot", "dot_noE") and (self.inflation is not None or self.weight != "robust" or self.robust_weight):
            raise ValueError(f"residual={self.residual!r} needs no inflation and the exponential weight (robust_weight=False)")
        if self.flat_precision and (self.inflation is not None or self.weight != "robust"):
            raise ValueError("flat_precision needs no inflation and weight='robust'")

    @classmethod
    def from_args(cls, args, d_model, n_heads, head_dim):
        """
        Build a config from the argparse-style `args` of the presets and notebooks. The dynamics and noise
        flags are shared with RFAConfig.from_args; DKA's own are dka_prior, dka_init_prior_weight,
        dka_init_prior_var, dka_inflation, dka_learn_inflation, dka_saturation and dka_learn_saturation. The S_bar calibration ("window") uses
        the training length args.seq_len.
        """
        for name, default in _RFA_ONLY_ARGS.items():
            if getattr(args, name, default) != default:
                raise ValueError(f"args.{name}={getattr(args, name)!r} is an RFA ablation with no DKA counterpart.")
        if getattr(args, "scale_decay_by_time_interval", False):
            decay_scale = args.max_fixed_decay / (args.seq_len - 1)
        else:
            decay_scale = 1.0
        use_sc = args.use_SC_RoPE
        return cls(
            d_model=d_model, n_heads=n_heads, head_dim=head_dim,
            frequency_init="spectral" if use_sc else "rope",
            decay_init="log_linear" if (args.use_log_linear_decay and not use_sc) else "spectral",
            damping=args.damping,
            zero_decay_frac=args.zero_frac,
            decay_scale=decay_scale,
            omega_rescale=args.omega_rescale,
            rope_base=getattr(args, "rope_base", 10000.0),
            paired_frequencies=not getattr(args, "no_lift", False),
            learn_rotations=args.learn_rotations,
            process_noise="steady_state" if args.use_ss_process_noise else "variance",
            init_steady_state_var=args.target_ss_process_var,
            init_measurement_var=args.target_measurement_var,
            robust_weight=args.use_robust_weight,
            weight=getattr(args, "dka_weight", "robust"),
            init_relevance_logit=getattr(args, "dka_init_relevance_logit", 0.0),
            prior=getattr(args, "dka_prior", "tokens"),
            init_prior_weight=getattr(args, "dka_init_prior_weight", 1.0),
            calibration_length=args.seq_len,
            init_prior_var=getattr(args, "dka_init_prior_var", 1.0),
            inflation=getattr(args, "dka_inflation", None),
            learn_inflation=getattr(args, "dka_learn_inflation", True),
            saturation=getattr(args, "dka_saturation", None),
            learn_saturation=getattr(args, "dka_learn_saturation", True),
            far_evidence=getattr(args, "dka_far_evidence", False),
            static_heads=getattr(args, "dka_static_heads", 0),
            brownian_static=getattr(args, "dka_brownian_static", False),
            length_temper=getattr(args, "dka_length_temper", "default"),
            temperature=getattr(args, "dka_temperature", False),
            output=getattr(args, "dka_output", "innovation"),
            step_gain=getattr(args, "dka_step_gain", False),
            lean_params=getattr(args, "dka_lean_params", False),
            transition_dt=1.0 / args.num_blocks if getattr(args, "dka_transition", False) else None,
            rotate_values=getattr(args, "rotate_values", True),
            zero_rotations=getattr(args, "zero_rotations", False),
            qk_norm=getattr(args, "dka_qk_norm", False),
            prope_length=getattr(args, "prope_length", None),
            decay_cap=getattr(args, "dka_decay_cap", None),
            residual=getattr(args, "dka_residual", "euclidean"),
            polar_forcing=getattr(args, "dka_polar_forcing", "constant"),
            polar_magnitude=getattr(args, "dka_polar_magnitude", "token"),
            polar_test=getattr(args, "dka_polar_test", "total"),
            flat_precision=getattr(args, "dka_flat_precision", False),
            zero_decay=getattr(args, "dka_zero_decay", False),
            pure_rotation=getattr(args, "dka_pure_rotation", False),
            plain_values=getattr(args, "dka_plain_values", False),
            key_evidence=getattr(args, "dka_key_evidence", False),
            key_gain_cap=getattr(args, "dka_key_gain_cap", None),
            key_noise=getattr(args, "dka_key_noise", None),
            query_prior=getattr(args, "dka_query_prior", False),
            token_step=getattr(args, "dka_token_step", False),
            test_scale=getattr(args, "dka_test_scale", "sigma_n"),
            learn_decay=getattr(args, "dka_learn_decay", False),
            learn_decay_cap=getattr(args, "dka_learn_decay_cap", None),
            learn_decay_param=getattr(args, "dka_learn_decay_param", "softplus"),
            learn_decay_init=getattr(args, "dka_learn_decay_init", None),
            kernel=getattr(args, "dka_kernel", "explicit"),
            window_horizons=getattr(args, "dka_window_horizons", 5.0),
            window_cap=getattr(args, "dka_window_cap", None),
            epsilon=args.epsilon,
        )


# RFA ablation flags (args name -> RFA default) that have no DKA counterpart
_RFA_ONLY_ARGS = {"additive_bias_type": 1, "multiplicative_bias_type": 1, "use_full_residual_norm": 1,
                  "lambda_real_zero": False,
                  "zero_process_noise": False, "zero_key_measurement_noise": False}


@dataclass(frozen=True)
class PolarConfig:
    """
    Configuration of a multi-head Polar Transformer attention layer (Polar Transformer.tex, Algorithm 1; the spec is
    the docstring of polar_transformer/polar_reference.py).

    No lift: the projections are d_model -> n_heads * head_dim, and a head's head_dim real channels are head_dim / 2
    complex coordinates, one frequency each, in RoPE's pair layout. d = head_dim in the log-weights.

        rope:            "rope" (the same RoPE spectrum in every head) or "sc_rope" (one spectrum partitioned across
                         heads, head 0 = lowest frequencies)
        weight:          "exponential" (Welsch, softmax attention) or "student_t" (nu_t = exp(log_nu_t) per head)
        key_magnitude:   learn eta^2 per head (token-specific key precision kappa_j = m^2 / (eta^2 + rho^2 m^2));
                         False fixes eta = 0, so kappa = 1 / rho^2: QK-normalized attention (an ablation)
        init_half_magnitude: eta^2 = rho^2 m_0^2 at initialization, so kappa is half its maximum 1 / rho^2 at
                         |K| = m_0, where d kappa / d log eta^2 is largest; None = sqrt(head_dim / 3), the typical key
                         norm at initialization (a pre-normed input of RMS 1 through nn.Linear's default init gives
                         each key coordinate variance 1/3). Far below the key norms (e.g. 0.1) kappa ~ 1 / rho^2 and
                         d kappa / d log eta^2 ~ eta^2, so eta gets no gradient (the Stage 5 dead zone)
        init_logit_gain: the gain on the cosine, 2 kappa / d, at initialization for a key of norm m_0; None =
                         sqrt(head_dim), the initial gain of the QK-norm baseline (AttentionConfig.qk_norm). With
                         key_magnitude, rho^2 = 1 / (d g) (keys far above m_0 approach 2 g); without it, rho^2 = 2 / (d g)
        step:            "proximal" (the radial-tangential step, output W_o dV) or "add" (the standard Transformer's
                         W_o v_bar, added to the stream; an ablation)
        shares:          "evidence": alpha_r = W / (c_r + W), alpha_t = W / (c_t + W), c_r and c_t log-parameterized
                         per head; "fixed": alpha_r, alpha_t learned per head, independent of the evidence (sigmoid,
                         from init_fixed_share), the learned-XSA-like ablation
        init_c_r, init_c_t:  initial prior precisions; None (the default) = e^{-g} at the initial logit gain g: the
                         null slot worth one key orthogonal to the query (log-weight -g), so that alpha = W / (c + W)
                         starts where the baseline's learned null slot does (logit 0 against scores g cos); 1 = worth one
                         perfectly agreeing key (alpha ~ N e^{-g} at init: the steps start near 0 at early positions)
        rotate_values:   transport the values to the query's time (False: aggregate them as they are; an ablation)
        epsilon:         floor under |Q|^2, |K|^2 (normalization, kappa) and |V|^2 (the proximal step)
        kernel:          "explicit" (the pairwise tensors in PyTorch) or "sdpa": the exponential log-weight is a dot
                         product of augmented vectors, -2 kappa_j (1 - c_ij) / d = <[q, 1], [2 kappa_j k / d,
                         -2 kappa_j / d]> (q, k the rotated unit directions), so torch's scaled_dot_product_attention
                         computes pi and v_bar (weights never materialized; cuDNN / flash / memory-efficient), and a
                         null key of logit log c_t gives alpha_t (exponential weight only; diagnostics with
                         return_metadata use the explicit path)

    Planned ablation, not implemented: aggregate the values with w_ij kappa_j instead of w_ij (log kappa_j as a key
    bias), so a key's confidence also weights its value; at eta = 0 it is the current model.
    """

    d_model: int
    n_heads: int
    head_dim: int
    rope: Literal["rope", "sc_rope"] = "rope"
    rope_base: float = 10000.0
    weight: Literal["exponential", "student_t"] = "exponential"
    init_nu_t: float = 16.0
    key_magnitude: bool = True
    init_half_magnitude: Optional[float] = None
    init_logit_gain: Optional[float] = None
    step: Literal["proximal", "add"] = "proximal"
    shares: Literal["evidence", "fixed"] = "evidence"
    init_c_r: Optional[float] = None
    init_c_t: Optional[float] = None
    init_fixed_share: float = 0.5
    rotate_values: bool = True
    epsilon: float = 1e-6
    kernel: Literal["explicit", "sdpa"] = "explicit"

    def __post_init__(self):
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even (head_dim / 2 complex coordinates), got {self.head_dim}")
        for name, allowed in (("rope", ("rope", "sc_rope")), ("weight", ("exponential", "student_t")),
                              ("step", ("proximal", "add")), ("shares", ("evidence", "fixed")),
                              ("kernel", ("explicit", "sdpa"))):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {getattr(self, name)!r}")
        if not 0 < self.init_fixed_share < 1:
            raise ValueError(f"init_fixed_share must be in (0, 1), got {self.init_fixed_share}")
        if self.kernel == "sdpa" and self.weight != "exponential":
            raise ValueError("kernel='sdpa' needs the exponential weight (the Student-t log-weight is not a dot product)")
        priors = [v for v in (self.init_c_r, self.init_c_t) if v is not None]
        priors += [] if self.init_half_magnitude is None else [self.init_half_magnitude]
        if min([self.init_nu_t] + priors) <= 0 or self.epsilon < 0:
            raise ValueError("init_nu_t, init_half_magnitude, init_c_r, init_c_t must be > 0 and epsilon >= 0")
