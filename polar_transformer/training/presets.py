"""
Named model configurations from the paper, as overrides of the notebook-style `args`.

    args = make_args("M3", device=device)     # defaults + preset + any overrides
    model = build_language_model(args)

Presets starting with "B" are dot-product baselines (TransformerNetwork), those starting with "D" are DKA, those
starting with "P" are the Polar Transformer (attention_type="polar"), the others are RFA. RFA presets ending in ".I" output the innovation W_o (V_bar - V) instead of the
estimate W_o V_bar (the published runs).
"""

from argparse import Namespace

import torch.nn as nn

# Defaults shared by every model (paper setup: 6 blocks, d=256, 8 heads, trained at L=512)
BASE_ARGS = dict(
    # Architecture
    vocab_size=50257, d_e=256, d_k_total=256, d_v_total=256, n_heads=8, num_blocks=6,
    seq_len=512,                      # training context; also sets the decay scale when scale_decay_by_time_interval
    use_real_input_norm=True, use_real_output_norm=True, use_outer_residual=True,
    norm_type="layer", ffn_type="relu",  # the 20M layout (GPT-2); the 152M runs use "rms" and "swiglu" (Llama)
    grad_checkpointing=False,         # recompute blocks in backward (much less memory, ~30% slower)
    io_projections=True,              # extra d->d maps around the blocks (as in the published runs)
    compute_metadata=False,           # return attention matrices etc. in eval mode (for plots)

    # RFA dynamics
    use_SC_RoPE=False, damping=0.05, zero_frac=0.25,
    use_log_linear_decay=True, scale_decay_by_time_interval=True, max_fixed_decay=5.0,
    omega_rescale=1.0, learn_rotations=False,
    rope_base=10000.0,                # base of the RoPE spectrum (RoPE, SC-RoPE, SC-RFA and SC-DKA frequencies)
    bias_slope_scale=1.0,             # B5 / B10: multiplies the coupled slopes 2 mu_h (1 = DKA's prediction)

    # RFA noise model
    use_ss_process_noise=False, target_ss_process_var=0.1, target_measurement_var=1.0,

    # RFA attention weights and ablation switches
    use_robust_weight=True, additive_bias_type=1, multiplicative_bias_type=1,
    use_full_residual_norm=1, rotate_values=True, zero_rotations=False, lambda_real_zero=False,
    zero_process_noise=False, zero_key_measurement_noise=False,

    # Numerics
    epsilon=1e-5, min_exponent=-10, max_exponent=0,

    # Attention family of the non-baseline presets: "rfa" or "dka"
    attention_type="rfa",
    rfa_output="estimate",            # RFA: "estimate" (published runs) or "innovation" (paper Alg. 1, as DKA)
    rfa_prior="flat",                 # RFA: "flat" (the paper) or "tokens" (DKA's null slot, gamma^-2 worth c_h tokens)
    rfa_init_prior_weight=1.0,        # initial c_h for rfa_prior="tokens"

    # DKA (only used when attention_type="dka"; dynamics and noise use the RFA flags above)
    dka_prior="tokens",               # null slot gamma^-2 = c_h / eta^2 ("tokens"), c_h S_bar ("window"), "direct", or "none"
    dka_init_prior_weight=1.0,        # initial c_h: the prior is worth c_h agreeing tokens
    dka_init_prior_var=1.0,           # initial gamma^2 for dka_prior="direct"
    dka_inflation=None,               # None = stationary prior; zeta in [0, 1) = initial variance inflation (App. F)
    dka_learn_inflation=True,
    dka_saturation=None,              # None = independent tokens; n_sat > 0 = evidence saturates at n_sat / eta^2 (R12)
    dka_learn_saturation=True,
    dka_temperature=False,            # True = learned inverse temperature per head on DKA's content term
    dka_output="innovation",          # "innovation" = W_o dV (the paper) or "estimate" = W_o (V + dV), as RFA's runs

    # Baseline attention (only used by "B" presets)
    use_rope=True, use_alibi=False, use_relative_decay_vanilla=False, use_sc_linear_bias=False,
    use_kerple_log=False, use_xpos=False, use_softmax_one=False,
    baseline_output="estimate",       # "innovation" = W_o (sum_j w_j V_j - V_i), DKA's output form
    baseline_null=False,              # innovation only: null slot with value V_i and a learned logit per head
    baseline_qk_norm=False,           # unit-normalized queries and keys, score g_h cos(q, k) (polar DKA's test)
    yarn_original_length=None,        # inference: e.g. --set yarn_original_length=512 applies YaRN to RoPE models

    # Polar Transformer (only used when attention_type="polar"; no lift only; polar_transformer.PolarConfig documents each flag)
    polar_weight="exponential",       # "exponential" (softmax) or "student_t"
    polar_init_nu_t=16.0,             # initial nu_t of the Student-t weight
    polar_key_magnitude=True,         # learned eta^2: token-specific key precision (False: eta = 0, QK-norm attention)
    polar_init_half_magnitude=None,   # eta^2 = rho^2 m_0^2 at init: kappa is half its maximum at |K| = m_0; None =
                                      # sqrt(head_dim / 3), the typical key norm at init
    polar_init_logit_gain=None,       # initial gain 2 kappa / d at |K| = m_0; None = sqrt(head_dim), the QK-norm baseline's
    polar_step="proximal",            # "proximal" (radial-tangential step) or "add" (W_o v_bar, the standard block)
    polar_shares="evidence",          # "evidence" (alpha = W / (c + W)) or "fixed" (learned per head, learned-XSA-like)
    polar_init_c_r=None, polar_init_c_t=None,   # None = e^{-g}: the null slot of an orthogonal key (the baseline's null init)
    polar_init_fixed_share=0.5,
    polar_rotate_values=True,         # transport the values to the query's time
    polar_epsilon=1e-6,
)

_SC = dict(use_SC_RoPE=True, scale_decay_by_time_interval=False, use_log_linear_decay=False)
def sc_base(b, horizon, n_heads=8, n_freqs=16):
    """RoPE base for which the slowest SC head has decay horizon 1/mu = `horizon` tokens at damping b.

    The SC spectrum splits base^(-k / (H F)), k = 0..H F - 1, across H heads of F frequencies, highest first, and
    mu_h = b omega_h,max. The fastest head has omega_max = 1, so its horizon is 1/b whatever the base; the slowest
    head's largest frequency is base^(-(H - 1) F / (H F)), so its horizon is base^((H - 1) / H) / b.
    """
    return (horizon * b) ** (n_heads / (n_heads - 1))


# Spectra for the paper-size model (8 heads of 16 frequencies), parametrized by b and the slowest horizon.
# 625 tokens is D3's slowest horizon (b = 5, base 10000), about 1.2 L.
_BASE_B02 = sc_base(0.2, 625)       # ~249
_BASE_B05 = sc_base(0.5, 625)       # ~710
_DKA = dict(attention_type="dka", zero_frac=0.0)
_NO_DLE = dict(zero_process_noise=True, zero_key_measurement_noise=True, additive_bias_type=0, multiplicative_bias_type=0)

PRESETS = {
    # --- Baselines ---
    "B1":   dict(use_rope=True, use_alibi=False),                                   # RoPE
    "B2":   dict(use_rope=False, use_alibi=True),                                   # ALiBi
    "B3":   dict(use_rope=True, use_alibi=False, use_relative_decay_vanilla=True,   # RoPE + decay
                 use_SC_RoPE=False, damping=0.05),
    "B4":   dict(use_rope=False, use_alibi=False, use_relative_decay_vanilla=True,  # SC-RoPE + decay
                 use_SC_RoPE=True, damping=0.05),
    "B5":   dict(use_rope=False, use_alibi=False, use_sc_linear_bias=True,          # SC-RoPE + coupled linear bias
                 use_SC_RoPE=True, damping=5.0),                                   # slopes 2 mu_h, as D3 / M3
    "B6":   dict(use_rope=False, use_alibi=False, use_kerple_log=True),             # KERPLE-log
    "B7":   dict(use_rope=False, use_alibi=False, use_xpos=True),                   # xPos
    "B8":   dict(use_rope=False, use_alibi=False),                                  # NoPE
    "B9":   dict(use_rope=True, use_alibi=False, use_softmax_one=True),             # RoPE + softmax plus one
    "B1.I": dict(use_rope=True, use_alibi=False, baseline_output="innovation"),     # RoPE, innovation output
    "B1.I.null": dict(use_rope=True, use_alibi=False, baseline_output="innovation",  # + null slot holding V_i
                      baseline_null=True),
    # Token-dependent twins of DKA's .gate / .cq / .etaj: a step alpha_i on the output (B1.gate, B1.I.gate), a null
    # weight n_i per query (B1.I.nullq, against B1.I.null), a bias per key (B1.kbias)
    "B1.gate": dict(use_rope=True, use_alibi=False, baseline_gate=True),
    "B1.I.gate": dict(use_rope=True, use_alibi=False, baseline_output="innovation", baseline_gate=True),
    "B1.I.nullq": dict(use_rope=True, use_alibi=False, baseline_output="innovation", baseline_null_query=True),
    "B1.kbias": dict(use_rope=True, use_alibi=False, baseline_key_bias=True),
    "B10":  dict(use_rope=False, use_alibi=False, use_sc_linear_bias=True,          # B5 + softmax plus one: DKA
                 use_SC_RoPE=True, damping=5.0, use_softmax_one=True),             # without the noise model
    # --- RFA models ---
    "M1":   dict(use_log_linear_decay=False, damping=0.05),                         # Isotropic RFA
    "M2":   dict(_SC, damping=0.05),                                                # SC-RFA (in-window)
    "M3":   dict(_SC, damping=5.0, zero_frac=0.0, target_ss_process_var=0.5),       # SC-RFA (extrapolation)
    # --- Structural ablations of M2 ---
    "M2.1": dict(_SC, damping=0.05, use_robust_weight=False),                       # exponential weight
    "M2.2": dict(_SC, damping=0.05, **_NO_DLE),                                     # flat prior
    "M2.3": dict(_SC, damping=0.05, multiplicative_bias_type=0),                    # no multiplicative gate
    "M2.4": dict(_SC, damping=0.05, rotate_values=False),                           # no value rotations
    "M2.5": dict(_SC, damping=0.05, zero_rotations=True),                           # no rotations
    "M2.6": dict(_SC, damping=0.0, use_robust_weight=False, use_full_residual_norm=0, # pure rotation
                 lambda_real_zero=True, max_fixed_decay=0.0, **_NO_DLE),
    # Minimal SC-RFA: rotary dot-product attention plus only the additive precision bias
    # -log(sigma^2 dt + eta^2 + gamma^2) (zero decay, exponential weight, no gate, no value rotation).
    # damping=0.05 is kept so sigma^2 is initialized coupled to the spectrum (2 * 0.05 * omega_max * 0.1).
    # (Trained 2026-10-23 as run "M2.8", before the presets were renumbered to match the paper.)
    "M2.7": dict(_SC, damping=0.05, lambda_real_zero=True, use_robust_weight=False, use_full_residual_norm=0,
                 multiplicative_bias_type=0, rotate_values=False),
    # Rotary limit: M2.6 without value rotation, i.e. exactly rotary dot-product attention (conjugate-pair
    # frequencies, learned temperature), RoPE implemented inside RFA. Add --set use_SC_RoPE=False for the
    # standard (unpartitioned) RoPE spectrum in every head.
    # (Trained 2026-10-18/19 as runs "M2.7" and "M2.7_rope_spec", before the renumbering.)
    "M2.8": dict(_SC, damping=0.0, use_robust_weight=False, use_full_residual_norm=0,
                 lambda_real_zero=True, max_fixed_decay=0.0, rotate_values=False, **_NO_DLE),
    # --- RFA with the innovation output (comparable with DKA) ---
    "M1.I": dict(use_log_linear_decay=False, damping=0.05, rfa_output="innovation"),
    "M2.I": dict(_SC, damping=0.05, rfa_output="innovation"),
    "M3.I": dict(_SC, damping=5.0, zero_frac=0.0, target_ss_process_var=0.5, rfa_output="innovation"),
    # --- DKA models (counterparts of M1-M3, with slow heads instead of zero-decay heads) ---
    "D1":   dict(_DKA, use_log_linear_decay=False, damping=0.05),                   # Isotropic DKA
    "D2":   dict(_DKA, **_SC, damping=0.05),                                        # SC-DKA (in-window)
    "D3":   dict(_DKA, **_SC, damping=5.0, target_ss_process_var=0.5),              # SC-DKA (extrapolation)
    # Variance inflation (App. F), learned from zeta = 0.5
    "D2.Z": dict(_DKA, **_SC, damping=0.05, dka_inflation=0.5),
    "D3.Z": dict(_DKA, **_SC, damping=5.0, target_ss_process_var=0.5, dka_inflation=0.5),
    # Evidence saturation (R12), learned from n_sat = 1 (D2's evidence within 512 tokens is ~0.1-1 agreeing tokens)
    "D2.S": dict(_DKA, **_SC, damping=0.05, dka_saturation=1.0),
    "D3.S": dict(_DKA, **_SC, damping=5.0, target_ss_process_var=0.5, dka_saturation=1.0),
    # No null slot (gamma^-2 = 0), stationary measurement model kept: isolates the null slot (vs D2 / D3)
    "D2.N": dict(_DKA, **_SC, damping=0.05, dka_prior="none"),
    "D3.N": dict(_DKA, **_SC, damping=5.0, target_ss_process_var=0.5, dka_prior="none"),
    # Learned inverse temperature on the content term (frees kappa from nu; -log Sigma and the null slot unchanged)
    "D3.T": dict(_DKA, **_SC, damping=5.0, target_ss_process_var=0.5, dka_temperature=True),
    # --- Spectrum: b sets each head's Q = 1 / (2b) (phase advance 1/b rad over its horizon 1/mu), the base sets
    # the range. Bases chosen so the slowest head keeps D3's horizon 1/mu = 625 tokens (see _BASE_B02 above).
    # These include the learned temperature (as RFA does); the .noT variants turn it off.
    "D3.b02": dict(_DKA, **_SC, damping=0.2, rope_base=_BASE_B02, target_ss_process_var=0.5, dka_temperature=True),
    "D3.b05": dict(_DKA, **_SC, damping=0.5, rope_base=_BASE_B05, target_ss_process_var=0.5, dka_temperature=True),
    "D3.b02.noT": dict(_DKA, **_SC, damping=0.2, rope_base=_BASE_B02, target_ss_process_var=0.5),
    "D3.b05.noT": dict(_DKA, **_SC, damping=0.5, rope_base=_BASE_B05, target_ss_process_var=0.5),
    # b = 1 and 2 at the same slowest horizon (625 tokens): locate the extrapolation boundary along b
    "D3.b1": dict(_DKA, **_SC, damping=1.0, rope_base=sc_base(1.0, 625), target_ss_process_var=0.5, dka_temperature=True),
    "D3.b2": dict(_DKA, **_SC, damping=2.0, rope_base=sc_base(2.0, 625), target_ss_process_var=0.5, dka_temperature=True),
    # b = 0.5 at RoPE's base 10^4 (the best SC-RFA damping in the RFA paper) and its RFA twin, no zero-decay heads
    "D3.b05.r1e4": dict(_DKA, **_SC, damping=0.5, target_ss_process_var=0.5, dka_temperature=True),
    "M3.b05.r1e4": dict(_SC, damping=0.5, zero_frac=0.0, target_ss_process_var=0.5),
    "D3.b1.r1e4": dict(_DKA, **_SC, damping=1.0, target_ss_process_var=0.5, dka_temperature=True),   # b = 1, base 10^4
    "M3.b1.r1e4": dict(_SC, damping=1.0, zero_frac=0.0, target_ss_process_var=0.5),
    "M3.b1.r1e4.lean": dict(_SC, damping=1.0, zero_frac=0.0, target_ss_process_var=0.5, rfa_flat_precision=True,
                            use_robust_weight=False),      # the lean RFA (flat precision, exponential weight)
    # b = 2 at base 10^4 (slowest horizon ~1581): with b = 0.5, 1, 5 the spectrum sweep at RoPE's base
    "D3.b2.r1e4": dict(_DKA, **_SC, damping=2.0, target_ss_process_var=0.5, dka_temperature=True),
    # Output form and null slot at b = 1, base 10^4: DKA in RFA's estimate form, and RFA with DKA's null slot
    # (innovation form), which keeps the flat prior on past states (evidence sum a, not sum a E^2)
    "D3.b1.r1e4.est": dict(_DKA, **_SC, damping=1.0, target_ss_process_var=0.5, dka_temperature=True,
                           dka_output="estimate"),
    "M3.b1.r1e4.null": dict(_SC, damping=1.0, zero_frac=0.0, target_ss_process_var=0.5, rfa_output="innovation",
                            rfa_prior="tokens"),
    "D3.b1.r1e4.N": dict(_DKA, **_SC, damping=1.0, target_ss_process_var=0.5, dka_temperature=True,
                         dka_prior="none"),                                 # without the null slot
    "D3.b05.r1e4.N": dict(_DKA, **_SC, damping=0.5, target_ss_process_var=0.5, dka_temperature=True,
                          dka_prior="none"),                                # without the null slot
    # Fair controls at the same spectrum: SC-RFA (no zero-decay heads) and RoPE with the same base
    # Slowest-horizon sweep at b = 0.2 and 0.5, with the temperature: a half and a quarter of D3's 625 tokens
    # (D3.b05 at 625 does not extrapolate: its phases turn ~1/b rad per horizon over lags never seen in training)
    "D3.b02.h312": dict(_DKA, **_SC, damping=0.2, rope_base=sc_base(0.2, 312.5), target_ss_process_var=0.5,
                      dka_temperature=True),
    "D3.b02.h156": dict(_DKA, **_SC, damping=0.2, rope_base=sc_base(0.2, 156.25), target_ss_process_var=0.5,
                      dka_temperature=True),
    "D3.b05.h312": dict(_DKA, **_SC, damping=0.5, rope_base=sc_base(0.5, 312.5), target_ss_process_var=0.5,
                      dka_temperature=True),
    "D3.b05.h156": dict(_DKA, **_SC, damping=0.5, rope_base=sc_base(0.5, 156.25), target_ss_process_var=0.5,
                      dka_temperature=True),
    "M3.b02": dict(_SC, damping=0.2, rope_base=_BASE_B02, zero_frac=0.0, target_ss_process_var=0.5),
    "M3.b05": dict(_SC, damping=0.5, rope_base=_BASE_B05, zero_frac=0.0, target_ss_process_var=0.5),
    "B1.b02": dict(use_rope=True, use_alibi=False, rope_base=_BASE_B02),
    "B1.b05": dict(use_rope=True, use_alibi=False, rope_base=_BASE_B05),
    # B5 (and B10, for the 2x2 ablation) at the new spectra, and B5 with the slopes 2 mu_h scaled by 0.5 and 2:
    # is DKA's predicted slope (log h = -2 mu dt) the best one?
    "B5.b02": dict(use_rope=False, use_alibi=False, use_sc_linear_bias=True, use_SC_RoPE=True,
                  damping=0.2, rope_base=_BASE_B02),
    "B5.b02.x05": dict(use_rope=False, use_alibi=False, use_sc_linear_bias=True, use_SC_RoPE=True,
                  damping=0.2, rope_base=_BASE_B02, bias_slope_scale=0.5),
    "B5.b02.x2": dict(use_rope=False, use_alibi=False, use_sc_linear_bias=True, use_SC_RoPE=True,
                  damping=0.2, rope_base=_BASE_B02, bias_slope_scale=2.0),
    "B5.b05": dict(use_rope=False, use_alibi=False, use_sc_linear_bias=True, use_SC_RoPE=True,
                  damping=0.5, rope_base=_BASE_B05),
    "B5.b05.x05": dict(use_rope=False, use_alibi=False, use_sc_linear_bias=True, use_SC_RoPE=True,
                  damping=0.5, rope_base=_BASE_B05, bias_slope_scale=0.5),
    "B5.b05.x2": dict(use_rope=False, use_alibi=False, use_sc_linear_bias=True, use_SC_RoPE=True,
                  damping=0.5, rope_base=_BASE_B05, bias_slope_scale=2.0),
    "B10.b02": dict(use_rope=False, use_alibi=False, use_sc_linear_bias=True, use_SC_RoPE=True,
                  damping=0.2, rope_base=_BASE_B02, use_softmax_one=True),
    "B10.b05": dict(use_rope=False, use_alibi=False, use_sc_linear_bias=True, use_SC_RoPE=True,
                  damping=0.5, rope_base=_BASE_B05, use_softmax_one=True),
    # B5 and B10 at DKA's best spectrum (b = 1, base 10^4), the controls for D3.b1.r1e4
    "B5.b1.r1e4": dict(use_rope=False, use_alibi=False, use_sc_linear_bias=True, use_SC_RoPE=True, damping=1.0),
    "B10.b1.r1e4": dict(use_rope=False, use_alibi=False, use_sc_linear_bias=True, use_SC_RoPE=True, damping=1.0,
                        use_softmax_one=True),
}


# --- Ablation suite at base 10^4, for each candidate b: the full DKA (D3.<b>.r1e4) with one component removed ---
#   .N      no null slot                       .est    estimate output W_o (V + dV)
#   .noT    no learned temperature (tau = 1)   .exp    exponential weight instead of the Student-t
#   .noVR   no value rotation                  .noR    no rotations (decay only)
#   .flat   flat precision Sigma_n = eta^2     .mu0    mu = 0 (rotation only; forcing kept: Sigma_n = eta^2 + sigma^2 dt)
#   .nonSC  RoPE frequencies in every head, decays kept (frequency and decay uncoupled)
#   .nonSC.prope  .nonSC with p-RoPE: in heads with horizon > 512, frequencies with period > 512 set to 0
#   .prope  p-RoPE on the SC spectrum (the slow heads' frequencies all have periods > 512: they become decay-only)
#   .cap3 / .cap5  decay ceiling mu_h <= c / 512: the fast heads keep their high frequencies over the window
#           (E(512) = e^-c), slow heads unchanged; RoPE-like localization within the window
#   .Z      variance inflation from zeta = 0.5 (toward RFA's flat prior)
#   .qkn    QK normalization (an addition, not a removal)
#   .mix    contamination-model weight sigmoid(lambda + beta_h) instead of the Student-t (with the learned temperature)
#   .polar  polar geometry: key direction vs query direction (lag-invariant match), precision E^2 |K|^2 / Sigma_n,
#           each value aggregated undivided by E (the direction is unbiased; DKA divides out the attenuation)
#   .polar.qkn  .polar with QK normalization (the spherical geometry the polar model assumes; keeps the bound)
#   .polar.const / .polar.mag  polar appendix with the test and the information separated (residual polar_obs):
#           d^2 = 2 kappa^obs (1 - cos), kappa^obs = m^2 / Sigma_{n,t} (no E), information E^2 kappa^obs, null
#           c_h kappa_ii, sigma_t^2 = eta^2 + rho^2 m^2; forcing v_inf (1 - E^2) (.const) or m^2 (1 - E^2) / 2d (.mag)
#   .polar.const.nomag  .polar.const with a learned m_h^2 per head in place of every key magnitude m_j^2 (the
#           ablation of the magnitude-dependent precision: magnitudes enter only through the directions)
#   .polar.const.minfo  the key magnitude m_j^2 in the information and the null slot only; the test at a common,
#           learned scale per head (case weights and a common scale, notes/mm_derivation.tex): magnitude can only
#           raise a key's weight, whereas in .polar.const it mostly lowered it
#   .polar.const.mt / .polar.mag.mt  the test at the measurement scale sigma_t^2 (no forcing), the forcing only in
#           the information (candidate A of notes/polar_notes.tex): weights non-increasing in the lag for every key
#   .dot    dot-product content: .exp with the residual's |K|^2 and E^2 |Q|^2 terms dropped, logit
#           -log Sigma_n + 2 E Re<Q~, K~> / (nu Sigma_n); everything else as DKA (compare with .exp)
#   .dot.noE  .dot without the attenuation on the content term: -log Sigma_n + 2 Re<Q~, K~> / (nu Sigma_n)
#   .plain    plain values: weight A E^2 on U v_j instead of A E (estimate U v_j, not U v_j / E), weights sum <= 1
#   .plain.dot.noE  .dot.noE with plain values
#   .mtest    the match tested against the measurement noise eta^2 alone, influence 1/Sigma_n (test_scale)
#   .stest    the match tested against its own Sigma_test with a separate forcing, starting equal to DKA's
#   .kgain    a capped gain per key (at most 10 nats), log g_j = 10 sigmoid(u_h . K_j + b_h) from the unrotated key,
#             on its information only: strong keys can rise above the null slot (far recall), the test unchanged
#   .etaj     per-key measurement noise from the key's token, eta_j^2 = e^-5 eta_0^2 + softplus(w . z_j + b), in Sigma_n
#             (bias and test; the null slot keeps gamma^-2 = c_h / eta^2), from eta^2; .etak the same from the key's magnitude,
#             softplus(a_h + b_h |K_j| / sqrt(2 d_h))
#   .cq       per-query prior strength c_i = 1e-3 + softplus(w . z_i + b) in place of c_h, from c = 1
#   .gate     per-query step alpha_i = softplus(w . z_i + b) on dV, from 1 (RoPE twins: B1.gate, B1.I.gate)
#   .lmu      learned decay per head, from the coupling b = 1: fully covered heads free (horizon <= L), others b >= 1
#   .lmu.mid  .lmu with the uncovered heads also free to slow down to horizon L / 2 (E(L) <= e^-2), if not already
#             slower: at b = 1 the middle heads (horizons 100, 32) may slow, the slow ones (3162, 1000, 316) may not;
#             the covered (fast) heads start 10x weaker, at b = 0.1 (do they strengthen back?); b moves in log space,
#             at 0.1x the learning rate (per step at most ~0.01% in b - floor; ~11 log units over the run)
#   .lean     flat precision and the exponential weight (.flat + .exp): the logit log E - tau R^2 / (nu eta^2), the
#             cheapest form for a fused kernel
# plus the RFA twin with the null slot (M3.<b>.r1e4.null) and the endpoints without the noise model: B5 (rotations
# and the coupled linear bias 2 mu_h), B10 (B5 + softmax plus one), and B10 with the slopes scaled by 0.5 and 2.
_ABLATIONS = {"N": dict(dka_prior="none"), "est": dict(dka_output="estimate"), "noT": dict(dka_temperature=False),
              "exp": dict(use_robust_weight=False), "noVR": dict(rotate_values=False), "noR": dict(zero_rotations=True),
              "nonSC": dict(use_SC_RoPE=False), "Z": dict(dka_inflation=0.5), "qkn": dict(dka_qk_norm=True),
              "mix": dict(dka_weight="mixture"), "flat": dict(dka_flat_precision=True), "mu0": dict(dka_zero_decay=True),
              "nonSC.prope": dict(use_SC_RoPE=False, prope_length=512), "prope": dict(prope_length=512),
              "cap3": dict(dka_decay_cap=3 / 512), "cap5": dict(dka_decay_cap=5 / 512),
              "polar": dict(dka_residual="polar"), "polar.qkn": dict(dka_residual="polar", dka_qk_norm=True),
              "dot": dict(use_robust_weight=False, dka_residual="dot"),
              "dot.noE": dict(use_robust_weight=False, dka_residual="dot_noE"),
              "plain": dict(dka_plain_values=True),
              "mtest": dict(dka_test_scale="measurement"), "stest": dict(dka_test_scale="split"),
              "lmu": dict(dka_learn_decay=True),
              "kgain": dict(dka_key_gain_cap=10.0),
              "etaj": dict(dka_key_noise="token"), "etak": dict(dka_key_noise="magnitude"),
              "cq": dict(dka_query_prior=True), "gate": dict(dka_token_step=True),
              "lmu.mid": dict(dka_learn_decay=True, dka_learn_decay_cap=0.5, dka_learn_decay_param="log",
                              dka_learn_decay_init=0.1, train_decay_lr_scale=0.1),
              "lean": dict(dka_flat_precision=True, use_robust_weight=False),
              "plain.dot.noE": dict(use_robust_weight=False, dka_residual="dot_noE", dka_plain_values=True),
              # polar head (paper v8): the Euclidean head with the key-frame residual replaced by the cosine of
              # normalized Q and K, beta (c - 1), tested at the constant scale eta^2 (does not weaken with lag);
              # values rescaled by 1 / E, h = E^2 and the null slot as in DKA
              "dot.noE.qkn.mtest": dict(use_robust_weight=False, dka_residual="dot_noE", dka_qk_norm=True,
                                        dka_test_scale="measurement"),
              # the same cosine tested at Sigma_n(lag), so its selectivity falls as Sigma_n grows with lag
              "dot.noE.qkn": dict(use_robust_weight=False, dka_residual="dot_noE", dka_qk_norm=True),
              # the decayed cosine E c: the direction's concentration falls as E (decorrelation), tested at eta^2
              "dot.qkn.mtest": dict(use_robust_weight=False, dka_residual="dot", dka_qk_norm=True,
                                    dka_test_scale="measurement"),
              "polar.const": dict(dka_residual="polar_obs", dka_polar_forcing="constant"),
              "polar.mag": dict(dka_residual="polar_obs", dka_polar_forcing="magnitude"),
              "polar.const.nomag": dict(dka_residual="polar_obs", dka_polar_forcing="constant",
                                        dka_polar_magnitude="constant"),
              "polar.const.minfo": dict(dka_residual="polar_obs", dka_polar_forcing="constant",
                                        dka_polar_magnitude="information"),
              "polar.const.mt": dict(dka_residual="polar_obs", dka_polar_forcing="constant",
                                     dka_polar_test="measurement"),
              "polar.mag.mt": dict(dka_residual="polar_obs", dka_polar_forcing="magnitude",
                                   dka_polar_test="measurement")}
for _tag, _b in (("b1", 1.0), ("b05", 0.5)):
    _full = dict(_DKA, **_SC, damping=_b, target_ss_process_var=0.5, dka_temperature=True)
    for _name, _change in _ABLATIONS.items():
        PRESETS.setdefault(f"D3.{_tag}.r1e4.{_name}", dict(_full, **_change))
    PRESETS.setdefault(f"M3.{_tag}.r1e4.null", dict(_SC, damping=_b, zero_frac=0.0, target_ss_process_var=0.5,
                                                    rfa_output="innovation", rfa_prior="tokens"))
    PRESETS.setdefault(f"M3.{_tag}.r1e4.I", dict(_SC, damping=_b, zero_frac=0.0, target_ss_process_var=0.5,
                                                 rfa_output="innovation"))           # RFA in innovation form
    # Fine-tunes of the trained D3.<b>.r1e4 for 2 epochs at peak lr 1e-4: .keyS.ft carries each layer's evidence
    # share into the next layer's key noise (key_evidence, starting exactly at DKA); .ft is the control
    _ft = dict(init_from=f"D3.{_tag}.r1e4", train_epochs=2, train_lr=1e-4)
    PRESETS.setdefault(f"D3.{_tag}.r1e4.ft", dict(_full, **_ft))
    PRESETS.setdefault(f"D3.{_tag}.r1e4.keyS.ft", dict(_full, dka_key_evidence=True, **_ft))
    _b5 = dict(use_rope=False, use_alibi=False, use_sc_linear_bias=True, use_SC_RoPE=True, damping=_b)
    PRESETS.setdefault(f"B5.{_tag}.r1e4", _b5)
    PRESETS.setdefault(f"B10.{_tag}.r1e4", dict(_b5, use_softmax_one=True))
    PRESETS.setdefault(f"B10.{_tag}.r1e4.I", dict(_b5, baseline_output="innovation", baseline_null=True))  # B5 + null V_i
    # Polar DKA's prediction in standard attention: B10.<b>.r1e4.I with QK normalization (score g_h cos(q, k), bounded
    # for every key) and the polar slope mu_h (E, not the Euclidean E^2: bias_slope_scale 0.5 of B5's 2 mu_h)
    PRESETS.setdefault(f"B10.{_tag}.r1e4.I.qkn", dict(_b5, baseline_output="innovation", baseline_null=True,
                                                      baseline_qk_norm=True, bias_slope_scale=0.5))
    # the same with the Euclidean slope 2 mu_h (B5's): separates the normalization from the slope
    PRESETS.setdefault(f"B10.{_tag}.r1e4.I.qkn.x2", dict(_b5, baseline_output="innovation", baseline_null=True,
                                                         baseline_qk_norm=True))
    for _x, _s in (("x05", 0.5), ("x2", 2.0)):
        PRESETS.setdefault(f"B10.{_tag}.r1e4.{_x}", dict(_b5, use_softmax_one=True, bias_slope_scale=_s))
    # Spectral coupling in RoPE with DKA's innovation output (against B1.I, RoPE + innovation): B5.<b>.r1e4.nobias.I has the
    # spectrally coupled frequencies (each head a band of RoPE's) and no decay; B5.<b>.r1e4.I adds the decay bias
    PRESETS.setdefault(f"B5.{_tag}.r1e4.nobias.I", dict(_b5, bias_slope_scale=0.0, baseline_output="innovation"))
    PRESETS.setdefault(f"B5.{_tag}.r1e4.I", dict(_b5, baseline_output="innovation"))

# More seeds of the headline models (the published runs use seed 2025): <preset>.s2 and .s3 train with 2026 and 2027
for _base in ("B1", "B2", "M3.b1.r1e4", "D3.b1.r1e4", "D3.b1.r1e4.qkn"):     # .qkn: the polar head (Q, K normalized)
    for _k, _seed in (("s2", 2026), ("s3", 2027)):
        PRESETS.setdefault(f"{_base}.{_k}", dict(PRESETS[_base], train_seed=_seed))
    # the production settings: fused kernels (FlexAttention / flash attention) and bf16 autocast in training
    PRESETS.setdefault(f"{_base}.fx", dict(PRESETS[_base], dka_kernel="flex", train_bf16=True))

# RoPE base at b = 1, at the training lengths 512 and 1024 (20M, WikiText-103, 8 x 1024 tokens per step at 1024, so
# tokens per step and epochs are unchanged): D3.b1.r<base>[.L1024]. The slowest head's horizon is base^(7/8) (601,
# 3162, 12940 tokens), i.e. 1.2, 6.2, 25 L at 512 and 0.6, 3.1, 12.6 L at 1024
for _name, _rb in (("r1500", 1500.0), ("r1e4", 1e4), ("r5e4", 5e4)):
    _p = dict(PRESETS["D3.b1.r1e4"], rope_base=_rb)
    if _name != "r1e4":
        PRESETS.setdefault(f"D3.b1.{_name}", _p)
    PRESETS.setdefault(f"D3.b1.{_name}.L1024", dict(_p, seq_len=1024, train_batch_size=8))
PRESETS.setdefault("B1.L1024", dict(PRESETS["B1"], seq_len=1024, train_batch_size=8))   # RoPE at 1024, the reference
# The lean DKA (D6) through the Triton kernel in bf16, as the scaled runs compute it: the check of the fused training
# path against the explicit D3.b1.r1e4.lean (WikiText-103, 512), before the base sweep on PG-19
PRESETS.setdefault("D3.b1.r1e4.lean.tr", dict(PRESETS["D3.b1.r1e4.lean"], dka_kernel="triton", train_bf16=True))

# The base sweep (20M, PG-19): the rule for the RoPE base against the training length, before the scaled runs. The
# lean DKA through Triton in bf16 at b = 1, trained at L = 512 / 1024 / 2048 / 4096 on 1.76B tokens of PG-19 (a fixed
# random subset, one pass, as many tokens as the WikiText-103 runs, in 15 parts), 8192 tokens per step. At b = 1 the
# slowest head's horizon is base^(7/8); D3.b1.lean.p<L>.h<3|6|12> set it to 3.1 / 6.2 / 12.4 L (half, once and twice
# the 6.2 L of base 10^4 at 512), i.e. base = 10^4 (f L / 512)^(8/7) with f = 1/2, 1, 2. B1.p<L>: RoPE (base 10^4)
# through its fused kernel, the reference at each length. Run with train_lm --dataset pg19.
_PGS = dict(train_bf16=True, train_max_tokens=1.76e9, train_epochs=15)
for _L in (512, 1024, 2048, 4096):
    for _tag, _f in (("h1.5", 0.25), ("h3", 0.5), ("h6", 1.0), ("h12", 2.0)):     # h1.5 added 2026-11-23
        PRESETS.setdefault(f"D3.b1.lean.p{_L}.{_tag}",
                           dict(PRESETS["D3.b1.r1e4.lean"], **_PGS, dka_kernel="triton", seq_len=_L,
                                train_batch_size=8192 // _L, rope_base=1e4 * (_f * _L / 512) ** (8 / 7)))
    PRESETS.setdefault(f"B1.p{_L}", dict(PRESETS["B1"], **_PGS, dka_kernel="flex", seq_len=_L,
                                         train_batch_size=8192 // _L))
    # ALiBi at each length (added 2026-11-22, so the 20M grid has all three models)
    PRESETS.setdefault(f"B2.p{_L}", dict(PRESETS["B2"], **_PGS, dka_kernel="flex", seq_len=_L,
                                         train_batch_size=8192 // _L))
# A check before the 152M runs (not reported): DKA h3 and RoPE at 20M with RMSNorm and SwiGLU, the only change
for _L in (512, 1024):
    PRESETS.setdefault(f"D3.b1.lean.p{_L}.h3.pp", dict(PRESETS[f"D3.b1.lean.p{_L}.h3"], norm_type="rms",
                                                        ffn_type="swiglu"))
    PRESETS.setdefault(f"B1.p{_L}.pp", dict(PRESETS[f"B1.p{_L}"], norm_type="rms", ffn_type="swiglu"))
# Why does DKA trail RoPE at 152M (added 2026-11-30)? DKA h6 and RoPE at 20M, 512: .wd adds only weight decay 0.1 on
# matrices and embeddings (AdamW, Adam's betas 0.9 / 0.999); .gpt3 is the full 152M recipe (RMSNorm, SwiGLU, AdamW with
# betas 0.9 / 0.95, weight decay 0.1, no io projections, embedding init N(0, 0.02))
for _key in ("D3.b1.lean.p512.h6", "B1.p512", "B2.p512"):
    PRESETS.setdefault(f"{_key}.wd", dict(PRESETS[_key], train_weight_decay=0.1, train_betas=(0.9, 0.999)))
    PRESETS.setdefault(f"{_key}.gpt3", dict(PRESETS[_key], norm_type="rms", ffn_type="swiglu", train_weight_decay=0.1,
                                            train_betas=(0.9, 0.95), io_projections=False, train_embed_init_std=0.02))
PRESETS.setdefault("D3.b1.lean.p512.h6.wd.sg", dict(PRESETS["D3.b1.lean.p512.h6.wd"], dka_step_gain=True))   # .wd + step gain alpha_h on dV
PRESETS.setdefault("D3.b1.lean.p512.h6.wd.qkn", dict(PRESETS["D3.b1.lean.p512.h6.wd"], dka_qk_norm=True))   # .wd + QK-norm (learned length s_h, not decayed)
PRESETS.setdefault("D3.b1.lean.p512.h1.5.wd", dict(PRESETS["D3.b1.lean.p512.h1.5"], train_weight_decay=0.1, train_betas=(0.9, 0.999)))   # horizon fix under decay
PRESETS.setdefault("B1.p512.wd.b2051", dict(PRESETS["B1.p512.wd"], rope_base=PRESETS["D3.b1.lean.p512.h1.5"]["rope_base"]))   # RoPE + decay at the base of DKA h1.5 (2051): the small base without the decay horizons
PRESETS.setdefault("D3.b1.lean.p512.h1.5.gpt3", dict(PRESETS["D3.b1.lean.p512.h1.5"], norm_type="rms", ffn_type="swiglu", train_weight_decay=0.1, train_betas=(0.9, 0.95), io_projections=False, train_embed_init_std=0.02, dka_step_gain=True, dka_lean_params=True))   # the 20M analogue of the 152M DKA: same recipe (incl. embedding init 0.02) and per-head scalars (c, tau, alpha)
# Static heads (paper, Appendix "Static Heads"; added 2026-12-02): h1.5.wd with its slowest head static (mu = 0, omega = 0):
# .static without length tempering, .static.ts with tau_h(i) = tau_h + s_h log m_eff,i in the static head, .static.ta in every head
PRESETS.setdefault("D3.b1.lean.p512.h1.5.wd.static", dict(PRESETS["D3.b1.lean.p512.h1.5.wd"], dka_static_heads=1, dka_length_temper=None))   # untempered (DKA-S defaults to tempering the static heads)
PRESETS.setdefault("D3.b1.lean.p512.h1.5.wd.static.ts", dict(PRESETS["D3.b1.lean.p512.h1.5.wd.static"], dka_kernel="explicit", dka_length_temper="static"))
# RoPE-base spectrum (h6 = base 1e4 at 512, horizons 6.18 L, 1.95 L, 0.62 L, ...) with the heads over the horizon made static
# and tempered instead of compressing the spectrum: .static.ts the slowest only, .static2.ts both heads with horizon > L
for _n, _tag in ((1, "static.ts"), (2, "static2.ts")):
    PRESETS.setdefault(f"D3.b1.lean.p512.h6.wd.{_tag}", dict(PRESETS["D3.b1.lean.p512.h6.wd"], dka_static_heads=_n, dka_length_temper="static"))   # Triton
    # the same with Brownian heads (static + the forcing of their coupled decay, Sigma = eta^2 + sigma^2 dt, KERPLE-like)
    PRESETS.setdefault(f"D3.b1.lean.p512.h6.wd.{_tag.replace('static', 'brown')}", dict(PRESETS[f"D3.b1.lean.p512.h6.wd.{_tag}"], dka_brownian_static=True, dka_kernel="explicit"))   # Sigma grows with lag: explicit only
PRESETS.setdefault("D3.b1.lean.p512.h6.wd.static.ts.nd", dict(PRESETS["D3.b1.lean.p512.h6.wd.static.ts"], dka_zero_decay=True))   # no decay (mu = 0 in every head), otherwise static.ts: is decay needed beyond the static head?
PRESETS.setdefault("D3.b1.lean.p512.h6.wd.static4.ts.nd", dict(PRESETS["D3.b1.lean.p512.h6.wd.static.ts.nd"], dka_static_heads=4))   # no decay, the 4 heads with no full rotation within L = 512 static: does seeing a full period suffice?
PRESETS.setdefault("D3.b1.lean.p512.h6.wd.static4.ts", dict(PRESETS["D3.b1.lean.p512.h6.wd"], dka_static_heads=4, dka_length_temper="static"))   # its pair with decay: the 4 heads static, the rotating heads keep the coupled decay
PRESETS.setdefault("D3.b1.lean.p512.h1.5.wd.static.ta", dict(PRESETS["D3.b1.lean.p512.h1.5.wd.static"], dka_length_temper="all"))   # Triton (per-row kappa, 2026-12-03)
for _tag, _f in (("h0.75", 0.125), ("h3", 0.5)):   # the horizon under the full recipe (added 2026-12-02)
    PRESETS.setdefault(f"D3.b1.lean.p512.{_tag}.gpt3", dict(PRESETS["D3.b1.lean.p512.h1.5.gpt3"], rope_base=1e4 * _f ** (8 / 7)))
PRESETS.setdefault("D3.b1.lean.p512.h6.tr", dict(PRESETS["D3.b1.lean.p512.h6"], dka_transition=True))   # + linear transition Phi(1/L) after the update
PRESETS.setdefault("D3.b1.lean.p512.h6.wd.fe", dict(PRESETS["D3.b1.lean.p512.h6.wd"], dka_kernel="explicit", dka_far_evidence=True))   # .wd + far-field bound S_eff = S / (1 + v_inf T), explicit path

# Learned-decay diagnostics (D3.b1.r1e4.lmu went NaN by step 99): 5000 steps on the full run's schedule, logging the
# decay and gradient norms every step and dumping the state before the first non-finite step; .eager without
# torch.compile (inductor returned non-finite gradients for qk_norm / flat precision before), .lr01 with the decay at
# 0.1 x the learning rate (Adam moves each parameter by ~lr per step whatever its gradient, so clipping cannot slow it)
_DIAG = dict(PRESETS["D3.b1.r1e4.lmu"], train_stop_after=5000, train_diagnose=True)
PRESETS.setdefault("D3.b1.r1e4.lmu.diag", _DIAG)
PRESETS.setdefault("D3.b1.r1e4.lmu.diag.eager", dict(_DIAG, train_compile=False))
PRESETS.setdefault("D3.b1.r1e4.lmu.diag.lr01", dict(_DIAG, train_decay_lr_scale=0.1))

# The scale-up on PG-19: 12 layers x 768, 12 heads (152M, embedding tied to the output head; about 20 tokens per
# parameter for one pass), fused kernels (DKA:
# the lean variant, flat precision and the exponential weight, through polar_transformer/fused.py; the others: dka_kernel="flex") and
# bf16, micro-batches of 8192 tokens accumulated to 262k tokens per optimizer step, learning rate 6e-4, embedding
# init N(0, 0.02), one pass over PG-19 (3.07B tokens) in 10 parts: <base>.pg<1024|2048|4096>. The learning-rate check:
# <base>.pg<context>.lr<lr>, 300M tokens (a fixed subset of the pass) in 3 parts, same schedule shape
_PG = dict(d_e=768, d_k_total=768, d_v_total=768, n_heads=12, num_blocks=12, dka_kernel="flex", train_bf16=True,
           train_grad_accum=32, train_lr=6e-4, train_epochs=10, train_embed_init_std=0.02)
for _base in ("B1", "B2", "M3.b1.r1e4", "D3.b1.r1e4"):
    for _ctx in (1024, 2048, 4096):
        _pg = dict(PRESETS[_base], **_PG, seq_len=_ctx, train_batch_size=8192 // _ctx)
        if _base.startswith("D3"):     # DKA scales up as the lean variant, through its own fused kernel
            _pg.update(dka_flat_precision=True, use_robust_weight=False, dka_kernel="triton")
        PRESETS.setdefault(f"{_base}.pg{_ctx}", _pg)
        for _lr in (3e-4, 6e-4, 1.2e-3):
            PRESETS.setdefault(f"{_base}.pg{_ctx}.lr{_lr:g}", dict(_pg, train_lr=_lr, train_max_tokens=3e8,
                                                                    train_epochs=3))

# The 152M runs (decided 2026-11-23): RMSNorm and SwiGLU (the Llama layout) in place of LayerNorm and ReLU, training
# lengths 512-4096, DKA (lean, Triton) at the base rule h6 of the 20M sweep (decided 2026-11-25: slowest horizon
# 10^(7/2) L / 512 = 6.2 L, base = sc_base(1, 6.2 L, 12 heads)), RoPE at base 10^4, ALiBi: <B1|B2|D3.b1>.pp<L>, and
# the learning-rate check at 1024, .pp1024.lr<rate> (0.3B tokens). The learning-rate check keeps the base it started
# with, 10^4 (L / 1024)^(8/7): meant as h3, but the exponent 8/7 is for 8 heads, so with 12 heads it gives 4.5-4.8 L.
# Decided 2026-11-26: the full runs (not the learning-rate check) also follow the GPT-3 recipe: AdamW, betas (0.9, 0.95),
# weight decay 0.1 on matrices and embeddings, and no extra d->d maps around the blocks (io_projections). The 20M
# models keep Adam and the maps, as in the ablations.
_PP = dict(norm_type="rms", ffn_type="swiglu")
_PP_RECIPE = dict(train_weight_decay=0.1, train_betas=(0.9, 0.95), io_projections=False)
for _base, _key in (("B1", "B1"), ("B2", "B2"), ("D3.b1.r1e4", "D3.b1")):
    for _ctx in (512, 1024, 2048, 4096):
        _pg = dict(PRESETS[_base], **_PG, **_PP, seq_len=_ctx, train_batch_size=8192 // _ctx)
        _lr_base = {}
        if _base.startswith("D3"):
            _pg.update(dka_flat_precision=True, use_robust_weight=False, dka_kernel="triton",
                       rope_base=sc_base(1.0, 10 ** 3.5 * _ctx / 512, n_heads=_PG["n_heads"]))
            _lr_base = dict(rope_base=1e4 * (_ctx / 1024) ** (8 / 7))
            # decided 2026-12-02: the full runs at h1.5 (slowest horizon 1.5 L), which extrapolates under weight decay
            # at 20M where h6 fails; .h6 keeps the earlier base (the D3.b1.pp512 run of 2026-11-26)
            PRESETS.setdefault(f"{_key}.pp{_ctx}.h6", dict(_pg, **_PP_RECIPE))
            _h15 = dict(rope_base=sc_base(1.0, 0.25 * 10 ** 3.5 * _ctx / 512, n_heads=_PG["n_heads"]),
                        dka_step_gain=True, dka_lean_params=True)   # alpha_h on dV (weight decay); only live scalars
            PRESETS.setdefault(f"{_key}.pp{_ctx}", dict(_pg, **_PP_RECIPE, **_h15))
        else:
            PRESETS.setdefault(f"{_key}.pp{_ctx}", dict(_pg, **_PP_RECIPE))
        for _lr in (3e-4, 6e-4, 1.2e-3):
            PRESETS.setdefault(f"{_key}.pp{_ctx}.lr{_lr:g}", dict(_pg, **_lr_base, train_lr=_lr,
                                                                  train_max_tokens=3e8, train_epochs=3))

# No lift (decided 2026-12-03): every model with d -> d projections, heads of standard width (DKA and RFA read a
# head's d channels as d / 2 complex coordinates, one frequency each, no (+omega, -omega) duplicate): 124M instead of
# 152M at 12 x 768. .nl at 20M (17.6M, the full recipe as .gpt3) and at scale; DKA-S (.S): RoPE base 10^4 with every
# head whose horizon base^((H - 1 - j) / H) exceeds L static and tempered in the static heads (the default), 2 at 20M
# / 512 and 3 / 2 / 2 / 1 at scale at 512 / 1024 / 2048 / 4096. RFA (M3.b1) at 20M at DKA's h1.5 spectrum.
_n_static = lambda H, L: sum(1e4 ** ((H - 1 - j) / H) > L for j in range(H))
for _key in ("B1.p512", "B2.p512", "D3.b1.lean.p512.h1.5"):
    PRESETS.setdefault(f"{_key}.nl", dict(PRESETS[f"{_key}.gpt3"], no_lift=True))
# The direct comparison with the standard 19.4M WikiText-103 models (added 2026-12-03): RoPE, ALiBi, DKA, RFA of the
# extrapolation table with only no_lift (d -> d projections, one frequency per coordinate), everything else as there;
# DKA-S is DKA with its 2 heads of horizon > 512 static and tempered (no lifted counterpart).
for _key in ("B1", "B2", "D3.b1.r1e4", "M3.b1.r1e4"):
    PRESETS.setdefault(f"{_key}.nl", dict(PRESETS[_key], no_lift=True))
PRESETS.setdefault("D3.b1.r1e4.S.nl", dict(PRESETS["D3.b1.r1e4.nl"], dka_static_heads=_n_static(8, 512)))
# Static heads x decay on the standard 19.4M setup (WikiText-103, the extrapolation-table DKA, lifted; added
# 2026-12-04): the n slowest heads static (heads 0..n-1, mu = sigma^2 = 0, omega = 0; 4 = every head with no full
# rotation within L = 512),
# tempered in the static heads only (the default); .nd: pure rotation in the other heads (no decay and no forcing:
# Sigma_n = eta^2 at every lag), the static heads as in S<n>. n = 0: D3.b1.r1e4 and D3.b1.r1e4.S0.nd (unlike .mu0,
# which keeps the forcing, so Sigma_n grows with lag).
PRESETS.setdefault("D3.b1.r1e4.S0.nd", dict(PRESETS["D3.b1.r1e4"], dka_zero_decay=True, dka_pure_rotation=True))
for _n in (1, 2, 4):
    PRESETS.setdefault(f"D3.b1.r1e4.S{_n}", dict(PRESETS["D3.b1.r1e4"], dka_static_heads=_n))
    PRESETS.setdefault(f"D3.b1.r1e4.S{_n}.nd", dict(PRESETS[f"D3.b1.r1e4.S{_n}"], dka_zero_decay=True,
                                                   dka_pure_rotation=True))
    if _n <= 2:   # Brownian static heads: they keep their coupled forcing, Sigma_n = eta^2 + sigma^2 dt
        PRESETS.setdefault(f"D3.b1.r1e4.S{_n}.br", dict(PRESETS[f"D3.b1.r1e4.S{_n}"], dka_brownian_static=True))
PRESETS.setdefault("D3.b1.r1e4.trans", dict(PRESETS["D3.b1.r1e4"], dka_transition=True))   # + the linear transition Phi(dt) on the output (learned dt per layer), standard setup
PRESETS.setdefault("D3.b1.lean.p512.S.nl", dict(PRESETS["D3.b1.lean.p512.h1.5.nl"], rope_base=1e4,
                                                dka_static_heads=_n_static(8, 512)))
PRESETS.setdefault("M3.b1.p512.nl", dict(PRESETS["M3.b1.r1e4"], **_PGS, **_PP, **_PP_RECIPE, dka_kernel="flex",
                                         seq_len=512, train_batch_size=16, train_embed_init_std=0.02, no_lift=True,
                                         rope_base=PRESETS["D3.b1.lean.p512.h1.5"]["rope_base"]))
for _ctx in (512, 1024, 2048, 4096):
    for _key in ("B1", "B2", "D3.b1"):
        PRESETS.setdefault(f"{_key}.pp{_ctx}.nl", dict(PRESETS[f"{_key}.pp{_ctx}"], no_lift=True))
    PRESETS.setdefault(f"D3.b1.S.pp{_ctx}.nl", dict(PRESETS[f"D3.b1.pp{_ctx}.nl"], rope_base=1e4,
                                                    dka_static_heads=_n_static(_PG["n_heads"], _ctx)))
# RFA at scale (added 2026-12-08), the third baseline of the main table at 1024: the recipe of the 124M runs, at the
# h1.5 spectrum of D3.b1.pp1024 (as M3.b1.p512.nl at 20M)
PRESETS.setdefault("M3.b1.pp1024.nl", dict(PRESETS["M3.b1.r1e4"], **_PG, **_PP, **_PP_RECIPE, seq_len=1024,
                                           train_batch_size=8, no_lift=True,
                                           rope_base=PRESETS["D3.b1.pp1024"]["rope_base"]))

# The Polar Transformer (Polar Transformer.tex; added 2026-12-09) on the standard 19.4M WikiText-103 setup with no lift,
# everything else as B1.nl (RoPE base 10^4, LayerNorm, ReLU FFN, Adam), next to B1.nl and its QK-norm twin B1.nl.qkn
# (score g_h cos(q, k), g_h from sqrt(head_dim), as the Polar layer's initial logit gain 2 / (d rho^2)). P1.nl: the full
# method with attention pre-norm (the default; the paper's form without it is .nopre). Ablations: .st Student-t weight;
# the paper's three changes one at a time, .noeta (eta = 0: no key-magnitude test), .norot (no value transport), .add
# (the standard step W_o v_bar); .off all three (QK-norm attention, = B1.nl.qkn up to the RoPE sign convention); .fixed
# step shares learned per head, independent of the evidence (learned-XSA-like); .tied c_r = c_t (one prior precision, the
# null-slot model) is not a preset: it needs a shared parameter.
PRESETS.setdefault("B1.nl.qkn", dict(PRESETS["B1.nl"], baseline_qk_norm=True))
PRESETS.setdefault("P1.nl", dict(PRESETS["B1.nl"], attention_type="polar"))
for _tag, _over in (("nopre", dict(use_real_input_norm=False)), ("st", dict(polar_weight="student_t")),
                    ("noeta", dict(polar_key_magnitude=False)), ("norot", dict(polar_rotate_values=False)),
                    ("add", dict(polar_step="add")), ("fixed", dict(polar_shares="fixed")),
                    ("off", dict(polar_key_magnitude=False, polar_rotate_values=False, polar_step="add"))):
    PRESETS.setdefault(f"P1.nl.{_tag}", dict(PRESETS["P1.nl"], **_over))


def make_args(preset, **overrides):
    """Namespace of BASE_ARGS, updated with PRESETS[preset], then with `overrides`."""
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    d = dict(BASE_ARGS)
    d.update(PRESETS[preset])
    d.update(overrides)
    d["preset"] = preset
    return Namespace(**d)


def is_baseline(args):
    return args.preset.startswith("B")


def is_polar(args):
    return getattr(args, "attention_type", "rfa") == "polar"


def ffn_width(args, d):
    """Hidden width of the feedforward network: 4 d for ReLU; for SwiGLU (three matrices instead of two) 8 d / 3,
    rounded to a multiple of 32, so the parameter count stays about the same."""
    if getattr(args, "ffn_type", "relu") == "swiglu":
        return int(round(8 * d / 3 / 32)) * 32
    return 4 * d


def backbone_config(args):
    """Typed BackboneConfig of the model described by `args`: the paper's 20M layout is LayerNorm and a ReLU FFN of
    width 4 d (norm_type="layer", ffn_type="relu"); the 152M runs use RMSNorm and SwiGLU ("rms", "swiglu")."""
    from polar_transformer.model import BackboneConfig
    from polar_transformer.model.compat import attention_config_from_args, rfa_config_from_args, rfa_backbone_config
    norm, ffn = getattr(args, "norm_type", "layer"), getattr(args, "ffn_type", "relu")
    lift = 1 if getattr(args, "no_lift", False) else 2   # no_lift: d -> d projections in every model (heads of standard width)
    if is_polar(args):
        from polar_transformer.model.compat import polar_config_from_args
        attention = polar_config_from_args(args, args.d_e, args.n_heads, lift * args.d_e)
        return BackboneConfig(attention=attention, n_blocks=args.num_blocks, ffn_dim=ffn_width(args, args.d_e),
                              norm=norm, attn_norm=args.use_real_input_norm, ffn_norm=args.use_real_output_norm,
                              io_projections=args.io_projections, ffn=ffn)
    if is_baseline(args):
        attention = attention_config_from_args(args, args.d_e, args.n_heads, lift * args.d_e)
        return BackboneConfig(attention=attention, n_blocks=args.num_blocks, ffn_dim=ffn_width(args, args.d_e),
                              norm=norm, io_projections=args.io_projections, ffn=ffn)
    attention = rfa_config_from_args(args, args.n_heads, args.d_e, query_key_dim_total=args.d_k_total * lift // 2,
                                     value_dim_total=args.d_v_total * lift // 2)   # complex coordinates
    Norm = {"layer": nn.LayerNorm, "rms": nn.RMSNorm}[norm]
    return rfa_backbone_config(args, attention, args.num_blocks, ffn_width(args, args.d_v_total), Norm,
                               args.io_projections, ffn=ffn)


def build_backbone(args):
    from polar_transformer.model import Backbone
    return Backbone(backbone_config(args), grad_checkpointing=args.grad_checkpointing)


def build_language_model(args, embed_init_std=None):
    """embed_init_std=None is the published runs' N(0, 1) embedding init; 0.02 is the usual choice."""
    from polar_transformer.model import LanguageModel
    return LanguageModel(build_backbone(args), vocab_size=args.vocab_size, embed_dim=args.d_e,
                         embed_init_std=embed_init_std)
