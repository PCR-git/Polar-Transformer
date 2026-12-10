"""Typed configuration of the transformer backbones (the RFA, DKA and Polar layers are configured by polar_transformer.RFAConfig,
polar_transformer.DKAConfig and polar_transformer.PolarConfig)."""

from dataclasses import dataclass
from typing import Literal, Optional, Union

from polar_transformer import RFAConfig, DKAConfig, PolarConfig


@dataclass(frozen=True)
class AttentionConfig:
    """
    Baseline multi-head dot-product attention with optional positional mechanisms:

        rope:          None (NoPE) | "rope" | "sc_rope" | "xpos"   rotary embedding of queries and keys
        alibi:         linear distance bias on the logits
        decay_damping: exponential decay of the attention weights, mu_h = damping * omega_h,max
                       (applied after the softmax, as in RFA); None = no decay
        bias_damping:  linear distance bias -2 mu_h |i - j| on the logits (before the softmax), mu_h = damping *
                       omega_h,max: DKA's log h with zeta = 0, i.e. ALiBi with frequency-coupled slopes; None = none

        kerple_log:    KERPLE's logarithmic bias -p_h log(1 + a_h |i - j|) on the logits, p_h and a_h learned per head
                       (initialized uniform on [0, 2] and [0, 1], clamped at 0.01, as in the KERPLE code)
        softmax_plus_one: an extra null logit 0 in the softmax (Miller, 2023), so a head can attend to nothing
        output:        "estimate" = W_o sum_j w_j V_j (standard) or "innovation" = W_o (sum_j w_j V_j - V_i), DKA's
                       output form, so the attention returns a change of the current value
        learned_null:  innovation only: a null slot with value V_i and a learned logit b_h per head (init 0), so
                       the output is sum_j w_j (V_j - V_i) with sum_j w_j = 1 - w_null (DKA's null: the current
                       estimate, against softmax_plus_one's zero)
        gate:          a step alpha_i = softplus(w_h . x_i + b_h) per query and head on the attention output before
                       W_o (after the innovation's - V_i), from 1 (zero weights)
        query_null:    innovation only: a null slot with value V_i and weight n_i = 1e-3 + softplus(w_h . x_i + b_h)
                       per query (logit log n_i), from n = 1 (logit 0, as learned_null at init)
        key_bias:      a bias softplus(w_h . x_j + b_h) - log 2 per key and head added to every logit for key j, from
                       0 (zero weights, b = 0): the content-dependent key precision of DKA's key_noise, for dot products
        qk_norm:       unit-normalize queries and keys after the rotation; the score is g_h cos(q, k) with a learned
                       gain per head (log-parameterized, init sqrt(head_dim)): the directional test of polar DKA,
                       bounded for every key
        yarn_original_length: training length; if set, RoPE / SC-RoPE apply YaRN zero-shot beyond it (inference)
        rope_base:     base of the RoPE / SC-RoPE spectrum (and of the coupled decays and bias slopes)
        bias_slope_scale: multiplies the coupled bias slopes 2 mu_h (1 = DKA's prediction; tests whether it is best)
        kernel:        "explicit" (the weights are materialized and returned) or "fused": without a distance bias or
                       null slot, scaled_dot_product_attention (flash / memory-efficient kernels); with them,
                       FlexAttention (the bias as a score_mod, the null slot from the log-sum-exp). Weights are not
                       returned. Not with decay_damping or kerple_log

    The baselines of the paper are B1 = rope, B2 = alibi, B3 = rope + decay, B4 = sc_rope + decay,
    B5 = sc_rope + coupled linear bias, B6 = kerple_log, B7 = xpos, B8 = NoPE, B9 = rope + softmax plus one.
    """

    d_model: int
    n_heads: int
    width: int                       # total query/key/value width across heads
    rope: Optional[Literal["rope", "sc_rope", "xpos"]] = "rope"
    alibi: bool = False
    decay_damping: Optional[float] = None
    bias_damping: Optional[float] = None
    kerple_log: bool = False
    softmax_plus_one: bool = False
    yarn_original_length: Optional[int] = None
    rope_base: float = 10000.0
    bias_slope_scale: float = 1.0
    output: Literal["estimate", "innovation"] = "estimate"
    learned_null: bool = False
    gate: bool = False
    query_null: bool = False
    key_bias: bool = False
    qk_norm: bool = False
    kernel: Literal["explicit", "fused"] = "explicit"

    def __post_init__(self):
        if self.kernel not in ("explicit", "fused"):
            raise ValueError(f"kernel must be 'explicit' or 'fused', got {self.kernel!r}")
        if self.kernel == "fused" and (self.decay_damping is not None or self.kerple_log):
            raise ValueError("kernel='fused' does not support decay_damping or kerple_log")
        if self.output not in ("estimate", "innovation"):
            raise ValueError(f"output must be 'estimate' or 'innovation', got {self.output!r}")
        if self.learned_null and (self.output != "innovation" or self.softmax_plus_one):
            raise ValueError("learned_null needs output='innovation' and no softmax_plus_one")
        if self.query_null and (self.output != "innovation" or self.softmax_plus_one or self.learned_null):
            raise ValueError("query_null needs output='innovation', no softmax_plus_one and no learned_null")
        if (self.gate or self.query_null or self.key_bias) and self.kernel != "explicit":
            raise ValueError("gate, query_null and key_bias need kernel='explicit'")
        if self.width % self.n_heads != 0:
            raise ValueError(f"width={self.width} is not divisible by n_heads={self.n_heads}")
        if self.rope not in (None, "rope", "sc_rope", "xpos"):
            raise ValueError(f"rope must be None, 'rope', 'sc_rope' or 'xpos', got {self.rope!r}")


@dataclass(frozen=True)
class BackboneConfig:
    """
    A stack of pre-norm residual blocks, x + attn(norm1(x)) then x + ffn(norm2(x)), with a ReLU (GPT-2) or SwiGLU
    (Llama) feedforward network, a final norm, and optional d->d projections around the stack.
    """

    attention: Union[RFAConfig, DKAConfig, PolarConfig, AttentionConfig]
    n_blocks: int
    ffn_dim: int
    norm: Optional[Literal["layer", "rms"]] = "layer"  # None = no normalization layers at all
    ffn: Literal["relu", "swiglu"] = "relu"  # swiglu: W2 (silu(W1 x) * W3 x), ffn_dim the hidden width
    attn_norm: bool = True           # normalize the block input before attention
    ffn_norm: bool = True            # normalize before the feedforward network
    io_projections: bool = True      # needed when the backbone is used directly as a regressor; redundant
                                     # inside a LanguageModel (embedding and LM head already provide them)

    def __post_init__(self):
        if self.norm not in (None, "layer", "rms"):
            raise ValueError(f"norm must be None, 'layer' or 'rms', got {self.norm!r}")
        if self.ffn not in ("relu", "swiglu"):
            raise ValueError(f"ffn must be 'relu' or 'swiglu', got {self.ffn!r}")

    @property
    def d_model(self):
        return self.attention.d_model
