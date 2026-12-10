import torch.nn as nn

from polar_transformer import (RFAConfig, DKAConfig, PolarConfig, MultiheadIsotropicRFA, MultiheadIsotropicDKA,
                 MultiheadPolarAttention)
from .config import AttentionConfig, BackboneConfig
from .baselines import MultiHeadAttentionLayer

NORMS = {"layer": nn.LayerNorm, "rms": nn.RMSNorm}


class SwiGLU(nn.Module):
    """The gated feedforward network of Llama (Shazeer, 2020): W2 (silu(W1 x) * W3 x), hidden width h."""

    def __init__(self, d, h):
        super().__init__()
        self.w1, self.w3, self.w2 = nn.Linear(d, h), nn.Linear(d, h), nn.Linear(h, d)

    def forward(self, x):
        return self.w2(nn.functional.silu(self.w1(x)) * self.w3(x))


def build_attention(config):
    """RFA layer for an RFAConfig, DKA layer for a DKAConfig, Polar Transformer attention for a PolarConfig, baseline
    dot-product attention for an AttentionConfig."""
    if isinstance(config, RFAConfig):
        return MultiheadIsotropicRFA(config)
    if isinstance(config, DKAConfig):
        return MultiheadIsotropicDKA(config)
    if isinstance(config, PolarConfig):
        return MultiheadPolarAttention(config)
    if isinstance(config, AttentionConfig):
        return MultiHeadAttentionLayer(config)
    raise TypeError(f"Unknown attention config type {type(config).__name__}")


class Block(nn.Module):
    """
    Pre-norm residual block: x + attn(norm1(x)), then x + ffn(norm2(x)), with a ReLU feedforward network.
    The attention is RFA, DKA or a baseline, depending on the type of config.attention.
    """

    def __init__(self, config: BackboneConfig):
        super().__init__()
        d = config.d_model
        self.attn = build_attention(config.attention)
        norm = NORMS[config.norm] if config.norm else None
        self.norm1 = norm(d) if norm and config.attn_norm else None
        self.norm2 = norm(d) if norm and config.ffn_norm else None
        if config.ffn == "swiglu":
            self.ffn = SwiGLU(d, config.ffn_dim)
        else:
            self.ffn = nn.Sequential(nn.Linear(d, config.ffn_dim), nn.ReLU(), nn.Linear(config.ffn_dim, d))

    def forward(self, x, t_measure=None, causal=True, return_metadata=False, key_share=None):
        """x: [B, N, d_model]; key_share: the previous DKA layer's evidence share (key_evidence) or None.
        Returns (out [B, N, d_model], the attention layer's info dict)."""
        h = x if self.norm1 is None else self.norm1(x)
        extra = {} if key_share is None else {"key_share": key_share}
        attn_out, info = self.attn(h, t_measure=t_measure, causal=causal, return_metadata=return_metadata, **extra)
        x = x + attn_out
        h = x if self.norm2 is None else self.norm2(x)
        return x + self.ffn(h), info
