"""
Windowed DKA kernel, stage 6: token-by-token decoding of a lean DKA language model (flat precision, exponential
weight) with a per-head key-value cache sized by the heads' windows.

Head h keeps the keys at lag below W_h (kernel="triton_window": ceil(window_horizons / mu_h), capped at window_cap),
so its cache is a ring buffer of W_h slots: the key of position j sits in slot j mod W_h, and at query position n the
slot s holds the position whose lag is (n - s) mod W_h. The heads' buffers are packed end to end ([B, sum_h W_h,
...], head h from offset[h]), so the cache holds sum_h W_h keys instead of H N, and each step reads only the slots in
use. Positions are regular (0, 1, 2, ...).

  decode_attention   one query per (batch, head) against the cache: (o1, lse1, lse2) as the Triton forward kernel
                     returns them for the last row (polar_transformer/fused_window.py); one program per head for rings of up to
                     1024 slots in use (one launch), else split over programs and reduced by log-sum-exp
  LayerCache         a layer's packed ring buffers (rotated keys and values)
  layer_step         one token through one MultiheadIsotropicDKA layer (the same projections as its forward, through
                     _frame, and the same null-slot combination, flex.combine)
  Decoder            prefill (the windowed forward over the prompt, filling the caches) and step (one token through
                     the whole LanguageModel: embedding, blocks, final norm, head)

The model must be lean and built with kernel="triton_window" (its windows are read from the layers); a cache of
max_len slots per head at most (windows longer than max_len are cut to it, which changes nothing for positions
< max_len).
"""
import math

import torch
import triton
import triton.language as tl

from .flex import combine

_LOG2E = 1.4426950408889634


@triton.jit
def _decode_kernel(Q, KC, VC, OFF, WIN, MU, KAPPA, M, L1, L2, ACC, n, H, TOT, S, PER,
                   D2: tl.constexpr, DV: tl.constexpr, BLOCK: tl.constexpr, FINAL: tl.constexpr):
    """One program per (batch, head, split): its slots [split * PER, (split + 1) * PER) of the head's ring, in
    chunks of BLOCK with a running maximum. FINAL (one split): writes o1 and the two log-sum-exps (natural log)
    directly; else the split's partials (maximum in log2 units, the two sums, the weighted values)."""
    bh = tl.program_id(0)
    sp = tl.program_id(1)
    b = bh // H
    h = bh % H
    w = tl.load(WIN + h)
    cnt = tl.minimum(n + 1, w)                                   # slots in use
    offs_d = tl.arange(0, D2)
    offs_v = tl.arange(0, DV)
    base = b * TOT + tl.load(OFF + h)
    q = tl.load(Q + bh * D2 + offs_d).to(tl.float32)
    q_sq = tl.sum(q * q, 0)
    mu2 = tl.load(MU + h) * 1.4426950408889634
    kappa2 = tl.load(KAPPA + h) * 1.4426950408889634
    m_i = float("-inf")
    l1 = 0.0
    l2 = 0.0
    acc = tl.zeros([DV], dtype=tl.float32)
    lo = sp * PER
    hi = tl.minimum(lo + PER, cnt)
    for start in range(lo, hi, BLOCK):
        slots = start + tl.arange(0, BLOCK)
        valid = slots < hi
        k = tl.load(KC + (base + slots)[:, None] * D2 + offs_d[None, :], mask=valid[:, None], other=0.0)
        k = k.to(tl.float32)
        v = tl.load(VC + (base + slots)[:, None] * DV + offs_v[None, :], mask=valid[:, None], other=0.0)
        v = v.to(tl.float32)
        lag = ((n - slots) % w).to(tl.float32)                   # n - slot >= 0 for every valid slot
        log2_e = -mu2 * lag
        e = tl.exp2(log2_e)
        r2 = tl.sum(k * k, 1) + e * e * q_sq - 2.0 * e * tl.sum(k * q[None, :], 1)
        r2 = tl.maximum(r2, 0.0)
        wt = tl.where(valid, log2_e - kappa2 * r2, float("-inf"))   # log2 of the unnormalized weight
        m_new = tl.maximum(m_i, tl.max(wt, 0))                   # finite: the chunk has a valid slot
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(wt - m_new)
        l1 = l1 * alpha + tl.sum(p, 0)
        l2 = l2 * alpha + tl.sum(p * e, 0)
        acc = acc * alpha + tl.sum(p[:, None] * v, 0)
        m_i = m_new
    out = bh * S + sp
    if FINAL:
        tl.store(ACC + bh * DV + offs_v, acc / l1)
        tl.store(L1 + bh, (m_i + tl.log2(l1)) / 1.4426950408889634)
        tl.store(L2 + bh, (m_i + tl.log2(l2)) / 1.4426950408889634)
    else:
        tl.store(M + out, m_i)
        tl.store(L1 + out, l1)
        tl.store(L2 + out, l2)
        tl.store(ACC + out * DV + offs_v, acc)


def decode_attention(q, kc, vc, offsets, windows, n, mu, kappa, ring_max, block=64, per=1024):
    """
    (o1 [B, H, DV] float32, lse1, lse2 [B, H]) of query position n against the packed ring buffers. q: [B, H, 2D];
    kc: [B, TOT, 2D], vc: [B, TOT, DV] (one dtype); offsets, windows: [H] int32 (device; windows = ring sizes);
    mu, kappa: [H] float32; ring_max: the largest ring size (an int, so no host copy per step). lse1, lse2 are
    without -log eta^2, as from the Triton forward kernel. Rings of at most `per` slots in use take one program per
    head and one launch; longer ones are split over programs of `per` slots and reduced by log-sum-exp.
    """
    B, H, D2 = q.shape
    DV = vc.shape[-1]
    S = triton.cdiv(min(n + 1, ring_max), per)
    q = q.contiguous()
    if S == 1:
        o1 = torch.empty(B, H, DV, device=q.device, dtype=torch.float32)
        lse1, lse2 = torch.empty(B, H, device=q.device), torch.empty(B, H, device=q.device)
        _decode_kernel[(B * H, 1)](q, kc, vc, offsets, windows, mu, kappa, lse1, lse1, lse2, o1, n, H, kc.shape[1],
                                   1, per, D2=D2, DV=DV, BLOCK=block, FINAL=True, num_warps=4)
        return o1, lse1, lse2
    m = torch.empty(B, H, S, device=q.device, dtype=torch.float32)
    l1, l2 = torch.empty_like(m), torch.empty_like(m)
    acc = torch.empty(B, H, S, DV, device=q.device, dtype=torch.float32)
    _decode_kernel[(B * H, S)](q, kc, vc, offsets, windows, mu, kappa, m, l1, l2, acc, n, H, kc.shape[1], S, per,
                               D2=D2, DV=DV, BLOCK=block, FINAL=False, num_warps=4)
    top = m.amax(-1, keepdim=True)
    scale = torch.exp2(m - top)                                  # splits with no slots: exp2(-inf) = 0
    L1, L2 = (scale * l1).sum(-1), (scale * l2).sum(-1)
    o1 = (scale[..., None] * acc).sum(-2) / L1[..., None]
    top = top[..., 0]
    return o1, (top + torch.log2(L1)) / _LOG2E, (top + torch.log2(L2)) / _LOG2E


def decode_reference(q, k_hist, v_hist, windows, mu, kappa):
    """The same output from the full history (float64): q [B, H, 2D] at position n = len - 1; k_hist [B, H, n + 1,
    2D], v_hist [B, H, n + 1, DV]; windows [H] (the lags kept: < W_h)."""
    from .fused_window_reference import window_reference
    n1 = k_hist.shape[2]
    qs = torch.zeros_like(k_hist)
    qs[:, :, -1] = q
    t = torch.arange(n1, dtype=torch.float64)[None]
    o, l1, l2 = window_reference(qs, k_hist, v_hist, t, mu, kappa, windows, causal=True)
    return o[:, :, -1], l1[:, :, -1], l2[:, :, -1]


class LayerCache:
    """Packed ring buffers of one layer: keys [B, TOT, 2D] and values [B, TOT, DV], head h in slots offset[h] ..
    offset[h] + ring[h] - 1, ring[h] = min(W_h, max_len)."""

    def __init__(self, windows, max_len, B, D2, DV, dtype, device):
        ring = [min(int(w), max_len) for w in windows]
        self.ring = ring
        self.ring_max = max(ring)
        self.offsets_list = [0] + list(torch.tensor(ring).cumsum(0)[:-1].tolist())
        self.tot = sum(ring)
        self.k = torch.zeros(B, self.tot, D2, device=device, dtype=dtype)
        self.v = torch.zeros(B, self.tot, DV, device=device, dtype=dtype)
        self.offsets = torch.tensor(self.offsets_list, device=device, dtype=torch.int32)
        self.windows = torch.tensor(ring, device=device, dtype=torch.int32)
        self._ring_cpu = torch.tensor(ring)
        self._off_cpu = torch.tensor(self.offsets_list)

    def slots(self, n):
        """[H] packed slot of position n in every head (on the device)."""
        return (self._off_cpu + n % self._ring_cpu).to(self.k.device, non_blocking=True)

    def write(self, k, v, n):
        """k [B, H, 2D], v [B, H, DV] of position n."""
        idx = self.slots(n)
        self.k[:, idx] = k.to(self.k.dtype)
        self.v[:, idx] = v.to(self.v.dtype)

    def fill(self, K, V):
        """Prefill: K [B, H, N, 2D], V [B, H, N, DV] of positions 0 .. N - 1 (the last ring[h] of them are kept)."""
        N = K.shape[2]
        for h, (off, r) in enumerate(zip(self.offsets_list, self.ring)):
            pos = torch.arange(max(0, N - r), N, device=K.device)
            self.k[:, off + pos % r] = K[:, h, pos].to(self.k.dtype)
            self.v[:, off + pos % r] = V[:, h, pos].to(self.v.dtype)


def _flat(X):
    """[B, N, H, D, 2] -> [B, H, N, 2D], as triton_window_update hands the kernel q, k and v."""
    return X.flatten(-2).transpose(1, 2)


class _Consts:
    """A layer's parameters for decoding, computed once (eval: fixed)."""

    def __init__(self, layer):
        with torch.no_grad():
            p = {k: v.detach() for k, v in layer.sde_params().items() if torch.is_tensor(v)}
            eta, nu = p["eta_sq"].float(), p["nu"].float()
            tau = torch.exp(layer.log_tau.detach()).float() if layer.log_tau is not None else torch.ones_like(nu)
            self.p = p
            self.mu = p["mu"].float().contiguous()
            self.kappa = (tau / (nu * eta)).contiguous()
            self.shift = -torch.log(eta)
            self.null = p["log_prior_precision"].float()


def layer_step(layer, consts, cache, z, n):
    """One token at position n through a MultiheadIsotropicDKA layer: z [B, 1, d_model] -> [B, 1, d_model], writing
    its key and value into the cache first (lag 0 is always kept)."""
    c = layer.config
    B = z.shape[0]
    t = torch.full((1, 1), float(n), device=z.device, dtype=consts.p["mu"].dtype)
    cos, sin, Q, K, V, V_rot = layer._frame(consts.p, z, z, z, t)
    low = torch.is_autocast_enabled(z.device.type)
    dtype = torch.get_autocast_dtype(z.device.type) if low else Q.dtype
    q, k, v = (_flat(X)[:, :, 0].to(dtype) for X in (Q, K, V_rot))          # [B, H, 2D]
    cache.write(k, v, n)
    o1, lse1, lse2 = decode_attention(q, cache.k, cache.v, cache.offsets, cache.windows, n, consts.mu, consts.kappa,
                                      cache.ring_max)
    H, D = c.n_heads, c.head_dim
    o1 = o1.reshape(B, 1, H, D, 2)
    lse1, lse2 = (x[:, None] + consts.shift for x in (lse1, lse2))
    rot = (cos, sin) if c.rotate_values else (None, None)
    V = V.to(torch.float32)
    dV, _ = combine(o1, lse1, lse2, consts.null, V, *rot)
    X = dV + V if c.output == "estimate" else dV
    return layer.W_o(X.permute(0, 1, 4, 2, 3).reshape(B, 1, -1).to(z.dtype))


class Decoder:
    """Prefill and token-by-token decoding of a lean DKA LanguageModel built with kernel="triton_window"."""

    def __init__(self, model, B, max_len, dtype=None):
        from .dka_attention import MultiheadIsotropicDKA
        self.model = model
        self.blocks = model.backbone.blocks
        self.n = 0
        self.caches, self.consts = [], []
        param = next(model.parameters())
        dtype = dtype or param.dtype
        for block in self.blocks:
            layer = block.attn
            if not isinstance(layer, MultiheadIsotropicDKA) or layer.config.kernel != "triton_window":
                raise ValueError("Decoder needs DKA layers with kernel='triton_window'")
            consts = _Consts(layer)
            W = layer._windows(consts.p, max_len)
            D2 = 2 * layer.config.head_dim
            self.caches.append(LayerCache(W, max_len, B, D2, D2, dtype, param.device))
            self.consts.append(consts)

    @torch.no_grad()
    def prefill(self, ids):
        """ids [B, N]: the windowed forward over the prompt (per block, so each layer's keys and values can be
        cached); returns the logits [B, N, vocab]."""
        bb = self.model.backbone
        x = bb.input_proj(self.model.token_embedding(ids))
        N = ids.shape[1]
        for block, cache, consts in zip(self.blocks, self.caches, self.consts):
            h = x if block.norm1 is None else block.norm1(x)
            t = torch.arange(N, device=ids.device, dtype=consts.p["mu"].dtype)[None]
            _, _, _, K, _, V_rot = block.attn._frame(consts.p, h, h, h, t)
            cache.fill(_flat(K), _flat(V_rot))
            attn_out, _ = block.attn(h)
            x = x + attn_out
            x = x + block.ffn(x if block.norm2 is None else block.norm2(x))
        self.n = N
        return self._head(x)

    @torch.no_grad()
    def step(self, token):
        """token [B] at position self.n: the logits [B, vocab] for position n + 1."""
        x = self.model.backbone.input_proj(self.model.token_embedding(token[:, None]))
        for block, cache, consts in zip(self.blocks, self.caches, self.consts):
            h = x if block.norm1 is None else block.norm1(x)
            x = x + layer_step(block.attn, consts, cache, h, self.n)
            x = x + block.ffn(x if block.norm2 is None else block.norm2(x))
        self.n += 1
        return self._head(x)[:, 0]

    def _head(self, x):
        bb = self.model.backbone
        if bb.final_norm is not None:
            x = bb.final_norm(x)
        return self.model.lm_head(bb.output_proj(x))

    def cache_keys(self):
        """Keys held per layer (sum over heads) and the full cache's H * max positions, for reporting."""
        return [c.tot for c in self.caches]
