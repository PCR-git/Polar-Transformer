import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .config import PolarConfig
from .init import init_rope, init_spectrally_coupled_rope
from .kernels import rotate, rotation_angles
from .polar_kernels import sq_norm, unit, key_precision, agreement, log_weights, evidence, step_shares, estimate, \
    proximal_step


class MultiheadPolarAttention(nn.Module):
    """
    Multi-head Polar Transformer attention (Algorithm 1 of Polar Transformer.tex): the explicit kernel, or with
    config.kernel = "sdpa" torch's scaled_dot_product_attention on augmented vectors (see _sdpa).

    Each head tests every past key by its direction against the query's, at a precision set by the key's magnitude,
    kappa_j = m^2 / (eta^2 + rho^2 m^2), with log-weight -2 kappa_j (1 - c_ij) / d (or its Student-t form); averages
    the values transported to the query's time with pi = w / W; and takes the radial-tangential proximal step from
    the current value v_i toward the estimate v_bar_i:

        dV = alpha_t P_T(u_v) v_bar + alpha_r (l_hat - m_v) u_v,   alpha = W / (c + W) = sigmoid(log W - log c).

    The output W_o dV is added to the residual stream.

    Parameters (per head [H]):
        omega        rotation frequencies [H, head_dim / 2] (buffer)
        log_rho_sq   proportional key noise, rho^2 = exp(log_rho_sq): the logit gain is 2 / (d rho^2) at most
        log_eta_sq   fixed key noise, eta^2 = exp(log_eta_sq) (key_magnitude; else eta = 0)
        log_nu_t     Student-t degrees of freedom, nu_t = exp(log_nu_t) (weight="student_t")
        log_c_r, log_c_t   radial and tangential prior precisions (step="proximal", shares="evidence")
        share_r_raw, share_t_raw   alpha_r = sigmoid(share_r_raw), alpha_t likewise (shares="fixed")

    query_chunk (attribute, None = all at once): process the queries in blocks of this size against all keys (the
    same result with less memory; set by the evaluations for long sequences).
    """

    def __init__(self, config: PolarConfig):
        super().__init__()
        self.config = c = config
        H, hd = c.n_heads, c.head_dim
        width = H * hd
        # Real projections with nn.Linear's default init, as the baseline attention (no lift)
        self.W_q = nn.Linear(c.d_model, width)
        self.W_k = nn.Linear(c.d_model, width)
        self.W_v = nn.Linear(c.d_model, width)
        self.W_o = nn.Linear(width, c.d_model)

        n_freqs = hd // 2
        omega = (init_rope(H, n_freqs, base=c.rope_base) if c.rope == "rope"
                 else init_spectrally_coupled_rope(H, n_freqs, base=c.rope_base)[0])
        self.register_buffer("omega", omega)

        # The logit gain 2 kappa / d is g at a key of norm m_0, where kappa is half its maximum 1 / rho^2 (with eta)
        gain = c.init_logit_gain if c.init_logit_gain is not None else math.sqrt(hd)
        rho_sq = (1 if c.key_magnitude else 2) / (hd * gain)
        m_0 = c.init_half_magnitude if c.init_half_magnitude is not None else math.sqrt(hd / 3)
        full = lambda v: torch.full((H,), float(v))
        self.log_rho_sq = nn.Parameter(full(math.log(rho_sq)))
        self.log_eta_sq = nn.Parameter(full(math.log(rho_sq * m_0**2))) if c.key_magnitude else None
        self.log_nu_t = nn.Parameter(full(math.log(c.init_nu_t))) if c.weight == "student_t" else None
        proximal = c.step == "proximal"
        evidence_shares = proximal and c.shares == "evidence"
        log_c = lambda v: -gain if v is None else math.log(v)    # None: the null slot of an orthogonal key, e^{-g}
        self.log_c_r = nn.Parameter(full(log_c(c.init_c_r))) if evidence_shares else None
        self.log_c_t = nn.Parameter(full(log_c(c.init_c_t))) if evidence_shares else None
        logit = math.log(c.init_fixed_share / (1 - c.init_fixed_share))
        self.share_r_raw = nn.Parameter(full(logit)) if proximal and not evidence_shares else None
        self.share_t_raw = nn.Parameter(full(logit)) if proximal and not evidence_shares else None
        self.query_chunk = None

    def head_params(self):
        """Constrained per-head parameters: dict of [H] tensors (omega [H, head_dim / 2]); absent ones are None."""
        rho_sq = torch.exp(self.log_rho_sq)
        exp = lambda p: None if p is None else torch.exp(p)
        sig = lambda p: None if p is None else torch.sigmoid(p)
        return dict(omega=self.omega, rho_sq=rho_sq,
                    eta_sq=torch.zeros_like(rho_sq) if self.log_eta_sq is None else torch.exp(self.log_eta_sq),
                    nu_t=exp(self.log_nu_t), c_r=exp(self.log_c_r), c_t=exp(self.log_c_t),
                    share_r=sig(self.share_r_raw), share_t=sig(self.share_t_raw))

    def forward(self, x, t_measure=None, causal=True, return_metadata=False):
        """
        Args:
            x:          real inputs [B, N, d_model].
            t_measure:  observation times [B, N]; None means regular positions 0..N-1.
            causal:     restrict attention to j <= i (by index).
            return_metadata: also return the attention weights, evidence, shares, precisions and the estimate.

        Returns:
            out [B, N, d_model] = W_o dV (to be added to the residual stream), and a dict with the per-head parameters
            (plus diagnostics if return_metadata).
        """
        c = self.config
        B, N, _ = x.shape
        H, hd = c.n_heads, c.head_dim
        p = self.head_params()
        split = lambda W: W(x).view(B, N, H, hd // 2, 2)
        Q, K, V = split(self.W_q), split(self.W_k), split(self.W_v)
        f32 = torch.promote_types(Q.dtype, torch.float32)     # directions and magnitudes in at least float32
        Q, K = Q.to(f32), K.to(f32)

        t = (torch.arange(N, device=x.device, dtype=p["omega"].dtype)[None] if t_measure is None
             else t_measure.to(p["omega"].dtype))
        cos, sin = rotation_angles(p["omega"], t)
        Qu = rotate(unit(Q, c.epsilon), cos, -sin)
        Ku = rotate(unit(K, c.epsilon), cos, -sin)
        kappa = key_precision(sq_norm(K), p["eta_sq"], p["rho_sq"], c.epsilon)
        if c.kernel == "sdpa" and not return_metadata:
            dV = self._sdpa(p, Qu, Ku, V, kappa, cos, sin, causal)
            return self.W_o(dV.reshape(B, N, H * hd).to(x.dtype)), {k: v for k, v in p.items() if v is not None}
        chunk = self.query_chunk if self.query_chunk and N > self.query_chunk else N
        rows = [self._rows(p, Qu, Ku, V, kappa, cos, sin, i0, min(i0 + chunk, N), causal)
                for i0 in range(0, N, chunk)]
        cat = lambda key: None if rows[0][key] is None else torch.cat([r[key] for r in rows], dim=1)
        dV = cat("dV")
        out = self.W_o(dV.reshape(B, N, H * hd).to(x.dtype))

        info = {k: v for k, v in p.items() if v is not None}
        if return_metadata:
            info.update(attn_mat=rows[0]["pi"].permute(0, 3, 1, 2) if len(rows) == 1 else None,   # only unchunked
                        log_W=cat("log_W"), alpha_r=cat("alpha_r"), alpha_t=cat("alpha_t"), kappa=kappa, V=V,
                        V_bar=cat("V_bar"), dV=dV)
        return out, info

    def _rows(self, p, Qu, Ku, V, kappa, cos, sin, i0, i1, causal):
        """Queries i0..i1-1 against all keys: dict of dV, V_bar, log_W, alpha_r, alpha_t, pi for those rows."""
        c = self.config
        N = Ku.shape[1]
        logw = log_weights(agreement(Qu[:, i0:i1], Ku), kappa, c.head_dim, p["nu_t"])
        mask = None
        if causal:
            pos = torch.arange(N, device=Ku.device)
            mask = (pos[None, :] <= pos[i0:i1, None])[None, :, :, None]
        log_W, pi = evidence(logw, mask)
        V_bar = estimate(pi, V, cos, sin, cos[:, i0:i1], sin[:, i0:i1], rotate_values=c.rotate_values)
        alpha_r = alpha_t = None
        if c.step == "add":
            dV = V_bar
        else:
            if c.shares == "evidence":
                alpha_r, alpha_t = step_shares(log_W, self.log_c_r), step_shares(log_W, self.log_c_t)
            else:
                alpha_r, alpha_t = p["share_r"].expand_as(log_W), p["share_t"].expand_as(log_W)
            dV = proximal_step(V[:, i0:i1], V_bar, alpha_r, alpha_t, c.epsilon)
        return dict(dV=dV, V_bar=V_bar, log_W=log_W, alpha_r=alpha_r, alpha_t=alpha_t, pi=pi)

    def _sdpa(self, p, Qu, Ku, V, kappa, cos, sin, causal):
        """
        The layer through scaled_dot_product_attention (exponential weight). With q, k the rotated unit directions,

            log w_ij = -2 kappa_j (1 - c_ij) / d = <[q_i, 1], [g_j k_j, -g_j]>,   g_j = 2 kappa_j / d,

        so SDPA at scale 1 gives sum_j pi_ij V~_j (V~ the values rotated into the common frame). With evidence shares,
        a null key [0, log c_t] (logit log c_t against every query) is prepended, its value 0 except a channel of 1,
        and the keys' values carry a channel of 1: the outputs are alpha_t sum pi V~, alpha_t and 1 - alpha_t (each
        in full relative precision), and

            alpha_r = c_t alpha_t / (c_r (1 - alpha_t) + c_t alpha_t),   alpha_r / alpha_t = c_t / (same).

        Under the causal mask a dummy query is prepended too, so that the square causal mask lets query i see the null
        key and keys 0..i (its own output is dropped). Widths are padded to a multiple of 8.
        Returns dV [B, N, H, D, 2], as the explicit path.
        """
        c = self.config
        B, N, H, D, _ = V.shape
        hd = c.head_dim
        w = -(-(hd + 2) // 8) * 8
        g = (2 / hd) * kappa[..., None]                                       # [B, N, H, 1]
        q = Qu.flatten(-2)
        q = F.pad(torch.cat([q, torch.ones_like(q[..., :1])], -1), (0, w - hd - 1))
        k = F.pad(torch.cat([Ku.flatten(-2) * g, -g], -1), (0, w - hd - 1))
        V_rot = rotate(V, cos, -sin) if c.rotate_values else V
        f32 = torch.promote_types(V_rot.dtype, torch.float32)
        v = V_rot.flatten(-2)
        evidence_shares = c.step == "proximal" and c.shares == "evidence"
        if evidence_shares:
            v = F.pad(torch.cat([v, torch.ones_like(v[..., :1])], -1), (0, w - hd - 1))
            null_k = F.pad(self.log_c_t.to(k.dtype).view(1, 1, H, 1).expand(B, 1, H, 1), (hd, w - hd - 1))
            null_v = F.pad(torch.ones(B, 1, H, 1, dtype=v.dtype, device=v.device), (hd + 1, w - hd - 2))
            k, v = torch.cat([null_k, k], 1), torch.cat([null_v, v], 1)
            if causal:
                q = torch.cat([torch.zeros_like(q[:, :1]), q], 1)
        else:
            v = F.pad(v, (0, w - hd))
        with sdpa_kernel(_SDPA_PRIORITY, set_priority=True):
            O = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                               is_causal=causal, scale=1.0)
        O = O.transpose(1, 2).to(f32)
        if evidence_shares and causal:
            O = O[:, 1:]
        M = O[..., :hd].unflatten(-1, (D, 2))
        A = rotate(M, cos, sin) if c.rotate_values else M                       # alpha_t v_bar (or v_bar)
        if not evidence_shares:
            if c.step == "add":
                return A
            alpha_r, alpha_t = (p[k_].expand(B, N, H) for k_ in ("share_r", "share_t"))
            return proximal_step(V, A, alpha_r, alpha_t, c.epsilon)
        a_t, a_null = O[..., hd], O[..., hd + 1]                                # alpha_t, 1 - alpha_t
        denom = p["c_r"] * a_null + p["c_t"] * a_t
        alpha_r, ratio = p["c_t"] * a_t / denom, p["c_t"] / denom
        # dV = alpha_t v_bar + (alpha_r - alpha_t) <v, v_bar> v / m_v^2 - alpha_r v, with alpha_t v_bar = A
        proj = (V * A).sum(dim=(-1, -2)) / (sq_norm(V) + c.epsilon)
        return A + ((ratio - 1) * proj)[..., None, None] * V - alpha_r[..., None, None] * V


# scaled_dot_product_attention's backends in order of preference (as the baselines: PyTorch's own choice falls back
# to the memory-efficient kernel where flash attention is not built, e.g. the RTX 50xx, where cuDNN's is faster)
_SDPA_PRIORITY = [SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
                  SDPBackend.MATH]
