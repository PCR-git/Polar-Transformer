import math

import torch
import torch.nn as nn

from .config import PolarConfig
from .init import init_rope, init_spectrally_coupled_rope
from .kernels import rotate, rotation_angles
from .polar_kernels import sq_norm, unit, key_precision, agreement, log_weights, evidence, step_shares, estimate, \
    proximal_step


class MultiheadPolarAttention(nn.Module):
    """
    Multi-head Polar Transformer attention (Algorithm 1 of Polar Transformer.tex), explicit kernel.

    Each head tests every past key by its direction against the query's, at a precision set by the key's magnitude,
    kappa_j = m^2 / (eta^2 + rho^2 m^2), with log-weight -2 kappa_j (1 - c_ij) / d (or its Student-t form); averages
    the values transported to the query's time with pi = w / W; and takes the radial-tangential proximal step from
    the current value v_i toward the estimate v_bar_i:

        dV = alpha_t P_T(u_v) v_bar + alpha_r (l_hat - m_v) u_v,   alpha = W / (c + W) = sigmoid(log W - log c).

    The output W_o dV is added to the residual stream.

    Parameters (per head [H]):
        omega        rotation frequencies [H, head_dim / 2] (buffer)
        log_rho_sq   proportional key noise, rho^2 = exp(log_rho_sq): the logit gain 2 / (d rho^2)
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

        gain = c.init_logit_gain if c.init_logit_gain is not None else math.sqrt(hd)
        rho_sq = 2 / (hd * gain)
        full = lambda v: torch.full((H,), float(v))
        self.log_rho_sq = nn.Parameter(full(math.log(rho_sq)))
        self.log_eta_sq = (nn.Parameter(full(math.log(rho_sq * c.init_half_magnitude**2))) if c.key_magnitude
                           else None)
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
