"""
Pure functions implementing the Polar Transformer head (Polar Transformer.tex, Algorithm 1), vectorized, in the
common frame: queries, keys and values are rotated once by Phi-_j = e^{-i Omega t_j}, the agreements are one
product, and the estimate is rotated back by Phi+_i. The spec and the literal reference are in
polar_transformer/polar_reference.py.

Layout conventions (as polar_transformer/kernels.py):
    complex vectors     [B, N, H, D, 2]   (D complex coordinates per head, last dim = real, imaginary)
    per-token scalars   [B, N, H]
    pairwise tensors    [B, Nq, N, H]     (query i, key j, head h)
    per-head scalars    [H]
"""

import torch

from .kernels import cross_dot, rotate


def sq_norm(X):
    """|X|^2 per token and head: [B, N, H, D, 2] -> [B, N, H]."""
    return X.pow(2).sum(dim=(-1, -2))


def unit(X, eps=0.0):
    """X / sqrt(|X|^2 + eps), per token and head: the direction on the head's sphere (no gain)."""
    return X / sq_norm(X).add(eps).sqrt()[..., None, None]


def key_precision(k_sq, eta_sq, rho_sq, eps=0.0):
    """
    kappa_j = m^2 / (eta^2 + rho^2 m^2) with m^2 = |K_j|^2 + eps (Eq. concentration, token-specific keys).

    k_sq: [B, N, H]; eta_sq, rho_sq: [H]. At eta = 0 it is 1 / rho^2 for every key, including a zero key when
    eps > 0; with eta > 0 a zero key has kappa = eps / (eta^2 + rho^2 eps) ~ 0. Bounded above by 1 / rho^2.
    """
    m_sq = k_sq + eps
    return m_sq / (eta_sq + rho_sq * m_sq)


def agreement(Qu, Ku):
    """c_ij = <u_q,i, Phi_ij u_k,j> = <Phi-_i u_q,i, Phi-_j u_k,j>, from unit directions rotated into the common
    frame. Qu: [B, Nq, H, D, 2]; Ku: [B, N, H, D, 2]. Returns [B, Nq, N, H], in float32 or wider."""
    return cross_dot(Qu, Ku)


def log_weights(c, kappa, d, nu_t=None):
    """
    log w_ij from the directional distance D2_ij = 2 kappa_j (1 - c_ij) (Eq. mahalanobis):

        exponential (nu_t=None):  -D2 / d
        Student-t:                -(nu_t + 1) log(1 + D2 / (nu_t d))     (Eq. student_t_weight)

    Both are <= 0, with 0 at perfect agreement. c: [B, Nq, N, H]; kappa: [B, N, H]; nu_t: [H] or None. 1 - c is
    clamped at 0 against round-off.
    """
    D2 = 2 * kappa[:, None] * (1 - c).clamp_min(0)
    if nu_t is None:
        return -D2 / d
    return -(nu_t + 1) * torch.log1p(D2 / (nu_t * d))


def evidence(logw, mask=None):
    """
    The evidence and the attention weights from the log-weights:

        log W_i = logsumexp_j log w_ij,    pi_ij = w_ij / W_i,

    computed against the row maximum, so a row of tiny weights gives a finite log W (and alpha -> 0 through the
    step shares) rather than 0 / 0. mask: bool, broadcastable to logw, True where key j is visible to query i. A row
    with no visible key gives log W = -inf and pi = 0, with finite gradients.

    logw: [B, Nq, N, H]. Returns (log_W [B, Nq, H], pi [B, Nq, N, H]).
    """
    if mask is not None:
        logw = logw.masked_fill(~mask, -torch.inf)
    m = logw.amax(dim=2, keepdim=True).detach()
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    e = torch.exp(logw - m)
    s = e.sum(dim=2, keepdim=True)
    nonempty = s > 0
    s_safe = torch.where(nonempty, s, torch.ones_like(s))
    log_W = torch.where(nonempty, torch.log(s_safe) + m, torch.full_like(s, -torch.inf))
    return log_W.squeeze(2), e / s_safe


def step_shares(log_W, log_c):
    """alpha = W / (c + W) = sigmoid(log W - log c) (identity 2: the share of a null slot with logit log c).
    log_W: [B, Nq, H]; log_c: [H]. alpha = 0 where log W = -inf."""
    return torch.sigmoid(log_W - log_c)


def estimate(pi, V, cos, sin, cos_q=None, sin_q=None, rotate_values=True):
    """
    v_bar_i = Phi+_i sum_j pi_ij Phi-_j v_j: the values transported to the query's time and averaged.

    pi: [B, Nq, N, H]; V: [B, N, H, D, 2]; cos, sin: the keys' angles omega t_j, [B, N, H, D]; cos_q, sin_q: the
    queries' angles (default: the keys', for self-attention over the same positions). rotate_values=False averages
    the values as they are (the standard Transformer; an ablation). Returns [B, Nq, H, D, 2].
    """
    if not rotate_values:
        return torch.einsum("bijh,bjhdc->bihdc", pi.to(V.dtype), V)
    cos_q = cos if cos_q is None else cos_q
    sin_q = sin if sin_q is None else sin_q
    V_rot = rotate(V, cos, -sin)                      # the angles' dtype may promote V (bf16 values, float32 angles)
    M = torch.einsum("bijh,bjhdc->bihdc", pi.to(V_rot.dtype), V_rot)
    return rotate(M, cos_q, sin_q)


def proximal_step(V, V_bar, alpha_r, alpha_t, eps=0.0):
    """
    The radial-tangential proximal step (Eq. pooled_step) without normalizing the value (identity 1):

        dV = alpha_t P_T(u_v) v_bar + alpha_r (l_hat - m_v) u_v
           = alpha_t v_bar + (alpha_r - alpha_t) <v, v_bar> v / (m_v^2 + eps) - alpha_r v.

    eps is the m_v floor: it only enters the (alpha_r - alpha_t) term, which is bounded by |alpha_r - alpha_t|
    |v_bar| and tends to 0 at v = 0, so a zero value gives dV = alpha_t v_bar. With alpha_r = alpha_t = alpha the
    step is alpha (v_bar - v).

    V, V_bar: [B, N, H, D, 2]; alpha_r, alpha_t: [B, N, H]. Returns [B, N, H, D, 2].
    """
    a_r, a_t = alpha_r[..., None, None], alpha_t[..., None, None]
    proj = ((V * V_bar).sum(dim=(-1, -2)) / (sq_norm(V) + eps))[..., None, None]
    return a_t * V_bar + (a_r - a_t) * proj * V - a_r * V
