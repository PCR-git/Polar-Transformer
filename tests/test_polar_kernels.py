"""
Checks of the vectorized Polar Transformer kernels in polar_transformer/polar_kernels.py against the literal reference
(polar_transformer/polar_reference.py), their limits, and their numerical behavior in float32 and bfloat16.

    python tests/test_polar_kernels.py
"""

import math
import os
import sys

import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from polar_transformer.kernels import rotate, rotation_angles
from polar_transformer.polar_kernels import (sq_norm, unit, key_precision, agreement, log_weights, evidence, step_shares,
                               estimate, proximal_step)
from polar_transformer import polar_reference as ref

C128, F64 = torch.complex128, torch.float64

# Per-head scalars: key noise eta^2, proportional noise rho^2, radial and tangential prior precisions, Student-t nu_t
ETA_SQ = torch.tensor([0.3, 0.05, 1.2], dtype=F64)
RHO_SQ = torch.tensor([0.05, 0.2, 0.01], dtype=F64)
C_R = torch.tensor([2.0, 0.1, 1.0], dtype=F64)
C_T = torch.tensor([0.5, 10.0, 1.0], dtype=F64)
NU_T = torch.tensor([1.5, 4.0, 30.0], dtype=F64)


def close(a, b, tol=1e-12):
    a, b = (x if torch.is_tensor(x) else torch.tensor(x, dtype=F64) for x in (a, b))
    err = (a - b).abs().max().item()
    assert err <= tol, f"max abs error {err:.3e} > {tol:.1e}"


def gen(seed):
    return torch.Generator().manual_seed(seed)


def to_complex(X):
    """[..., D, 2] -> complex [..., D]."""
    return torch.view_as_complex(X.contiguous())


def causal(N):
    return torch.ones(N, N, dtype=torch.bool).tril()[None, :, :, None]


def kernel_head(Q, K, V, t, omega, eta_sq, rho_sq, c_r, c_t, nu_t=None, rotate_values=True, eps=0.0):
    """The head composed from the kernels, as the layer will compose it. Q, K, V: [B, N, H, D, 2]; t: [B, N];
    omega: [H, D]. Returns dict with dV, v_bar, log_W, pi, alpha_r, alpha_t."""
    d = 2 * Q.shape[-2]
    cos, sin = rotation_angles(omega, t)
    Qu, Ku = rotate(unit(Q, eps), cos, -sin), rotate(unit(K, eps), cos, -sin)
    kappa = key_precision(sq_norm(K), eta_sq, rho_sq, eps)
    logw = log_weights(agreement(Qu, Ku), kappa, d, nu_t)
    log_W, pi = evidence(logw, causal(Q.shape[1]))
    v_bar = estimate(pi, V, cos, sin, rotate_values=rotate_values)
    a_r, a_t = step_shares(log_W, torch.log(c_r)), step_shares(log_W, torch.log(c_t))
    return dict(dV=proximal_step(V, v_bar, a_r, a_t, eps), v_bar=v_bar, log_W=log_W, pi=pi, alpha_r=a_r,
                alpha_t=a_t, kappa=kappa)



def inputs(B, N, H, D, seed, dtype=F64):
    g = gen(seed)
    Q, K, V = (torch.randn(B, N, H, D, 2, generator=g, dtype=F64).to(dtype) for _ in range(3))
    t = torch.cumsum(0.5 + torch.rand(B, N, generator=g, dtype=F64), 1).to(dtype)    # irregular, per sequence
    omega = torch.randn(H, D, generator=g, dtype=F64).to(dtype)
    return Q, K, V, t, omega


# ---------------------------------------------------------------------------------------------------
# Kernels against the reference
# ---------------------------------------------------------------------------------------------------

def test_key_precision_matches_reference():
    """kappa against the reference's m^2 / (eta^2 + rho^2 m^2); at eta = 0 it is 1 / rho^2 for every key (zero keys
    too, with eps > 0); it rises from 0 to 1 / rho^2 with the magnitude."""
    g = gen(0)
    k_sq = torch.rand(2, 7, 3, generator=g, dtype=F64) * 5
    close(key_precision(k_sq, ETA_SQ, RHO_SQ), ref.key_precision(k_sq.sqrt(), ETA_SQ, RHO_SQ))
    zero_eta = torch.zeros(3, dtype=F64)
    k_sq[0, 0] = 0
    close(key_precision(k_sq, zero_eta, RHO_SQ, eps=1e-5), (1 / RHO_SQ).expand_as(k_sq), 1e-9)
    m = torch.tensor([0.0, 1e-3, 1.0, 1e3, 1e8], dtype=F64)[:, None]
    kappa = key_precision(m**2, ETA_SQ, RHO_SQ)
    assert (kappa.diff(dim=0) >= 0).all() and kappa[0].abs().max() == 0
    close(kappa[-1], 1 / RHO_SQ, 1e-9)


def test_log_weights_match_reference():
    """exp(log w) is the reference's exponential and Student-t weight of D2 = 2 kappa (1 - c); log w = 0 at c = 1;
    the Student-t weight tends to the exponential one as nu_t -> inf."""
    g = gen(1)
    B, N, H, d = 2, 5, 3, 8
    c = torch.rand(B, N, N, H, generator=g, dtype=F64) * 2 - 1
    kappa = torch.rand(B, N, H, generator=g, dtype=F64) * 20
    D2 = 2 * kappa[:, None] * (1 - c)
    close(log_weights(c, kappa, d).exp(), ref.exponential_weight(D2, d))
    for h in range(H):
        close(log_weights(c, kappa, d, NU_T)[..., h].exp(), ref.student_t_weight(D2[..., h], NU_T[h], d))
    close(log_weights(torch.ones_like(c), kappa, d, NU_T), 0, 0)
    close(log_weights(c, kappa, d, torch.full((H,), 1e9, dtype=F64)), log_weights(c, kappa, d), 1e-6)


def test_step_matches_reference():
    """proximal_step (identity 1, no normalized value) is the reference's explicit posterior solve, for priors from
    the XSA side to the full step; with c_r = c_t it is alpha (v_bar - v)."""
    g = gen(2)
    B, N, H, D = 2, 4, 3, 3
    V, V_bar = (torch.randn(B, N, H, D, 2, generator=g, dtype=F64) for _ in range(2))
    W = torch.rand(B, N, H, generator=g, dtype=F64) * 5
    for c_r, c_t in ((1.0, 1.0), (0.1, 10.0), (10.0, 0.1), (1e-3, 1e3)):
        a_r, a_t = W / (c_r + W), W / (c_t + W)
        dV = to_complex(proximal_step(V, V_bar, a_r, a_t))
        v, vb = to_complex(V), to_complex(V_bar)
        for b in range(B):
            for i in range(N):
                for h in range(H):
                    close(dV[b, i, h], ref.proximal_step(v[b, i, h], vb[b, i, h], W[b, i, h].item(), c_r, c_t), 1e-10)
    a = W / (0.7 + W)
    close(proximal_step(V, V_bar, a, a), a[..., None, None] * (V_bar - V))


def test_head_matches_reference():
    """The head composed from the kernels equals the literal reference per sequence and head: batched sequences with
    different irregular times, per-head scalars, both weights, with and without value transport."""
    B, N, H, D = 2, 6, 3, 3
    Q, K, V, t, omega = inputs(B, N, H, D, seed=3)
    q, k, v = to_complex(Q), to_complex(K), to_complex(V)
    for nu_t in (None, NU_T):
        for rotate_values in (True, False):
            out = kernel_head(Q, K, V, t, omega, ETA_SQ, RHO_SQ, C_R, C_T, nu_t, rotate_values)
            for b in range(B):
                for h in range(H):
                    r = ref.polar_head(q[b, :, h], k[b, :, h], v[b, :, h], t[b], omega[h], ETA_SQ[h].item(),
                                       RHO_SQ[h].item(), C_R[h].item(), C_T[h].item(),
                                       None if nu_t is None else nu_t[h].item(), rotate_values)
                    close(to_complex(out["dV"])[b, :, h], r["dV"], 1e-11)
                    close(to_complex(out["v_bar"])[b, :, h], r["v_bar"], 1e-11)
                    close(out["log_W"][b, :, h].exp(), r["W"], 1e-11)
                    close(out["pi"][b, :, :, h], r["w"] / r["W"][:, None], 1e-12)


def test_null_slot_and_qk_norm_limits():
    """Identity 2: with c_r = c_t = c the step is softmax over the keys and a null slot of logit log c holding v_i,
    minus v_i. Identity 3: at eta = 0 the estimate (values untransported) is torch's causal SDPA on the unit rotated
    queries and keys at scale 2 / (d rho^2)."""
    B, N, H, D = 2, 6, 3, 4
    d = 2 * D
    Q, K, V, t, omega = inputs(B, N, H, D, seed=4)
    c = torch.tensor([0.3, 1.0, 4.0], dtype=F64)
    out = kernel_head(Q, K, V, t, omega, ETA_SQ, RHO_SQ, c, c)
    logw = (out["pi"].log() + out["log_W"][:, :, None]).masked_fill(~causal(N), -torch.inf)
    null = torch.log(c).expand(B, N, 1, H)
    p = torch.softmax(torch.cat([logw, null], 2), 2)
    cos, sin = rotation_angles(omega, t)
    Vr = rotate(V, cos, -sin)
    mixed = rotate(torch.einsum("bijh,bjhdc->bihdc", p[:, :, :N], Vr), cos, sin) + p[:, :, N, :, None, None] * V
    close(out["dV"], mixed - V, 1e-12)

    zero = torch.zeros(H, dtype=F64)
    out = kernel_head(Q, K, V, t, omega, zero, RHO_SQ, C_R, C_T, rotate_values=False)
    Qu, Ku = rotate(unit(Q), cos, -sin), rotate(unit(K), cos, -sin)
    for h in range(H):
        flat = lambda X: X[:, :, h].flatten(-2)                     # [B, N, d]
        sdpa = F.scaled_dot_product_attention(flat(Qu), flat(Ku), flat(V), is_causal=True,
                                              scale=2 / (d * RHO_SQ[h].item()))
        close(out["v_bar"][:, :, h].flatten(-2), sdpa, 1e-12)


# ---------------------------------------------------------------------------------------------------
# Numerics
# ---------------------------------------------------------------------------------------------------

def test_evidence_is_stable():
    """A row of tiny weights (log w = -1e4, where exp underflows) still gives log W = logsumexp and normalized pi, and
    alpha -> 0 without NaN; a row with no visible key gives log W = -inf, pi = 0, alpha = 0 and finite gradients."""
    g = gen(5)
    logw = (torch.randn(1, 3, 4, 2, generator=g, dtype=F64) - 1e4).requires_grad_()
    mask = torch.ones(1, 3, 4, 1, dtype=torch.bool)
    mask[0, 2] = False                                               # query 2 sees nothing
    log_W, pi = evidence(logw, mask)
    close(log_W[0, :2], torch.logsumexp(logw[0, :2].detach(), 1), 1e-12)
    assert (logw.detach().exp().sum(2) == 0).all()                   # the naive W would be 0 / 0
    close(pi[0, :2].sum(1), 1, 1e-12)
    assert torch.isneginf(log_W[0, 2]).all() and (pi[0, 2] == 0).all()
    alpha = step_shares(log_W, torch.zeros(2, dtype=F64))
    assert (alpha == 0).all()
    (alpha.sum() + pi.pow(2).sum() + torch.where(torch.isfinite(log_W), log_W, 0).sum()).backward()
    assert torch.isfinite(logw.grad).all()


def test_zero_value_and_key():
    """A zero value gives dV = alpha_t v_bar (the m_v floor only enters the (alpha_r - alpha_t) term), with finite
    gradients. A zero key with eta > 0 has kappa ~ 0, so D2 ~ 0 and log w ~ 0 for every query: the model's weight
    for a key with no directional information is the maximum, 1 (pinned here as the behavior of Algorithm 1)."""
    g = gen(6)
    V = torch.randn(1, 2, 3, 4, 2, generator=g, dtype=F64)
    V[0, 0] = 0
    V.requires_grad_()
    V_bar = torch.randn(1, 2, 3, 4, 2, generator=g, dtype=F64)
    a_r, a_t = torch.full((1, 2, 3), 0.8, dtype=F64), torch.full((1, 2, 3), 0.2, dtype=F64)
    dV = proximal_step(V, V_bar, a_r, a_t, eps=1e-6)
    close(dV[0, 0], 0.2 * V_bar[0, 0], 1e-15)
    dV.pow(2).sum().backward()
    assert torch.isfinite(V.grad).all()

    B, N, H, D = 1, 5, 3, 4
    Q, K, V, t, omega = inputs(B, N, H, D, seed=7)
    K[0, 1] = 0
    out = kernel_head(Q, K, V, t, omega, ETA_SQ, RHO_SQ, C_R, C_T, eps=1e-6)
    logw = out["pi"].log() + out["log_W"][:, :, None]
    close(logw[0, 1:, 1], 0, 1e-4)


def test_float32_and_bfloat16_extremes():
    """Values and gradients stay finite in float32 and bfloat16 with zero, tiny and huge keys and values, eta^2 from
    0 to large, nu_t from 0.1 to 1e6 and lags up to 1e5; and float32 agrees with float64 to float32 precision."""
    B, N, H, D = 2, 9, 3, 4
    Q, K, V, t, omega = inputs(B, N, H, D, seed=8, dtype=torch.float32)
    t[1] = t[1] * 1e4
    scale = torch.tensor([0.0, 1e-4, 1.0, 1e3, 1.0, 1e-3, 1.0, 1e2, 0.0])[None, :, None, None, None]
    K, V = K * scale, V * scale.flip(1)
    eta_sq = torch.tensor([0.0, 1e-4, 50.0])
    rho_sq = torch.tensor([1e-3, 0.1, 1.0])
    c_r, c_t = torch.tensor([1e-4, 1.0, 1e4]), torch.tensor([1e4, 1.0, 1e-4])
    for nu_t in (None, torch.tensor([0.1, 5.0, 1e6])):
        for dtype in (torch.float32, torch.bfloat16):
            leaves = [x.clone().to(dtype).requires_grad_() for x in (Q, K, V)]
            out = kernel_head(*leaves, t, omega, eta_sq, rho_sq, c_r, c_t, nu_t, eps=1e-5)
            for key in ("dV", "v_bar", "log_W", "pi"):
                assert torch.isfinite(out[key]).all(), (dtype, key)
            out["dV"].float().pow(2).sum().backward()
            for x in leaves:
                assert torch.isfinite(x.grad).all(), dtype
        lo = kernel_head(Q, K, V, t, omega, eta_sq, rho_sq, c_r, c_t, nu_t, eps=1e-5)
        hi = kernel_head(*(x.double() for x in (Q, K, V, t, omega, eta_sq, rho_sq, c_r, c_t)),
                         None if nu_t is None else nu_t.double(), eps=1e-5)
        close(lo["dV"].double(), hi["dV"], 2e-3 * hi["dV"].abs().max().item())


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"[pass]  {name}")
            except Exception as e:
                failed += 1
                print(f"[FAIL]  {name}: {type(e).__name__}: {e}")
    print(f"\n{failed} failing test(s)")
    sys.exit(1 if failed else 0)
