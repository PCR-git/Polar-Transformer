"""
Checks of the Polar Transformer model (Polar Transformer.tex, Sections 3.1-3.6 and Appendix A), using the literal
reference implementation in polar_transformer/polar_reference.py.

Two kinds of check:
  * the reference against independent computations (Monte Carlo simulation of the polar model, autograd,
    optimization on the sphere), so that it can be trusted;
  * the paper's closed forms, and the identities the layer will use, against the reference.

    python tests/test_polar_theory.py
"""

import math
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from polar_transformer.polar_reference import (inner, norm, realify, complexify, transition, key_precision, student_t_weight,
                                 exponential_weight, robust_penalty, welsch_penalty, proximal_step, polar_head,
                                 polar_attention)

C128 = torch.complex128
F64 = torch.float64


def close(a, b, tol=1e-9):
    a, b = (x if torch.is_tensor(x) else torch.tensor(x, dtype=F64) for x in (a, b))
    err = (a - b).abs().max().item()
    assert err <= tol, f"max abs error {err:.3e} > {tol:.1e}"


def gen(seed):
    return torch.Generator().manual_seed(seed)


def crandn(*shape, g):
    return torch.complex(torch.randn(*shape, generator=g, dtype=F64), torch.randn(*shape, generator=g, dtype=F64))


def unit(z):
    return z / norm(z)[..., None]


def max_z_score(residuals, m_hat, n_bins=5):
    """Largest |mean| / standard error of each residual within quantile bins of m_hat."""
    edges = torch.quantile(m_hat[:100000], torch.linspace(0, 1, n_bins + 1, dtype=F64))
    edges[0], edges[-1] = -math.inf, math.inf
    worst = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = (m_hat >= lo) & (m_hat < hi)
        for r in residuals:
            worst = max(worst, (r[b].mean().abs() / (r[b].std() / b.sum().sqrt())).item())
    return worst


# ---------------------------------------------------------------------------------------------------
# The polar model (Section 3.1)
# ---------------------------------------------------------------------------------------------------

def _vmf_moments(kappa, d):
    """E[cos] = A_d(kappa) and E[cos^2] = 1 - (d - 1) A_d(kappa) / kappa of a vMF direction on S^{d-1}."""
    if d == 2:
        A = torch.special.i1e(kappa) / torch.special.i0e(kappa)
    elif d == 3:
        A = 1 / torch.tanh(kappa) - 1 / kappa
    else:
        raise ValueError(d)
    return A, 1 - (d - 1) * A / kappa


def test_vmf_given_magnitude():
    """Given its observed magnitude, a reading x_hat = m u + eps has a vMF direction about u with
    kappa = m_hat m / sigma^2 (Eq. vmf): E[cos | m_hat] and E[cos^2 | m_hat] match the vMF moments within bins of
    m_hat (exactly, by the tower property). The same test rejects kappa = m_hat^2 / sigma^2."""
    g = gen(0)
    for d, m, sigma in ((2, 1.5, 1.0), (3, 2.0, 0.8)):
        x = sigma * torch.randn(2_000_000, d, generator=g, dtype=F64)
        x[:, 0] += m                                                       # u = e_1
        m_hat = x.norm(dim=1)
        cos = x[:, 0] / m_hat
        for kappa, right in ((m_hat * m / sigma**2, True), (m_hat**2 / sigma**2, False)):
            A, A2 = _vmf_moments(kappa, d)
            z = max_z_score((cos - A, cos**2 - A2), m_hat)
            assert (z < 5) if right else (z > 20), (d, right, z)


def test_transport_is_unitary():
    """Phi(tau) = e^{i Omega tau} is unitary, preserves <a, b> = Re(a^dagger b), composes, and factors as
    Phi_ij = Phi+_i Phi-_j (RoPE); so a transported reading keeps its agreement with the transported direction, and
    hence its concentration, at every lag (Section 3.1, "Transported observations")."""
    g = gen(1)
    n = 4
    omega = torch.randn(n, generator=g, dtype=F64)
    t_i, t_j, s = 3.7, 1.2, 0.9
    Phi = transition(omega, t_i - t_j)
    close(Phi.conj().T @ Phi, torch.eye(n, dtype=C128), 1e-12)
    a, b = crandn(n, g=g), crandn(n, g=g)
    close(inner(Phi @ a, Phi @ b), inner(a, b), 1e-12)
    close(transition(omega, t_i - t_j) @ transition(omega, s), transition(omega, t_i - t_j + s), 1e-12)
    close(Phi, torch.diag(torch.exp(1j * omega * t_i) * torch.exp(-1j * omega * t_j)), 1e-12)
    close(inner(a, b), realify(a) @ realify(b), 1e-12)
    close(complexify(realify(a)), a, 0)
    u_j, u_hat_j = unit(crandn(n, g=g)), unit(crandn(n, g=g))
    close(inner(Phi @ u_j, Phi @ u_hat_j), inner(u_j, u_hat_j), 1e-12)


def test_latent_magnitude_posterior():
    """With m ~ N(l, zeta^2) and the radial reading m_hat | m ~ N(m, sigma^2), E[m | m_hat] = lambda m_hat +
    (1 - lambda) l, lambda = zeta^2 / (sigma^2 + zeta^2) (Eq. pooled_concentration), by Monte Carlo. At lambda -> 1
    the concentration is the key precision m_hat^2 / (eta^2 + rho^2 m_hat^2) (Eq. concentration); at lambda = 0 it is
    m_hat l / sigma^2, and weighting the directions by it sums the unnormalized readings."""
    g = gen(2)
    l, zeta, sigma = 2.0, 0.7, 0.5
    m = l + zeta * torch.randn(2_000_000, generator=g, dtype=F64)
    m_hat = m + sigma * torch.randn(2_000_000, generator=g, dtype=F64)
    lam = zeta**2 / (sigma**2 + zeta**2)
    assert max_z_score((m - (lam * m_hat + (1 - lam) * l),), m_hat) < 5

    eta_sq, rho_sq = 0.3, 0.05
    x_hat = crandn(6, 3, g=g)
    mh = norm(x_hat)
    sig_sq = eta_sq + rho_sq * mh**2
    lam = 1e10 / (sig_sq + 1e10)                                             # token-specific
    close(mh * (lam * mh + (1 - lam) * l) / sig_sq, key_precision(mh, eta_sq, rho_sq), 1e-8)
    kappa = mh * l / sigma**2                                                # shared level, common noise
    close((kappa[:, None] * unit(x_hat)).sum(0), l / sigma**2 * x_hat.sum(0), 1e-12)


# ---------------------------------------------------------------------------------------------------
# Estimation of the direction (Sections 3.2-3.3)
# ---------------------------------------------------------------------------------------------------

def test_consensus_maximizes_likelihood():
    """The negative log-likelihood -sum kappa <u, u_hat> is the chordal least squares 1/2 sum kappa |u - u_hat|^2 up
    to a constant on the sphere, and its minimizer is the normalized precision-weighted average (Eq. consensus):
    lower than at random unit vectors, and the limit of Riemannian gradient descent (autograd) from a random start.
    With kappa proportional to the magnitude, it is the direction of the sum of the unnormalized readings."""
    g = gen(3)
    n, N = 3, 7
    u_hat = unit(crandn(N, n, g=g))
    kappa = 0.1 + 3 * torch.rand(N, generator=g, dtype=F64)
    nll = lambda u: -(kappa * inner(u, u_hat)).sum(-1)
    u_star = unit((kappa[:, None] * u_hat).sum(0))

    v = unit(crandn(2000, 1, n, g=g))
    close(nll(v) + kappa.sum(), 0.5 * (kappa * norm(v - u_hat) ** 2).sum(-1), 1e-12)
    assert (nll(u_star) <= nll(v) + 1e-12).all()

    ur = realify(unit(crandn(n, g=g)))
    for _ in range(3000):
        ur = ur.detach().requires_grad_()
        (grad,) = torch.autograd.grad(nll(complexify(ur)), ur)
        ur = ur - 0.05 * (grad - ur * (ur @ grad))
        ur = ur / ur.norm()
    close(complexify(ur.detach()), u_star, 1e-9)

    x_hat = crandn(N, n, g=g)
    close(unit((norm(x_hat)[:, None] * unit(x_hat)).sum(0)), unit(x_hat.sum(0)), 1e-12)


def test_student_t_weight_is_penalty_derivative():
    """The Student-t weight (Eq. student_t_weight) is rho'(s) of the bounded penalty rho(s) = d [1 - (1 + s / nu)^
    (-nu / d)], nu = nu_t d, whose influence s rho'(s) falls to zero; Welsch's exp(-s / d) is the derivative of
    d [1 - exp(-s / d)] and the nu_t -> infinity limit of the Student-t weight (Section 3.3)."""
    d = 8
    s = torch.linspace(0, 200, 401, dtype=F64, requires_grad=True)
    for nu_t in (0.5, 2.0, 30.0):
        (dr,) = torch.autograd.grad(robust_penalty(s, nu_t, d).sum(), s)
        close(dr, student_t_weight(s.detach(), nu_t, d), 1e-12)
        big = torch.tensor([1e2, 1e4, 1e6], dtype=F64)
        assert (robust_penalty(big, nu_t, d) <= d).all() and abs(robust_penalty(1e12 * big, nu_t, d) - d).max() < 1e-2
        infl = big * student_t_weight(big, nu_t, d)
        assert infl[2] < infl[1] < infl[0], infl
    (dr,) = torch.autograd.grad(welsch_penalty(s, d).sum(), s)
    close(dr, exponential_weight(s.detach(), d), 1e-12)
    s0 = s.detach()[:101]                                                   # s in [0, 50]
    close(student_t_weight(s0, 1e7, d), exponential_weight(s0, d), 1e-5)


def test_irls_fixed_point_is_stationary():
    """Evaluating the weights at the current estimate and taking the weighted consensus (IRLS), iterated, converges
    to a stationary point of the robust objective sum_j rho(2 kappa_j (1 - <u, u_hat_j>)) on the sphere (autograd),
    for the Student-t and the exponential weight, and it is pulled less by outlying readings than the consensus of
    the quadratic loss (Section 3.3)."""
    g = gen(4)
    n = 3
    d = 2 * n
    a = unit(crandn(n, g=g))
    inliers = unit(a + 0.3 * crandn(6, n, g=g))
    outliers = unit(crandn(3, n, g=g))
    u_hat = torch.cat([inliers, outliers])
    kappa = torch.cat([2 + torch.rand(6, generator=g, dtype=F64), torch.full((3,), 5.0, dtype=F64)])
    u_quad = unit((kappa[:, None] * u_hat).sum(0))
    for nu_t in (1.0, None):
        weight = (lambda s: exponential_weight(s, d)) if nu_t is None else (lambda s: student_t_weight(s, nu_t, d))
        penalty = (lambda s: welsch_penalty(s, d)) if nu_t is None else (lambda s: robust_penalty(s, nu_t, d))
        u = a
        for _ in range(500):
            w = weight(2 * kappa * (1 - inner(u, u_hat)))
            u = unit(((w * kappa)[:, None] * u_hat).sum(0))
        ur = realify(u).requires_grad_()
        loss = penalty(2 * kappa * (1 - realify(u_hat) @ ur)).sum()
        (grad,) = torch.autograd.grad(loss, ur)
        close(grad - ur.detach() * (ur.detach() @ grad), 0, 1e-9)
        assert inner(u, a) > inner(u_quad, a), (nu_t, inner(u, a).item(), inner(u_quad, a).item())


def test_level_and_weighted_mean():
    """Section 3.4: with kappa proportional to the magnitude, A_ij = pi_ij m_hat_j / m_bar_i, and the consensus is the
    direction of x_bar = sum_j pi_ij x_hat_j = m_bar u_bar; the level l_hat = <u_i, x_bar> = sum_j pi_ij m_hat_j c_ij
    minimizes sum_j w_ij |x_hat_j - l u_i|^2."""
    g = gen(5)
    N, n = 6, 4
    x_hat = crandn(N, n, g=g)
    w = torch.rand(N, generator=g, dtype=F64)
    u_i = unit(crandn(n, g=g))
    m_hat = norm(x_hat)
    pi = w / w.sum()
    m_bar = (pi * m_hat).sum()
    A = w * m_hat / (w * m_hat).sum()
    close(A, pi * m_hat / m_bar, 1e-12)
    u_bar = (A[:, None] * unit(x_hat)).sum(0)
    x_bar = (pi[:, None] * x_hat).sum(0)
    close(x_bar, m_bar * u_bar, 1e-12)
    l_hat = inner(u_i, x_bar)
    close(l_hat, (pi * m_hat * inner(u_i, unit(x_hat))).sum(), 1e-12)
    l = l_hat.clone().requires_grad_()
    (grad,) = torch.autograd.grad((w * norm(x_hat - l * u_i) ** 2).sum(), l)
    close(grad, 0, 1e-12)


# ---------------------------------------------------------------------------------------------------
# The proximal step (Section 3.4)
# ---------------------------------------------------------------------------------------------------

def closed_form_step(v, v_bar, W, c_r, c_t):
    """Eq. pooled_step: alpha_t P_T(u) v_bar + alpha_r (l_hat - m) u, alpha = W / (c + W), l_hat = <u, v_bar>."""
    m = norm(v)
    u = v / m
    a_r, a_t = W / (c_r + W), W / (c_t + W)
    l_hat = inner(u, v_bar)
    return a_t * (v_bar - u * l_hat) + a_r * (l_hat - m) * u


PRIORS = [(1.0, 1.0), (0.1, 10.0), (10.0, 0.1), (1e-3, 1e3), (3.0, 3.0)]


def test_step_is_posterior_mean():
    """The reference's step minimizes the Gaussian objective 1/2 e^T (c_r P_R + c_t P_T) e + 1/2 sum_j w_j |x -
    x_hat_j|^2, e = x - x_i (autograd), and equals Eq. pooled_step; the readings act as one observation at x_bar with
    precision W (their objective and W |x - x_bar|^2 differ by a constant)."""
    g = gen(6)
    N, n = 5, 4
    for c_r, c_t in PRIORS:
        x_i, x_hat = crandn(n, g=g), crandn(N, n, g=g)
        w = torch.rand(N, generator=g, dtype=F64)
        W = w.sum()
        x_bar = (w[:, None] * x_hat).sum(0) / W
        dV = proximal_step(x_i, x_bar, W, c_r, c_t)
        close(dV, closed_form_step(x_i, x_bar, W, c_r, c_t), 1e-12)

        xi = realify(x_i)
        u = xi / xi.norm()
        P_R = torch.outer(u, u)
        prior = c_r * P_R + c_t * (torch.eye(2 * n, dtype=F64) - P_R)
        xr = realify(x_i + dV).requires_grad_()
        e = xr - xi
        objective = 0.5 * e @ prior @ e + 0.5 * (w * ((xr - realify(x_hat)) ** 2).sum(-1)).sum()
        (grad,) = torch.autograd.grad(objective, xr)
        close(grad, 0, 1e-9)

    y1, y2 = crandn(n, g=g), crandn(n, g=g)
    f = lambda y: (w * norm(y - x_hat) ** 2).sum() - W * norm(y - x_bar) ** 2
    close(f(y1), f(y2), 1e-10)


def test_step_limits():
    """c_r = c_t = c: the step alpha (v_bar - v) toward the estimate; c_r -> inf, c_t -> 0: P_T(u) v_bar (XSA, here
    with value transport); c -> 0: lands on v_bar. The proximal step moves the magnitude toward the level,
    m + alpha_r (l_hat - m), and scales the tangential part by alpha_t, while adding v_bar (the standard
    Transformer) adds the level to the magnitude, m + l_hat (Section 3.5)."""
    g = gen(7)
    n = 4
    v, v_bar = crandn(n, g=g), crandn(n, g=g)
    W, c = 2.3, 0.7
    u = unit(v)
    P_T = lambda x: x - u * inner(u, x)
    close(proximal_step(v, v_bar, W, c, c), W / (c + W) * (v_bar - v), 1e-12)
    close(proximal_step(v, v_bar, W, 1e8, 1e-8), P_T(v_bar), 1e-6)       # the solve's conditioning is c_r / c_t
    close(proximal_step(v, v_bar, W, 1e-8, 1e-8), v_bar - v, 1e-6)
    c_r, c_t = 1.5, 0.4
    a_r, a_t = W / (c_r + W), W / (c_t + W)
    m, l_hat = norm(v), inner(u, v_bar)
    v_plus = v + proximal_step(v, v_bar, W, c_r, c_t)
    close(inner(u, v_plus), m + a_r * (l_hat - m), 1e-12)
    close(P_T(v_plus), a_t * P_T(v_bar), 1e-12)
    close(inner(u, v + v_bar), m + l_hat, 1e-12)


def test_step_without_normalized_value():
    """Identity 1: dV = alpha_t v_bar + (alpha_r - alpha_t) <v, v_bar> v / m^2 - alpha_r v, so the normalized value
    enters only through the (alpha_r - alpha_t) term."""
    g = gen(8)
    n, W = 4, 1.7
    for c_r, c_t in PRIORS:
        v, v_bar = crandn(n, g=g), crandn(n, g=g)
        a_r, a_t = W / (c_r + W), W / (c_t + W)
        close(closed_form_step(v, v_bar, W, c_r, c_t),
              a_t * v_bar + (a_r - a_t) * inner(v, v_bar) * v / norm(v) ** 2 - a_r * v, 1e-12)


def _inputs(N, n, seed, irregular=True):
    g = gen(seed)
    Xq, Xk, Xv = (crandn(N, n, g=g) for _ in range(3))
    t = torch.cumsum(0.5 + torch.rand(N, generator=g, dtype=F64), 0) if irregular else torch.arange(N, dtype=F64)
    omega = torch.randn(n, generator=g, dtype=F64)
    return Xq, Xk, Xv, t, omega


def test_null_slot_identity():
    """Identity 2: alpha = W / (c + W) = sigmoid(logsumexp_j log w_ij - log c), and with c_r = c_t = c the step is
    softmax over the keys and a null slot of logit log c holding v_i, minus v_i (innovation form)."""
    N, n, c = 6, 3, 0.6
    Xq, Xk, Xv, t, omega = _inputs(N, n, seed=9)
    out = polar_head(Xq, Xk, Xv, t, omega, eta_sq=0.2, rho_sq=0.1, c_r=c, c_t=c)
    for i in range(N):
        logw = out["w"][i, :i + 1].log()
        close(out["W"][i] / (c + out["W"][i]), torch.sigmoid(torch.logsumexp(logw, 0) - math.log(c)), 1e-12)
        p = torch.softmax(torch.cat([logw, torch.tensor([math.log(c)], dtype=F64)]), 0)
        y = torch.stack([transition(omega, (t[i] - t[j]).item()) @ Xv[j] for j in range(i + 1)])
        close(out["dV"][i], (p[:-1, None] * y).sum(0) + p[-1] * Xv[i] - Xv[i], 1e-12)


# ---------------------------------------------------------------------------------------------------
# The attention layer (Section 3.5-3.6, Appendix A)
# ---------------------------------------------------------------------------------------------------

def closed_form_head(Xq, Xk, Xv, t, omega, eta_sq, rho_sq, c_r, c_t, nu_t=None, rotate_values=True):
    """Algorithm 1 in the common frame, as the layer will compute it: rotate once by Phi-, one product for the
    agreements, log-weights, logsumexp for the evidence, aggregate, rotate back by Phi+, and the step of identity 1."""
    N, n = Xq.shape
    d = 2 * n
    minus = torch.exp(-1j * t[:, None] * omega[None])
    plus = minus.conj()
    c = ((unit(Xq) * minus).conj() @ (unit(Xk) * minus).T).real
    kappa = key_precision(norm(Xk), eta_sq, rho_sq)
    D2 = 2 * kappa[None] * (1 - c)
    logw = -D2 / d if nu_t is None else -(nu_t + 1) * torch.log1p(D2 / (nu_t * d))
    logw = logw.masked_fill(~torch.ones(N, N, dtype=torch.bool).tril(), -math.inf)
    lse = torch.logsumexp(logw, -1)
    pi = torch.softmax(logw, -1).to(C128)
    v_bar = plus * (pi @ (Xv * minus)) if rotate_values else pi @ Xv
    a_r, a_t = torch.sigmoid(lse - math.log(c_r)), torch.sigmoid(lse - math.log(c_t))
    dV = (a_t[:, None] * v_bar + ((a_r - a_t) * inner(Xv, v_bar) / norm(Xv) ** 2)[:, None] * Xv
          - a_r[:, None] * Xv)
    return dict(dV=dV, v_bar=v_bar, W=lse.exp(), w=logw.exp(), c=c.tril())


def test_reference_matches_closed_form_head():
    """The literal head (per pair, consensus direction times robust mean magnitude, explicit posterior solve) equals
    the common-frame closed form, with irregular times, both weights, with and without value transport."""
    N, n = 7, 3
    Xq, Xk, Xv, t, omega = _inputs(N, n, seed=10)
    for nu_t in (None, 1.5):
        for rotate_values in (True, False):
            args = (Xq, Xk, Xv, t, omega, 0.3, 0.05, 2.0, 0.5, nu_t, rotate_values)
            ref, cf = polar_head(*args), closed_form_head(*args)
            for key in ("dV", "v_bar", "W", "w", "c"):
                close(ref[key], cf[key], 1e-11)


def test_qk_norm_limit():
    """Identity 3: at eta_k = 0 every key has kappa = 1 / rho^2, and the attention weights are those of
    QK-normalized RoPE attention, softmax_j(g c_ij), at gain g = 2 / (d rho^2)."""
    N, n, rho_sq = 6, 4, 0.02
    Xq, Xk, Xv, t, omega = _inputs(N, n, seed=11)
    out = polar_head(Xq, Xk, Xv, t, omega, eta_sq=0.0, rho_sq=rho_sq, c_r=1.0, c_t=1.0)
    close(out["kappa"], 1 / rho_sq, 1e-10)
    gain = 2 / (2 * n * rho_sq)
    mask = torch.ones(N, N, dtype=torch.bool).tril()
    pi = torch.softmax((gain * out["c"]).masked_fill(~mask, -math.inf), -1)
    close(out["w"] / out["W"][:, None], pi, 1e-12)


def test_fused_logit_split():
    """Appendix A, "Fused attention": -2 kappa_j / d (1 - c_ij) is the dot product of the query with 1 appended and
    the key rescaled by 2 kappa_j / (d r^2) with -2 kappa_j / d appended, for rotated vectors of norm r."""
    N, n = 5, 3
    d = 2 * n
    Xq, Xk, Xv, t, omega = _inputs(N, n, seed=12)
    out = polar_head(Xq, Xk, Xv, t, omega, eta_sq=0.3, rho_sq=0.05, c_r=1.0, c_t=1.0)
    minus = torch.exp(-1j * t[:, None] * omega[None])
    kappa = out["kappa"]
    for r in (1.0, 2.5):
        q = realify(r * unit(Xq) * minus)
        k = realify(r * unit(Xk) * minus)
        q_aug = torch.cat([q, torch.ones(N, 1, dtype=F64)], -1)
        k_aug = torch.cat([(2 * kappa / (d * r**2))[:, None] * k, (-2 * kappa / d)[:, None]], -1)
        logits = (q_aug @ k_aug.T).tril()
        close(logits, (-out["D2"] / d).tril(), 1e-12)


def test_translation_invariance_and_transport():
    """Shifting every time by a constant leaves the head unchanged (only lags enter); value transport changes the
    estimate when the frequencies are nonzero and is the identity at omega = 0."""
    N, n = 6, 3
    Xq, Xk, Xv, t, omega = _inputs(N, n, seed=13)
    a = polar_head(Xq, Xk, Xv, t, omega, 0.3, 0.05, 2.0, 0.5)
    b = polar_head(Xq, Xk, Xv, t + 5.3, omega, 0.3, 0.05, 2.0, 0.5)
    close(a["dV"], b["dV"], 1e-11)
    plain = polar_head(Xq, Xk, Xv, t, omega, 0.3, 0.05, 2.0, 0.5, rotate_values=False)
    assert (a["v_bar"] - plain["v_bar"]).abs().max() > 1e-2
    zero = torch.zeros_like(omega)
    close(polar_head(Xq, Xk, Xv, t, zero, 0.3, 0.05, 2.0, 0.5)["dV"],
          polar_head(Xq, Xk, Xv, t, zero, 0.3, 0.05, 2.0, 0.5, rotate_values=False)["dV"], 1e-12)


def test_multihead_is_per_head():
    """Multiple heads (Appendix A): each head is a single-head filter on its own block of frequencies with its own
    scalars, normalized separately; the steps are stacked per head."""
    g = gen(14)
    N, H, n = 5, 3, 2
    Xq, Xk, Xv = (crandn(N, H, n, g=g) for _ in range(3))
    t = torch.arange(N, dtype=F64)
    omega = torch.randn(H, n, generator=g, dtype=F64)
    eta_sq, rho_sq, c_r, c_t, nu_t = [0.1, 0.3, 0.5], [0.02, 0.05, 0.1], [1.0, 3.0, 0.2], [1.0, 0.1, 5.0], [1.0, 4.0, 30.0]
    dV = polar_attention(Xq, Xk, Xv, t, omega, eta_sq, rho_sq, c_r, c_t, nu_t)
    for h in range(H):
        ref = polar_head(Xq[:, h], Xk[:, h], Xv[:, h], t, omega[h], eta_sq[h], rho_sq[h], c_r[h], c_t[h], nu_t[h])
        close(dV[:, h], ref["dV"], 1e-12)
    scaled = Xk.clone()
    scaled[:, 0] *= 7.0                      # one head's key magnitudes change its precisions, not the other heads
    dV2 = polar_attention(Xq, scaled, Xv, t, omega, eta_sq, rho_sq, c_r, c_t, nu_t)
    assert (dV2[:, 0] - dV[:, 0]).abs().max() > 1e-3
    close(dV2[:, 1:], dV[:, 1:], 1e-12)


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
