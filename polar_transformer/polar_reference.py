"""
Slow, literal reference implementation of the Polar Transformer (Polar Transformer.tex, Sections 3.1-3.6 and
Appendix A), the main method only: deterministic rotations (no process noise), token-specific keys and
shared-level values. The Extensions (Learned-Scatter, signed amplitudes, stochastic dynamics, coupled prediction)
are not implemented.

Everything here works with explicit complex vectors and matrices, one query-key pair at a time, and derives each
quantity from its definition (matrix exponentials, an explicit Gaussian posterior solve, the consensus as a
precision-weighted average of directions) rather than from the closed forms used by the layer, so that the closed
forms and the fast layer can be checked against it. Nothing here is fast; use complex128 tensors and small sizes.

Specification (the decisions behind the layer)
----------------------------------------------
Representation. A head with d real channels holds n = d / 2 complex coordinates, each with its own frequency omega_k
(no lift: the projections are d_model x d_model, and the conjugate partners at -omega_k are implied). The inner
product is <a, b> = Re(a^dagger b), the Euclidean product of the stored real channels; realify() lays the channels
out as (re_0, im_0, re_1, im_1, ...), the pair layout of polar_transformer.kernels.rotate.

Dynamics. Phi(tau) = e^{i Omega tau}, Omega = diag(omega): unitary, so transport preserves norms and inner products,
and Phi_ij = Phi(t_i - t_j) = Phi+_i Phi-_j with Phi+-[k, i] = e^{+-i omega_k t_i} (RoPE).

Per head, with queries q_i, keys k_j and values v_j (complex [N, n]) and scalars eta_k^2, rho_k^2, c_r, c_t, nu_t:

    magnitudes   m_k,j = |k_j|, m_v,j = |v_j|, measured before normalization
    directions   u_q,i = q_i / |q_i|, u_k,j = k_j / |k_j| (unit sphere: no RMSNorm gain; it would cancel in c_ij)
    agreement    c_ij = <u_q,i, Phi_ij u_k,j>
    precision    kappa_j = m_k,j^2 / (eta_k^2 + rho_k^2 m_k,j^2)                    (token-specific keys)
    distance     D2_ij = 2 kappa_j (1 - c_ij)
    weight       w_ij = (1 + D2 / (nu_t d))^-(nu_t + 1)  (Student-t), or exp(-D2 / d) (exponential, nu_t -> inf)
    evidence     W_i = sum_{j<=i} w_ij,  pi_ij = w_ij / W_i
    estimate     v_bar_i = sum_j pi_ij Phi_ij v_j                                     (shared-level values)
    step         the posterior mean of a Gaussian prior at v_i with precision c_r P_R + c_t P_T about
                 u_v,i = v_i / |v_i| (radial P_R = u u^T, tangential P_T = I - u u^T, in real coordinates) and the
                 readings, which act as one isotropic observation at v_bar_i with precision W_i:
                     dV_i = (c_r P_R + c_t P_T + W_i I)^-1 ((c_r P_R + c_t P_T) v_i + W_i v_bar_i) - v_i
    output       Z + W_o dV (the projections are applied by the layer, not here)

The closed form the layer uses (Eq. pooled_step / rt_transformer_update, step sizes renamed beta -> alpha):

    alpha_r = W / (c_r + W),  alpha_t = W / (c_t + W),  l_hat = <u_v, v_bar>
    dV = alpha_t P_T(u_v) v_bar + alpha_r (l_hat - m_v) u_v
       = alpha_t v_bar + (alpha_r - alpha_t) <v, v_bar> v / m_v^2 - alpha_r v

and alpha = sigmoid(logsumexp_j log w_ij - log c): with c_r = c_t = c the layer is softmax with a null slot of logit
log c holding v_i, in innovation form. At eta_k = 0 the weights are QK-normalized attention at gain 2 / (d rho_k^2).

Decisions for the layer (not part of this reference): attention pre-norm on by default (the paper's form, without
it, is an ablation); rho_k initialized so that 2 / (d rho_k^2) = sqrt(d) (the QK-norm baseline's initial logit
scale), eta_k small; c_r, c_t log-parameterized, initialized at 1; the exponential weight by default.
"""

import torch

C128 = torch.complex128


def inner(a, b):
    """<a, b> = Re(a^dagger b) over the last dim."""
    return (a.conj() * b).sum(-1).real


def norm(a):
    return inner(a, a).sqrt()


def realify(z):
    """Complex [..., n] -> real [..., 2n], laid out (re_0, im_0, re_1, im_1, ...)."""
    return torch.view_as_real(z).flatten(-2)


def complexify(x):
    """Inverse of realify."""
    return torch.view_as_complex(x.unflatten(-1, (-1, 2)).contiguous())


def transition(omega, tau):
    """Phi(tau) = e^{i Omega tau} as an explicit [n, n] matrix."""
    return torch.linalg.matrix_exp(1j * torch.diag(omega).to(C128) * tau)


def key_precision(m, eta_sq, rho_sq):
    """kappa = m^2 / sigma^2 with sigma^2 = eta^2 + rho^2 m^2 (Eq. concentration)."""
    return m**2 / (eta_sq + rho_sq * m**2)


def student_t_weight(d2, nu_t, d):
    """w = (1 + d^2 / (nu_t d))^-(nu_t + 1) (Eq. student_t_weight)."""
    return (1 + d2 / (nu_t * d)) ** (-(nu_t + 1))


def exponential_weight(d2, d):
    """Welsch's weight w = exp(-d^2 / d), the nu_t -> infinity limit."""
    return torch.exp(-d2 / d)


def robust_penalty(s, nu_t, d):
    """rho(s) = d [1 - (1 + s / nu)^(-nu / d)], nu = nu_t d, whose derivative is the Student-t weight."""
    nu = nu_t * d
    return d * (1 - (1 + s / nu) ** (-nu / d))


def welsch_penalty(s, d):
    """rho(s) = d [1 - exp(-s / d)], whose derivative is the exponential weight."""
    return d * (1 - torch.exp(-s / d))


def proximal_step(x, x_bar, W, c_r, c_t):
    """
    Posterior mean of the state minus the current state x, by an explicit solve in real coordinates.

    Prior: Gaussian at x with precision c_r P_R + c_t P_T about u = x / |x|. Observation: x_bar with precision W I.
    x, x_bar: complex [n]; W, c_r, c_t: scalars. Returns complex [n].
    """
    xr, xbr = realify(x), realify(x_bar)
    u = xr / xr.norm()
    P_R = torch.outer(u, u)
    I = torch.eye(xr.shape[-1], dtype=xr.dtype)
    prior = c_r * P_R + c_t * (I - P_R)
    post = torch.linalg.solve(prior + W * I, prior @ xr + W * xbr)
    return complexify(post - xr)


def polar_head(Xq, Xk, Xv, t, omega, eta_sq, rho_sq, c_r, c_t, nu_t=None, rotate_values=True):
    """
    One Polar Transformer attention head (Algorithm 1 before W_o), literally, query by query and key by key.

    Xq, Xk, Xv: complex [N, n], the projected queries, keys and values. t: [N] times. omega: [n] frequencies.
    nu_t=None uses the exponential weight. rotate_values=False aggregates the values without transport (as the
    standard Transformer does; an ablation).

    The estimate is formed as in Section 3.4: the consensus direction u_bar_i = sum_j A_ij u_v,ij weights each
    transported value direction by w_ij kappa^v_j, with the shared-level precision kappa^v_j proportional to m_v,j
    (its constant l / sigma_v^2 cancels), and v_bar_i = m_bar_i u_bar_i with the robust mean magnitude
    m_bar_i = sum_j pi_ij m_v,j.

    Returns dict with dV [N, n], v_bar [N, n], W [N], w, c, D2 [N, N] (0 above the diagonal) and kappa [N].
    """
    N, n = Xq.shape
    d = 2 * n
    dV = torch.zeros_like(Xv)
    v_bar = torch.zeros_like(Xv)
    W = torch.zeros(N, dtype=torch.float64)
    w = torch.zeros(N, N, dtype=torch.float64)
    c = torch.zeros(N, N, dtype=torch.float64)
    D2 = torch.zeros(N, N, dtype=torch.float64)
    m_k = norm(Xk)
    kappa = key_precision(m_k, eta_sq, rho_sq)
    for i in range(N):
        u_q = Xq[i] / norm(Xq[i])
        transported = []                          # (w_ij, Phi_ij v_j)
        for j in range(i + 1):
            Phi = transition(omega, (t[i] - t[j]).item())
            c[i, j] = inner(u_q, Phi @ (Xk[j] / m_k[j]))
            D2[i, j] = 2 * kappa[j] * (1 - c[i, j])
            w[i, j] = exponential_weight(D2[i, j], d) if nu_t is None else student_t_weight(D2[i, j], nu_t, d)
            transported.append(Phi @ Xv[j] if rotate_values else Xv[j])
        W[i] = w[i, :i + 1].sum()
        pi = w[i, :i + 1] / W[i]
        m_v = torch.stack([norm(y) for y in transported])
        A = pi * m_v / (pi * m_v).sum()                                 # w kappa^v / sum w kappa^v
        u_bar = sum(A[j] * transported[j] / m_v[j] for j in range(i + 1))
        v_bar[i] = (pi * m_v).sum() * u_bar
        dV[i] = proximal_step(Xv[i], v_bar[i], W[i], c_r, c_t)
    return dict(dV=dV, v_bar=v_bar, W=W, w=w, c=c, D2=D2, kappa=kappa)


def polar_attention(Xq, Xk, Xv, t, omega, eta_sq, rho_sq, c_r, c_t, nu_t=None, rotate_values=True):
    """
    Multi-head: the frequencies are partitioned into H blocks, each normalized separately (a product of spheres),
    and each head is a single-head Polar Filter with its own scalars (Appendix A, "Multiple heads").

    Xq, Xk, Xv: complex [N, H, n]. omega: [H, n]. eta_sq, rho_sq, c_r, c_t, nu_t: sequences of H scalars (nu_t may
    be None). Returns dV [N, H, n], the per-head steps, to be concatenated and mapped through one W_o.
    """
    H = Xq.shape[1]
    nus = [None] * H if nu_t is None else nu_t
    return torch.stack([polar_head(Xq[:, h], Xk[:, h], Xv[:, h], t, omega[h], eta_sq[h], rho_sq[h], c_r[h], c_t[h],
                                   nus[h], rotate_values)["dV"] for h in range(H)], dim=1)
