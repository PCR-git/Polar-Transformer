"""
Per-head windowed DKA kernel, stage 1: the specification of the windowed lean update, a dense reference of it, and
the window policy. Pure PyTorch (no Triton), so it runs on the CPU.

The lean update (flat precision, exponential weight) of polar_transformer/fused.py, per batch element and head, with q, k:
[N, 2D] (the rotated queries and keys flattened), v: [N, Dv], positions t and per-head constants mu and
kappa = tau / (nu eta^2), keeps pair (i, j) iff j <= i (if causal) and the lag is below the head's window W_h:

    lag = t_i - t_j (|t_i - t_j| if not causal),   kept iff lag < W_h,   log E = -mu lag,
    R^2 = max(|k_j|^2 + E^2 |q_i|^2 - 2 E q_i . k_j, 0),   w = log E - kappa R^2,

    o1 = sum_j softmax_j(w) v_j,   lse1 = logsumexp_j(w),   lse2 = logsumexp_j(w + log E)   (over kept pairs).

Lag 0 is always kept (W_h >= 1); W_h >= the largest lag gives the full update of polar_transformer/fused.py. The layer adds
-log eta^2 to both log-sum-exps and combines the null slot outside the kernel (flex.combine), as for the full kernel.

The window policies, each optionally capped at the training length, depend only on the head's parameters and the
context length (they hold for any content): window_sizes, the smallest T with B_h(T) <= eps, the whole-update bound
of the paper's Proposition 2(b) (evals/eval_eviction.py, bound policy); horizon_windows, k horizons, ceil(k / mu_h),
so that by Proposition 2(a) a dropped key weighs at most e^{-k} times an agreeing key at lag 0 (horizon policy).
"""
import torch


def window_reference(q, k, v, t, mu, kappa, W, causal=True):
    """The windowed lean update, dense and differentiable: (o1, lse1, lse2). q, k: [B, H, N, 2D]; v: [B, H, N, Dv];
    t: [B|1, N]; mu, kappa: [H]; W: [H] (integer windows, >= 1)."""
    s = q @ k.transpose(-1, -2)                                                  # [B, H, N, N]
    lag = (t[:, :, None] - t[:, None, :])[:, None]                               # [B|1, 1, N, N]
    future = lag < 0 if causal else torch.zeros_like(lag, dtype=torch.bool)
    lag = lag.clamp_min(0) if causal else lag.abs()
    outside = lag >= W.to(lag.dtype)[None, :, None, None]
    log_E = -mu[None, :, None, None] * lag
    E = torch.exp(log_E)
    R2 = (k.pow(2).sum(-1)[:, :, None, :] + E * E * q.pow(2).sum(-1)[:, :, :, None] - 2 * E * s).clamp_min(0)
    w = (log_E - kappa[None, :, None, None] * R2).masked_fill(future | outside, float("-inf"))
    o1 = torch.softmax(w, dim=-1) @ v
    return o1, torch.logsumexp(w, dim=-1), torch.logsumexp(w + log_E, dim=-1)


def window_sizes(p, eps, N, cap=None):
    """Per-head windows [H] (long): the smallest T with B_h(T) <= eps over a context of N tokens, from the head's
    parameters p (sde_params(): mu, sigma_sq, eta_sq, log_prior_precision), then capped at cap (e.g. the training
    length). B_h(T) = (eta^2 / c_h) sum_{lag >= T} (E + (2 + K_h) E^2) / Sigma_n, K_h = (eta^2 / c_h) sum_lag
    E / Sigma_n, as evals/eval_eviction.py's bound policy; N if no T <= N - 1 satisfies the bound."""
    with torch.no_grad():
        mu, eta_sq = p["mu"].detach().double().cpu(), p["eta_sq"].detach().double().cpu()
        v_inf = p["sigma_sq"].detach().double().cpu() / (2 * mu)
        c_over = torch.exp(p["log_prior_precision"].detach().double().cpu()) * eta_sq     # c_h
        lag = torch.arange(N, dtype=torch.float64)[:, None]
        E = torch.exp(-mu * lag)
        Sigma = v_inf * (1 - E * E) + eta_sq
        K = (E / Sigma).sum(0) * eta_sq / c_over                                         # [H]
        term = (E + (2 + K) * E * E) / Sigma                                             # [N, H]
        tail = term.flip(0).cumsum(0).flip(0) * eta_sq / c_over                          # B_h(T), T = 0..N-1
        ok = tail <= eps
        T = torch.where(ok.any(0), ok.double().argmax(0), torch.full_like(mu, N)).clamp(min=1).long()
        return T if cap is None else T.clamp(max=int(cap))


def horizon_windows(mu, k, N, cap=None):
    """Per-head windows [H] (long): k of the head's horizons, ceil(k / mu_h), between 1 and N, then capped at cap
    (e.g. the training length), as evals/eval_eviction.py's horizon / horizoncap policies. mu: [H]."""
    with torch.no_grad():
        T = torch.ceil(k / mu.detach().double().cpu()).clamp(min=1, max=N).long()
        return T if cap is None else T.clamp(max=int(cap))
