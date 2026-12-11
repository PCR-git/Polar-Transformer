"""
Stage 5 check of the Polar Transformer on its own generative model (Polar Transformer.tex, Section 3.1): a latent
unit direction rotating under known frequencies, u(t) = e^{i Omega t} u0 in C^n (d = 2n real channels), read by
every token at its own magnitude. Each reading's direction is drawn exactly from the model's conditional law given
its observed magnitude, von Mises-Fisher about u(t_j) with kappa_j = m_j^2 / (eta^2 + rho^2 m_j^2) (Eq.
concentration: token-specific magnitudes, lambda -> 1), and a fraction of readings are outliers with a uniformly
random direction (and a magnitude from the same law, so some outliers look confident). The task is to estimate
u(t_i) from the readings j <= i.

References, on a fixed test set, without training (every estimate is made in the common frame,
y_j = Phi-_j x_j, where every inlier reads u0):
    ml            the exact maximum-likelihood direction under the outlier mixture with the true parameters,
                  (1 - p) vMF(kappa_j) + p uniform, by EM from several starts (the best likelihood kept)
    consensus     the precision-weighted consensus sum_j kappa_j u_j (Eq. consensus): the ML without outliers
    sum           the sum of the unnormalized readings (shared-level magnitudes: kappa proportional to m)
    mean          the mean of the reading directions (flat precision, as QK-norm with eta = 0)
    last          the token's own reading
    layer         MultiheadPolarAttention with identity projections, the true omega, eta, rho and a full step
                  (c -> 0): one IRLS step of the Welsch M-estimator from the token's own reading, the values
                  averaged with pi = w / W (shared-level values)
    layer.irls    the same weights iterated to convergence (what a stack of such layers approaches)
    layer.wk      one step with the values averaged with w kappa (Eq. directional_update with token-specific
                  precision; the planned w kappa ablation)
    layer.wk.irls the same, iterated

Trained models: one attention layer, one head of width d, on z = C x (C a fixed random orthogonal embedding),
output z + layer(z), loss 1 - cos(output, C u(t_i)), fresh trajectories every step. The frequencies are set to the
true ones (a buffer, as RoPE's); the projections and the per-head scalars are learned.
    polar         P1: exponential weight, key-magnitude precision, rotated values, evidence-shared proximal step
    polar.st      Student-t weight
    polar.noeta   eta = 0 (the QK-norm weights)
    polar.norot   values not rotated
    polar.off     QK-norm attention as in the standard Transformer (eta = 0, values not rotated, output added)
    polar.h01     polar with eta initialized for half-saturated precision at |k| = 0.1 rather than the typical key
                  norm (the earlier default: kappa ~ 1 / rho^2 for every key, where d kappa / d log eta^2 ~ eta^2
                  vanishes, so eta stays where it started)
    softmax       standard RoPE dot-product attention (values not rotated, output added)
    softmax.rot   dot-product attention with rotated values
    <model>.x4    a stack of 4 such layers (each z <- z + layer(z)): later layers test the readings against the
                  estimate rather than the token's own reading, as the IRLS iterations do

Errors are angles in degrees between the estimate and the true direction, by position (the number of readings).

    python dynamics/polar_estimator.py                        # writes runs/polar_estimator/<date>/
    python dynamics/polar_estimator.py --check                # the references only (no training)
    python dynamics/polar_estimator.py --steps 200 --seeds 0  # quick test
"""

import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_ROOT]   # run from the repo root: python dynamics/polar_estimator.py
import argparse
import datetime
import json
import math
import os
import time

import matplotlib
matplotlib.use("Agg")
import torch
import torch.nn as nn
from matplotlib import pyplot as plt

from polar_transformer import MultiheadPolarAttention, PolarConfig
from polar_transformer.kernels import rotate, rotation_angles
from polar_transformer.polar_diagnostics import position_bins
from polar_transformer.polar_reference import realify, complexify

F64 = torch.float64
REFERENCES = ("ml", "consensus", "sum", "mean", "last", "layer", "layer.irls", "layer.wk", "layer.wk.irls")
VARIANTS = {"polar": {}, "polar.st": dict(weight="student_t"), "polar.noeta": dict(key_magnitude=False),
            "polar.norot": dict(rotate_values=False),
            "polar.off": dict(key_magnitude=False, rotate_values=False, step="add"),
            "polar.h01": dict(init_half_magnitude=0.1)}
MODELS = tuple(VARIANTS) + ("softmax", "softmax.rot", "polar.x4", "polar.h01.x4", "softmax.rot.x4")


# ---------------------------------------------------------------------------------------------------
# The generative model
# ---------------------------------------------------------------------------------------------------

def unit(x):
    return x / x.norm(dim=-1, keepdim=True)


def uniform_sphere(shape, d, gen, dtype=F64):
    """Uniform directions on S^{d-1}, [*shape, d]."""
    return unit(torch.randn(*shape, d, generator=gen, dtype=dtype))


def precision(m, eta, rho):
    """kappa = m^2 / (eta^2 + rho^2 m^2) (Eq. concentration)."""
    return m**2 / (eta**2 + rho**2 * m**2)


class VMFTable:
    """
    log M(kappa) = log E_uniform[e^{kappa <u, x>}] on S^{d-1}, so that the vMF density relative to the uniform one is
    e^{kappa c - log M(kappa)}; and the mean cosine A(kappa) = d log M / d kappa. By quadrature over the cosine
    t in [-1, 1], whose uniform density is proportional to (1 - t^2)^{(d - 3) / 2}, on a grid of kappa in
    [0, kappa_max], interpolated linearly.
    """

    def __init__(self, d, kappa_max, kappa_step=0.02, n_t=4001):
        t = torch.linspace(-1, 1, n_t, dtype=F64)
        log_f = torch.special.xlogy(0.5 * (d - 3), (1 - t) * (1 + t))  # -inf at the ends for d > 3, 0 for d = 3
        log_f[[0, -1]] += math.log(0.5)                                # trapezoid weights
        log_f = log_f - torch.logsumexp(log_f, 0)
        self.kappa = torch.arange(0, kappa_max + 2 * kappa_step, kappa_step, dtype=F64)
        self.step = kappa_step
        log_M, mean_t = [], []
        for k in self.kappa.split(512):
            e = k[:, None] * t + log_f
            lse = torch.logsumexp(e, 1)
            log_M.append(lse)
            mean_t.append((torch.exp(e - lse[:, None]) * t).sum(1))
        self._log_M, self._mean_t = torch.cat(log_M), torch.cat(mean_t)

    def _interp(self, table, kappa):
        x = (kappa / self.step).clamp(0, len(self.kappa) - 1.000001)
        i = x.floor().long()
        f = x - i
        return table[i] * (1 - f) + table[i + 1] * f

    def log_M(self, kappa):
        return self._interp(self._log_M, kappa)

    def mean_cos(self, kappa):
        return self._interp(self._mean_t, kappa)


def sample_vmf(mu, kappa, gen):
    """
    Directions from vMF(mu, kappa) on S^{d-1} by Wood's (1994) rejection sampler. mu: unit [..., d]; kappa: [...].
    The Beta((d - 1) / 2, (d - 1) / 2) variate is (1 + the first coordinate of a uniform direction) / 2.
    """
    d = mu.shape[-1]
    kappa = kappa.to(F64)
    b = (d - 1) / (2 * kappa + torch.sqrt(4 * kappa**2 + (d - 1) ** 2))
    x0 = (1 - b) / (1 + b)
    c = kappa * x0 + (d - 1) * torch.log1p(-x0**2)
    w = torch.zeros_like(kappa)
    todo = torch.ones_like(kappa, dtype=torch.bool)
    while todo.any():
        z = 0.5 * (1 + uniform_sphere(kappa.shape, d, gen)[..., 0])
        cand = (1 - (1 + b) * z) / (1 - (1 - b) * z)
        u = torch.rand(kappa.shape, generator=gen, dtype=F64)
        ok = todo & (kappa * cand + (d - 1) * torch.log1p(-x0 * cand) - c >= torch.log(u))
        w = torch.where(ok, cand, w)
        todo = todo & ~ok
    g = torch.randn(mu.shape, generator=gen, dtype=F64)
    tangent = unit(g - (g * mu).sum(-1, keepdim=True) * mu)
    return w[..., None] * mu + torch.sqrt((1 - w**2).clamp_min(0))[..., None] * tangent


def random_frequencies(n, lo, hi, gen):
    return lo + (hi - lo) * torch.rand(n, generator=gen, dtype=F64)


def simulate(B, N, omega, eta, rho, m_range, outlier_p, gen):
    """
    B trajectories of N readings at times 0..N-1. Returns a dict of float64 tensors:
        x [B, N, d]   the readings, m_j u_hat_j, realified (re_0, im_0, ...), as the layer reads them
        u [B, N, d]   the true direction at each time
        y [B, N, d]   the readings in the common frame, Phi-_j x_j (every inlier reads u0)
        u0 [B, d]     the true direction in the common frame
        m, kappa [B, N], outlier [B, N] (bool)
    """
    n = omega.numel()
    d = 2 * n
    t = torch.arange(N, dtype=F64)
    phase = torch.exp(1j * omega * t[:, None])                          # [N, n], Phi+_j
    u0 = uniform_sphere((B,), d, gen)
    u = realify(complexify(u0)[:, None] * phase)
    lo, hi = math.log(m_range[0]), math.log(m_range[1])
    m = torch.exp(lo + (hi - lo) * torch.rand(B, N, generator=gen, dtype=F64))
    kappa = precision(m, eta, rho)
    dirs = sample_vmf(u, kappa, gen)
    outlier = torch.rand(B, N, generator=gen, dtype=F64) < outlier_p
    dirs = torch.where(outlier[..., None], uniform_sphere((B, N), d, gen), dirs)
    x = m[..., None] * dirs
    y = realify(complexify(x) * phase.conj())
    return dict(x=x, u=u, y=y, u0=u0, m=m, kappa=kappa, outlier=outlier)


# ---------------------------------------------------------------------------------------------------
# References (common frame; one estimate per query position, from the readings j <= i)
# ---------------------------------------------------------------------------------------------------

def prefix_consensus(vectors):
    """unit(sum_{j <= i} vectors_j) for every i: [B, N, d]."""
    return unit(torch.cumsum(vectors, dim=1))


def mixture_log_lik(e, y_dir, kappa, log_M, p, mask):
    """Per query, sum_j log((1 - p) e^{kappa c - log M} + p) over the visible readings, at directions e [B, N, d]."""
    la = kappa[:, None] * torch.einsum("bid,bjd->bij", e, y_dir) - log_M[:, None]
    if p > 0:
        la = torch.logaddexp(la + math.log1p(-p), torch.full_like(la, math.log(p)))
    return (la * mask).sum(-1)


def mixture_ml(y_dir, kappa, p, table, starts, iters=100):
    """
    The maximum-likelihood direction under (1 - p) vMF(u0, kappa_j) + p uniform, per query position, by EM: the
    responsibilities r_j of the vMF component, then u = unit(sum_j r_j kappa_j u_j) (each step does not lower the
    likelihood). One run from each start ([B, N, d] each); the best likelihood is kept per query.
    """
    N = y_dir.shape[1]
    mask = torch.ones(N, N, dtype=F64).tril()
    log_M = table.log_M(kappa)
    best, best_ll = None, None
    for e in starts:
        for _ in range(iters):
            if p > 0:
                la = kappa[:, None] * torch.einsum("bid,bjd->bij", e, y_dir) - log_M[:, None]
                r = torch.sigmoid(la + math.log1p(-p) - math.log(p))
            else:
                r = torch.ones(1, dtype=F64)
            e = unit(torch.einsum("bij,bjd->bid", r * kappa[:, None] * mask, y_dir))
        ll = mixture_log_lik(e, y_dir, kappa, log_M, p, mask)
        if best is None:
            best, best_ll = e, ll
        else:
            better = ll > best_ll
            best = torch.where(better[..., None], e, best)
            best_ll = torch.where(better, ll, best_ll)
    return best, best_ll


def welsch_irls(y, kappa, steps, values="magnitude"):
    """
    The layer's estimator iterated with the readings fixed: weights w_ij = exp(-2 kappa_j (1 - <q_i, u_j>) / d) at
    the current direction q_i (the token's own reading at the first step), then the estimate sum_j pi_ij y_j
    (values="magnitude": the layer's shared-level values) or sum_j w_ij kappa_j u_j (values="kappa"), and
    q_i <- its direction. Returns the list of estimates after each step ([B, N, d], unnormalized).
    """
    B, N, d = y.shape
    y_dir = unit(y)
    mask = torch.ones(N, N, dtype=torch.bool).tril()
    q, out = y_dir, []
    for _ in range(steps):
        logw = -2 * kappa[:, None] * (1 - torch.einsum("bid,bjd->bij", q, y_dir)).clamp_min(0) / d
        pi = torch.softmax(logw.masked_fill(~mask, -torch.inf), dim=-1)
        est = (torch.einsum("bij,bjd->bid", pi, y) if values == "magnitude"
               else torch.einsum("bij,bjd->bid", pi * kappa[:, None], y_dir))
        out.append(est)
        q = unit(est)
    return out


def oracle_layer(omega, eta, rho, weight="exponential", nu_t=None):
    """MultiheadPolarAttention (float64) with identity projections, the true frequencies and noise, and a full step
    (c_r = c_t = 1e-12): x + layer(x) = v_bar, one IRLS step from each token's own reading."""
    d = 2 * omega.numel()
    layer = MultiheadPolarAttention(PolarConfig(d_model=d, n_heads=1, head_dim=d, weight=weight, init_c_r=1e-12,
                                                init_c_t=1e-12, epsilon=0.0)).double()
    with torch.no_grad():
        for lin in (layer.W_q, layer.W_k, layer.W_v, layer.W_o):
            lin.weight.copy_(torch.eye(d, dtype=F64))
            lin.bias.zero_()
        layer.omega.copy_(omega[None])
        layer.log_rho_sq.fill_(math.log(rho**2))
        layer.log_eta_sq.fill_(math.log(eta**2))
        if nu_t is not None:
            layer.log_nu_t.fill_(math.log(nu_t))
    return layer


def to_common_frame(x, omega):
    """Phi-_i x_i for x [B, N, d] at times 0..N-1."""
    t = torch.arange(x.shape[1], dtype=F64)
    return realify(complexify(x.to(F64)) * torch.exp(-1j * omega * t[:, None]))


def reference_estimates(data, omega, eta, rho, p, table, irls_steps=30):
    """Every reference's direction estimate in the common frame, [B, N, d] each."""
    y, kappa = data["y"], data["kappa"]
    y_dir = unit(y)
    est = dict(consensus=prefix_consensus(kappa[..., None] * y_dir), sum=prefix_consensus(y),
               mean=prefix_consensus(y_dir), last=y_dir)
    with torch.no_grad():
        layer = oracle_layer(omega, eta, rho)
        _, info = layer(data["x"], return_metadata=True)
    est["layer"] = unit(to_common_frame(info["V_bar"][:, :, 0].flatten(-2), omega))
    mag, wk = welsch_irls(y, kappa, irls_steps), welsch_irls(y, kappa, irls_steps, values="kappa")
    est["layer.irls"], est["layer.wk"], est["layer.wk.irls"] = unit(mag[-1]), unit(wk[0]), unit(wk[-1])
    starts = [est["consensus"], est["layer.wk.irls"], est["layer.irls"]]
    est["ml"], _ = mixture_ml(y_dir, kappa, p, table, starts)
    return est


def angle_deg(est, target):
    """Angle between unit vectors, degrees: [B, N]."""
    return torch.rad2deg(torch.acos((est * target).sum(-1).clamp(-1, 1)))


# ---------------------------------------------------------------------------------------------------
# Trained models
# ---------------------------------------------------------------------------------------------------

class SoftmaxRoPE(nn.Module):
    """One head of standard RoPE dot-product attention (logits <Phi-_i q_i, Phi-_j k_j> / sqrt(d)), causal; the
    values averaged as they are (rotate_values=False, the standard Transformer) or transported to the query's time."""

    def __init__(self, d, omega, rotate_values=False):
        super().__init__()
        self.W_q, self.W_k, self.W_v, self.W_o = (nn.Linear(d, d) for _ in range(4))
        self.register_buffer("omega", omega.float()[None])
        self.rotate_values = rotate_values

    def forward(self, x):
        B, N, d = x.shape
        split = lambda W: W(x).view(B, N, 1, d // 2, 2)
        cos, sin = rotation_angles(self.omega, torch.arange(N, dtype=x.dtype, device=x.device)[None])
        Q, K, V = rotate(split(self.W_q), cos, -sin), rotate(split(self.W_k), cos, -sin), split(self.W_v)
        logits = torch.einsum("bihdc,bjhdc->bhij", Q, K) / math.sqrt(d)
        mask = torch.ones(N, N, dtype=torch.bool, device=x.device).tril()
        A = torch.softmax(logits.masked_fill(~mask, -torch.inf), dim=-1)
        if self.rotate_values:
            out = rotate(torch.einsum("bhij,bjhdc->bihdc", A, rotate(V, cos, -sin)), cos, sin)
        else:
            out = torch.einsum("bhij,bjhdc->bihdc", A, V)
        return self.W_o(out.reshape(B, N, d)), {}


class Residual(nn.Module):
    def __init__(self, attn):
        super().__init__()
        self.attn = attn

    def forward(self, z):
        return z + self.attn(z)[0]


def make_model(name, omega):
    base, _, reps = name.rpartition(".x")
    if reps.isdigit():
        return nn.Sequential(*(make_model(base, omega) for _ in range(int(reps))))
    d = 2 * omega.numel()
    if name.startswith("softmax"):
        return Residual(SoftmaxRoPE(d, omega, rotate_values=name == "softmax.rot"))
    attn = MultiheadPolarAttention(PolarConfig(d_model=d, n_heads=1, head_dim=d, **VARIANTS[name]))
    with torch.no_grad():
        attn.omega.copy_(omega[None])
    return Residual(attn)


def cos_loss(out, target):
    return (1 - (unit(out) * target).sum(-1)).mean()


def train_model(name, omega, C, cfg, seed, log=print):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(10_000 + seed)
    model = make_model(name, omega)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.steps, pct_start=0.05)
    Cf = C.float()
    losses = []
    for step in range(cfg.steps):
        data = simulate(cfg.batch, cfg.N, omega, cfg.eta, cfg.rho, cfg.m_range, cfg.outlier_p, gen)
        z, target = data["x"].float() @ Cf.T, data["u"].float() @ Cf.T
        loss = cos_loss(model(z), target)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
        if (step + 1) % max(1, cfg.steps // 5) == 0:
            log(f"    {name} seed {seed} step {step + 1}: loss {sum(losses[-50:]) / len(losses[-50:]):.4f}")
    return model, losses


@torch.no_grad()
def evaluate(model, data, C):
    """Angles [B, N] (degrees) of the model's output, mapped back by C^T, against the true direction."""
    out = model(data["x"].float() @ C.float().T).double() @ C
    return angle_deg(unit(out), data["u"])


@torch.no_grad()
def learned_precision(model, data, C, m_edges):
    """For a Polar layer with key magnitudes: the learned kappa by bins of the reading magnitude (mean per bin), and
    the learned scalars, with eta in reading units (eta / s, s the RMS singular value of W_k C). The first layer of
    a stack."""
    attn = (model[0] if isinstance(model, nn.Sequential) else model).attn    # the first layer of a stack
    if not isinstance(attn, MultiheadPolarAttention):
        return None
    _, info = attn(data["x"].float() @ C.float().T, return_metadata=True)
    kappa, m = info["kappa"][..., 0].double(), data["m"]
    idx = torch.bucketize(m, m_edges[1:-1])
    by_bin = [kappa[idx == b].mean().item() for b in range(len(m_edges) - 1)]
    s = torch.linalg.svdvals(attn.W_k.weight.double() @ C).pow(2).mean().sqrt().item()
    p = attn.head_params()
    scal = {k: v.item() for k, v in p.items() if k != "omega" and v is not None}
    scal["eta_reading"] = math.sqrt(scal["eta_sq"]) / s
    scal["rho"] = math.sqrt(scal["rho_sq"])
    return dict(kappa_by_m=by_bin, scalars=scal)


# ---------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------

def summarize(angles, bins):
    """Mean angle overall and per position bin (lists of floats) from [B, N] angles."""
    return dict(overall=angles.mean().item(), bins=[angles[:, a:b].mean().item() for a, b in bins])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--d", type=int, default=16, help="real channels of the direction (head width)")
    p.add_argument("--N", type=int, default=64, help="readings per trajectory")
    p.add_argument("--eta", type=float, default=1.0)
    p.add_argument("--rho", type=float, default=0.1)
    p.add_argument("--m-range", type=float, nargs=2, default=[0.3, 30.0], help="log-uniform magnitude range")
    p.add_argument("--outlier-p", type=float, default=0.2)
    p.add_argument("--omega-range", type=float, nargs=2, default=[0.02, 0.6])
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    p.add_argument("--test-size", type=int, default=512)
    p.add_argument("--threads", type=int, default=4, help="CPU threads")
    p.add_argument("--check", action="store_true", help="references only (no training)")
    p.add_argument("--out-dir", default=None)
    cfg = p.parse_args()
    torch.set_num_threads(cfg.threads)

    out_dir = cfg.out_dir or os.path.join(_ROOT, "runs", "polar_estimator", datetime.date.today().isoformat())
    os.makedirs(out_dir, exist_ok=True)
    lines = []

    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    gen = torch.Generator().manual_seed(0)
    n = cfg.d // 2
    omega = random_frequencies(n, *cfg.omega_range, gen)
    C = torch.linalg.qr(torch.randn(cfg.d, cfg.d, generator=gen, dtype=F64))[0]
    test = simulate(cfg.test_size, cfg.N, omega, cfg.eta, cfg.rho, cfg.m_range, cfg.outlier_p,
                    torch.Generator().manual_seed(1234))
    table = VMFTable(cfg.d, precision(torch.tensor(1e9), cfg.eta, cfg.rho).item() * 1.01)
    bins = position_bins(cfg.N)
    log(f"Polar estimator check: d = {cfg.d}, N = {cfg.N}, eta = {cfg.eta}, rho = {cfg.rho}, m in {cfg.m_range} "
        f"(log-uniform), outliers {cfg.outlier_p:.0%}, kappa in [{test['kappa'].min():.2f}, "
        f"{test['kappa'].max():.1f}], {cfg.test_size} test trajectories")

    t0 = time.time()
    est = reference_estimates(test, omega, cfg.eta, cfg.rho, cfg.outlier_p, table)
    results = {"references": {k: summarize(angle_deg(est[k], test["u0"][:, None]), bins) for k in REFERENCES}}
    log(f"references in {time.time() - t0:.1f}s")

    if not cfg.check:
        m_edges = torch.logspace(math.log10(cfg.m_range[0]), math.log10(cfg.m_range[1]), 7, dtype=F64)
        results["models"], results["precision"] = {}, {}
        for name in cfg.models:
            runs, precs = [], []
            for seed in cfg.seeds:
                t0 = time.time()
                model, losses = train_model(name, omega, C, cfg, seed, log)
                model.eval()
                runs.append(summarize(evaluate(model, test, C), bins))
                precs.append(learned_precision(model, test, C, m_edges))
                log(f"  {name} seed {seed}: {runs[-1]['overall']:.2f} deg ({time.time() - t0:.0f}s)")
            mean = lambda xs: sum(xs) / len(xs)
            results["models"][name] = dict(
                overall=mean([r["overall"] for r in runs]), overall_seeds=[r["overall"] for r in runs],
                bins=[mean([r["bins"][b] for r in runs]) for b in range(len(bins))])
            if precs[0] is not None:
                results["precision"][name] = dict(
                    kappa_by_m=[mean([q["kappa_by_m"][b] for q in precs]) for b in range(len(m_edges) - 1)],
                    scalars={k: mean([q["scalars"][k] for q in precs]) for k in precs[0]["scalars"]})
        mids = (m_edges[:-1] * m_edges[1:]).sqrt()
        results["precision_true"] = dict(m_bin_mid=mids.tolist(),
                                         kappa_by_m=[test["kappa"][torch.bucketize(test["m"], m_edges[1:-1]) == b]
                                                     .mean().item() for b in range(len(mids))])

    # Report
    log()
    head = f"{'':16s}{'all':>7s}" + "".join(f"{f'{a}-{b - 1}' if b - a > 1 else str(a):>8s}" for a, b in bins)
    log("Mean angle to the true direction (degrees), by position")
    log(head)
    rows = [(k, results["references"][k]) for k in REFERENCES]
    rows += [(k, v) for k, v in results.get("models", {}).items()]
    for i, (k, r) in enumerate(rows):
        if i == len(REFERENCES):
            log("trained:")
        log(f"{k:16s}{r['overall']:7.2f}" + "".join(f"{x:8.2f}" for x in r["bins"]))
    if results.get("precision"):
        log()
        log("kappa by reading magnitude (bin centres), learned against true")
        log(f"{'m':16s}" + "".join(f"{x:8.2f}" for x in results["precision_true"]["m_bin_mid"]))
        log(f"{'true':16s}" + "".join(f"{x:8.2f}" for x in results["precision_true"]["kappa_by_m"]))
        for k, v in results["precision"].items():
            log(f"{k:16s}" + "".join(f"{x:8.2f}" for x in v["kappa_by_m"]))
        log()
        log(f"learned scalars (mean over seeds); true eta = {cfg.eta}, rho = {cfg.rho}")
        for k, v in results["precision"].items():
            log(f"  {k:14s}" + "  ".join(f"{s} {x:.4g}" for s, x in v["scalars"].items()))

    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(dict(config=vars(cfg), omega=omega.tolist(), bins=bins, **results), f, indent=1)
    with open(os.path.join(out_dir, "report.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")

    fig, axes = plt.subplots(1, 2 if results.get("precision") else 1, figsize=(13, 4.5), squeeze=False)
    ax = axes[0, 0]
    x = [0.5 * (a + b - 1) for a, b in bins]
    for k in ("ml", "consensus", "mean", "layer", "layer.irls", "layer.wk"):
        ax.plot(x, results["references"][k]["bins"], "--", marker=".", label=k)
    for k, v in results.get("models", {}).items():
        ax.plot(x, v["bins"], marker="o", label=f"{k} (trained)")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlabel("position (readings - 1)")
    ax.set_ylabel("mean angle to the true direction (deg)")
    ax.legend(fontsize=7, ncol=2)
    if results.get("precision"):
        ax = axes[0, 1]
        mids = results["precision_true"]["m_bin_mid"]
        ax.plot(mids, results["precision_true"]["kappa_by_m"], "k--", marker=".", label="true")
        for k, v in results["precision"].items():
            ax.plot(mids, v["kappa_by_m"], marker="o", label=k)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("reading magnitude m")
        ax.set_ylabel("kappa")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "polar_estimator.png"), dpi=120)
    log(f"\nwritten to {out_dir}")


if __name__ == "__main__":
    main()
