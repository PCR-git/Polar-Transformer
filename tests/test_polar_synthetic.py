"""
Checks of the Stage 5 synthetic experiment (dynamics/polar_estimator.py) before its numbers are trusted: the vMF
normalizer against its closed form and the sampler against the mean cosine, the simulated readings against the
model (every inlier reads u0 in the common frame at its kappa), the EM maximum likelihood (the consensus without
outliers, a likelihood no start or perturbation beats with them), the oracle layer as one IRLS step of the script's
estimator, and a short training run.

    python tests/test_polar_synthetic.py
"""

import math
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "dynamics")]

from polar_estimator import (VMFTable, sample_vmf, simulate, unit, uniform_sphere, prefix_consensus, mixture_ml,
                             mixture_log_lik, welsch_irls, oracle_layer, to_common_frame, random_frequencies,
                             train_model, evaluate, MODELS, make_model)

F64 = torch.float64


def setup(B=64, N=24, n=4, p=0.2, seed=0):
    gen = torch.Generator().manual_seed(seed)
    omega = random_frequencies(n, 0.02, 0.6, gen)
    data = simulate(B, N, omega, 1.0, 0.1, (0.3, 30.0), p, gen)
    return omega, data, VMFTable(2 * n, 101.0)


def test_vmf_normalizer_and_sampler():
    """log M(kappa) = log(sinh(kappa) / kappa) on S^2; the sampled mean cosine matches A(kappa) = (log M)' within 4
    standard errors on S^15, and the samples are unit vectors."""
    t3 = VMFTable(3, 60.0)
    k = torch.tensor([0.0, 0.5, 3.0, 17.3, 55.0], dtype=F64)
    exact = torch.where(k > 0, torch.log(torch.sinh(k) / k.clamp_min(1e-12)), torch.zeros_like(k))
    assert (t3.log_M(k) - exact).abs().max() < 1e-4, (t3.log_M(k), exact)
    d, n = 16, 20000
    table = VMFTable(d, 101.0)
    gen = torch.Generator().manual_seed(1)
    for kappa in (0.0, 2.0, 20.0, 90.0):
        mu = uniform_sphere((n,), d, gen)
        x = sample_vmf(mu, torch.full((n,), kappa, dtype=F64), gen)
        c = (x * mu).sum(-1)
        assert (x.norm(dim=-1) - 1).abs().max() < 1e-12
        se = c.std() / math.sqrt(n)
        assert abs(c.mean() - table.mean_cos(torch.tensor(kappa, dtype=F64))) < 4 * se, (kappa, c.mean())
    # the derivative of log M is the mean cosine
    kk = torch.tensor([1.0, 10.0, 50.0], dtype=F64)
    h = 0.05
    assert ((table.log_M(kk + h) - table.log_M(kk - h)) / (2 * h) - table.mean_cos(kk)).abs().max() < 1e-3


def test_simulated_readings_follow_the_model():
    """In the common frame every inlier reads u0 with mean cosine A(kappa_j); outliers have mean cosine ~ 0;
    readings in the original frame reach the common frame by Phi-_j (to_common_frame); the outlier rate is p."""
    omega, data, table = setup(B=400, N=32)
    y_dir, u0 = unit(data["y"]), data["u0"][:, None]
    c = (y_dir * u0).sum(-1)
    inl = ~data["outlier"]
    resid = c[inl] - table.mean_cos(data["kappa"][inl])
    assert abs(resid.mean()) < 4 * resid.std() / math.sqrt(resid.numel()), resid.mean()
    assert abs(c[data["outlier"]].mean()) < 0.02
    assert abs(data["outlier"].double().mean() - 0.2) < 0.01
    assert (to_common_frame(data["x"], omega) - data["y"]).abs().max() < 1e-12
    assert (to_common_frame(data["u"], omega) - u0).abs().max() < 1e-12


def test_ml_is_the_consensus_without_outliers():
    """With p = 0 the EM estimate is the precision-weighted consensus (Eq. consensus) from any start, and random
    perturbations of it lower the vMF log-likelihood."""
    omega, data, table = setup(p=0.0)
    y_dir, kappa = unit(data["y"]), data["kappa"]
    cons = prefix_consensus(kappa[..., None] * y_dir)
    ml, ll = mixture_ml(y_dir, kappa, 0.0, table, [prefix_consensus(y_dir)], iters=3)
    assert (ml - cons).abs().max() < 1e-12
    mask = torch.ones(y_dir.shape[1], y_dir.shape[1], dtype=F64).tril()
    gen = torch.Generator().manual_seed(2)
    for scale in (1e-3, 1e-1):
        e = unit(ml + scale * torch.randn(ml.shape, generator=gen, dtype=F64))
        assert (mixture_log_lik(e, y_dir, kappa, table.log_M(kappa), 0.0, mask) < ll + 1e-12).all()


def test_ml_with_outliers():
    """With outliers: EM never lowers the likelihood from its start, the kept estimate is at least as likely as
    every start and every other reference, and small perturbations do not raise it (a local maximum)."""
    omega, data, table = setup(p=0.2)
    y_dir, kappa = unit(data["y"]), data["kappa"]
    mask = torch.ones(y_dir.shape[1], y_dir.shape[1], dtype=F64).tril()
    lm = table.log_M(kappa)
    ll_of = lambda e: mixture_log_lik(e, y_dir, kappa, lm, 0.2, mask)
    starts = [prefix_consensus(kappa[..., None] * y_dir), unit(welsch_irls(data["y"], kappa, 30)[-1])]
    ml, ll = mixture_ml(y_dir, kappa, 0.2, table, starts)
    assert (ll - ll_of(ml)).abs().max() < 1e-9
    for e in starts + [prefix_consensus(y_dir), prefix_consensus(data["y"])]:
        assert (ll >= ll_of(e) - 1e-9).all()
    gen = torch.Generator().manual_seed(3)
    for _ in range(5):
        e = unit(ml + 1e-3 * torch.randn(ml.shape, generator=gen, dtype=F64))
        assert (ll_of(e) <= ll + 1e-9).all()


def test_oracle_layer_is_one_irls_step():
    """MultiheadPolarAttention with identity projections, the true omega, eta, rho and c -> 0 gives
    x + layer(x) = v_bar, whose common-frame value is the first step of welsch_irls (pi-averaged readings, weights at
    the token's own reading); and the w kappa variant differs from it unless kappa is flat."""
    omega, data, table = setup()
    layer = oracle_layer(omega, 1.0, 0.1)
    out, info = layer(data["x"], return_metadata=True)
    V_bar = info["V_bar"][:, :, 0].flatten(-2)
    assert (data["x"] + out - V_bar).abs().max() < 1e-9          # a full step
    steps = welsch_irls(data["y"], data["kappa"], 2)
    assert (to_common_frame(V_bar, omega) - steps[0]).abs().max() < 1e-10
    assert (info["kappa"][..., 0] - data["kappa"]).abs().max() < 1e-10
    wk = welsch_irls(data["y"], data["kappa"], 1, values="kappa")[0]
    assert (unit(wk) - unit(steps[0])).abs().max() > 1e-3


def test_models_build_and_train():
    """Every model builds and maps [B, N, d] to [B, N, d]; 150 steps of polar lower the training loss and its test
    error is below the token's own reading's."""
    omega, data, _ = setup(B=32, N=16)
    d = 2 * omega.numel()
    for name in MODELS:
        assert make_model(name, omega)(torch.randn(2, 16, d)).shape == (2, 16, d), name

    class Cfg:
        steps, batch, N, eta, rho, m_range, outlier_p, lr = 150, 32, 16, 1.0, 0.1, (0.3, 30.0), 0.2, 3e-3
    C = torch.linalg.qr(torch.randn(d, d, generator=torch.Generator().manual_seed(4), dtype=F64))[0]
    model, losses = train_model("polar", omega, C, Cfg, seed=0, log=lambda s: None)
    assert sum(losses[-20:]) / 20 < 0.8 * sum(losses[:20]) / 20
    err = evaluate(model.eval(), data, C).mean()
    own = torch.rad2deg(torch.acos((unit(data["x"]) * data["u"]).sum(-1).clamp(-1, 1))).mean()
    assert err < own, (err, own)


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
