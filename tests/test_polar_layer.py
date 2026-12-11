"""
Checks of the Polar Transformer attention layer (polar_transformer/polar_attention.py): against the literal reference
(polar_transformer/polar_reference.py), against the baseline attention in its exact limits (QK-norm RoPE attention with the three
changes off; the learned null slot at c_r = c_t, eta = 0), the XSA limit, invariances, causality, gradients and
numerics.

    python tests/test_polar_layer.py
"""

import math
import os
import sys

import torch
from torch.func import functional_call

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from polar_transformer import PolarConfig, MultiheadPolarAttention
from polar_transformer import polar_reference as ref
from polar_transformer.model.config import AttentionConfig
from polar_transformer.model.baselines import MultiHeadAttentionLayer

F64 = torch.float64
D_MODEL, H, HD = 12, 3, 4            # width H * HD = D_MODEL, so W_o can be the identity


def close(a, b, tol):
    a, b = (x if torch.is_tensor(x) else torch.tensor(x, dtype=F64) for x in (a, b))
    err = (a - b).abs().max().item()
    assert err <= tol, f"max abs error {err:.3e} > {tol:.1e}"


def cplx(x):
    """[..., 2] real/imaginary pairs -> complex."""
    return torch.complex(x[..., 0], x[..., 1])


def make_layer(seed=0, identity_out=False, **kw):
    """A float64 layer with randomized per-head scalars and frequencies (so that no default value hides a mistake)."""
    torch.manual_seed(seed)
    kw.setdefault("epsilon", 0.0)
    layer = MultiheadPolarAttention(PolarConfig(d_model=D_MODEL, n_heads=H, head_dim=HD, **kw)).double()
    g = torch.Generator().manual_seed(seed + 100)
    rnd = lambda lo, hi: lo + (hi - lo) * torch.rand(H, generator=g, dtype=F64)
    with torch.no_grad():
        layer.omega.copy_(torch.rand(H, HD // 2, generator=g, dtype=F64) * 1.5)
        layer.log_rho_sq.copy_(rnd(-3.0, 0.0))
        for name, lo, hi in (("log_eta_sq", -2.0, 0.5), ("log_nu_t", -0.5, 3.0), ("log_c_r", -2.0, 2.0),
                             ("log_c_t", -2.0, 2.0), ("share_r_raw", -2.0, 2.0), ("share_t_raw", -2.0, 2.0)):
            if getattr(layer, name) is not None:
                getattr(layer, name).copy_(rnd(lo, hi))
        if identity_out:
            layer.W_o.weight.copy_(torch.eye(D_MODEL, dtype=F64))
            layer.W_o.bias.zero_()
    return layer


def inputs(B=2, N=6, seed=1, irregular=True):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, N, D_MODEL, generator=g, dtype=F64)
    t = (torch.cumsum(0.4 + torch.rand(B, N, generator=g, dtype=F64), 1) if irregular
         else torch.arange(N, dtype=F64).expand(B, N))
    return x, t


def reference_out(layer, x, t):
    """The layer's output computed by the literal reference per sequence and head from the layer's projections."""
    c, p = layer.config, layer.head_params()
    B, N, _ = x.shape
    proj = lambda W: cplx(W(x).view(B, N, H, HD // 2, 2))
    q, k, v = proj(layer.W_q), proj(layer.W_k), proj(layer.W_v)
    dV = torch.zeros_like(v)
    for b in range(B):
        for h in range(H):
            sc = lambda key: None if p[key] is None else p[key][h].item()
            if c.step == "proximal" and c.shares == "fixed":           # alpha = W / (c + W) with W = 1
                c_r, c_t = (1 - sc("share_r")) / sc("share_r"), (1 - sc("share_t")) / sc("share_t")
            else:
                c_r, c_t = (sc("c_r"), sc("c_t")) if c.step == "proximal" else (1.0, 1.0)
            r = ref.polar_head(q[b, :, h], k[b, :, h], v[b, :, h], t[b], p["omega"][h], p["eta_sq"][h].item(),
                               p["rho_sq"][h].item(), c_r, c_t, sc("nu_t"), c.rotate_values)
            if c.step == "add":
                dV[b, :, h] = r["v_bar"]
            elif c.shares == "fixed":
                dV[b, :, h] = torch.stack([ref.proximal_step(v[b, i, h], r["v_bar"][i], 1.0, c_r, c_t)
                                           for i in range(N)])
            else:
                dV[b, :, h] = r["dV"]
    return layer.W_o(torch.view_as_real(dV).reshape(B, N, H * HD))


# ---------------------------------------------------------------------------------------------------
# Against the reference
# ---------------------------------------------------------------------------------------------------

def test_layer_matches_reference():
    """The layer equals the literal reference per sequence and head: irregular times differing across the batch,
    randomized per-head scalars, both weights, value transport on and off, evidence and fixed shares, and the
    standard step; and at regular positions with t_measure=None."""
    x, t = inputs()
    for weight in ("exponential", "student_t"):
        for rotate_values in (True, False):
            for step, shares in (("proximal", "evidence"), ("proximal", "fixed"), ("add", "evidence")):
                layer = make_layer(weight=weight, rotate_values=rotate_values, step=step, shares=shares)
                out, _ = layer(x, t_measure=t)
                close(out, reference_out(layer, x, t), 1e-11)
    layer = make_layer(weight="student_t")
    reg = torch.arange(x.shape[1], dtype=F64).expand(x.shape[0], -1)
    close(layer(x)[0], reference_out(layer, x, reg), 1e-11)


# ---------------------------------------------------------------------------------------------------
# Exact limits against the baseline attention
# ---------------------------------------------------------------------------------------------------

def baseline_twin(layer, **kw):
    """The baseline RoPE attention with the layer's projections. The baseline rotates by +theta t, the layer by
    -omega t, so the layer's frequencies are set to -theta (the agreements c_ij are then identical)."""
    base = MultiHeadAttentionLayer(AttentionConfig(d_model=D_MODEL, n_heads=H, width=H * HD, rope="rope",
                                                   qk_norm=True, **kw)).double()
    with torch.no_grad():
        for mine, theirs in ((layer.W_q, base.query_projection), (layer.W_k, base.key_projection),
                             (layer.W_v, base.value_projection), (layer.W_o, base.output_projection)):
            theirs.weight.copy_(mine.weight)
            theirs.bias.copy_(mine.bias)
        layer.omega.copy_(-base.rope.theta.to(F64).expand(H, -1))
        gain = 2 / (HD * torch.exp(layer.log_rho_sq))
        base.log_qk_gain.copy_(torch.log(gain).view(1, H, 1, 1))
    return base, gain


def test_three_changes_off_is_qk_norm_attention():
    """With the paper's three changes off (no value transport, eta = 0, the standard step W_o v_bar) the layer is the
    QK-norm RoPE baseline at gain g = 2 / (d rho^2), exactly. The inputs are scaled by 100 so that the baseline's 1e-6
    under its norms (an error of order 1e-6 / |Q|^2) is negligible."""
    x = 100 * inputs(N=7)[0]
    layer = make_layer(rotate_values=False, key_magnitude=False, step="add")
    base, _ = baseline_twin(layer)
    close(layer(x)[0], base(x)[0], 1e-7)
    assert (make_layer(rotate_values=True, key_magnitude=False, step="add")(x)[0] - base(x)[0]).abs().max() > 1e-3


def test_tied_priors_are_the_null_slot_baseline():
    """Identity 2 in the layer: c_r = c_t = c, eta = 0, no value transport is the baseline's innovation output with a
    learned null slot holding V_i, with null logit log c + g (the layer's log-weights are g (c_ij - 1)). Inputs
    scaled as in the previous test."""
    x = 100 * inputs(N=7)[0]
    layer = make_layer(rotate_values=False, key_magnitude=False)
    with torch.no_grad():
        layer.log_c_t.copy_(layer.log_c_r)
    base, gain = baseline_twin(layer, output="innovation", learned_null=True)
    with torch.no_grad():
        base.null_logit.copy_((layer.log_c_r + gain).view(1, H, 1, 1))
    close(layer(x)[0], base(x)[0], 1e-7)


# ---------------------------------------------------------------------------------------------------
# Limits and properties
# ---------------------------------------------------------------------------------------------------

def test_xsa_and_estimate_limits():
    """c_r -> inf, c_t -> 0: dV = P_T(u_v) v_bar (XSA with value transport); c_r, c_t -> 0: dV = v_bar - v (the
    step lands on the estimate); fixed shares at 1: also v_bar - v."""
    x, t = inputs()
    layer = make_layer(identity_out=True)
    with torch.no_grad():
        layer.log_c_r.fill_(30.0)
        layer.log_c_t.fill_(-30.0)
    _, info = layer(x, t_measure=t, return_metadata=True)
    V, V_bar = info["V"], info["V_bar"]
    u = V / V.pow(2).sum((-1, -2), keepdim=True).sqrt()
    close(info["dV"], V_bar - u * (u * V_bar).sum((-1, -2), keepdim=True), 1e-9)
    with torch.no_grad():
        layer.log_c_r.fill_(-30.0)
    close(layer(x, t_measure=t, return_metadata=True)[1]["dV"], V_bar - V, 1e-9)
    fixed = make_layer(identity_out=True, shares="fixed")
    with torch.no_grad():
        fixed.share_r_raw.fill_(40.0)
        fixed.share_t_raw.fill_(40.0)
    _, info = fixed(x, t_measure=t, return_metadata=True)
    close(info["dV"], info["V_bar"] - info["V"], 1e-12)


def test_translation_invariance_and_causality():
    """Shifting all times leaves the output unchanged; changing later tokens leaves earlier outputs unchanged under
    causal attention and changes them without it."""
    x, t = inputs(N=8)
    for kw in (dict(), dict(weight="student_t", shares="fixed")):
        layer = make_layer(**kw)
        out = layer(x, t_measure=t)[0]
        close(layer(x, t_measure=t + 11.7)[0], out, 1e-11)
        y = x.clone()
        y[:, 5:] = torch.randn_like(y[:, 5:])
        close(layer(y, t_measure=t)[0][:, :5], out[:, :5], 1e-13)
        full = layer(x, t_measure=t, causal=False)[0]
        assert (layer(y, t_measure=t, causal=False)[0][:, :5] - full[:, :5]).abs().max() > 1e-3


def test_query_chunks():
    """Processing the queries in blocks (query_chunk, for long evaluations) gives the same output and diagnostics, with
    and without causality, for chunk sizes that do and do not divide the length."""
    x, t = inputs(N=7)
    for kw in (dict(), dict(weight="student_t", shares="fixed"), dict(step="add")):
        layer = make_layer(**kw)
        for causal in (True, False):
            out, info = layer(x, t_measure=t, causal=causal, return_metadata=True)
            for chunk in (1, 3):
                layer.query_chunk = chunk
                out_c, info_c = layer(x, t_measure=t, causal=causal, return_metadata=True)
                layer.query_chunk = None
                close(out_c, out, 1e-13)
                for key in ("log_W", "V_bar", "dV") + (("alpha_r",) if info["alpha_r"] is not None else ()):
                    close(info_c[key], info[key], 1e-13)


def test_gradcheck():
    """Analytic gradients against finite differences, for the inputs and every per-head scalar, both weights and
    both kinds of share (float64, epsilon > 0)."""
    x, t = inputs(B=1, N=4)
    for kw in (dict(weight="student_t"), dict(shares="fixed")):
        layer = make_layer(epsilon=1e-6, **kw)
        names = [n for n, _ in layer.named_parameters() if not n.startswith("W_")]
        params = tuple(getattr(layer, n).detach().clone().requires_grad_() for n in names)

        def f(x, *ps):
            return functional_call(layer, dict(zip(names, ps)), (x,), dict(t_measure=t))[0]

        assert torch.autograd.gradcheck(f, (x.clone().requires_grad_(),) + params, eps=1e-6, atol=1e-6)


def test_initialization():
    """At initialization: eta^2 = rho^2 m_0^2 with m_0 = sqrt(head_dim / 3), the typical key norm for inputs of RMS 1
    under nn.Linear's default init, so typical keys sit at half the maximum precision, where kappa responds to eta
    (eta's gradient is comparable to rho's; at m_0 = 0.1 it vanishes, the Stage 5 dead zone); the logit gain 2 kappa / d
    is sqrt(head_dim) (the QK-norm baseline's) at |K| = m_0 and for typical keys, twice that at most, and exactly that
    with eta = 0; c_r = c_t = e^{-g} (the baseline's null slot: log c + g = 0, cf.
    test_tied_priors_are_the_null_slot_baseline), or 1 when given."""
    torch.manual_seed(0)
    cfg = dict(d_model=64, n_heads=4, head_dim=16)
    layer = MultiheadPolarAttention(PolarConfig(**cfg))
    p = layer.head_params()
    close(2 / (16 * p["rho_sq"]), 8.0, 1e-5)
    close(p["eta_sq"] / p["rho_sq"], 16 / 3, 1e-5)
    close(p["c_r"], math.exp(-4.0), 1e-7)
    close(p["c_t"], math.exp(-4.0), 1e-7)
    p1 = MultiheadPolarAttention(PolarConfig(init_c_r=1.0, init_c_t=1.0, **cfg)).head_params()
    close(p1["c_r"], 1.0, 0)
    close(p1["c_t"], 1.0, 0)
    plain = MultiheadPolarAttention(PolarConfig(key_magnitude=False, **cfg)).head_params()
    close(2 / (16 * plain["rho_sq"]), 4.0, 1e-5)

    x = torch.randn(2, 32, 64)
    _, info = layer(x, return_metadata=True)
    gain = 2 * info["kappa"] / 16
    assert 0.8 * 4 < gain.median() < 1.2 * 4 and (gain < 8).all(), gain.median()
    grads = {}
    for m_0 in (None, 0.1):
        torch.manual_seed(0)
        l = MultiheadPolarAttention(PolarConfig(init_half_magnitude=m_0, **cfg))
        l(x)[0].pow(2).sum().backward()
        grads[m_0] = (l.log_eta_sq.grad.abs().mean() / l.log_rho_sq.grad.abs().mean()).item()
    assert grads[None] > 0.3 and grads[0.1] < 1e-2, grads


def test_numerics_float32_and_bfloat16():
    """Finite outputs and gradients in float32 and under bfloat16 autocast, with a head whose keys are all zero, a head
    whose values are all zero, both weights and shares at extremes, and lags up to 1e5."""
    for kw in (dict(), dict(weight="student_t", shares="fixed")):
        torch.manual_seed(0)
        layer = MultiheadPolarAttention(PolarConfig(d_model=D_MODEL, n_heads=H, head_dim=HD, **kw))
        with torch.no_grad():
            layer.W_k.weight[:HD].zero_()
            layer.W_k.bias[:HD].zero_()                      # head 0: zero keys
            layer.W_v.weight[HD:2 * HD].zero_()
            layer.W_v.bias[HD:2 * HD].zero_()                # head 1: zero values
            if layer.log_c_r is not None:
                layer.log_c_r.copy_(torch.tensor([-20.0, 0.0, 20.0]))
                layer.log_c_t.copy_(torch.tensor([20.0, 0.0, -20.0]))
            if layer.log_nu_t is not None:
                layer.log_nu_t.copy_(torch.tensor([-3.0, 0.0, 12.0]))
        x = torch.randn(2, 16, D_MODEL)
        t = torch.cumsum(torch.rand(2, 16), 1) * torch.tensor([[1.0], [1e4]])
        for autocast in (False, True):
            layer.zero_grad()
            xi = x.clone().requires_grad_()
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
                out, info = layer(xi, t_measure=t, return_metadata=True)
            assert torch.isfinite(out).all() and torch.isfinite(info["dV"]).all(), autocast
            out.float().pow(2).sum().backward()
            assert torch.isfinite(xi.grad).all()
            for n, prm in layer.named_parameters():
                assert prm.grad is None or torch.isfinite(prm.grad).all(), (autocast, n)


def sdpa_twin(layer):
    """The same layer (same weights) with kernel='sdpa'."""
    import dataclasses
    twin = MultiheadPolarAttention(dataclasses.replace(layer.config, kernel="sdpa")).to(layer.W_q.weight.dtype)
    twin.load_state_dict(layer.state_dict())
    return twin


def test_sdpa_kernel_matches_explicit():
    """kernel='sdpa' (augmented dot products, a null key for the shares) equals the explicit layer in float64,
    outputs and every gradient (inputs and parameters), causal and not, regular and irregular times, for every
    option of the exponential weight; with return_metadata it takes the explicit path; Student-t is refused."""
    configs = (dict(), dict(key_magnitude=False), dict(rotate_values=False), dict(step="add"), dict(shares="fixed"),
               dict(key_magnitude=False, rotate_values=False, step="add"), dict(epsilon=1e-6))
    for i, kw in enumerate(configs):
        layer = make_layer(seed=i, **kw)
        twin = sdpa_twin(layer)
        for causal in (True, False):
            for irregular in (True, False):
                x, t = inputs(B=2, N=9, seed=i + 10, irregular=irregular)
                outs, grads = [], []
                for m in (layer, twin):
                    m.zero_grad()
                    xi = x.clone().requires_grad_()
                    out = m(xi, t_measure=t, causal=causal)[0]
                    out.pow(2).sum().backward()
                    outs.append(out)
                    grads.append([xi.grad] + [p.grad for p in m.parameters()])
                close(outs[0], outs[1], 1e-12)
                for ga, gb in zip(*grads):
                    close(ga, gb, 1e-10 * (1 + ga.abs().max().item()))
    _, info = twin(x, t_measure=t, return_metadata=True)
    assert info["attn_mat"] is not None
    try:
        PolarConfig(d_model=D_MODEL, n_heads=H, head_dim=HD, weight="student_t", kernel="sdpa")
        raise AssertionError("Student-t accepted with kernel='sdpa'")
    except ValueError:
        pass


def test_sdpa_kernel_numerics():
    """kernel='sdpa' in float32 and under bfloat16 autocast with zero keys, zero values, shares at extremes
    (log c = +-20, so alpha_t and 1 - alpha_t reach e^-20) and lags up to 1e5: finite outputs and gradients, float32
    within 1e-5 of the explicit layer, bf16 within its rounding of float32."""
    torch.manual_seed(0)
    layer = MultiheadPolarAttention(PolarConfig(d_model=D_MODEL, n_heads=H, head_dim=HD))
    with torch.no_grad():
        layer.W_k.weight[:HD].zero_()
        layer.W_k.bias[:HD].zero_()
        layer.W_v.weight[HD:2 * HD].zero_()
        layer.W_v.bias[HD:2 * HD].zero_()
        layer.log_c_r.copy_(torch.tensor([-20.0, 0.0, 20.0]))
        layer.log_c_t.copy_(torch.tensor([20.0, 0.0, -20.0]))
    twin = sdpa_twin(layer)
    x = torch.randn(2, 16, D_MODEL)
    t = torch.cumsum(torch.rand(2, 16), 1) * torch.tensor([[1.0], [1e4]])
    ref_out = layer(x, t_measure=t)[0]
    for autocast in (False, True):
        twin.zero_grad()
        xi = x.clone().requires_grad_()
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
            out = twin(xi, t_measure=t)[0]
        assert torch.isfinite(out).all(), autocast
        err = (out.float() - ref_out).abs().max().item() / ref_out.abs().max().item()
        assert err < (3e-2 if autocast else 1e-5), (autocast, err)
        out.float().pow(2).sum().backward()
        assert torch.isfinite(xi.grad).all()
        for n, prm in twin.named_parameters():
            assert prm.grad is None or torch.isfinite(prm.grad).all(), (autocast, n)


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
