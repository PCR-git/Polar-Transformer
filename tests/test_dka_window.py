"""
Checks of the per-head windowed DKA kernel (polar_transformer/fused_window.py) and its reference and window policy
(polar_transformer/fused_window_reference.py). GPU tests are skipped without a GPU.

    python tests/test_dka_window.py
"""

import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "evals")]

from polar_transformer import DKAConfig, MultiheadIsotropicDKA
from polar_transformer.fused_reference import blocked_forward
from polar_transformer.fused_window_reference import horizon_windows, window_reference, window_sizes

F64 = torch.float64


def close(a, b, tol):
    a, b = (x if torch.is_tensor(x) else torch.tensor(x, dtype=F64) for x in (a, b))
    err = (a - b).abs().max().item()
    assert err <= tol, f"max abs error {err:.3e} > {tol:.1e}"


def gpu_available():
    try:
        import triton  # noqa: F401
        return torch.cuda.device_count() > 0
    except Exception:
        return False


def lean_inputs(B=2, H=3, N=150, D2=32, seed=0, irregular=False):
    g = torch.Generator().manual_seed(seed)
    q, k, v = (0.4 * torch.randn(B, H, N, D2, generator=g, dtype=F64) for _ in range(3))
    t = (torch.cumsum(0.4 + torch.rand(B, N, generator=g, dtype=F64), 1) if irregular
         else torch.arange(N, dtype=F64)[None])
    mu, kappa = torch.tensor([0.1, 0.4, 0.7], dtype=F64)[:H], torch.tensor([0.05, 0.2, 0.1], dtype=F64)[:H]
    return q, k, v, t, mu, kappa


def lean_consts(mu, kappa):
    """polar_transformer/fused_reference.py's constants for the lean update (Sigma_n = 1, exponential weight, coef = 1), shaped
    [1, H, 1, 1] as blocked_forward expects them."""
    H = mu.shape[0]
    consts = mu, torch.zeros(H, dtype=F64), torch.ones(H, dtype=F64), kappa, torch.ones(H, dtype=F64)
    return tuple(c.view(1, -1, 1, 1) for c in consts)


# ---------------------------------------------------------------------------------------------------------------------
# Stage 1: the reference and the window policy (CPU)
# ---------------------------------------------------------------------------------------------------------------------

def test_reference_full_window():
    """With every window at least the largest lag, the windowed reference equals the full lean update of
    polar_transformer/fused_reference.py (blocked_forward), causal and not, regular and irregular positions."""
    for irregular in (False, True):
        q, k, v, t, mu, kappa = lean_inputs(irregular=irregular)
        W = torch.full((3,), 10 ** 6, dtype=torch.long)
        for causal in (True, False):
            ref = blocked_forward(q, k, v, t, lean_consts(mu, kappa), False, causal, 32, 32)
            out = window_reference(q, k, v, t, mu, kappa, W, causal)
            for a, b in zip(out, ref):
                close(a, b, 1e-10)


def test_reference_window_is_truncation():
    """With regular positions, a query's windowed output equals the full update on the sequence cut to the last W_h
    tokens before it (keys at lag >= W_h removed), for every head and several windows, including W_h = 1 (only the
    token itself) and windows that do not divide the length."""
    q, k, v, t, mu, kappa = lean_inputs(N=97)
    for W in ([1, 7, 30], [64, 13, 97], [5, 5, 5]):
        Wt = torch.tensor(W)
        out = window_reference(q, k, v, t, mu, kappa, Wt, causal=True)
        for h, w in enumerate(W):
            for i in (0, w - 1, 50, 96):
                if i >= 97:
                    continue
                j0 = max(0, i - w + 1)
                sl = slice(j0, i + 1)
                full = window_reference(q[:, h:h + 1, sl], k[:, h:h + 1, sl], v[:, h:h + 1, sl], t[:, sl] - t[:, j0:j0 + 1],
                                        mu[h:h + 1], kappa[h:h + 1], torch.tensor([10 ** 6]), causal=True)
                for a, b in zip(out, full):
                    close(a[:, h, i], b[:, 0, -1], 1e-10)


def test_reference_gradients():
    """The reference is differentiable in q, k, v, mu and kappa (finite, nonzero gradients), and keys outside every
    window get no gradient."""
    q, k, v, t, mu, kappa = lean_inputs(N=40)
    ins = [x.clone().requires_grad_() for x in (q, k, v, mu, kappa)]
    W = torch.tensor([4, 9, 40])
    o1, lse1, lse2 = window_reference(ins[0], ins[1], ins[2], t, ins[3], ins[4], W, causal=True)
    (o1.square().sum() + lse1.sum() + lse2.sum()).backward()
    for x in ins:
        assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    # head 0 has W = 4: the last query's output does not depend on key 0
    ins2 = [x.clone().requires_grad_() for x in (q, k, v)]
    o1, _, _ = window_reference(ins2[0], ins2[1], ins2[2], t, mu, kappa, W, causal=True)
    o1[:, 0, -1].sum().backward()
    assert ins2[1].grad[:, 0, :36].abs().max() == 0 and ins2[2].grad[:, 0, :36].abs().max() == 0


def test_window_sizes_match_bound():
    """window_sizes equals evals/eval_eviction.py's bound_T for the same layer, eps and length; the cap clamps it;
    windows grow as eps falls and are at least 1."""
    from eval_eviction import bound_T
    torch.manual_seed(0)
    layer = MultiheadIsotropicDKA(DKAConfig(d_model=64, n_heads=8, head_dim=16, frequency_init="spectral", damping=1.0))
    with torch.no_grad():
        layer.log_c.copy_(torch.linspace(-5, -1, 8))
    p = layer.sde_params()
    for N in (512, 4096):
        for eps in (0.1, 0.01, 0.001):
            close(window_sizes(p, eps, N).double(), bound_T(layer, eps, N).double(), 0)
        W = window_sizes(p, 0.01, N)
        close(window_sizes(p, 0.01, N, cap=512).double(), W.clamp(max=512).double(), 0)
        assert (W >= 1).all() and (window_sizes(p, 0.001, N) >= W).all()



def test_horizon_windows():
    """k horizons per head: ceil(k / mu_h), within [1, N], capped (rates that are powers of two, so k / mu_h is exact)."""
    mu = torch.tensor([2.0 ** -13, 2.0 ** -10, 2.0 ** -7, 2.0 ** -3, 0.5, 1.0, 4.0])
    assert horizon_windows(mu, 3, 4096).tolist() == [4096, 3072, 384, 24, 6, 3, 1]
    assert horizon_windows(mu, 2.5, 4096, cap=512).tolist() == [512, 512, 320, 20, 5, 3, 1]
    assert horizon_windows(mu, 0.1, 4096).min().item() == 1

# ---------------------------------------------------------------------------------------------------------------------
# Stage 0: the copy equals polar_transformer/fused.py (GPU)
# ---------------------------------------------------------------------------------------------------------------------

def test_copy_equals_fused_gpu():
    """FusedLeanWindow (polar_transformer/fused_window.py, stage 0) equals FusedLean (polar_transformer/fused.py): outputs and the gradients of
    q, k, v, mu and kappa through o1, lse1 and lse2, float32 and bf16, causal and not, irregular positions, a length
    that is not a multiple of the block size. Both are also checked against the full reference."""
    if not gpu_available():
        print("        (skipped: no GPU or Triton)")
        return
    from polar_transformer.fused import FusedLean
    from polar_transformer.fused_window import FusedLeanWindow
    q, k, v, t, mu, kappa = lean_inputs(N=150, irregular=True)
    g = torch.Generator().manual_seed(1)
    wts = [torch.randn(2, 3, 150, 32, generator=g), torch.randn(2, 3, 150, generator=g), torch.randn(2, 3, 150, generator=g)]
    W = torch.full((3,), 10 ** 6, dtype=torch.long)
    for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 3e-2)):
        for causal in (True, False):
            grads, outs = [], []
            for Fn in (FusedLean, FusedLeanWindow):
                ins = [x.to(dtype).cuda().clone().requires_grad_() for x in (q, k, v)]
                ins += [x.float().cuda().clone().requires_grad_() for x in (mu, kappa)]
                out = Fn.apply(*ins[:3], t.float().cuda(), ins[3], ins[4], causal)
                sum((o.float() * w.cuda()).sum() for o, w in zip(out, wts)).backward()
                outs.append([o.float().cpu() for o in out])
                grads.append([x.grad.float().cpu() for x in ins])
            for a, b in zip(*outs):
                close(a / b.abs().max(), b / b.abs().max(), tol)
            for a, b in zip(*grads):
                close(a / b.abs().max(), b / b.abs().max(), tol)
            if dtype == torch.float32:                                      # and both against the reference
                ref = window_reference(q, k, v, t, mu, kappa, W, causal)
                for a, b in zip(outs[1], ref):
                    close(a.double() / b.abs().max(), b / b.abs().max(), 1e-5)


# ---------------------------------------------------------------------------------------------------------------------
# Stage 2: the windowed forward pass (GPU)
# ---------------------------------------------------------------------------------------------------------------------

def test_forward_windows_gpu():
    """window_forward with per-head windows against window_reference: windows of 1 (only the token itself), short,
    not dividing the block sizes, longer than a block, and full (>= N), mixed across heads; N = 500 (not a multiple of
    any block); explicit block configurations (BLOCK_M 64 / 128, BLOCK_N 16 / 32 / 64) and the tuned one; regular
    positions (block skipping) and positions perturbed off the integers (masking without skipping); causal and not;
    float32 (1e-5 of the largest value) and bf16. Without a window it is the full update."""
    if not gpu_available():
        print("        (skipped: no GPU or Triton)")
        return
    from polar_transformer.fused_window import window_forward
    N = 500
    q, k, v, t, mu, kappa = lean_inputs(N=N)
    H = mu.shape[0]
    one, zero = torch.ones(H), torch.zeros(H)
    consts = (mu.float().cuda(), zero.cuda(), one.cuda(), kappa.float().cuda(), one.cuda())
    # not regular: offsets that are multiples of 1/1024, exact in float32, so the kernel's float32 lags equal the
    # reference's and a pair at the window's edge is kept or dropped by both alike
    t_shift = t + torch.randint(1, 256, (1, N), generator=torch.Generator().manual_seed(2)).to(F64) / 1024
    # [40, 20, 9], [70, 33, 17], [21, 9, 5]: windows past a block whose dropped keys still weigh e^{-2} to e^{-7} of the
    # nearest (mu = 0.1, 0.4, 0.7), so a tile on the window's boundary run without its mask is detected
    windows = [None, [1, 7, 64], [300, 10 ** 6, 5], [513, 37, 128], [13, 13, 13], [40, 20, 9], [70, 33, 17],
               [21, 9, 5]]
    configs = [(64, 64, 4, 2), (64, 32, 4, 2), (128, 64, 4, 2), (128, 16, 4, 2), None]
    for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 3e-2)):
        qd, kd, vd = (x.to(dtype).cuda() for x in (q, k, v))
        q_sq, k_sq = qd.float().pow(2).sum(-1), kd.float().pow(2).sum(-1)
        for tt in (t, t_shift):
            for causal in (True, False):
                for W in windows:
                    Wt = torch.full((H,), 10 ** 6) if W is None else torch.tensor(W)
                    ref = window_reference(q, k, v, tt, mu, kappa, Wt, causal)
                    for cfg in configs if dtype == torch.float32 else [None]:
                        out = window_forward(qd, kd, vd, tt.float().cuda(), q_sq, k_sq, consts, False, causal,
                                             config=cfg, flat=True, window=None if W is None else Wt)
                        for a, b in zip(out, ref):
                            close(a.double().cpu() / b.abs().max(), b / b.abs().max(), tol)


def test_backward_windows_gpu():
    """window_backward with per-head windows against autograd through window_reference (float64): dq, dk, dv, dmu and
    dkappa for a random cotangent of (o1, lse1, lse2); the windows, positions and N of test_forward_windows_gpu;
    explicit block configurations of both backward kernels (BLOCK_M 16-64, BLOCK_N 16-64, including BLOCK_N > BLOCK_M
    for the dK/dV kernel) and the tuned one; float32 (2e-5 of each gradient's largest entry) and bf16 (5e-2). Also the
    autograd function (FusedLeanWindow) end to end."""
    if not gpu_available():
        print("        (skipped: no GPU or Triton)")
        return
    from polar_transformer.fused_window import FusedLeanWindow, window_backward, window_forward
    N = 500
    q, k, v, t, mu, kappa = lean_inputs(N=N)
    H = mu.shape[0]
    g = torch.Generator().manual_seed(5)
    go, g1, g2 = torch.randn(v.shape, generator=g, dtype=F64), *(torch.randn(q.shape[:3], generator=g, dtype=F64)
                                                                 for _ in range(2))
    one, zero = torch.ones(H), torch.zeros(H)
    consts = (mu.float().cuda(), zero.cuda(), one.cuda(), kappa.float().cuda(), one.cuda())
    t_shift = t + torch.randint(1, 256, (1, N), generator=torch.Generator().manual_seed(2)).to(F64) / 1024
    # [40, 20, 9], [70, 33, 17], [21, 9, 5]: windows past a block whose dropped keys still weigh e^{-2} to e^{-7} of the
    # nearest (mu = 0.1, 0.4, 0.7), so a tile on the window's boundary run without its mask is detected
    windows = [None, [1, 7, 64], [300, 10 ** 6, 5], [513, 37, 128], [13, 13, 13], [40, 20, 9], [70, 33, 17],
               [21, 9, 5]]
    configs = [((16, 32, 4, 1), (32, 16, 4, 1)), ((32, 32, 4, 1), (32, 32, 4, 1)), ((64, 16, 4, 1), (64, 16, 4, 1)),
               ((16, 64, 4, 1), (64, 64, 4, 2)), None]

    def ref_grads(tt, W, causal):
        ins = [x.clone().requires_grad_() for x in (q, k, v, mu, kappa)]
        o1, lse1, lse2 = window_reference(ins[0], ins[1], ins[2], tt, ins[3], ins[4], W, causal)
        ((o1 * go).sum() + (lse1 * g1).sum() + (lse2 * g2).sum()).backward()
        return [x.grad for x in ins]

    for dtype, tol in ((torch.float32, 2e-5), (torch.bfloat16, 5e-2)):
        qd, kd, vd = (x.to(dtype).cuda() for x in (q, k, v))
        q_sq, k_sq = qd.float().pow(2).sum(-1), kd.float().pow(2).sum(-1)
        for tt in (t, t_shift):
            for causal in (True, False):
                for W in windows:
                    Wt = torch.full((H,), 10 ** 6) if W is None else torch.tensor(W)
                    win = None if W is None else Wt
                    ref = ref_grads(tt, Wt, causal)
                    ttd = tt.float().cuda()
                    o, lse1, lse2 = window_forward(qd, kd, vd, ttd, q_sq, k_sq, consts, False, causal, flat=True,
                                                   window=win)
                    for cfg in configs if dtype == torch.float32 else [None]:
                        out = window_backward(qd, kd, vd, ttd, consts[0], consts[3], o, lse1, lse2,
                                              go.to(dtype).cuda(), g1.float().cuda(), g2.float().cuda(), causal,
                                              config=cfg, window=win)
                        for a, b in zip(out, ref):
                            scale = b.abs().max()
                            close(a.double().cpu() / scale, b / scale, tol)
    # the autograd function, float32, causal, regular positions
    W = torch.tensor([7, 300, 13])
    ins = [x.float().cuda().requires_grad_() for x in (q, k, v, mu, kappa)]
    o1, lse1, lse2 = FusedLeanWindow.apply(ins[0], ins[1], ins[2], t.float().cuda(), ins[3], ins[4], True,
                                           tuple(W.tolist()), True)
    ((o1 * go.float().cuda()).sum() + (lse1 * g1.float().cuda()).sum() + (lse2 * g2.float().cuda()).sum()).backward()
    for x, b in zip(ins, ref_grads(t, W, True)):
        close(x.grad.double().cpu() / b.abs().max(), b / b.abs().max(), 2e-5)


# ---------------------------------------------------------------------------------------------------------------------
# Stage 5: the layer (kernel="triton_window")
# ---------------------------------------------------------------------------------------------------------------------

def test_window_layer_gpu():
    """The layer with kernel="triton_window" (lean: flat precision, exponential weight), float32: (1) windows longer
    than the context give the explicit layer's output and gradients; (2) its windows are ceil(window_horizons / mu_h)
    capped at window_cap; (3) with those windows it equals the same layer with the kernel call replaced by
    window_reference (float64), outputs and every parameter gradient, causal with regular positions (block skipping)
    and with irregular positions (masking), and non-causal."""
    if not gpu_available():
        print("        (skipped: no GPU or Triton)")
        return
    import math
    import polar_transformer.fused_window as fw
    lean = dict(d_model=48, n_heads=3, head_dim=16, flat_precision=True, robust_weight=False, temperature=True)
    N = 300
    g = torch.Generator().manual_seed(3)
    x = torch.randn(2, N, 48, generator=g).cuda()
    t_irr = torch.cumsum(0.5 + torch.rand(2, N, generator=g), 1).cuda()

    def pair(**kw):
        torch.manual_seed(0)
        ref = MultiheadIsotropicDKA(DKAConfig(**lean)).cuda()
        win = MultiheadIsotropicDKA(DKAConfig(**lean, kernel="triton_window", **kw)).cuda()
        win.load_state_dict(ref.state_dict())
        with torch.no_grad():
            for m in (ref, win):
                m.sigma_raw.add_(1.0)
                m.log_tau.copy_(torch.tensor([0.3, -0.2, 0.5]))
        return ref, win

    def grads(m):
        return {n: q.grad.double().clone() for n, q in m.named_parameters() if q.grad is not None}

    def compare(m_a, m_b, o_a, o_b, tol_o, tol_g):
        close(o_b.double(), o_a.double(), tol_o)
        o_a.square().mean().backward()
        o_b.square().mean().backward()
        ga, gb = grads(m_a), grads(m_b)
        assert ga.keys() == gb.keys()
        for n in ga:
            sc = ga[n].abs().max().clamp_min(1e-12)
            close(gb[n] / sc, ga[n] / sc, tol_g)

    # (1) full windows: the explicit layer
    ref, win = pair(window_horizons=1e6)
    for t_m, causal in ((None, True), (t_irr, True), (t_irr, False)):
        ref.zero_grad(); win.zero_grad()
        compare(ref, win, ref(x, t_measure=t_m, causal=causal)[0], win(x, t_measure=t_m, causal=causal)[0], 2e-5, 1e-4)

    # (2) the windows
    _, win = pair(window_horizons=0.2, window_cap=100)
    mu = win.sde_params()["mu"].detach().double().cpu()
    W = win._windows(win.sde_params(), N)
    # horizons 9283 / 431 / 20 at this init: windows 100 (capped) / 87 / 4
    assert W == tuple(min(100, max(1, math.ceil(0.2 / m))) for m in mu.tolist()), (W, mu)
    assert len(set(W)) == 3 and min(W) < 100, W         # three different windows, two below the cap

    # (3) against the layer through window_reference
    def ref_call(q, k, v, t, mu, kappa, causal, window=None, regular=None):
        Wt = torch.tensor(window)
        out = window_reference(q.double().cpu(), k.double().cpu(), v.double().cpu(), t.double().cpu(),
                               mu.double().cpu(), kappa.double().cpu(), Wt, causal)
        return tuple(o.to(q.device, torch.float32) for o in out)

    real = fw._window_call
    for t_m, causal in ((None, True), (t_irr, True), (t_irr, False)):
        (_, a), (_, b) = pair(window_horizons=0.2, window_cap=100), pair(window_horizons=0.2, window_cap=100)
        fw._window_call = ref_call
        try:
            o_a = a(x, t_measure=t_m, causal=causal)[0]
        finally:
            fw._window_call = real
        o_b = b(x, t_measure=t_m, causal=causal)[0]
        compare(a, b, o_a, o_b, 2e-5, 1e-4)


# ---------------------------------------------------------------------------------------------------------------------
# Stage 6: decoding (polar_transformer/decode.py)
# ---------------------------------------------------------------------------------------------------------------------

def test_decode_attention_gpu():
    """decode_attention on packed ring buffers against decode_reference (float64, from the whole history): windows
    of 1, shorter and longer than a chunk (64), and longer than the history; query positions before, at and after the
    rings wrap (n + 1 < W, = W, > W, several times W); one program per head and split over programs of 64 slots
    (some splits empty for the short rings); float32 (1e-5 relative)."""
    if not gpu_available():
        print("        (skipped: no GPU or Triton)")
        return
    from polar_transformer.decode import LayerCache, decode_attention, decode_reference
    B, H, D2 = 2, 4, 32
    windows = [1, 37, 130, 10 ** 6]
    mu = torch.tensor([0.5, 0.1, 0.02, 0.003], dtype=F64)
    kappa = torch.tensor([0.05, 0.2, 0.1, 0.02], dtype=F64)
    g = torch.Generator().manual_seed(4)
    hist = 400
    K, V = (0.4 * torch.randn(B, H, hist, D2, generator=g, dtype=F64) for _ in range(2))
    q_all = 0.4 * torch.randn(B, H, hist, D2, generator=g, dtype=F64)
    for n in (0, 5, 36, 37, 64, 129, 130, 131, 399):
        cache = LayerCache(windows, hist, B, D2, D2, torch.float32, "cuda")
        cache.fill(K[:, :, :n + 1].float().cuda(), V[:, :, :n + 1].float().cuda())
        ref = decode_reference(q_all[:, :, n], K[:, :, :n + 1], V[:, :, :n + 1], torch.tensor(windows), mu, kappa)
        for per in (1024, 64):                   # one program per head; split over programs of 64 slots
            out = decode_attention(q_all[:, :, n].float().cuda(), cache.k, cache.v, cache.offsets, cache.windows, n,
                                   mu.float().cuda(), kappa.float().cuda(), cache.ring_max, per=per)
            for a, b in zip(out, ref):
                close(a.double().cpu() / b.abs().max(), b / b.abs().max(), 1e-5)


def test_decoder_matches_forward_gpu():
    """A small lean DKA language model (kernel="triton_window", windows of 1 horizon capped at 48, so the slow heads'
    rings wrap) decoded token by token equals its windowed forward pass: the prefill logits on the prompt and each
    step's logits for the next 150 positions (float32, 1e-4 of the largest logit). Also with no cap (rings of
    max_len)."""
    if not gpu_available():
        print("        (skipped: no GPU or Triton)")
        return
    from polar_transformer.decode import Decoder
    from polar_transformer.training.presets import make_args, build_language_model
    N, P = 200, 50
    ids = torch.randint(0, 100, (2, N), generator=torch.Generator().manual_seed(5)).cuda()
    for cap in (48, None):
        args = make_args("D3.b1.r1e4.lean", d_e=64, d_k_total=64, d_v_total=64, n_heads=4, num_blocks=2, seq_len=64,
                         vocab_size=100, device="cuda", dka_kernel="triton_window", dka_window_horizons=1.0,
                         dka_window_cap=cap)
        torch.manual_seed(0)
        lm = build_language_model(args).cuda().eval()
        with torch.no_grad():
            full, _ = lm(ids)
        scale = full.abs().max()
        dec = Decoder(lm, B=2, max_len=N)
        if cap is not None:
            rings = dec.caches[0].ring
            assert min(rings) < cap and max(rings) == cap and len(set(rings)) > 1, rings
        close(dec.prefill(ids[:, :P]).double() / scale, full[:, :P].double() / scale, 1e-4)
        for n in range(P, N):
            close(dec.step(ids[:, n]).double() / scale, full[:, n].double() / scale, 1e-4)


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
