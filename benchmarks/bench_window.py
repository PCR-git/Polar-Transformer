"""
Windowed DKA kernel, stage 4: time and memory of one attention core (no projections), bf16, causal, one sequence of
12 heads of width 128 (the 124M / 153M PG-19 shapes), at 4k to 32k tokens, forward and forward + backward:

  dka full      the lean Triton kernel, full context (polar_transformer/fused.py)
  dka win k     the windowed kernel (polar_transformer/fused_window.py), k horizons per head capped at 512 keys (horizon_windows)
  rope full     softmax attention through SDPA (flash / cuDNN), full context
  swa 512       softmax attention with a 512-key sliding window (compiled FlexAttention with a block mask)
  flex full     the same FlexAttention, full causal context (the per-pair cost of a fused softmax kernel; SDPA on
                Windows has no flash attention, so "rope full" runs the memory-efficient kernel)

The heads' decay rates are those of the coupled spectrum at base 1e4 (horizons log-spaced from 1 to 3162 tokens),
so the windows are those of a trained lean model up to its learned null slot. Pause any training first.

    python benchmarks/bench_window.py [--lengths 4096 8192 16384 32768] [--out benchmarks/bench_window.json]
"""
import argparse
import json
import math
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from polar_transformer.fused import _lean_call                                    # noqa: E402
from polar_transformer.fused_window import _window_call                           # noqa: E402
from polar_transformer.fused_window_reference import horizon_windows              # noqa: E402

H, D2 = 12, 128


def timed(fn, reps=20):
    """Median milliseconds of fn() after 3 warm-ups (the first call also tunes the Triton kernels)."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        st.record(); fn(); en.record(); torch.cuda.synchronize()
        ts.append(st.elapsed_time(en))
    return sorted(ts)[len(ts) // 2]


def peak_mb(fn):
    """Peak memory allocated during fn(), beyond what was allocated before it, in MB."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2 ** 20


def methods(N, ks, cap, flex_full=False):
    g = torch.Generator(device="cuda").manual_seed(0)
    rnd = lambda: (0.4 * torch.randn(1, H, N, D2, device="cuda", generator=g)).to(torch.bfloat16).requires_grad_()
    q, k, v = rnd(), rnd(), rnd()
    t = torch.arange(N, device="cuda", dtype=torch.float32)[None]
    horizons = torch.logspace(math.log10(3162.3), 0, H, dtype=torch.float64)            # slowest head first
    mu = (1 / horizons).float().cuda().requires_grad_()
    kappa = torch.full((H,), 0.1, device="cuda").requires_grad_()
    dka_ins = (q, k, v, mu, kappa)

    def dka(window):
        def run():
            if window is None:
                o, l1, l2 = _lean_call(q, k, v, t, mu, kappa, True)
            else:
                o, l1, l2 = _window_call(q, k, v, t, mu, kappa, True, window, True)
            return o.float().sum() + l1.sum() + l2.sum()
        return run, dka_ins

    out = {"dka full": dka(None)}
    for kk in ks:
        W = tuple(horizon_windows(mu.detach(), kk, N, cap=cap).tolist())
        out[f"dka win {kk:g}"] = dka(W)
    sdpa = torch.nn.functional.scaled_dot_product_attention
    out["rope full"] = (lambda: sdpa(q, k, v, is_causal=True).float().sum(), (q, k, v))

    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    flex = torch.compile(flex_attention, dynamic=False)
    swa = lambda b, h, i, j: (i >= j) & (i - j < cap)
    mask = create_block_mask(swa, None, None, N, N, device="cuda")
    out[f"swa {cap}"] = (lambda: flex(q, k, v, block_mask=mask).float().sum(), (q, k, v))
    if flex_full:            # opt-in: after a few lengths torch.compile's recompile limit falls back to dense (OOM)
        full_mask = create_block_mask(lambda b, h, i, j: i >= j, None, None, N, N, device="cuda")
        out["flex full"] = (lambda: flex(q, k, v, block_mask=full_mask).float().sum(), (q, k, v))
    windows = {f"dka win {kk:g}": tuple(horizon_windows(mu.detach(), kk, N, cap=cap).tolist()) for kk in ks}
    return out, windows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lengths", type=int, nargs="+", default=[4096, 8192, 16384, 32768])
    p.add_argument("--ks", type=float, nargs="+", default=[3.0, 5.0])
    p.add_argument("--cap", type=int, default=512)
    p.add_argument("--flex-full", action="store_true", help="also time FlexAttention with full causal context")
    p.add_argument("--out", default=os.path.join(REPO, "benchmarks", "bench_window.json"))
    cli = p.parse_args()
    rows = []
    print(f"{torch.cuda.get_device_name(0)}; 1 x {H} heads x width {D2}, bf16, causal; ms (median of 20) and peak MB")
    print(f"{'N':>6}  {'method':<12} {'fwd ms':>8} {'fwd+bwd ms':>11} {'fwd MB':>8} {'f+b MB':>8}  keys/query")
    for N in cli.lengths:
        fns, windows = methods(N, cli.ks, cli.cap, cli.flex_full)
        for name, (f, ins) in fns.items():
            def fb():
                for x in ins:
                    x.grad = None
                f().backward()
            with torch.no_grad():
                t_f = timed(f)
                m_f = peak_mb(f)
            t_fb, m_fb = timed(fb), peak_mb(fb)
            if name in windows:
                W = torch.tensor(windows[name], dtype=torch.float64)
                keys = (torch.minimum(W, torch.arange(1, N + 1, dtype=torch.float64)[:, None])).mean().item()
            elif name.startswith("swa"):
                keys = torch.arange(1, N + 1).clamp(max=cli.cap).double().mean().item()
            else:
                keys = (N + 1) / 2
            if name == "rope full":
                torch.cuda.synchronize()
            rows.append(dict(N=N, method=name, fwd_ms=t_f, fwdbwd_ms=t_fb, fwd_mb=m_f, fwdbwd_mb=m_fb, keys=keys,
                             windows=windows.get(name)))
            print(f"{N:>6}  {name:<12} {t_f:>8.3f} {t_fb:>11.3f} {m_f:>8.0f} {m_fb:>8.0f}  {keys:>8.1f}", flush=True)
        del fns
        torch.cuda.empty_cache()
    with open(cli.out, "w") as fh:
        json.dump(dict(device=torch.cuda.get_device_name(0), heads=H, width=D2, rows=rows), fh, indent=1)
    print("wrote", cli.out)


if __name__ == "__main__":
    main()
