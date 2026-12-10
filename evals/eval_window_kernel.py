"""
Windowed DKA kernel, stage 5: a trained lean DKA (flat precision, exponential weight) run through the per-head
windowed Triton kernel (kernel="triton_window", polar_transformer/fused_window.py) against the full Triton kernel, on the test
blocks of evals/eval_eviction.py (WikiText-103, the first --blocks blocks of --length tokens): perplexity on
positions L/2..L and on every position, kept keys per query, and time per block (the whole model's forward pass,
median over the blocks after one warm-up).

The windows are k horizons per head, ceil(k / mu_h), uncapped and capped at --cap (the training length), so the
perplexities should equal those of eval_eviction.py's horizon / horizoncap policies (the explicit layers with the
same keys masked) up to float32 rounding.

usage: python evals/eval_window_kernel.py <run_dir> [--length 4096] [--blocks 32] [--ks 3 5] [--cap 512] [--bf16]
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_ROOT, _os.path.join(_ROOT, "evals")]   # run from the repo root: python evals/eval_window_kernel.py
import argparse
import math
import time

import torch
import torch.nn.functional as F

from eval_extrapolation import latest_checkpoint, test_blocks
from polar_transformer.dka_attention import MultiheadIsotropicDKA
from polar_transformer.training.lm_data import load_tokenizer
from polar_transformer.training.presets import build_language_model


def load(run_dir, device, kernel, k=None, cap=None):
    ckpt = torch.load(latest_checkpoint(run_dir), map_location="cpu", weights_only=False)
    args = ckpt["args"]
    args.device = device
    args.dka_kernel = kernel
    if k is not None:
        args.dka_window_horizons, args.dka_window_cap = k, cap
    model = build_language_model(args)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval()


@torch.no_grad()
def evaluate(model, blocks, device, bf16):
    nll, times = [], []
    for i, row in enumerate([blocks[0]] + list(blocks)):          # the first block twice: warm-up (tuning)
        ids = row[None].to(device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            logits, _ = model(ids)
        torch.cuda.synchronize()
        if i:
            times.append(time.perf_counter() - t0)
            nll.append(F.cross_entropy(logits[0, :-1].float(), ids[0, 1:], reduction="none").cpu())
    return torch.stack(nll), sorted(times)[len(times) // 2]


def kept_keys(model, N):
    """Kept keys per query on positions N/2..N, averaged over heads and layers."""
    pos = torch.arange(N // 2, N, dtype=torch.float64) + 1
    out = []
    for m in model.modules():
        if isinstance(m, MultiheadIsotropicDKA):
            if m.config.kernel != "triton_window":
                out.append(pos.mean().item())
                continue
            W = torch.tensor(m._windows(m.sde_params(), N), dtype=torch.float64)
            out.append(torch.minimum(W[:, None], pos[None]).mean().item())
    return sum(out) / len(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run")
    p.add_argument("--length", type=int, default=4096)
    p.add_argument("--blocks", type=int, default=32)
    p.add_argument("--ks", type=float, nargs="+", default=[3.0, 5.0])
    p.add_argument("--cap", type=int, default=512)
    p.add_argument("--bf16", action="store_true")
    cli = p.parse_args()
    device = torch.device("cuda")
    N = cli.length
    blocks = test_blocks("wikitext103", load_tokenizer(), N, "datasets", 4)[:cli.blocks]
    settings = [("full", None, None)] + [(f"horizon {k:g}", k, None) for k in cli.ks] + \
               [(f"horizoncap {k:g}", k, cli.cap) for k in cli.ks]
    print(f"{cli.run}: {len(blocks)} WikiText-103 test blocks of {N} tokens, {'bf16' if cli.bf16 else 'float32'}")
    print(f"{'policy':<16} {'keys':>8} {'ppl L/2-L':>10} {'ppl all':>8} {'ms/block':>9} {'max |dNLL|':>11}")
    base = None
    for label, k, cap in settings:
        model = load(cli.run, device, "triton" if k is None else "triton_window", k, cap)
        nll, t = evaluate(model, blocks, device, cli.bf16)
        if base is None:
            base = nll
        dmax = (nll - base).abs().max().item()
        print(f"{label:<16} {kept_keys(model, N):>8.1f} {math.exp(nll[:, N // 2 - 1:].mean()):>10.2f} "
              f"{math.exp(nll.mean()):>8.2f} {1e3 * t:>9.1f} {dmax:>11.3f}", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
