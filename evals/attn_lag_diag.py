"""Where does a DKA head's attention go beyond the training length: dilution, or out-of-distribution matches?

Beyond the training length L, a rotating head's joint phase pattern e^{i w_k l} (all its frequencies at once) is as far
from every pattern seen in training as random phases are, even in heads whose every frequency completes a period
within L (--phase prints the distance). So the question is not whether far keys repeat a seen lag, but whether the
head treats a far key like a key at a mid lag (L/2 < l <= L, whose joint phases are just as scrambled) or differently.

For the last --queries queries of test windows of each length (PG-19: within books, as in eval_long.py; WikiText-103:
the test split grouped as in eval_extrapolation.py, across articles), every
DKA head's normalized weights over keys and the null slot are summarized per layer and head:

    far        attention mass on far keys (lag > L)
    null       weight of the null slot
    eff_keys   exp(entropy) of the weights over keys (renormalized without the null slot)
    per_key    mean weight of a far key / mean weight of a mid key (L/2 < lag <= L)

Dilution: per_key <= ~1 (each far key looks like a mid key) while far mass and eff_keys grow with the length, since
there are more keys. Out-of-distribution matches (the far phases misread): per_key > 1, growing with the length.
Results go to <run dir>/attn_lag_diag.txt.

usage: python evals/attn_lag_diag.py <run_dir> [...] [--dataset pg19|wikitext103] [--lengths 2048 8192] [--windows 4]
       [--queries 512] [--phase]
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_ROOT, _os.path.join(_ROOT, "evals")]
import argparse
import os

import torch

from eval_extrapolation import test_blocks
from eval_long import book_spans, load
from polar_transformer.training.lm_data import load_tokenizer, pg19_tokens


def dka_layers(model):
    return [m for m in model.modules() if hasattr(m, "_rows") and hasattr(m, "sde_params")]


@torch.no_grad()
def phase_distance(omega, N, L, chunk=512):
    """d_h(l) for l = 0..N-1 [H, N]: d^2 = min_{l' <= L} mean_k |e^{i w_k l} - e^{i w_k l'}|^2 (random phases: sqrt 2)."""
    seen = torch.arange(L + 1, device=omega.device, dtype=omega.dtype)
    out = []
    for l0 in range(0, N, chunk):
        lags = torch.arange(l0, min(l0 + chunk, N), device=omega.device, dtype=omega.dtype)
        c = torch.cos(omega[:, None, None, :] * (lags[:, None] - seen[None])[None, :, :, None]).mean(-1)
        out.append((2 - 2 * c.max(-1).values).clamp_min(0).sqrt())
    return torch.cat(out, dim=1)


@torch.no_grad()
def head_stats(layer, Z, L, n_queries, chunk=128):
    """Per head over the last n_queries queries: far mass, null weight, effective keys, per-key ratio ([H] each)."""
    B, N, _ = Z.shape
    p = layer.sde_params()
    t = torch.arange(N, device=Z.device, dtype=p["mu"].dtype)[None]
    cos, sin, Q, K, V, V_rot = layer._frame(p, Z, Z, Z, t)
    j = torch.arange(N, device=Z.device)
    acc = {k: 0.0 for k in ("far", "null", "eff", "far_key", "mid_key")}
    for i0 in range(N - n_queries, N, chunk):
        i1 = min(i0 + chunk, N)
        _, A_hat, null, S, S_eff, m, denom = layer._rows(p, t, Q, K, V, V_rot, cos, sin, i0, i1, True)
        w = A_hat / denom[:, :, None, :]                                            # [B, nq, N, H]
        lag = torch.arange(i0, i1, device=Z.device)[:, None] - j[None]              # [nq, N]
        far = (lag > L)[None, :, :, None]
        mid = ((lag > L // 2) & (lag <= L))[None, :, :, None]
        w_far = (w * far).sum(2)                                                    # [B, nq, H]
        acc["far"] = acc["far"] + w_far.sum((0, 1))
        acc["null"] = acc["null"] + (null / denom).sum((0, 1))
        wk = w / w.sum(2, keepdim=True).clamp_min(1e-30)
        acc["eff"] = acc["eff"] + torch.exp(-(wk * torch.log(wk.clamp_min(1e-30))).sum(2)).sum((0, 1))
        acc["far_key"] = acc["far_key"] + (w_far / far.sum(2).clamp_min(1)).sum((0, 1))
        acc["mid_key"] = acc["mid_key"] + ((w * mid).sum(2) / mid.sum(2).clamp_min(1)).sum((0, 1))
    n = B * n_queries
    return acc["far"] / n, acc["null"] / n, acc["eff"] / n, acc["far_key"] / acc["mid_key"].clamp_min(1e-30)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--lengths", type=int, nargs="+", default=[2048, 8192])
    ap.add_argument("--dataset", choices=("pg19", "wikitext103"), default="pg19")
    ap.add_argument("--windows", type=int, default=4, help="test windows per length")
    ap.add_argument("--queries", type=int, default=512, help="the last queries of each window")
    ap.add_argument("--phase", action="store_true", help="also print each head's phase distance by lag range")
    ap.add_argument("--data-dir", default="datasets")
    ap.add_argument("--gpu", type=int, default=0)
    cli = ap.parse_args()
    device = torch.device(f"cuda:{cli.gpu}" if torch.cuda.is_available() else "cpu")
    tok = load_tokenizer()
    if cli.dataset == "pg19":     # one window per book span, the same tokens at every length
        spans = book_spans(pg19_tokens("test", tok, cli.data_dir), tok.eos_token_id, max(cli.lengths), cli.windows)
    else:                         # the first windows of the longest length, grouped as in training
        spans = test_blocks(cli.dataset, tok, max(cli.lengths), cli.data_dir, 4)[:cli.windows]

    for run in cli.runs:
        model, ckpt, args = load(run, device, fused=False, query_chunk=1024)
        L = args.seq_len
        layers = dka_layers(model)
        inputs = {}
        hooks = [l.register_forward_pre_hook(lambda mod, a, kw, i=i: inputs.__setitem__(i, a[0] if a else kw["Z_q"]),
                                             with_kwargs=True) for i, l in enumerate(layers)]
        lines = [f"{os.path.basename(run)}  (training length {L}; last {cli.queries} queries of {len(spans)} windows)"]
        if cli.phase:
            N = max(cli.lengths)
            d = phase_distance(layers[0].sde_params()["omega"], N, L)
            edges = [L + 1] + [e for e in (2 * L, 4 * L, 8 * L, 16 * L, 32 * L, 64 * L) if e < N] + [N]
            lines.append("phase distance to the nearest seen lag (random phases: 1.414), mean over lags")
            for h in range(d.shape[0]):
                lines.append(f"  head {h}: " + "  ".join(f"{lo - 1}-{hi}: {d[h, lo:hi].mean():.3f}"
                                                         for lo, hi in zip(edges[:-1], edges[1:])))
        lines.append(f"{'len':>6} {'layer':>5} {'head':>4} {'far':>7} {'null':>7} {'eff_keys':>9} {'per_key':>8}")
        for N in cli.lengths:
            tot = None
            for row in spans:
                model(row[:N][None].to(device))
                st = torch.stack([torch.stack(head_stats(l, inputs[i], L, cli.queries)) for i, l in enumerate(layers)])
                tot = st if tot is None else tot + st                               # [layers, 4, H]
            tot = tot / len(spans)
            for li in range(tot.shape[0]):
                for h in range(tot.shape[2]):
                    far, null, eff, per_key = tot[li, :, h].tolist()
                    lines.append(f"{N:>6} {li:>5} {h:>4} {far:7.4f} {null:7.4f} {eff:9.1f} {per_key:8.3f}")
        for hk in hooks:
            hk.remove()
        text = "\n".join(lines)
        print(text, flush=True)
        with open(os.path.join(run, "attn_lag_diag.txt"), "w") as f:
            f.write(text + "\n")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
