"""
Diagnostics of a language model with Polar Transformer layers: per-head scalars, the evidence log W and the step
shares alpha_r, alpha_t by position (the evidence grows with the context, so the shares drift toward 1 with length),
how much of its maximum 1 / rho^2 the key precision kappa reaches, and the RMS of the residual stream after every
block (the paper predicts that the proximal step bounds its growth).

    d = polar_diagnostics(model, input_ids)      # one forward pass, no gradients
    print(format_polar_diagnostics(d))
"""

import math

import torch

from .polar_attention import MultiheadPolarAttention


def position_bins(N):
    """Position bins [0, 1), [1, 2), [2, 4), ..., up to N: (start, end) pairs."""
    edges = [0] + [2**k for k in range(int(math.log2(max(N - 1, 1))) + 1) if 2**k < N] + [N]
    return list(zip(edges[:-1], edges[1:]))


@torch.no_grad()
def polar_diagnostics(model, input_ids):
    """
    One forward pass of a LanguageModel on input_ids [B, N] with metadata. Returns a dict:
        bins:      the position bins
        layers:    per Polar layer, a dict of the per-head scalars ([H] numpy arrays: rho_sq, eta_sq, gain = 2 / (d
                   rho^2), the maximum, c_r, c_t, nu_t, share_r, share_t, whichever exist), kappa_frac (mean kappa rho^2 per head),
                   and log_W, alpha_r, alpha_t binned by position ([n_bins, H], mean over the batch; shares only with
                   evidence shares)
        resid_rms: RMS of the residual stream after each block (mean over tokens), [n_blocks]
    """
    blocks = list(model.backbone.blocks)
    rms = []
    hooks = [b.register_forward_hook(lambda m, i, o: rms.append(o[0].float().pow(2).mean(-1).sqrt().mean().item()))
             for b in blocks]
    was_training = model.training
    model.eval()
    try:
        # forward, not __call__: bypasses a backbone compiled in place (train_lm --compile), which would recompile
        _, infos = model.backbone.forward(model.token_embedding(input_ids), causal=True, return_metadata=True)
    finally:
        for h in hooks:
            h.remove()
        model.train(was_training)
    N = input_ids.shape[1]
    bins = position_bins(N)
    polar = [i for i, b in enumerate(blocks) if isinstance(b.attn, MultiheadPolarAttention)]
    layers = []
    for i in polar:
        info, cfg = infos[i], blocks[i].attn.config
        entry = {k: info[k].float().cpu().numpy() for k in ("rho_sq", "eta_sq", "c_r", "c_t", "nu_t", "share_r",
                                                             "share_t") if k in info}
        entry["gain"] = (2 / (cfg.head_dim * info["rho_sq"].float())).cpu().numpy()
        entry["kappa_frac"] = (info["kappa"].float() * info["rho_sq"].float()).mean((0, 1)).cpu().numpy()
        for key in ("log_W", "alpha_r", "alpha_t"):
            if info.get(key) is not None:
                x = info[key].float().mean(0)                                            # [N, H]
                entry[key] = torch.stack([x[a:b].mean(0) for a, b in bins]).cpu().numpy()
        layers.append(entry)
    return dict(bins=bins, layers=layers, resid_rms=rms)


def format_polar_diagnostics(d, title=None):
    """A text report of polar_diagnostics: per-head scalars per layer, then log W and the shares by position (mean
    over heads, with the head range), then the residual RMS by depth."""
    lines = [f"# {title}"] if title else []
    fmt = lambda a: " ".join(f"{v:8.3g}" for v in a)
    for li, e in enumerate(d["layers"]):
        lines.append(f"layer {li}")
        for key in ("gain", "rho_sq", "eta_sq", "kappa_frac", "c_r", "c_t", "nu_t", "share_r", "share_t"):
            if key in e:
                lines.append(f"  {key:<10} {fmt(e[key])}")
        bins = [f"{a}-{b - 1}" if b - a > 1 else f"{a}" for a, b in d["bins"]]
        lines.append(f"  {'position':<10} " + " ".join(f"{s:>16}" for s in bins))
        for key in ("log_W", "alpha_r", "alpha_t"):
            if key in e:
                x = e[key]
                lines.append(f"  {key:<10} " + " ".join(
                    f"{m:6.3f} [{lo:4.2f},{hi:4.2f}]" if key != "log_W" else f"{m:6.2f} [{lo:5.1f},{hi:5.1f}]"
                    for m, lo, hi in zip(x.mean(1), x.min(1), x.max(1))))
    lines.append("resid_rms  " + fmt(d["resid_rms"]))
    return "\n".join(lines)
