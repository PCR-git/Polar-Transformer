"""
How DKA's steps change with depth, into images/dka_depth/ (not in the paper; a check of the reading of depth as
iterative denoising, under which early layers would take large steps and late layers small ones):

    dka_depth_c_h.pdf          c_h per layer, one line per head (log scale), with the geometric mean over heads
    dka_depth_share.pdf        the trained evidence share S_i / (gamma^-2 + S_i) per layer and head, with the mean
    dka_depth_update.pdf       the relative size of each layer's residual updates on test text, median over tokens of
                               |update| / |residual stream entering the block|, for attention and the FFN, DKA and RoPE

    python figures/dka_depth.py [--blocks 16]          # CPU only

The evidence share is the training-time batch mean train_lm.py logs every 100 steps (history "step"), averaged over
the last 10 logs, as in dka_parameters.py; the updates are measured on WikiText-103 test blocks of 512 tokens.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap

from common import IMAGES, latest_run, load_checkpoint, load_model
from eval_extrapolation import test_blocks
from polar_transformer.training.lm_data import load_tokenizer

RAMP = LinearSegmentedColormap.from_list("head", ["#8b1a1a", "#e34948", "#9b4f9e", "#2a78d6", "#5598e7"])
ROPE_RUN = "C:/rfa_runs/wikitext103/B1__2026-10-18"


def relative_updates(model, blocks):
    """Median over tokens of |attention update| / |residual in| and |FFN update| / |residual in|, per layer."""
    rec = {i: {"z": [], "a": [], "f": []} for i in range(len(model.backbone.blocks))}
    hooks = []
    for i, b in enumerate(model.backbone.blocks):
        hooks.append(b.register_forward_pre_hook(lambda m, inp, i=i: rec[i]["z"].append(inp[0].norm(dim=-1).flatten())))
        hooks.append(b.attn.register_forward_hook(lambda m, inp, o, i=i: rec[i]["a"].append(o[0].norm(dim=-1).flatten())))
        hooks.append(b.ffn.register_forward_hook(lambda m, inp, o, i=i: rec[i]["f"].append(o.norm(dim=-1).flatten())))
    with torch.no_grad():
        for blk in blocks:
            model(blk[None])
    for h in hooks:
        h.remove()
    out = {"attn": [], "ffn": []}
    for i in rec:
        z, a, f = (torch.cat(rec[i][k]) for k in ("z", "a", "f"))
        out["attn"].append(torch.median(a / z).item())
        out["ffn"].append(torch.median(f / z).item())
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--blocks", type=int, default=16, help="test blocks of 512 tokens for the update sizes")
    p.add_argument("--run", default="D3.b1.r1e4")
    cli = p.parse_args()
    run = latest_run(cli.run)
    model, _ = load_model(run, torch.device("cpu"))
    history = load_checkpoint(run)["history"]
    with torch.no_grad():
        c_h = np.array([torch.exp(b.attn.log_c).numpy() for b in model.backbone.blocks])          # [layers, H]
        horizon = (1 / model.backbone.blocks[0].attn.sde_params()["mu"]).numpy()
    share = np.array(history["step"], dtype=float)[-10:].mean(0)                                 # [layers, H]
    blocks = test_blocks("wikitext103", load_tokenizer(), 512, "datasets", 4)[:cli.blocks]
    upd = {"DKA": relative_updates(model, blocks)}
    rope, _ = load_model(ROPE_RUN, torch.device("cpu"))
    upd["RoPE"] = relative_updates(rope, blocks)
    layers = np.arange(1, c_h.shape[0] + 1)                     # numbered from 1, as in the paper
    colors = [RAMP(x) for x in np.linspace(0, 1, c_h.shape[1])]

    out_dir = os.path.join(IMAGES, "dka_depth")
    os.makedirs(out_dir, exist_ok=True)
    with plt.rc_context({"font.family": "serif", "font.size": 10, "pdf.fonttype": 42}):
        for stem, data, ylabel, log, mean in (
                ("c_h", c_h, r"$c_h$ (prior weight, agreeing tokens)", True, np.exp(np.log(c_h).mean(1))),
                ("share", share, r"evidence share $S_i/(\gamma^{-2}+S_i)$", False, share.mean(1))):
            fig, ax = plt.subplots(figsize=(4.6, 3.4), layout="constrained")
            for k in range(data.shape[1]):
                ax.plot(layers, data[:, k], "-o", color=colors[k], lw=1.2, ms=3, label=f"{horizon[k]:.3g}")
            ax.plot(layers, mean, "-", color="black", lw=2.4, label="mean" if not log else "geometric mean")
            if log:
                ax.set_yscale("log")
            ax.set_xlabel("layer")
            ax.set_ylabel(ylabel)
            ax.set_xticks(layers)
            ax.grid(alpha=0.25, which="both")
            ax.legend(title="horizon", fontsize=7, title_fontsize=7, ncol=2, frameon=False)
            for ext in ("pdf", "png"):
                fig.savefig(os.path.join(out_dir, f"dka_depth_{stem}.{ext}"), dpi=200)
            plt.close(fig)

        fig, ax = plt.subplots(figsize=(4.6, 3.4), layout="constrained")
        for model_name, color in (("DKA", "black"), ("RoPE", "#E69F00")):
            ax.plot(layers, upd[model_name]["attn"], "-o", color=color, lw=1.6, ms=4, label=f"{model_name}, attention")
            ax.plot(layers, upd[model_name]["ffn"], "--s", color=color, lw=1.2, ms=4, mfc="white",
                    label=f"{model_name}, FFN")
        ax.set_xlabel("layer")
        ax.set_ylabel(r"$\|\Delta Z\| / \|Z\|$ (median over tokens)")
        ax.set_xticks(layers)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, frameon=False)
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(out_dir, f"dka_depth_update.{ext}"), dpi=200)
        plt.close(fig)
    print("wrote", out_dir)
    for name, u in upd.items():
        print(f"{name}: attention {np.round(u['attn'], 3).tolist()}  FFN {np.round(u['ffn'], 3).tolist()}")


if __name__ == "__main__":
    main()
