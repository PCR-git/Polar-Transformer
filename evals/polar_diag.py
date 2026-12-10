"""Polar Transformer diagnostics at the training length and beyond: per-head scalars, the evidence log W and the step
shares alpha_r, alpha_t by position, the key precision, and the residual RMS by depth (polar_transformer/polar_diagnostics.py), on
the first --n-seq test blocks of each length. The evidence sums over every visible key, so it grows with the context
and the shares drift toward 1 beyond the training length; this shows by how much. Results go to
<run dir>/polar_diag_long.txt and are printed.

usage: python evals/polar_diag.py <run_dir> [...] --dataset wikitext103 [--lengths 512 2048 8192] [--n-seq 4]
       [--query-chunk 2048] [--bf16]
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_ROOT]   # run from the repo root: python evals/polar_diag.py
import argparse
import contextlib
import os

import torch

from eval_extrapolation import latest_checkpoint, test_blocks
from polar_transformer.polar_diagnostics import polar_diagnostics, format_polar_diagnostics
from polar_transformer.training.lm_data import load_tokenizer
from polar_transformer.training.presets import build_language_model


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="run directories written by train_lm.py")
    p.add_argument("--dataset", choices=("wikitext103", "babylm", "pg19"), required=True)
    p.add_argument("--lengths", type=int, nargs="+", default=[512, 2048, 8192])
    p.add_argument("--n-seq", type=int, default=4, help="test blocks per length")
    p.add_argument("--query-chunk", type=int, default=2048, help="queries per block in the explicit layers")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--data-dir", default="datasets")
    p.add_argument("--num-proc", type=int, default=4)
    p.add_argument("--gpu", type=int, default=0)
    cli = p.parse_args()

    device = torch.device(f"cuda:{cli.gpu}" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer()
    blocks = {L: test_blocks(cli.dataset, tokenizer, L, cli.data_dir, cli.num_proc)[:cli.n_seq] for L in cli.lengths}
    amp = (torch.autocast("cuda", dtype=torch.bfloat16) if cli.bf16 and device.type == "cuda"
           else contextlib.nullcontext())
    for run_dir in cli.runs:
        ckpt_path = latest_checkpoint(run_dir)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        args = ckpt["args"]
        args.device = device
        model = build_language_model(args).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        for m in model.modules():
            if hasattr(m, "query_chunk"):
                m.query_chunk = cli.query_chunk
        reports = []
        for L in cli.lengths:
            with amp:
                d = polar_diagnostics(model, blocks[L].to(device))
            reports.append(format_polar_diagnostics(d, f"{ckpt_path} (preset {args.preset}), length {L}, "
                                                       f"{len(blocks[L])} test blocks"))
        text = "\n\n".join(reports) + "\n"
        print(text)
        with open(os.path.join(run_dir, "polar_diag_long.txt"), "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
