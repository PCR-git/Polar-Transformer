"""
Train a language model (RFA or baseline) on WikiText-103, BabyLM-2025 or PG-19.

    python train_lm.py --dataset wikitext103 --preset M3 --compile
    python train_lm.py --dataset babylm --preset B1 --batch-size 12
    python train_lm.py --dataset pg19 --preset D3.b1.r1e4 --compile   # one pass over the books in --epochs parts
    python train_lm.py --dataset pg19 --preset D3.b1.r1e4 --compile --max-tokens 2e9 --epochs 20
    python train_lm.py --dataset wikitext103 --preset M2 --set damping=0.5     # override any args field
    python train_lm.py --dataset wikitext103 --preset M3 --resume runs/wikitext103/.../resume.pt

Presets are defined in polar_transformer/training/presets.py. Each run writes to <out-dir>/<dataset>/<name>__<date>/
(<name> defaults to <backbone>__<preset>):
    lm_epoch_N.pt   model weights after epoch N (the two most recent epochs; ~77 MB each)
    resume.pt       weights + optimizer/scheduler state of the latest epoch (deleted when the run finishes)
    metrics.txt     per-epoch train/validation loss, validation perplexity, time; test perplexity at the end
    polar_diag.txt  Polar Transformer models: per-head scalars, evidence and step shares by position, residual RMS by
                    depth, on validation sequences after every epoch (polar_transformer/polar_diagnostics.py)
    training_progress_epoch_N.png
The default <out-dir> is $DKA_RUNS_DIR if set (e.g. a folder outside a synced source tree), else ./runs.
"""

import argparse
import ast
import datetime
import glob
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import torch

from polar_transformer import MultiheadPolarAttention
from polar_transformer.polar_diagnostics import polar_diagnostics, format_polar_diagnostics
from polar_transformer.training import single_epoch_lm, evaluate_lm
from polar_transformer.training.train_utils_lm import _autocast
from polar_transformer.training.lm_data import DATASETS, load_tokenizer, load_lm_datasets, make_dataloaders, make_pg19_dataloaders
from polar_transformer.training.presets import PRESETS, make_args, build_language_model
from polar_transformer.utils import count_parameters, seed_everything
from visualization import plot_training_progress_lm


def parse_overrides(pairs):
    out = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        try:
            out[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            out[key] = value
    return out


def write_metrics(path, header, history, test=None):
    """Per-epoch train loss, validation loss/perplexity and time, plus the test result once known."""
    lines = [f"# {header}", f"{'epoch':>5} {'train_loss':>10} {'val_loss':>9} {'val_ppl':>9} {'time_s':>7}"]
    for i, (tl, vl, vp, t) in enumerate(zip(history["train_loss"], history["val_loss"], history["val_ppl"],
                                            history["epoch_times"])):
        lines.append(f"{i + 1:>5} {tl:>10.4f} {vl:>9.4f} {vp:>9.2f} {t:>7.0f}")
    if test is not None:
        lines.append(f"test_loss {test[0]:.4f}  test_ppl {test[1]:.2f}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


DEFAULT_OUT_DIR = os.environ.get("DKA_RUNS_DIR", "runs")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=DATASETS, required=True)
    p.add_argument("--preset", choices=sorted(PRESETS), required=True)
    p.add_argument("--epochs", type=int, default=None, help="default: the preset's train_epochs, else 15")
    p.add_argument("--batch-size", type=int, default=None, help="sequences per micro-batch; default: the preset's "
                   "train_batch_size, else 16")
    p.add_argument("--grad-accum", type=int, default=None, help="micro-batches (of --batch-size sequences) per optimizer "
                   "step; default: the preset's train_grad_accum, else 1")
    p.add_argument("--lr", type=float, default=None, help="default: the preset's train_lr, else 1e-3")
    p.add_argument("--compile", action="store_true", help="torch.compile the backbone (needs Triton; ~1.8x faster RFA)")
    p.add_argument("--grad-checkpointing", action="store_true", help="trade ~30%% speed for much less memory")
    p.add_argument("--bf16", action="store_true", help="bf16 autocast for training and validation (default: the "
                   "preset's train_bf16; matmuls in bf16; "
                   "positions, phases, the residual's cross term and the elementwise kernels stay float32)")
    p.add_argument("--tf32", action="store_true", help="TF32 tensor cores for float32 matmuls")
    p.add_argument("--kernel", choices=("explicit", "flex", "triton"), default=None, help="how attention is computed; flex = "
                   "fused kernels, weights never materialized (DKA, RFA: FlexAttention; baselines: flash / memory-efficient "
                   "attention, FlexAttention with a distance bias or null slot); triton = the fused kernels of the lean "
                   "DKA and RFA (flat precision, exponential weight), the others as with flex; needs CUDA; the Polar Transformer "
                   "runs through scaled_dot_product_attention with either; default explicit")
    p.add_argument("--small-embed-init", action="store_true", help="embedding init std 0.02 instead of the published "
                   "N(0,1) (default: the preset's train_embed_init_std)")
    p.add_argument("--max-steps", type=int, default=None, help="limit train/eval batches per epoch (quick tests)")
    p.add_argument("--max-tokens", type=float, default=None,
                   help="PG-19: train on this many tokens (e.g. 2e9), a fixed random subset of the blocks, "
                        "split into --epochs parts; default the preset's train_max_tokens, else one full pass (3.07B)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override fields of args")
    p.add_argument("--init-from", default=None, help="start from the weights of a trained run (run name in "
                   "<out-dir>/<dataset>, run directory or .pt; new parameters keep their init); default: the "
                   "preset's init_from")
    p.add_argument("--resume", default=None, help="resume.pt of an unfinished run (continues in its directory)")
    p.add_argument("--name", default=None, help="run directory name (default <backbone>__<preset>)")
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--data-dir", default="datasets")
    p.add_argument("--num-proc", type=int, default=4, help="processes for tokenization")
    p.add_argument("--seed", type=int, default=None, help="default: the preset's train_seed, else 2025")
    p.add_argument("--gpu", type=int, default=0)
    cli = p.parse_args()

    device = torch.device(f"cuda:{cli.gpu}" if torch.cuda.is_available() else "cpu")
    overrides = parse_overrides(cli.set)
    if cli.kernel is not None:
        overrides["dka_kernel"] = cli.kernel
    batch_size = cli.batch_size or PRESETS[cli.preset].get("train_batch_size") or 16
    args = make_args(cli.preset, device=device, batch_size=batch_size, grad_checkpointing=cli.grad_checkpointing,
                     **overrides)
    seed_everything(cli.seed if cli.seed is not None else getattr(args, "train_seed", 2025))
    args.bf16 = cli.bf16 or getattr(args, "train_bf16", False)
    args.grad_accum = cli.grad_accum or getattr(args, "train_grad_accum", None) or 1
    if cli.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    # presets may carry their own schedule (fine-tunes from a trained run); the command line takes precedence
    epochs = cli.epochs or getattr(args, "train_epochs", None) or 15
    lr = cli.lr or getattr(args, "train_lr", None) or 1e-3
    init_from = cli.init_from or getattr(args, "init_from", None)
    max_tokens = cli.max_tokens or getattr(args, "train_max_tokens", None)

    # --- Data ---
    tokenizer = load_tokenizer()
    if cli.dataset == "pg19":   # one pass over the books (or --max-tokens of them), split into --epochs parts
        loaders = make_pg19_dataloaders(tokenizer, args.seq_len, args.batch_size, epochs, cli.data_dir,
                                        max_tokens=max_tokens)
    elif max_tokens is not None:
        raise ValueError("--max-tokens applies to --dataset pg19 only")
    else:
        lm_datasets = load_lm_datasets(cli.dataset, tokenizer, block_size=args.seq_len, root=cli.data_dir,
                                       num_proc=cli.num_proc)
        loaders = make_dataloaders(lm_datasets, tokenizer, args.batch_size)
    if cli.max_steps:
        from itertools import islice
        loaders = {k: list(islice(v, cli.max_steps)) for k, v in loaders.items()}
    print({k: len(v) for k, v in loaders.items()}, "batches per split")

    # --- Model, optimizer, schedule ---
    embed_init_std = 0.02 if cli.small_embed_init else getattr(args, "train_embed_init_std", None)
    model = build_language_model(args, embed_init_std=embed_init_std).to(device)
    print(f"{cli.preset}: {type(model.backbone).__name__}, {count_parameters(model):,} parameters")
    if cli.kernel not in (None, "explicit"):
        from polar_transformer import MultiheadIsotropicDKA, MultiheadIsotropicRFA
        from polar_transformer.model.baselines import MultiHeadAttentionLayer
        kinds = (MultiheadIsotropicDKA, MultiheadIsotropicRFA, MultiHeadAttentionLayer, MultiheadPolarAttention)
        if not any(isinstance(m, kinds) for m in model.modules()):
            raise ValueError("--kernel applies to DKA, RFA, Polar and the baselines only")
    if init_from and not cli.resume:
        path = init_from
        if not path.endswith(".pt"):
            if not os.path.isdir(path):
                runs = sorted(glob.glob(os.path.join(cli.out_dir, cli.dataset, f"{init_from}__*")))
                if not runs:
                    raise FileNotFoundError(f"--init-from {init_from}: no run in {os.path.join(cli.out_dir, cli.dataset)}")
                path = runs[-1]
            path = max(glob.glob(os.path.join(path, "lm_epoch_*.pt")),
                       key=lambda f: int(f.rsplit("_", 1)[1].split(".")[0]))
        state = torch.load(path, map_location=device, weights_only=False)["model_state_dict"]
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected:
            raise ValueError(f"--init-from {path}: parameters not in this model: {unexpected}")
        print(f"Initialized from {path}; new parameters: {missing}")
    if cli.compile and getattr(args, "train_compile", True):        # a preset can turn compilation off
        model.backbone.compile()  # in place, so checkpoint keys are unchanged (first steps include compile time)

    decay_scale = getattr(args, "train_decay_lr_scale", None)          # the learned decay at a smaller learning rate
    if decay_scale:
        decay = [p for n, p in model.named_parameters() if n.endswith("decay_beta")]
        rest = [p for n, p in model.named_parameters() if not n.endswith("decay_beta")]
        groups, max_lr = [{"params": rest}, {"params": decay, "lr": lr * decay_scale}], [lr, lr * decay_scale]
    else:
        groups, max_lr = model.parameters(), lr
    weight_decay = getattr(args, "train_weight_decay", 0.0)
    if weight_decay:   # AdamW (GPT-3 recipe): decay the matrices and embeddings, not biases, norms or per-head scalars
        if decay_scale:
            raise ValueError("train_weight_decay with train_decay_lr_scale is not supported")
        params = [p for p in model.parameters() if p.requires_grad]
        groups = [{"params": [p for p in params if p.dim() >= 2], "weight_decay": weight_decay},
                  {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}]
        optimizer = torch.optim.AdamW(groups, lr=lr, betas=getattr(args, "train_betas", (0.9, 0.95)), eps=1e-8)
    else:
        optimizer = torch.optim.Adam(groups, lr=lr, betas=(0.9, 0.999), eps=1e-8)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=max_lr, epochs=epochs, steps_per_epoch=-(-len(loaders["train"]) // args.grad_accum) + 2,
        pct_start=0.05, anneal_strategy="cos", div_factor=25.0, final_div_factor=1000.0)

    history = {"loss": [], "train_loss": [], "val_loss": [], "val_ppl": [], "epoch_times": []}
    start_epoch = 0
    if cli.resume:
        ckpt = torch.load(cli.resume, map_location=device, weights_only=False)
        if "optimizer_state_dict" not in ckpt:
            raise ValueError(f"{cli.resume} holds only model weights; resume from the run's resume.pt")
        if ckpt.get("total_epochs", epochs) != epochs:
            raise ValueError(f"Checkpoint is from a {ckpt['total_epochs']}-epoch run; resume with --epochs "
                             f"{ckpt['total_epochs']} (the one-cycle LR schedule cannot be extended).")
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        history, start_epoch = ckpt["history"], ckpt["epoch"] + 1
        if hasattr(getattr(loaders["train"], "sampler", None), "part"):   # PG-19: continue with the next part
            loaders["train"].sampler.part = start_epoch
        print(f"Resumed from {cli.resume} at epoch {start_epoch}")

    if cli.resume:
        run_dir = os.path.dirname(os.path.abspath(cli.resume))
    else:
        name = cli.name or f"{type(model.backbone).__name__}__{cli.preset}"
        run_dir = os.path.join(cli.out_dir, cli.dataset, f"{name}__{datetime.date.today()}")
    os.makedirs(run_dir, exist_ok=True)
    args.run_dir = run_dir
    metrics_path = os.path.join(run_dir, "metrics.txt")
    resume_path = os.path.join(run_dir, "resume.pt")
    header = f"{cli.dataset} {cli.preset} | python train_lm.py {' '.join(sys.argv[1:])}"

    # --- Training ---
    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        _, history = single_epoch_lm(model, loaders["train"], history, optimizer, args, scheduler=scheduler)
        history["epoch_times"].append(time.time() - t0)
        n_train = len(loaders["train"])
        history.setdefault("train_loss", []).append(sum(history["loss"][-n_train:]) / n_train)

        val_loss, val_ppl = evaluate_lm(model, loaders["validation"], args)
        history["val_loss"].append(val_loss)
        history["val_ppl"].append(val_ppl)
        print(f"Epoch {epoch + 1}/{epochs} | train loss {history['train_loss'][-1]:.4f} | "
              f"val loss {val_loss:.4f} | val ppl {val_ppl:.2f} | {history['epoch_times'][-1]:.0f}s")

        ckpt = {"epoch": epoch, "total_epochs": epochs, "model_state_dict": model.state_dict(),
                "history": history, "args": args}
        torch.save(ckpt, os.path.join(run_dir, f"lm_epoch_{epoch + 1}.pt"))
        for old in sorted(glob.glob(os.path.join(run_dir, "lm_epoch_*.pt")), key=os.path.getmtime)[:-2]:
            os.remove(old)  # keep the two most recent epochs
        if epoch + 1 < epochs:  # written to a temporary file first, so a crash never leaves a broken resume.pt
            torch.save({**ckpt, "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict()}, resume_path + ".tmp")
            os.replace(resume_path + ".tmp", resume_path)
        elif os.path.exists(resume_path):
            os.remove(resume_path)
        plot_training_progress_lm(history, epoch, run_dir)
        write_metrics(metrics_path, header, history)
        if any(isinstance(m, MultiheadPolarAttention) for m in model.modules()):
            ids = next(iter(loaders["validation"]))["input_ids"][:4].to(device)
            with _autocast(args):
                report = format_polar_diagnostics(polar_diagnostics(model, ids), f"epoch {epoch + 1}")
            with open(os.path.join(run_dir, "polar_diag.txt"), "a") as f:
                f.write(report + "\n\n")
        if getattr(args, "train_stop_after", None):                    # a short (diagnostic) run: one partial epoch
            break

    test_loss, test_ppl = evaluate_lm(model, loaders["test"], args)
    print(f"Test | avg NLL {test_loss:.4f} | PPL {test_ppl:.2f}")
    write_metrics(metrics_path, header, history, test=(test_loss, test_ppl))


if __name__ == "__main__":
    main()
