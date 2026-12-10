import contextlib
import copy
import math
import os

import torch
import torch.nn as nn
from tqdm import tqdm

##########################################################################################
##########################################################################################

# Per-head RFA/DKA parameters logged to `history` (output-dict key -> history key); keys a layer does not
# return are skipped (tau is RFA only; prior_weight c_h, zeta and the mean step are DKA only)
_RFA_LOG_KEYS = {"mu_v": "mu", "sigma_sq_v": "sigma", "sigma_tilde_sq_v": "sigma_tilde",
                 "eta_sq_v": "eta", "gamma_sq_v": "gamma", "tau": "tau", "nu_over_d": "nu_over_d",
                 "prior_weight": "prior_weight", "zeta": "zeta", "saturation": "saturation",
                 "step_mean": "step", "v_inf_all": "v_inf_all", "v_inf_test_all": "v_inf_test_all", "b_all": "b_all"}
_POLAR_LOG_KEYS = ("rho_sq", "eta_sq", "c_r", "c_t", "nu_t", "share_r", "share_t")   # Polar: history['polar_<key>'], [n_blocks, H]
_PER_BLOCK_KEYS = ("prior_weight", "zeta", "saturation", "step_mean", "v_inf_all", "v_inf_test_all", "b_all")   # logged for every block, [n_blocks, H]; the rest last block, [H]


def _autocast(args):
    """bf16 autocast on the GPU when args.bf16 (train_lm --bf16); otherwise a no-op (the published runs are float32)."""
    if getattr(args, "bf16", False) and torch.cuda.is_available():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


NAN_PATIENCE = 200          # single_epoch_lm stops after this many consecutive non-finite training losses


def single_epoch_lm(model, train_loader, history, optimizer, args, scheduler=None, log_every=100):
    """
    One epoch of next-token language-model training (RFA or baseline backbone).
    args.grad_accum micro-batches (default 1) make one optimizer step; the gradient is their mean.
    args.train_stop_after: stop after this many micro-batches (the schedule is the full run's). args.train_diagnose:
    log every step, with the gradient norm and that of the learned decay, and at the first non-finite loss or gradient
    save the state before the step and the batch to <args.run_dir>/diagnose_dump.pt and stop.
    Appends the loss of every micro-batch to history['loss'], and for RFA/DKA models, every `log_every`
    steps, the per-head parameters of the last block (history['mu'], ['sigma'], ..., [H] arrays as the
    plotting code expects); for DKA also c_h, zeta and the mean step of every block (history['prior_weight'],
    ['zeta'], ['step'], [n_blocks, H] arrays).
    """
    model.train()
    output_dict = None
    accum = getattr(args, "grad_accum", 1)          # micro-batches per optimizer step (gradient accumulation)

    pbar = tqdm(train_loader, desc="Training", leave=False, mininterval=5.0)
    optimizer.zero_grad()
    bad = 0                                         # consecutive non-finite losses
    diagnose = getattr(args, "train_diagnose", False)
    stop_after = getattr(args, "train_stop_after", None)
    if diagnose:
        log_every = 1
        decay = [p for n, p in model.named_parameters() if n.endswith("decay_beta")]
        prev = None
    for it, batch in enumerate(pbar):
        if stop_after is not None and it >= stop_after:
            break
        input_ids = batch["input_ids"].to(args.device)
        labels = batch["labels"].to(args.device)
        if diagnose:                                # the state before this step, to replay a failing one
            prev = ({k: v.detach().clone() for k, v in model.state_dict().items()},
                    copy.deepcopy(optimizer.state_dict()), scheduler.state_dict() if scheduler else None)

        with _autocast(args):
            loss, output_dict = model.loss(input_ids, labels, causal=True)
        (loss / accum).backward()
        if (it + 1) % accum == 0 or it + 1 == len(train_loader):
            if diagnose:
                g_decay = torch.sqrt(sum(p.grad.float().pow(2).sum() for p in decay if p.grad is not None)).item() \
                    if decay else float("nan")
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            if diagnose:
                history.setdefault("grad_norm", []).append(grad_norm.item())
                history.setdefault("grad_norm_decay", []).append(g_decay)
                if not (math.isfinite(loss.item()) and math.isfinite(grad_norm.item())):
                    path = os.path.join(getattr(args, "run_dir", "."), "diagnose_dump.pt")
                    torch.save({"step": it, "model": prev[0], "optimizer": prev[1], "scheduler": prev[2],
                                "batch": {k: v.cpu() for k, v in batch.items()}, "history": history,
                                "loss": loss.item(), "grad_norm": grad_norm.item()}, path)
                    raise FloatingPointError(f"non-finite loss {loss.item()} / gradient norm {grad_norm.item()} at "
                                             f"step {it}; the state before it is in {path}")
            optimizer.step()
            optimizer.zero_grad()
            if scheduler:
                scheduler.step()

        history['loss'].append(loss.item())
        bad = bad + 1 if not math.isfinite(history['loss'][-1]) else 0
        if bad >= NAN_PATIENCE:                     # a diverged run: stop instead of training on NaN for hours
            raise FloatingPointError(f"training loss non-finite for {bad} consecutive steps (step {it})")
        if it % 100 == 0:
            pbar.set_postfix({"loss": f"{history['loss'][-1]:.4f}"})

        # Backbone returns one info dict per block; the notebooks' RFATransformerNetwork only the last one
        infos = output_dict if isinstance(output_dict, list) else [output_dict]
        if it % log_every == 0 and isinstance(infos[-1], dict) and "mu_v" in infos[-1]:
            for key, hist_key in _RFA_LOG_KEYS.items():
                if key not in infos[-1]:
                    continue
                if key in _PER_BLOCK_KEYS:
                    value = torch.stack([info[key].detach() for info in infos])
                else:
                    value = infos[-1][key].detach()
                history.setdefault(hist_key, []).append(value.cpu().numpy())
        if it % log_every == 0 and isinstance(infos[-1], dict) and "rho_sq" in infos[-1]:
            for key in _POLAR_LOG_KEYS:
                if key in infos[-1]:
                    value = torch.stack([info[key].detach().float() for info in infos])
                    history.setdefault(f"polar_{key}", []).append(value.cpu().numpy())

    return output_dict, history

##########################################################################################
##########################################################################################

@torch.no_grad()
def evaluate_lm(model, loader, args):
    """Token-weighted mean next-token loss and perplexity over `loader`: (avg_nll, ppl)."""
    model.eval()
    total_nll, total_tokens = 0.0, 0
    for batch in loader:
        input_ids = batch["input_ids"].to(args.device)
        labels = batch["labels"].to(args.device)
        with _autocast(args):
            loss, _ = model.loss(input_ids, labels, causal=True)
        n = (labels[:, 1:] != -100).sum().item()
        total_nll += loss.item() * n
        total_tokens += n
    avg_nll = total_nll / total_tokens
    return avg_nll, math.exp(avg_nll)
