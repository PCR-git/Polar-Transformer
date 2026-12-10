"""Multi-query associative recall (MQAR) after fine-tuning: can a pretrained LM, taught the task at the training
length, recall key-value bindings across longer gaps?

Each sequence holds N key-value pairs, a gap of filler text, then the N keys again in a random order, each followed
by its value (teacher forcing, as in Zoology / Arora et al. 2023):
    [prefix filler] k1 v1 k2 v2 ... kN vN [gap filler] k_p1 v_p1 k_p2 v_p2 ... k_pN v_pN
Keys and values are drawn per sequence from two disjoint fixed sets of GPT-2 tokens, so a binding exists only in
the context. The loss and accuracy are on the values of the query block only.

Fine-tuning uses sequences of the training length (512) with N drawn from --train-pairs and the gap uniform over
what is left; filler comes from WikiText-103 validation. Evaluation uses test-split filler, a 16-token prefix and
gaps from GAPS (beyond 512 is extrapolation), at each N of --eval-pairs; it runs before fine-tuning (zero-shot) and
after. ":swa" after the run directory evaluates with a 512-token sliding window (as eval_retrieval.py); fine-tuning
is unaffected, since its sequences fit in the window.

usage: python evals/finetune_mqar.py <out.txt> <name=run_dir[:swa]> [...] [--steps 2000] [--lr 1e-4] [--batch-size 16]
           [--train-pairs 4,8,16,32] [--eval-pairs 8,32] [--trials 128] [--scratch] [--save]
           [--task mqar|update|hop] [--all-gaps]
--scratch trains the same architecture from random initialization instead of the checkpoint; --save writes the
fine-tuned weights to <run_dir>/mqar_<N>steps.pt.

Probes of a lag-invariant (static) retrieval head, fine-tuned and evaluated on the task itself:
  --task update  every key is rebound after --inner-gap filler tokens (default 64) and the answer is the latest value
                 (the superseded value's rate is reported too); with the gap beyond 512 both bindings are out of the
                 window, and with --inner-gap beyond 512 too the two are never in one window, so only a recency
                 preference beyond the window separates them (fine-tuning keeps the inner gap within 512)
  --task hop     two lookups: k -> m, then m -> v (both blocks beyond the window at gaps > 512)
  --all-gaps     every gap at every N (load: 64-120 pairs beyond the window)
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_ROOT, _os.path.join(_ROOT, "evals")]   # run from the repo root: python evals/finetune_mqar.py
import math
import os
import sys
import time
import torch
import eval_eviction as ev
from polar_transformer.attention import MultiheadIsotropicRFA
from polar_transformer.dka_attention import MultiheadIsotropicDKA
from polar_transformer.model.baselines import MultiHeadAttentionLayer
from polar_transformer.training.lm_data import load_tokenizer
from polar_transformer.training.presets import build_language_model
from polar_transformer.utils import seed_everything
from eval_extrapolation import test_blocks

GAPS = (0, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048, 3072)
SEQ_LEN, PREFIX, N_SYMBOLS = 512, 16, 512


INNER_GAP = 64       # update / hop: filler between the first two blocks at evaluation (the gap is the second one); --inner-gap
N_BLOCKS = {"mqar": 1, "update": 2, "hop": 2}   # pair blocks before the query block


def symbol_sets(seed=0):
    """Three disjoint sets of N_SYMBOLS token ids (keys, values, the middle symbols of --task hop) from the common
    part of the GPT-2 vocabulary; keys and values are those of the original two-set draw."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randperm(20000 - 256, generator=g)[:3 * N_SYMBOLS] + 256
    return ids[:N_SYMBOLS], ids[N_SYMBOLS:2 * N_SYMBOLS], ids[2 * N_SYMBOLS:]


def _pairs(a, b):
    return torch.stack([a, b], 1).flatten()


def make_sequence(stream, syms, n_pairs, gaps, prefix, g, task="mqar"):
    """(input_ids [L], labels [L], stale [L]): labels = -100 except at the values of the query block; stale holds the
    superseded value there (--task update; -100 otherwise). gaps: the filler after each pair block.
    mqar:   [prefix] k v ... [gap] q-block
    update: [prefix] k v ... [gap0] k v' ... (every key rebound, new order) [gap1] q-block, answer v'
    hop:    [prefix] k m ... [gap0] m v ... (new order) [gap1] q-block k v, answer v (two lookups)"""
    keys, vals, mids = syms
    if task == "mqar":   # the original draw order: the same sequences as before the other tasks existed
        kv = torch.randperm(N_SYMBOLS, generator=g)[:n_pairs], torch.randperm(N_SYMBOLS, generator=g)[:n_pairs]
        k, v = keys[kv[0]], vals[kv[1]]
        blocks, stale = [_pairs(k, v)], None
    else:
        k = keys[torch.randperm(N_SYMBOLS, generator=g)[:n_pairs]]
        vv = vals[torch.randperm(N_SYMBOLS, generator=g)[:2 * n_pairs]]
        p2 = torch.randperm(n_pairs, generator=g)
        if task == "update":
            v, stale = vv[n_pairs:], vv[:n_pairs]
            blocks = [_pairs(k, stale), _pairs(k[p2], v[p2])]
        else:
            m, v, stale = mids[torch.randperm(N_SYMBOLS, generator=g)[:n_pairs]], vv[:n_pairs], None
            blocks = [_pairs(k, m), _pairs(m[p2], v[p2])]
    perm = torch.randperm(n_pairs, generator=g)
    query = _pairs(k[perm], v[perm])
    o = int(torch.randint(0, len(stream) - prefix - sum(gaps) - 1, (1,), generator=g))
    filler = stream[o:o + prefix + sum(gaps)]
    parts, c = [filler[:prefix]], prefix
    for block, gap in zip(blocks, gaps):
        parts += [block, filler[c:c + gap]]
        c += gap
    x = torch.cat(parts + [query])
    labels, st = torch.full_like(x, -100), torch.full_like(x, -100)
    labels[-2 * n_pairs + 1::2] = x[-2 * n_pairs + 1::2]              # the values of the query block
    if stale is not None:
        st[-2 * n_pairs + 1::2] = stale[perm]
    return x, labels, st


def train_batch(stream, syms, train_pairs, batch_size, g, task="mqar"):
    xs, ys = [], []
    for _ in range(batch_size):
        n = train_pairs[int(torch.randint(len(train_pairs), (1,), generator=g))]
        free = SEQ_LEN - 2 * n * (N_BLOCKS[task] + 1)
        if task == "mqar":
            prefix = int(torch.randint(0, free + 1, (1,), generator=g))  # gap uniform over 0..free
            gaps = [free - prefix]
        else:   # prefix and gaps a uniform split of the free length
            cuts = torch.randint(0, free + 1, (2,), generator=g).sort().values.tolist()
            prefix, gaps = cuts[0], [cuts[1] - cuts[0], free - cuts[1]]
        x, y, _ = make_sequence(stream, syms, n, gaps, prefix, g, task)
        xs.append(x)
        ys.append(y)
    return torch.stack(xs), torch.stack(ys)


def eval_gaps(n, task="mqar", all_gaps=False):
    """Gaps evaluated at n pairs: every gap for n <= 32 or all_gaps (beyond 512 is extrapolation); for more pairs
    only the gaps whose sequence fits in the training length (the within-window test at high load)."""
    used = PREFIX + 2 * n * (N_BLOCKS[task] + 1) + (INNER_GAP if N_BLOCKS[task] > 1 else 0)
    return [gap for gap in GAPS if n <= 32 or all_gaps or used + gap <= SEQ_LEN]


@torch.no_grad()
def evaluate(model, stream, syms, eval_pairs, trials, swa, dev, task="mqar", all_gaps=False, max_tokens=4096):
    """{(n_pairs, gap): (accuracy, mean probability of the value, mean cross-entropy of the value in nats, fraction
    predicting the superseded value (update; 0 otherwise))} on the query values."""
    model.eval()
    ev.CUT.update(policy="uniform" if swa else None, W=512, kept=[])
    out = {}
    for n in eval_pairs:
        for gap in eval_gaps(n, task, all_gaps):
            g = torch.Generator().manual_seed(1000 + 7 * n + gap)    # the same sequences for every model
            gaps = [gap] if task == "mqar" else [INNER_GAP, gap]
            correct = prob = nll = stale = count = 0
            batch = max(1, max_tokens // (PREFIX + sum(gaps) + 2 * n * (N_BLOCKS[task] + 1)))   # logits dominate
            for b0 in range(0, trials, batch):
                xs, ys, ss = zip(*(make_sequence(stream, syms, n, gaps, PREFIX, g, task)
                                   for _ in range(min(batch, trials - b0))))
                x, y, s = torch.stack(xs).to(dev), torch.stack(ys).to(dev), torch.stack(ss).to(dev)
                logits, _ = model(x)
                pred_pos = (y[:, 1:] != -100)                        # logits at t predict token t + 1
                lg, tgt = logits[:, :-1][pred_pos].float(), y[:, 1:][pred_pos]
                correct += int((lg.argmax(-1) == tgt).sum())
                stale += int((lg.argmax(-1) == s[:, 1:][pred_pos]).sum())
                logp = lg.log_softmax(-1).gather(1, tgt[:, None])
                prob += float(logp.exp().sum())
                nll -= float(logp.sum())
                count += tgt.numel()
            out[n, gap] = (correct / count, prob / count, nll / count, stale / count)
    ev.CUT.update(policy=None)
    model.train()
    return out


def format_table(name, stage, res, eval_pairs, scale=100.0, fmt=".1f"):
    """One row per n; cells not evaluated (eval_gaps) shown as --."""
    lines = []
    for n in eval_pairs:
        lines.append(f"{name:<12}{stage:<8}N={n:<4}" + "".join(
            f"{scale * res[n, gap]:>7{fmt}}" if (n, gap) in res else f"{'--':>7}" for gap in GAPS))
    return lines


def main():
    global INNER_GAP
    argv = sys.argv[1:]
    opt = {"--steps": "2000", "--lr": "1e-4", "--batch-size": "16", "--train-pairs": "4,8,16,32",
           "--eval-pairs": "8,32", "--trials": "128", "--task": "mqar", "--inner-gap": str(INNER_GAP)}
    flags = {f: f in argv for f in ("--scratch", "--save", "--all-gaps")}
    argv = [a for a in argv if a not in flags]
    for k in list(opt):
        if k in argv:
            j = argv.index(k)
            opt[k] = argv[j + 1]
            del argv[j:j + 2]
    out_path, runs = argv[0], [a.split("=", 1) for a in argv[1:]]
    steps, lr, bs = int(opt["--steps"]), float(opt["--lr"]), int(opt["--batch-size"])
    train_pairs = [int(x) for x in opt["--train-pairs"].split(",")]
    eval_pairs = [int(x) for x in opt["--eval-pairs"].split(",")]
    trials, task, all_gaps = int(opt["--trials"]), opt["--task"], flags["--all-gaps"]
    INNER_GAP = int(opt["--inner-gap"])
    assert task in N_BLOCKS, task
    dev = torch.device("cuda")

    tok = load_tokenizer()
    train_stream = test_blocks("wikitext103", tok, SEQ_LEN, "datasets", 4, split="validation").flatten()
    test_stream = test_blocks("wikitext103", tok, SEQ_LEN, "datasets", 4).flatten()
    syms = symbol_sets()

    hdr = f"{'model':<12}{'stage':<8}{'pairs':<6}" + "".join(f"{g:>7}" for g in GAPS)
    lines = [f"{'MQAR' if task == 'mqar' else f'MQAR --task {task} (inner gap {INNER_GAP})'} accuracy (%) on query "
             f"values vs gap; fine-tuned {steps} steps x {bs} sequences of {SEQ_LEN} tokens, N in {train_pairs}, "
             f"lr {lr}{', from scratch' if flags['--scratch'] else ''}; {trials} test sequences per cell", hdr]
    print("\n".join(lines), flush=True)
    prob_lines = ["", "mean probability of the correct value (final)", hdr]
    nll_lines = ["", "mean cross-entropy of the correct value, nats (final; before fine-tuning in the 'before' rows)",
                 hdr]
    stale_lines = ["", "predicting the superseded value (%, final)", hdr] if task == "update" else []
    for name, path in runs:
        swa = path.endswith(":swa")
        path = path[:-4] if swa else path
        ckpt = torch.load(ev.latest(path), map_location="cpu", weights_only=False)
        args = ckpt["args"]
        args.device = dev
        seed_everything(2025)
        model = build_language_model(args).to(dev)
        if not flags["--scratch"]:
            # checkpoints older than a config-derived buffer (e.g. forcing_mask) keep the freshly built value
            res = model.load_state_dict(ckpt["model_state_dict"], strict=False)
            params = dict(model.named_parameters())
            assert not res.unexpected_keys and not [k for k in res.missing_keys if k in params], res
        for m in model.modules():
            if isinstance(m, (MultiheadIsotropicDKA, MultiheadIsotropicRFA, MultiHeadAttentionLayer)):
                m.register_forward_pre_hook(lambda mod, inp: ev.CUT.update(layer=mod))

        res0 = evaluate(model, test_stream, syms, eval_pairs, trials, swa, dev, task, all_gaps)
        rows = format_table(name, "before", {k: v[0] for k, v in res0.items()}, eval_pairs)
        lines += rows
        nll_lines += format_table(name, "before", {k: v[2] for k, v in res0.items()}, eval_pairs, 1.0, ".3f")
        print("\n".join(rows), flush=True)

        opt_ = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
        warm = max(1, steps // 20)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt_, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
        g = torch.Generator().manual_seed(2025)
        model.backbone.compile()                                      # fixed training shapes (~20x faster DKA)
        model.train()
        t0, run_loss = time.time(), 0.0
        for step in range(steps):
            x, y = train_batch(train_stream, syms, train_pairs, bs, g, task)
            loss, _ = model.loss(x.to(dev), y.to(dev), causal=True)
            opt_.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt_.step()
            sched.step()
            run_loss += loss.item()
            if (step + 1) % 100 == 0:
                print(f"  {name} step {step + 1}/{steps}  loss {run_loss / 100:.3f}  {time.time() - t0:.0f}s",
                      flush=True)
                run_loss = 0.0

        model.backbone._compiled_call_impl = None                     # eager again for the varying eval lengths
        res = evaluate(model, test_stream, syms, eval_pairs, trials, swa, dev, task, all_gaps)
        rows = format_table(name, "after", {k: v[0] for k, v in res.items()}, eval_pairs)
        lines += rows
        prob_lines += format_table(name, "after", {k: v[1] for k, v in res.items()}, eval_pairs, 1.0, ".3f")
        nll_lines += format_table(name, "after", {k: v[2] for k, v in res.items()}, eval_pairs, 1.0, ".3f")
        if stale_lines:
            stale_lines += format_table(name, "after", {k: v[3] for k, v in res.items()}, eval_pairs)
            rows += stale_lines[-len(eval_pairs):]
        print("\n".join(rows), flush=True)
        if flags["--save"]:
            torch.save({"model_state_dict": model.state_dict(), "args": args},
                       os.path.join(path, f"mqar_{steps}steps{'_scratch' if flags['--scratch'] else ''}.pt"))
        del model, opt_
        torch.cuda.empty_cache()
        with open(out_path, "w") as f:                                # rewritten after every model
            f.write("\n".join(lines + stale_lines + prob_lines + nll_lines) + "\n")


if __name__ == "__main__":
    main()
