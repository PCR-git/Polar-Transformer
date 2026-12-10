"""
Checks of the Polar Transformer inside the language model: the presets build the intended configurations, P1.nl.off is
the QK-norm baseline model B1.nl.qkn exactly, query chunking and a checkpoint round trip leave the outputs unchanged,
training logs the per-head scalars and the diagnostics are well formed, a short training run lowers the loss, and on
CUDA torch.compile matches eager and bf16 autocast stays finite; the SDPA kernel (--kernel flex) equals the explicit model.

    python tests/test_polar_integration.py
"""

import math
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from polar_transformer import MultiheadPolarAttention, PolarConfig
from polar_transformer.model.baselines import MultiHeadAttentionLayer
from polar_transformer.polar_diagnostics import polar_diagnostics, format_polar_diagnostics, position_bins
from polar_transformer.training import single_epoch_lm
from polar_transformer.training.presets import make_args, build_language_model, PRESETS

SMALL = dict(num_blocks=2, d_e=64, d_k_total=64, d_v_total=64, n_heads=4, vocab_size=101, seq_len=32)


def small_model(preset, seed=0, **kw):
    torch.manual_seed(seed)
    args = make_args(preset, device="cpu", **SMALL, **kw)
    return build_language_model(args, embed_init_std=0.02), args


def tokens(B=2, N=32, seed=1):
    return torch.randint(0, SMALL["vocab_size"], (B, N), generator=torch.Generator().manual_seed(seed))


def test_presets_build_the_intended_layers():
    """Each P1.nl preset builds Polar layers whose PolarConfig carries its flags; .nopre drops the attention pre-norm
    only; P1.nl.off has the parameter count of B1.nl.qkn, and P1.nl adds exactly the per-head scalars."""
    expect = {"P1.nl": {}, "P1.nl.st": dict(weight="student_t"), "P1.nl.noeta": dict(key_magnitude=False),
              "P1.nl.norot": dict(rotate_values=False), "P1.nl.add": dict(step="add"),
              "P1.nl.fixed": dict(shares="fixed"),
              "P1.nl.off": dict(key_magnitude=False, rotate_values=False, step="add"), "P1.nl.nopre": {}}
    for preset, fields in expect.items():
        model, _ = small_model(preset)
        cfg = model.backbone.blocks[0].attn.config
        assert isinstance(cfg, PolarConfig) and cfg.head_dim == 16 and cfg.rope == "rope", preset
        for k, v in dict(PolarConfig(d_model=64, n_heads=4, head_dim=16).__dict__, **fields).items():
            assert getattr(cfg, k) == v, (preset, k)
        for b in model.backbone.blocks:
            assert (b.norm1 is None) == (preset == "P1.nl.nopre") and b.norm2 is not None
    n = lambda m: sum(p.numel() for p in m.parameters())
    assert n(small_model("P1.nl.off")[0]) == n(small_model("B1.nl.qkn")[0])
    assert n(small_model("P1.nl")[0]) - n(small_model("P1.nl.off")[0]) == 3 * 4 * 2      # eta, c_r, c_t (both have rho)
    assert all(k.startswith("P1.nl") or not PRESETS[k].get("attention_type") == "polar" for k in PRESETS)


def test_off_is_the_qk_norm_baseline_model():
    """P1.nl.off with the weights of B1.nl.qkn (the layer's frequencies at -theta, its gain matching the baseline's) gives
    the same logits and loss (float64; up to the baseline's 1e-6 under its norms)."""
    polar, _ = small_model("P1.nl.off")
    base, _ = small_model("B1.nl.qkn", seed=1)
    polar, base = polar.double(), base.double()
    names = {"query_projection": "W_q", "key_projection": "W_k", "value_projection": "W_v", "output_projection": "W_o"}
    state = {}
    for k, v in base.state_dict().items():
        if k.endswith(("rope.theta", "log_qk_gain")):        # set on the Polar side below
            continue
        for old, new in names.items():
            k = k.replace(f"attn.{old}.", f"attn.{new}.")
        state[k] = v
    missing, unexpected = polar.load_state_dict(state, strict=False)
    assert not unexpected and all(k.endswith(("omega", "log_rho_sq")) for k in missing), (missing, unexpected)
    with torch.no_grad():
        for b_polar, b_base in zip(polar.backbone.blocks, base.backbone.blocks):
            hd = b_polar.attn.config.head_dim
            b_polar.attn.omega.copy_(-b_base.attn.rope.theta.double().expand_as(b_polar.attn.omega))
            b_polar.attn.log_rho_sq.copy_(torch.log(2 / (hd * torch.exp(b_base.attn.log_qk_gain).view(-1))))
    ids = tokens()
    lp, lb = polar.loss(ids)[0], base.loss(ids)[0]
    assert abs(lp.item() - lb.item()) < 1e-7, (lp.item(), lb.item())
    assert (polar(ids)[0] - base(ids)[0]).abs().max() < 1e-5


def test_query_chunks_and_checkpoint_round_trip():
    """Query chunking leaves the model's logits unchanged; a model rebuilt from its args and state dict (as the evals
    load checkpoints) gives the same logits."""
    model, args = small_model("P1.nl.st")
    model.eval()
    ids = tokens()
    ref = model(ids)[0]
    for m in model.modules():
        if isinstance(m, MultiheadPolarAttention):
            m.query_chunk = 5
    assert (model(ids)[0] - ref).abs().max() < 1e-5
    rebuilt = build_language_model(args)
    rebuilt.load_state_dict(model.state_dict())
    rebuilt.eval()
    assert (rebuilt(ids)[0] - ref).abs().max() == 0


def test_training_logs_and_diagnostics():
    """single_epoch_lm logs every block's per-head scalars (history['polar_<key>'], [n_blocks, H]); a short run on a
    repeating sequence lowers the loss; the diagnostics have shares in [0, 1] that grow with position at init, one
    residual RMS per block, and a text report."""
    for preset in ("P1.nl", "P1.nl.fixed"):
        model, args = small_model(preset, grad_accum=1)
        ids = tokens(B=4, seed=2)
        loader = [{"input_ids": ids, "labels": ids}] * 40
        opt = torch.optim.Adam(model.parameters(), lr=3e-3)
        history = {"loss": []}
        single_epoch_lm(model, loader, history, opt, args, log_every=10)
        keys = ("rho_sq", "eta_sq") + (("c_r", "c_t") if preset == "P1.nl" else ("share_r", "share_t"))
        for k in keys:
            assert len(history[f"polar_{k}"]) == 4 and history[f"polar_{k}"][0].shape == (2, 4), k
        assert history["loss"][-1] < 0.5 * history["loss"][0], (history["loss"][0], history["loss"][-1])

    model, _ = small_model("P1.nl")
    d = polar_diagnostics(model, tokens(B=2, N=32))
    assert d["bins"] == position_bins(32) and d["bins"][0] == (0, 1) and d["bins"][-1][1] == 32
    assert len(d["layers"]) == 2 and len(d["resid_rms"]) == 2
    for e in d["layers"]:
        for k in ("alpha_r", "alpha_t"):
            assert ((e[k] >= 0) & (e[k] <= 1)).all() and e[k].shape == (len(d["bins"]), 4)
        assert (e["alpha_r"].mean(1)[-1] > e["alpha_r"].mean(1)[0]) and abs(e["gain"] - 4.0).max() < 1e-5
    assert "alpha_t" in format_polar_diagnostics(d, "init")
    assert model.training                                  # restored


def test_sdpa_kernel_model():
    """dka_kernel='flex' (train_lm --kernel flex) builds the Polar layers with kernel='sdpa', the model's loss and
    gradients equal the explicit model's (float64, same weights), and the diagnostics still run (explicit path)."""
    for preset in ("P1.nl", "P1.nl.fixed", "P1.nl.off"):
        explicit, _ = small_model(preset)
        fused, _ = small_model(preset, dka_kernel="flex")
        assert all(b.attn.config.kernel == "sdpa" for b in fused.backbone.blocks)
        fused.load_state_dict(explicit.state_dict())
        explicit, fused = explicit.double(), fused.double()
        ids = tokens()
        losses = []
        for m in (explicit, fused):
            loss = m.loss(ids)[0]
            loss.backward()
            losses.append(loss.item())
        assert abs(losses[0] - losses[1]) < 1e-12, losses
        for (n, pa), pb in zip(explicit.named_parameters(), fused.parameters()):
            assert (pa.grad - pb.grad).abs().max() < 1e-10 * (1 + pa.grad.abs().max()), (preset, n)
    d = polar_diagnostics(fused, tokens(B=1, N=32))
    assert len(d["layers"]) == 2


def test_compile_and_bf16_cuda():
    """On CUDA, for the explicit layer (P1.nl.st) and the SDPA kernel (P1.nl, --kernel flex): the compiled backbone (as
    train_lm --compile) matches eager in loss and gradients, and under bf16 autocast the loss and gradients are finite
    and close to float32's."""
    if not torch.cuda.is_available():
        print("  (no CUDA: skipped)")
        return
    for preset, kw in (("P1.nl.st", {}), ("P1.nl", dict(dka_kernel="flex"))):
        _compile_and_bf16_cuda(preset, kw)


def _compile_and_bf16_cuda(preset, kw):
    model, _ = small_model(preset, **kw)
    model = model.cuda()
    ids = tokens(B=4, seed=3).cuda()

    def run(m, autocast=False):
        m.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            loss = m.loss(ids)[0]
        loss.backward()
        return loss.item(), {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}

    l_eager, g_eager = run(model)
    l_bf16, g_bf16 = run(model, autocast=True)
    model.backbone.compile()
    l_comp, g_comp = run(model)
    assert abs(l_comp - l_eager) < 1e-4, (l_comp, l_eager)
    for n in g_eager:
        scale = g_eager[n].abs().max().item() + 1e-8
        assert (g_comp[n] - g_eager[n]).abs().max().item() < 1e-3 * scale + 1e-6, n
        assert torch.isfinite(g_bf16[n]).all(), n
    assert math.isfinite(l_bf16) and abs(l_bf16 - l_eager) < 0.05, (l_bf16, l_eager)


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
