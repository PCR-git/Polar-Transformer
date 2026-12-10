"""
Windowed DKA kernel, stage 6: decoding speed and cache size.

  (a) one layer's attention step (one query per head against the cache), batch --batch, 12 heads of width 128, bf16, at
      context n = 4k .. 32k: DKA with windows of k horizons capped at 512 (polar_transformer/decode.py, packed ring buffers), DKA
      with the full cache (the same kernel, rings of n + 1), and softmax attention through SDPA against a 512-key
      window and against the full cache. Median microseconds over 200 calls; keys held per layer.
  (b) whole-model tokens per second of a trained lean checkpoint (--run): prefill --prompt tokens, then decode --gen
      tokens greedily, windowed (k horizons capped at --cap) and with the full cache (no window). The model runs
      eagerly, one kernel launch per operation, so at this size (b) is dominated by launch overhead; (a) is the
      attention cost itself.

    python benchmarks/bench_decode.py [--run C:/dka_runs/wikitext103/D3.b1.r1e4.lean__2026-11-13]
"""
import argparse
import math
import os
import sys
import time

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "evals")]

from polar_transformer.decode import Decoder, LayerCache, decode_attention       # noqa: E402
from polar_transformer.fused_window_reference import horizon_windows              # noqa: E402

H, D2 = 12, 128


def timed_us(fn, reps=200):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        st.record(); fn(); en.record(); torch.cuda.synchronize()
        ts.append(st.elapsed_time(en))
    return 1e3 * sorted(ts)[reps // 2]


def attention_step(lengths, ks, cap, B=1):
    mu = (1 / torch.logspace(math.log10(3162.3), 0, H, dtype=torch.float64)).float().cuda()
    kappa = torch.full((H,), 0.1, device="cuda")
    q = (0.4 * torch.randn(B, H, D2, device="cuda")).bfloat16()
    sdpa = torch.nn.functional.scaled_dot_product_attention
    print(f"(a) one layer's attention step, {B} x {H} heads x width {D2}, bf16: microseconds (keys held per layer)")
    print(f"{'n':>6}" + "".join(f"{'dka win ' + format(k, 'g'):>18}" for k in ks)
          + f"{'dka full':>18}{'softmax 512':>18}{'softmax full':>18}")
    for n in lengths:
        row = []
        for W in [tuple(horizon_windows(mu, k, 2 ** 30, cap=cap).tolist()) for k in ks] + [(n,) * H]:
            cache = LayerCache(W, n, B, D2, D2, torch.bfloat16, "cuda")
            cache.k.normal_(0, 0.4)
            cache.v.normal_(0, 0.4)
            us = timed_us(lambda: decode_attention(q, cache.k, cache.v, cache.offsets, cache.windows, n - 1, mu,
                                                   kappa, cache.ring_max))
            row.append(f"{us:>9.1f} ({cache.tot:>6})")
            del cache
        for L in (cap, n):
            k_c = (0.4 * torch.randn(B, H, L, D2, device="cuda")).bfloat16()
            v_c = torch.randn_like(k_c)
            us = timed_us(lambda: sdpa(q[:, :, None], k_c, v_c))
            row.append(f"{us:>9.1f} ({H * L:>6})")
            del k_c, v_c
        print(f"{n:>6}" + "".join(f"{r:>18}" for r in row), flush=True)


def model_tokens_per_second(run, prompt, gen, k, cap, bf16):
    from eval_extrapolation import latest_checkpoint, test_blocks
    from polar_transformer.training.lm_data import load_tokenizer
    from polar_transformer.training.presets import build_language_model
    ckpt = torch.load(latest_checkpoint(run), map_location="cpu", weights_only=False)
    ids = test_blocks("wikitext103", load_tokenizer(), prompt, "datasets", 4)[0][None].cuda()
    print(f"\n(b) {os.path.basename(run)}: prompt {prompt} tokens, {gen} tokens decoded greedily, "
          f"{'bf16' if bf16 else 'float32'}")
    print(f"{'cache':<26} {'keys/layer':>11} {'prefill s':>10} {'tokens/s':>9}  first tokens")
    for label, kk, cc in ((f"{k:g} horizons, cap {cap}", k, cap), ("full (no window)", 1e6, None)):
        args = ckpt["args"]
        args.device = "cuda"
        args.dka_kernel, args.dka_window_horizons, args.dka_window_cap = "triton_window", kk, cc
        lm = build_language_model(args)
        lm.load_state_dict(ckpt["model_state_dict"])
        lm = lm.cuda().eval()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            dec = Decoder(lm, B=1, max_len=prompt + gen, dtype=torch.bfloat16 if bf16 else None)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            logits = dec.prefill(ids)
            torch.cuda.synchronize()
            t_pre = time.perf_counter() - t0
            tok = logits[:, -1].argmax(-1)
            out = []
            t0 = time.perf_counter()
            for _ in range(gen):
                out.append(int(tok))
                tok = dec.step(tok).argmax(-1)
            torch.cuda.synchronize()
            tps = gen / (time.perf_counter() - t0)
        print(f"{label:<26} {sum(dec.cache_keys()) // len(dec.caches):>11} {t_pre:>10.2f} {tps:>9.1f}  {out[:8]}",
              flush=True)
        del lm, dec
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lengths", type=int, nargs="+", default=[4096, 8192, 16384, 32768])
    p.add_argument("--ks", type=float, nargs="+", default=[3.0, 5.0])
    p.add_argument("--cap", type=int, default=512)
    p.add_argument("--run", default=None)
    p.add_argument("--prompt", type=int, default=4096)
    p.add_argument("--gen", type=int, default=256)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--batch", type=int, default=1, help="(a): sequences decoded together")
    cli = p.parse_args()
    print(torch.cuda.get_device_name(0))
    attention_step(cli.lengths, cli.ks, cli.cap, cli.batch)
    if cli.run:
        model_tokens_per_second(cli.run, cli.prompt, cli.gen, 5.0, cli.cap, cli.bf16)


if __name__ == "__main__":
    main()
