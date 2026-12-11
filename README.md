# The Polar Transformer

Code for *The Transformer as a Polar State Estimator* (Peter Racioppo, in preparation).

The paper derives the core components of the Transformer from a single state-estimation problem. Each token is
treated as a noisy reading of a rotating direction on the hypersphere, taken at its own magnitude. Estimating that
direction gives the architecture:

- rotational dynamics give rotary encodings;
- robust estimation gives attention;
- normalization enforces the spherical geometry;
- the residual connection steps toward the estimate.

The same view reconciles normalized queries and keys with unnormalized values: they are opposite assumptions about
whether token magnitudes are independent or share a common scale.

The **Polar Transformer** restores three things standard blocks drop:

1. **Rotating values alongside keys:** values are transported to the query's time before they are averaged.
2. **Key magnitude as confidence:** a key's magnitude sets the precision of its directional test.
3. **Stepping toward the estimate:** the residual update is a proximal step toward the estimate, not an addition of it.

This repository starts from the code of [Dynamical Kernel Attention](https://github.com/PCR-git/Dynamical-Kernel-Attention)
(DKA) and its predecessor [Robust Filter Attention](https://github.com/PCR-git/Robust-Filter-Attention) (RFA), and
keeps both layers.

**Status:** work in progress. The method is being built in stages, each one tested against a literal implementation of
the equations before the next starts. The layer and the language-model plumbing are done. The synthetic check and a fused
kernel are done; the training runs come next (see [Roadmap](#roadmap)). For now only the main method is implemented
(deterministic rotations, zero process noise); the paper's extensions are not.

---

## The model

Take a head with $d$ real channels, read as $d/2$ complex coordinates, each with its own frequency $\omega_k$ (RoPE's
layout, with no lift). Write $q_i, k_j, v_j$ for the projected query, key and value, and $t_i$ for positions.

**Transport.** $\Phi(\tau) = e^{i\Omega\tau}$ rotates a vector forward by a lag $\tau$. It is unitary, and
$\Phi(t_i - t_j) = \Phi^+_i\Phi^-_j$ factors as RoPE does.

**The test.** Queries and keys are unit-normalized, with no RMSNorm gain, since it would cancel. A key's magnitude
$m_j = \|k_j\|$, measured before normalization, sets its precision:

$$
\kappa_j = \frac{m_j^2}{\eta^2 + \rho^2 m_j^2}, \qquad
c_{ij} = \langle u_{q,i},\, \Phi_{ij}\, u_{k,j}\rangle, \qquad
D^2_{ij} = 2\kappa_j\,(1 - c_{ij}).
$$

$\eta^2$ is noise of fixed size, which perturbs small keys more, and $\rho^2$ is noise proportional to the magnitude.
At $\eta = 0$ every key has $\kappa = 1/\rho^2$, which gives QK-normalized attention with gain $2/(d\rho^2)$.

**Robust weights and evidence.** The weight of key $j$ for query $i$ is

$$
w_{ij} = \exp(-D^2_{ij}/d) \quad\text{(Welsch: softmax)} \qquad\text{or}\qquad
w_{ij} = \Big(1 + \tfrac{D^2_{ij}}{\nu_t d}\Big)^{-(\nu_t+1)} \quad\text{(Student-}t\text{)}.
$$

From these come the evidence $W_i = \sum_{j\le i} w_{ij}$ and the attention $\pi_{ij} = w_{ij}/W_i$.

**The estimate.** The values are transported to the query's time and averaged:
$\bar v_i = \Phi^+_i \sum_j \pi_{ij}\,\Phi^-_j v_j$.

**The step.** The update is the posterior mean of a Gaussian prior at $v_i$, with radial and tangential precisions $c_r$
and $c_t$, given the readings, which act as one observation at $\bar v_i$ with precision $W_i$:

$$
\Delta v_i = \alpha_t\, P_T(u_v)\,\bar v_i + \alpha_r\,(\hat\ell_i - m_{v,i})\,u_v, \qquad
\alpha = \frac{W}{c + W} = \sigma(\log W - \log c), \qquad \hat\ell_i = \langle u_v, \bar v_i\rangle,
$$

where $u_v = v_i/\|v_i\|$ and $P_T$ projects onto the tangent space at $u_v$. The layer adds $W_o\,\Delta v$ to the
residual stream.

The step has these special cases:

- $c_r = c_t = c$: the step is softmax with a null slot of logit $\log c$ holding $v_i$, in innovation form.
- $c_r \to \infty$, $c_t \to 0$: the radial part is removed, $\Delta v = P_T\bar v$, which is the XSA update.
- $c \to 0$: the step lands on the estimate.

The magnitude moves *toward* the level $\hat\ell$, where standard attention *adds* the level to it.

Three closed forms make the layer cheap, and the tests check each one:

- the step can be computed without normalizing $v$;
- $\alpha$ is the share of a null slot, computed from a logsumexp;
- in a common frame, the agreements are a single product, as in standard attention.

---

## Installation

Python 3.11 and PyTorch 2.11 (CUDA 12.8); `requirements.txt` pins the exact versions.

```
git clone https://github.com/PCR-git/Polar-Transformer.git
cd Polar-Transformer
pip install -r requirements.txt
pip install -e .                  # makes `polar_transformer` importable from other projects
```

`pip install -e ".[compile]"` adds Triton, which `--compile` needs on Windows (the Linux PyTorch wheels include it).

**Data.** `python scripts/download_data.py` fetches WikiText-103 into `datasets/wikitext-103/`; `--pg19` also fetches
PG-19. The GPT-2 tokenizer is included in `gpt2_tokenizer/`.

---

## Using the layer

```python
import torch
from polar_transformer import PolarConfig, MultiheadPolarAttention

config = PolarConfig(d_model=256, n_heads=8, head_dim=32)    # head_dim real channels = 16 complex coordinates
layer = MultiheadPolarAttention(config)
x = torch.randn(4, 512, 256)
out, info = layer(x)                                          # add `out` to the residual stream
out, info = layer(x, return_metadata=True)                    # + weights, log W, alpha_r, alpha_t, kappa, v_bar, dV
out, info = layer(x, t_measure=torch.cumsum(torch.rand(4, 512), 1))   # irregular times
```

`PolarConfig` (`polar_transformer/config.py`):

| Option | Meaning |
| --- | --- |
| `rope`, `rope_base` | `"rope"` (the same spectrum in every head) or `"sc_rope"` (one spectrum split across heads) |
| `weight`, `init_nu_t` | `"exponential"` (softmax, default) or `"student_t"`, with $\nu_t$ learned per head |
| `key_magnitude`, `init_half_magnitude` | learned $\eta^2$ per head; $\eta^2 = \rho^2 m_0^2$ makes $\kappa$ half its maximum at $\|k\| = m_0$, by default $m_0 = \sqrt{d/3}$, the typical key norm at initialization (far below the key norms $\eta$ gets no gradient); the initial gain $\sqrt{d}$ holds at $m_0$. `False` fixes $\eta = 0$ (an ablation) |
| `init_logit_gain` | initial $2/(d\rho^2)$; default $\sqrt{d}$, which matches the QK-norm baseline's starting gain |
| `step` | `"proximal"` (default) or `"add"`, the standard $W_o\bar v$ (an ablation) |
| `shares` | `"evidence"`: $\alpha = W/(c+W)$, with $c_r, c_t$ learned per head. `"fixed"`: $\alpha_r, \alpha_t$ learned per head, independent of $W$ (a learned-XSA-like ablation) |
| `init_c_r`, `init_c_t` | default `None` = $e^{-g}$: the null slot is worth one key orthogonal to the query, where the baseline's learned null slot starts |
| `rotate_values` | transport the values (default) or average them as they are (an ablation) |

All per-head scalars are log-parameterized and are not weight-decayed. Setting `layer.query_chunk = n` processes
queries in blocks of `n`, for long evaluations; the result is the same.

---

## Training

```
python train_lm.py --dataset wikitext103 --preset P1.nl --compile
python train_lm.py --dataset wikitext103 --preset B1.nl.qkn --compile
python eval_extrapolation.py --dataset wikitext103 --lengths 512 1024 2048 4096 8192 runs/wikitext103/<run>
python evals/polar_diag.py runs/wikitext103/<run> --dataset wikitext103 --lengths 512 2048 8192
```

The setup is the standard 20M one with no lift: 6 layers, $d = 256$, 8 heads of width 32, LayerNorm, a ReLU FFN and
Adam, trained at length 512 on WikiText-103 (17.8M parameters).

| Preset | Model |
| --- | --- |
| `P1.nl` | the Polar Transformer: exponential weight, learned $\eta$, value transport, proximal step, attention pre-norm |
| `P1.nl.nopre` | without attention pre-norm (the paper's form, in which the proximal step bounds the values) |
| `P1.nl.st` | Student-$t$ weight |
| `P1.nl.noeta` / `.norot` / `.add` | each of the three changes removed: $\eta = 0$ / no value transport / the standard step |
| `P1.nl.off` | all three removed: QK-norm RoPE attention, the same model as `B1.nl.qkn` |
| `P1.nl.fixed` | step shares learned per head, independent of the evidence (learned-XSA-like) |
| `B1.nl`, `B1.nl.qkn` | RoPE baseline, and with QK normalization |

Override any field with `--set`, e.g. `--set polar_init_c_r=1.0 polar_init_c_t=1.0`. The DKA, RFA and baseline
presets of the DKA repository are all still available (`polar_transformer/training/presets.py`).

**Diagnostics.**
- During training, every block's per-head scalars are logged every 100 steps.
- After each epoch, `polar_diag.txt` in the run directory gets a report:
  - per-head $\rho^2$, $\eta^2$, gain, $c_r$, $c_t$;
  - $\kappa$ as a fraction of its maximum;
  - $\log W$ and $\alpha_r$, $\alpha_t$ by position;
  - the residual-stream RMS after every block.
- `evals/polar_diag.py` writes the same report at lengths beyond training. The evidence sums over every visible key,
  so the step shares grow with context length, and this report shows by how much.

The layer has two kernels. The explicit one materializes the $N \times N$ weights; it is the one the diagnostics use,
and it is about 2× slower than the baseline. The fused one (`PolarConfig.kernel="sdpa"`, or `train_lm --kernel flex`)
runs the exponential weight through PyTorch's `scaled_dot_product_attention`. The log-weight is a dot product of
augmented vectors,

$$-\frac{2\kappa_j(1 - c_{ij})}{d} = \Big\langle [\hat q_i, 1],\ \Big[\frac{2\kappa_j}{d}\hat k_j, -\frac{2\kappa_j}{d}\Big]\Big\rangle$$

with $\hat q, \hat k$ the rotated unit directions. A null key with logit $\log c_t$ and a value channel of ones gives
$\alpha_t$ and $1 - \alpha_t$, and $\alpha_r = c_t\alpha_t / (c_r(1 - \alpha_t) + c_t\alpha_t)$. It equals the explicit
layer in outputs and gradients (float64), and needs no hand-written backward.

---

## How the implementation is verified

The DKA codebase was built in stages, each tested against a literal implementation of its equations, and this project
follows the same discipline:

| Stage | Code | Tests |
| --- | --- | --- |
| 1. Literal reference | `polar_transformer/polar_reference.py`: one head, per query–key pair, complex128, explicit matrix exponentials, the step as an explicit posterior solve | `tests/test_polar_theory.py`: the model against Monte Carlo (the direction given its magnitude is von Mises–Fisher with $\kappa = \hat m m/\sigma^2$), consensus and robust estimation (autograd, IRLS), the step against the Gaussian posterior and its limits, and the layer's identities |
| 2. Kernels | `polar_transformer/polar_kernels.py`: vectorized, in the common frame | `tests/test_polar_kernels.py`: each kernel and the assembled head against the reference; the $\eta = 0$ limit against PyTorch's SDPA; numerics in float32 and bf16 |
| 3. Layer | `polar_transformer/polar_attention.py` | `tests/test_polar_layer.py`: against the reference (irregular times, randomized scalars, every option); with the three changes off it equals the QK-norm baseline exactly, and with $c_r = c_t$, $\eta = 0$ the null-slot baseline; XSA limit, invariance to shifting all positions, causality, gradcheck, query chunking |
| 4. Model | presets, logging, `polar_transformer/polar_diagnostics.py` | `tests/test_polar_integration.py`: `P1.nl.off` reproduces `B1.nl.qkn`'s loss to $10^{-7}$; checkpoint round trip; logging; `torch.compile` and bf16 on CUDA |
| 5. Synthetic estimator | `dynamics/polar_estimator.py`: the paper's generative model (vMF readings at token-specific magnitudes, 20% outliers), the exact mixture ML by EM and simpler references, the layer at the true parameters, and trained layers against softmax (CPU, ~30 min) | `tests/test_polar_synthetic.py`: the vMF normalizer and sampler, the simulated readings against the model, the EM estimate (the consensus without outliers, a local maximum with them), the layer at the true parameters as one IRLS step |

To confirm each suite can fail, bugs were planted in the reference, kernels and layer (swapped $c_r$/$c_t$, a flipped
rotation, $m$ for $m^2$, a leaky mask, and others). Every one was caught.

```
python tests/test_polar_theory.py
python tests/test_polar_kernels.py
python tests/test_polar_layer.py
python tests/test_polar_integration.py
python tests/test_polar_synthetic.py
```

Stage 5 results (d = 16, 64 readings, mean angle to the true direction; three seeds agree to 0.1°): the ML estimate
14.0°, the precision-weighted consensus 17.9°; trained, one Polar layer 17.4° and four 15.9°, against dot-product
attention with rotated values 19.7° (four layers 18.4°), and about 40° for every model whose values are not rotated.
One step from a token's own reading learns weights much flatter than the true precision (learned $\kappa$ rising
12.7 → 18.5 over magnitudes where the true one rises 0.2 → 80). $\eta$ learns only when it starts near the key norms
(the default): started at $m_0 = 0.1$ (`polar.h01`, the earlier default) $\kappa$ stays flat and $\eta$ where it began,
costing 0.2° (one layer) and 0.5° (four). Run `python dynamics/polar_estimator.py` for the full table.

The DKA, RFA and baseline suites are still there (`tests/test_dka_*.py`, `tests/test_smoke.py`,
`tests/check_regression.py`).

---

## Roadmap

- **20M runs on WikiText-103:** `P1.nl` against `B1.nl` and `B1.nl.qkn`, the ablations above, and length extrapolation.
  Diagnostics to watch: where heads settle between the XSA step and the full step ($c_r$, $c_t$), whether $\eta$ moves
  away from 0, the residual norm by depth, and how $\alpha$ behaves beyond the training length.
- **Scaling up past head width 128:** the SDPA kernel pads each head to a multiple of 8 above $d + 2$, and cuDNN
  takes widths up to 128. The 20M models (width 32) run through cuDNN; at width 128 SDPA falls back to the
  memory-efficient kernel. Options then: heads of width 120, or a Triton kernel.
- **Planned ablation:** aggregate the values with $w_{ij}\kappa_j$, so a key's confidence also weights its value. At
  present a key with almost no magnitude has $\kappa \approx 0$, so every query gives it the maximum weight.
- **Later:** the paper's extensions (Learned-Scatter, signed amplitudes, stochastic dynamics, coupled prediction).

---

## Repository structure

```
polar_transformer/
├── polar_reference.py    # literal Polar Transformer (ground truth for the tests; the spec is its docstring)
├── polar_kernels.py      # vectorized kernels: precision, log-weights, evidence, estimate, proximal step
├── polar_attention.py    # MultiheadPolarAttention
├── polar_diagnostics.py  # per-head scalars, evidence and shares by position, residual RMS by depth
├── config.py             # PolarConfig, DKAConfig, RFAConfig
├── dka_attention.py      # MultiheadIsotropicDKA (from the DKA repository)
├── attention.py          # MultiheadIsotropicRFA
├── kernels.py, flex.py, fused*.py, reference.py, decode.py   # DKA / RFA kernels, fused kernels, references
├── model/                # Backbone, LanguageModel, baseline attention (presets B*)
├── training/             # training loop, datasets, presets
└── utils/
train_lm.py, eval_extrapolation.py   # training; perplexity against length
evals/                    # evaluations of trained models (polar_diag.py, long context, positions, retrieval, ...)
tests/                    # the Polar suites (test_polar_*.py) and the DKA / RFA / baseline suites
scripts/, benchmarks/, figures/, dynamics/, visualization/   # data download, GPU benchmarks, DKA / RFA figures and simulators
```

## License

MIT (see `LICENSE`).

## Related work

```bibtex
@misc{racioppo2026dka,
  title         = {Dynamical Kernel Attention: Estimating the Present from a Record of the Past},
  author        = {Racioppo, Peter},
  year          = {2026},
  eprint        = {2610.24026},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2610.24026}
}

@inproceedings{racioppo2026rfa,
  title     = {Robust Filter Attention: Self-Attention as Precision-Weighted State Estimation},
  author    = {Racioppo, Peter},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  year      = {2026}
}
```
