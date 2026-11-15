# 🧩 MACaQ: MXFP4 Weights and Activations

<!-- navigation:start -->
[🏠 Home](Home) · [🧭 Choose a method](Choosing-a-Method-and-Dtype) · [🚀 Quickstart](Installation-and-Quickstart) · [🧰 Help](Troubleshooting-and-FAQ)

<details>
<summary>On this page</summary>

- [🧭 Choose and understand](#-choose-and-understand)
- [🚀 Use it](#-use-it)
- [🧠 Go deeper](#-go-deeper)
- [Source files](#source-files)
- [See also](#see-also)

</details>
<!-- navigation:end -->

<a id="macaq-mxfp4-weights-and-activations"></a>

MACaQ compresses weights and, optionally, activations to MXFP4 using calibration data to protect important signals. This guide is for model builders comparing four-bit floating-point W4A4 inference with a weight-only W4A16 path.

GPT-QModel includes a native port of Huawei CSL's [MACaQ](https://github.com/huawei-csl/MACaQ), a calibrated quantizer for low-precision weights and activations. This page describes source revision [`13ee428f2`](https://github.com/ModelCloud/GPTQModel/tree/13ee428f2177eda9fc0255d7963af02bcdd3f0a1).

## 🧭 Choose and understand

| Choose this when… | Consider another path when… |
| --- | --- |
| You can calibrate a supported model and want MXFP4 weights plus four-bit activations | You need calibration-free packing: compare [BitsAndBytes](BitsAndBytes) or [FP8 weight-only](FP8-and-NVFP4#weight-only-quantization) |
| You want to isolate activation rounding by comparing `"w4a4"` and `"w4a16"` | You need a GPTQ INT4 checkpoint/runtime: see [GPTQ](GPTQ) |
| Your runtime accepts the native `mxfp4_macaq` layout and transform state | Your deployment consumes GGUF: choose its supported formats in [GGUF](GGUF) |

**Before you start:** install [GPT-QModel](Installation-and-Quickstart), select a supported model, and prepare a representative calibration corpus. Input widths must be divisible by both 32 and `had_block`; there is no automatic padding. The LM head is not quantized. Native Triton execution is declared for NVIDIA CUDA and AMD ROCm `gfx1201`; use the Torch reference on other supported targets. [Backend details](#backends-and-packed-storage) describe the remaining limits.

**Read in three passes:** [use it](#quantize-save-and-reload) → [understand the solve](#-how-macaq-protects-the-output) → [tune controls](#configuration-reference). Still choosing? Start with [Choosing a Method and Dtype](Choosing-a-Method-and-Dtype).

## 🚀 Use it

### Quantize, save, and reload

```python
import torch
from gptqmodel import BACKEND, GPTQModel
from gptqmodel.quantization import MacaqConfig

calibration_texts = [
    "Quantization reduces model storage and inference bandwidth.",
    "Use a representative calibration corpus for real workloads.",
]
model = GPTQModel.load(
    "meta-llama/Llama-3.2-1B-Instruct",
    quantize_config=MacaqConfig(
        n_flip_iters=256,
        had_block=32,
        pre_alpha=0.75,
        activation_precision="w4a4",
    ),
    device="cuda:0",
    dtype=torch.bfloat16,
)
model.quantize(calibration_texts, batch_size=1, backend=BACKEND.AUTO)
model.save("./llama-macaq")
quantized = GPTQModel.load("./llama-macaq", backend=BACKEND.MACAQ_TRITON)
```

**API demo only:** the two short strings show the call sequence, not an accuracy recipe. Use a representative corpus and evaluate the resulting model. Save uses safetensors. On a compatible Apple Silicon MLX model, reload with `backend=BACKEND.MLX`; install the [MLX extra](MLX-Apple-Silicon) first.

## 🧠 Go deeper

### Method, format, and lifecycle

| Choice | Value | Meaning |
| --- | --- | --- |
| Method | `METHOD.MACAQ` / `"macaq"` | Calibration-based MACaQ solve, not a GPTQ variant or calibration-free conversion |
| Config | `MacaqConfig` | Import from `gptqmodel.quantization` |
| Format | `FORMAT.MXFP4_MACAQ` / `"mxfp4_macaq"` | Native packed MXFP4 weights plus MACaQ transform state |
| Default activation precision | `"w4a4"` | MXFP4 weights and runtime MXFP4 activations |
| Alternative | `"w4a16"` | Same 4-bit weights with non-MXFP4 activations |

The per-Linear solve captures a calibration Hessian, computes an activation-aware diagonal pre-scale (D1), applies a block-Hadamard rotation, rounds weights to OCP MXFP4, screens E8M0 exponent offsets using the Hessian, and optionally refines E2M1 levels with greedy flips. Calibration uses a combined block subset; packed W4A4 replay supplies inputs to later blocks. MACaQ shares calibration infrastructure with GPTQ, but uses a different grid, solve, checkpoint, and runtime.

OCP MXFP4 uses E2M1 values and one E8M0 scale byte per 32 values: nominally **4.25 bits/weight**, before pre-scale, Hadamard, bias, and other model state. `mxfp4_macaq` is a checkpoint contract, not a new number system. Generic MXFP4 or GGUF MXFP4 checkpoints are not interchangeable with it: the tensor layout and `pre_scale`/`BH` state must also match.

#### 🔬 How MACaQ protects the output

The intuition is to balance large channels, spread outliers with a rotation, then spend rounding effort where calibration says an error matters most. The recipe comes from [Muller et al., 2026](https://arxiv.org/abs/2611.10649).

Let $X \in \mathbb{R}^{T\times K}$ contain $T$ calibration input rows and $W \in \mathbb{R}^{N\times K}$ be a linear weight. The dense output is $XW^\top$. MACaQ collects $H=X^\top X$, a positive diagonal pre-scale $D=\operatorname{diag}(p)$, and a block-Hadamard rotation $R$. In ideal arithmetic,

$$
Z=XDR,\qquad V=WD^{-1}R,\qquad ZV^\top=XW^\top,
$$

where $R^\top R=I$. The implementation stores the transform in BF16, so this identity explains the design rather than promising exact finite-precision cancellation.

For column $j$, balancing uses

$$
p_j=\frac{\operatorname{std}(W_{:,j})^\alpha}
{\left(\sqrt{H_{jj}/T}\right)^{1-\alpha}}.
$$

The source clamps small denominators and limits $p_j$ to $[10^{-4},10^4]$. Default $\alpha=0.75$ is a recipe choice, not a learned parameter. With transformed Hessian $G=R^\top DHD R$, the weight objective is

$$
\min_{Q\ \text{on the MXFP4 grid}}\|Z(V-Q)^\top\|_F^2
=\sum_{i=1}^{N}(V_i-Q_i)^\top G(V_i-Q_i).
$$

Here $V_i,Q_i$ denote column-vector versions of weight row $i$. The practical solver approximates this discrete problem:

1. Round each block of 32 values to signed E2M1 magnitudes $\{0,0.5,1,1.5,2,3,4,6\}$ with a shared power-of-two scale.
2. Screen candidate scale exponents $\lfloor\log_2(\max|V_{\mathrm{block}}|)\rfloor-2+\mathrm{offset}$ using the diagonal of the metric.
3. Freeze exponents and greedily move individual values to adjacent E2M1 levels. For a decoded-value change $c$ at coordinate $j$, objective change is $c^2G_{jj}-2c\,g_j$, where $g=G(V_i-Q_i)$.

The refinement metric adds `ridge * mean(diag(G))` to the diagonal, rather than an absolute `ridge`. W4A4 also rounds transformed activations at runtime, adding an error source beyond this weight objective. W4A16 keeps the packed weights and avoids that extra activation rounding. See the [implementation](https://github.com/ModelCloud/GPTQModel/blob/13ee428f2177eda9fc0255d7963af02bcdd3f0a1/gptqmodel/quantization/macaq.py) and [OCP MX specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf).

#### Configuration reference

All fields below are declared in `MacaqConfig`; inherited controls are covered in [QuantizeConfig Reference](QuantizeConfig-Reference).

| Field | Default | Contract |
| --- | --- | --- |
| `bits` | `4` | Forced to 4 |
| `block_size`, `group_size` | `32`, `32` | `block_size` must be 32; `group_size` is set to it |
| `desc_act`, `sym` | `False`, `True` | Fixed by this format |
| `had_block` | `32` | Power of two, at least 32; input width must divide into these blocks |
| `do_flip` | `True` | Enable greedy code-level refinement |
| `n_flip_iters` | `256` | Nonnegative maximum sweep count |
| `fast_flip` | `True` | Active-set sweep |
| `compile_flip` | `True` | Compiled sweep on eligible NVIDIA CUDA with the GIL enabled or ROCm `gfx1201`; eager on other targets |
| `ridge` | `1.0` | Nonnegative multiplier of the mean Hessian diagonal added to the flip metric |
| `pre_mode` | `"balance"` | `"balance"` or `"none"` |
| `pre_alpha` | `0.75` | D1 exponent in `[0, 1]` |
| `exp_screen` | `True` | Hessian-weighted exponent search |
| `exp_offsets` | `(1, 0, -1)` | Nonempty exponent-offset sequence; serialized as a list |
| `activation_precision` | `"w4a4"` | `"w4a4"` or `"w4a16"` |

`lm_head=True` is rejected. `dynamic` supports exclusions and per-module overrides of `had_block`, `do_flip`, `n_flip_iters`, `fast_flip`, `compile_flip`, `ridge`, `pre_mode`, `pre_alpha`, `exp_screen`, `exp_offsets`, and `activation_precision`. Other dynamic keys raise; bits, symmetric packing, and MXFP4 scale-block size are not per-module knobs.

#### Backends and packed storage

| Backend | Runtime and limits |
| --- | --- |
| `MACAQ_TORCH` / `macaq_torch` | Portable Torch reference; FP16/BF16/FP32 activations, no training. Temporary reconstruction is limited to the current forward; no dense weight cache. |
| `MACAQ_TRITON` / `macaq_triton` | NVIDIA CUDA or ROCm **gfx1201** with Triton. W4A4 uses activation packing and `tl.dot_scaled` on packed E2M1 tiles. Other ROCm architectures are not qualified for this path. |
| `MLX` / `mlx` | Apple Silicon/Metal packed transfer into `MlxMACaQLinear`; FP16/BF16 checkpoint holders, no adapters or training. See [native MLX execution](MLX-Apple-Silicon#native-macaq-and-nf12-inference). |

Quantization preflight resolves AUTO to Triton on eligible configured CUDA/ROCm targets, otherwise Torch; an explicit Torch request remains Torch. Triton validation checks the selected GPU ordinal. The Torch/Triton modules require input width divisible by both 32 and `had_block`, support any output width, and do not auto-pad. A nontransient Triton execution exception disables Triton for that module and uses its Torch forward. An out-of-memory exception permits a later retry; the current Torch fallback can also fail for lack of memory. Inspect warnings instead of assuming every call stayed native.

Checkpoint buffers are `W_packed` (`uint8`, `[out_features, in_features / 2]`), `W_scales` (E8M0 bytes, `[out_features, in_features / 32]`), `pre_scale`, `BH`, and optional `bias`. MLX repacks the same nibble codes to uint32 words without changing E8M0 bytes or dropping the transforms. It uses `mx.qqmm` for W4A4 through 16 flattened rows; larger calls explicitly quantize/dequantize activations before `mx.quantized_matmul`. W4A16 uses the packed-weight matmul directly. Both restore the input activation dtype and retain only quantized weights between calls.

### Scope and troubleshooting

- A usable calibration Hessian is required for the calibrated solve. When the configured low-sample `fallback` threshold triggers, the port instead uses MXFP4 RTN with an identity metric, no D1 pre-scale, no exponent screening, and no flips. Without a triggered fallback, an unusable Hessian raises. This recovery path does not make the normal workflow calibration-free; see the [fallback implementation](https://github.com/ModelCloud/GPTQModel/blob/13ee428f2177eda9fc0255d7963af02bcdd3f0a1/gptqmodel/quantization/macaq.py#L702-L770).
- W4A16 avoids the additional runtime activation-quantization error; it does not change the saved 4-bit weight grid.
- This port does not include the upstream MoE-specific kernels, W4A8 FP8 lane, cuDNN/CUTLASS backend, Diffusers/TTS pipelines, GGUF writer, or vLLM plugin. Do not infer those integrations from the method name.
- Report output quality separately from speed. Repository measurements are model/device/recipe-specific, not guaranteed performance or quality for another workload.

#### 🛠️ First things to check

| If you see… | Try this |
| --- | --- |
| `ImportError` for `MacaqConfig` from the package root | Import from `gptqmodel.quantization` |
| Divisibility error | Check each input width against 32 and `had_block`; choose compatible blocks or exclude the module |
| Unexpected quality loss | Evaluate W4A16 with the same weights to separate weight error from activation error; revisit calibration coverage |
| Torch fallback warning | Check the selected GPU ordinal, architecture and Triton availability |
| Low-sample fallback in logs | Inspect which modules received calibration tokens before interpreting quality or timing |

**Next:** validate on held-out data with [Evaluation](Evaluation), then choose a matching [Inference Backend](Inference-Backends).

## Source files

- [Config and validation](https://github.com/ModelCloud/GPTQModel/blob/13ee428f2177eda9fc0255d7963af02bcdd3f0a1/gptqmodel/quantization/config.py)
- [Quantizer](https://github.com/ModelCloud/GPTQModel/blob/13ee428f2177eda9fc0255d7963af02bcdd3f0a1/gptqmodel/quantization/macaq.py) and [processor](https://github.com/ModelCloud/GPTQModel/blob/13ee428f2177eda9fc0255d7963af02bcdd3f0a1/gptqmodel/looper/macaq_processor.py)
- [Torch/Triton modules](https://github.com/ModelCloud/GPTQModel/blob/13ee428f2177eda9fc0255d7963af02bcdd3f0a1/gptqmodel/nn_modules/qlinear/macaq.py) and [Triton primitives](https://github.com/ModelCloud/GPTQModel/blob/13ee428f2177eda9fc0255d7963af02bcdd3f0a1/gptqmodel/utils/macaq_triton.py)
- [MLX runtime](https://github.com/ModelCloud/GPTQModel/blob/13ee428f2177eda9fc0255d7963af02bcdd3f0a1/gptqmodel/nn_modules/qlinear/mlx_macaq.py)
- [Port scope, measured validation, and upstream credits](https://github.com/ModelCloud/GPTQModel/blob/13ee428f2177eda9fc0255d7963af02bcdd3f0a1/docs/macaq.md)

## See also

- [QuantizeConfig Reference](QuantizeConfig-Reference)
- [Packing Formats and Compatibility](Packing-Formats-and-Compatibility)
- [Inference Backends](Inference-Backends)
- [MLX and Apple Silicon](MLX-Apple-Silicon)
