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

GPT-QModel includes a native port of Huawei CSL's [MACaQ](https://github.com/huawei-csl/MACaQ), a calibrated quantizer for low-precision weights and activations. This page describes source revision [`0df23ef0a`](https://github.com/ModelCloud/GPTQModel/tree/0df23ef0a7cea28d2ed2682f92708077970a28e4).

## 🧭 Choose and understand

| Choose this when… | Consider another path when… |
| --- | --- |
| You can calibrate a supported model and want MXFP4 weights plus four-bit activations | You need calibration-free packing: compare [BitsAndBytes](BitsAndBytes) or [GGUF](GGUF) |
| You want to isolate activation rounding by comparing `"w4a4"` and `"w4a16"` | You need a GPTQ INT4 checkpoint/runtime: see [GPTQ](GPTQ) |
| Your runtime accepts native MACaQ state, or you want the MLX loader to run transform-free W4A16 in a stock MLX layer | Your deployment consumes GGUF: choose its supported formats in [GGUF](GGUF) |

**Before you start:** install [GPT-QModel](Installation-and-Quickstart), select a supported model, and prepare a representative calibration corpus. Input widths must be divisible by both 32 and `had_block`; there is no automatic padding. The LM head is not quantized. Native Triton execution is declared for NVIDIA CUDA and AMD ROCm `gfx1201`; use the Torch reference on other supported targets. [Backend details](#backends-and-packed-storage) describe the remaining limits.

**Read in three passes:** [use it](#quantize-save-and-reload) → [understand the solve](#-how-macaq-protects-the-output) → [tune controls](#configuration-reference). Still choosing? Start with [Choosing a Method and Dtype](Choosing-a-Method-and-Dtype).

## 🚀 Use it

### Quantize, save, and reload

```python
import torch
from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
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
model.quantize(CalibrationConfig(dataset=calibration_texts, batch_size=1), backend=BACKEND.AUTO)
model.save("./llama-macaq")
quantized = GPTQModel.load("./llama-macaq", backend=BACKEND.MACAQ_TRITON)
```

**API demo only:** the two short strings show the call sequence, not an accuracy recipe. Use a representative corpus and evaluate the resulting model. Save uses safetensors. On a compatible Apple Silicon MLX model, reload with `backend=BACKEND.MLX`; install the [MLX extra](MLX-Apple-Silicon) first.

### Export a MACaQ checkpoint to dense weights

Use [dequantize_model](Packing-Formats-and-Compatibility#conversion-and-migration-paths) with a local MACaQ checkpoint and a separate output directory. The converter recognizes the saved MACaQ method even when a rotation-free checkpoint uses the `mxfp4` format. It decodes the packed E2M1 weights, folds saved transforms into the effective weight in FP64, and rounds to the output dtype. In an indexed checkpoint, the dense weight goes to the shard that held `W_packed`, and any bias stays in its original shard.

The dense model represents the W4A16 effective weight. Use the packed MACaQ checkpoint for input-dependent W4A4 activation rounding. [Converter](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/utils/model_dequant.py) · [Dense export details](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/macaq.md#dense-hugging-face-export)

For one loaded projection, use `MacaqLinear.effective_weight()`. It folds the saved rotation and pre-scaling into the dense weight when present. The decoder works in FP64 tiles and returns FP32 by default. Pass `dtype=torch.float64` to keep the wider result. [Weight decoder](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/nn_modules/qlinear/macaq.py#L595)

## 🧠 Go deeper

### Method, format, and lifecycle

| Choice | Value | Meaning |
| --- | --- | --- |
| Method | `METHOD.MACAQ` / `"macaq"` | Calibration-based MACaQ solve, not a GPTQ variant or calibration-free conversion |
| Config | `MacaqConfig` | Import from `gptqmodel.quantization` |
| Format | `FORMAT.MXFP4_MACAQ` / `"mxfp4_macaq"` by default | Packed MXFP4 weights plus enabled MACaQ transform state; `"mxfp4"` when both transforms are disabled |
| Default activation precision | `"w4a4"` | MXFP4 weights and runtime MXFP4 activations |
| Alternative | `"w4a16"` | Same 4-bit weights with non-MXFP4 activations |

The default per-Linear solve captures a calibration Hessian, computes an activation-aware diagonal pre-scale (D1), applies a block-Hadamard rotation, rounds weights to OCP MXFP4, screens E8M0 exponent offsets using the Hessian, and optionally refines E2M1 levels with greedy flips. D1 and rotation can be disabled independently. Calibration uses a combined block subset; packed replay with the selected activation precision supplies inputs to later blocks. MACaQ shares calibration infrastructure with GPTQ, but uses a different grid, solve, checkpoint, and runtime.

When [EoRA](EoRA) runs after MACaQ, packed replay supplies the calibration inputs that EoRA uses to fit adapters for the quantized projections. [Packed replay implementation](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/looper/macaq_processor.py)

Supported [quantization continuation runs](Quantization-Lifecycle#9-checkpoints-and-continuationresume) record the packed module's actual `compute_dtype` so `BH` and `pre_scale` restore in the saved dtype even when the source model config declares another dtype. This prevents a resume schema mismatch without changing MACaQ's inference checkpoint format or relaxing continuation admission rules.

The solver now drops unused pre-rotation weight/Hessian references after rotation and releases the rotated Hessian after constructing the flip metric. This reduces temporary memory overlap before exponent screening and the flip sweep, especially when several modules quantize concurrently. Packed codes and E8M0 exponents are unchanged, and no new option is required. See [buffer-lifetime regression coverage](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/tests/test_macaq.py).

On NVIDIA CUDA, free-threaded Python builds use eager flip sweeps even if a native extension re-enables the GIL at runtime. On eligible targets, GPT-QModel serializes the first compiled call for tracing and autotuning. Subsequent calls can run concurrently on standard Python builds. Free-threaded ROCm `gfx1201` serializes every compiled call. Set `compile_flip=False` to use eager sweeps on any target.

Exponent screening accumulates E2M1 codes in UINT8 and widens signed-grid indices to INT32 for gathering, avoiding full INT64 planes while preserving the weight and activation tie rules. Compiled flip sweeps use `fullgraph=True` and keep converged iterations in the graph with masked no-op updates, avoiding a data-dependent early return whose Dynamo resume frames could retain the Hessian working set. A future graph break raises rather than silently retaining those frames. With that cycle removed, the flip path no longer forces a full `gc.collect()` after each Linear; processor finalization retains one collection as the end-of-run cleanup backstop. These are automatic memory/performance changes; `compile_flip` and the packed format retain their existing contracts. See [flip-sweep implementation](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/macaq.py).

OCP MXFP4 uses E2M1 values and one E8M0 scale byte per 32 values: nominally **4.25 bits/weight**, before enabled pre-scale, Hadamard, bias, and other model state. `mxfp4_macaq` is a checkpoint contract, not a new number system. Generic MXFP4 or GGUF MXFP4 checkpoints are not interchangeable with it: the tensor layout and enabled `pre_scale`/`BH` state must also match. See [rotation-free weight-only MXFP4](#rotation-free-weight-only-mxfp4) for the transform-free format.

#### 🔬 How MACaQ protects the output

The ridge calculation and D1 column balancing recover from FP32 reduction overflow on extreme finite inputs. CPU and CUDA use wider reductions where needed, and other accelerators use normalized reductions. The D1 gain is bounded before it returns to FP32. [MACaQ solver](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/macaq.py)

MACaQ accumulates the calibration Hessian in FP32. If you add calibration batches after calling `materialize_hessian()`, the next call adds their contributions to a copy of the previous sum. Earlier snapshots stay intact, and repeated calls without new batches preserve the sum and sample count. Projections that share an input each use an independent FP32 copy of the merged sum. GPT-QModel combines partial sums in a fixed device order, but splitting calibration across devices can change the last few bits through rounding. [Shared Hessian implementation](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/macaq.py#L999-L1092)

MACaQ computes its weight and Hessian transforms in FP32 under ambient autocast. The exponent screen uses FP64 scoring if a large finite Hessian diagonal could overflow the FP32 weighted sum. [MACaQ screening and transforms](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/macaq.md)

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

The source clamps small denominators and limits $p_j$ to $[10^{-4},10^4]$. Weight standard deviation uses the unbiased estimate across output rows, except for a single output row: that case uses population standard deviation (zero), then the same positive $10^{-8}$ floor as zero-variance columns. This keeps narrow single-output projections finite. Non-finite weight statistics, activation RMS or resulting pre-scales raise `ValueError` instead of emitting NaN artifacts; empty or non-2-D weights are also rejected. Default $\alpha=0.75$ is a recipe choice, not a learned parameter. With transformed Hessian $G=R^\top DHD R$, the weight objective is

$$
\min_{Q\ \text{on the MXFP4 grid}}\|Z(V-Q)^\top\|_F^2
=\sum_{i=1}^{N}(V_i-Q_i)^\top G(V_i-Q_i).
$$

With D1 balancing enabled, the solver rounds the pre-scale to BF16 before transforming the weights and Hessian. It widens those rounded values to FP32 for the math and returns the same BF16 pre-scale with the packed weights. Code selection and reconstruction loss therefore use the pre-scale that inference receives. [MACaQ quantizer](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/macaq.py)

Here $V_i,Q_i$ denote column-vector versions of weight row $i$. The practical solver approximates this discrete problem:

1. Round each block of 32 values to signed E2M1 magnitudes $\{0,0.5,1,1.5,2,3,4,6\}$ with a shared power-of-two scale.
2. Screen candidate scale exponents $\lfloor\log_2(\max|V_{\mathrm{block}}|)\rfloor-2+\mathrm{offset}$ using the diagonal of the metric.
3. Freeze exponents and greedily move individual values to adjacent E2M1 levels. For a decoded-value change $c$ at coordinate $j$, objective change is $c^2G_{jj}-2c\,g_j$, where $g=G(V_i-Q_i)$.

Exponent screening divides every candidate's residual by the same per-block power of two before squaring and applying the Hessian diagonal. This avoids false ties when scores for very small blocks underflow to zero or scores for very large blocks overflow to infinity. On multi-GPU runs, screening uses the weight tensor's GPU and restores the caller's current device afterward. [Normalized exponent screening](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/macaq.md#exponent-screen-is-scored-per-block-in-a-normalized-domain)

The refinement metric adds `ridge * mean(diag(G))` to the diagonal, rather than an absolute `ridge`. W4A4 also rounds transformed activations at runtime, adding an error source beyond this weight objective. W4A16 keeps the packed weights and avoids that extra activation rounding. See the [implementation](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/macaq.py) and [OCP MX specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf).

The quantizer computes relative reconstruction loss in the original weight coordinates. Negative or non-finite Hessian-weighted energies produce a loss of positive infinity. The quantizer result records `loss_status="unreliable_energy"` for a non-finite loss and `loss_status="ok"` for a finite one. [MACaQ loss calculation](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/macaq.py)

#### Configuration reference

All fields below are declared in `MacaqConfig`; inherited controls are covered in [QuantizeConfig Reference](QuantizeConfig-Reference).

| Field | Default | Contract |
| --- | --- | --- |
| `bits` | `4` | Forced to 4 |
| `block_size`, `group_size` | `32`, `32` | `block_size` must be 32; `group_size` is set to it |
| `desc_act`, `sym` | `False`, `True` | Fixed by this format |
| `had_block` | `32` | Power of two, at least 32; input width must divide into these blocks |
| `rotation` | `"hadamard"` | Per-layer `"hadamard"` or `"none"`; legacy `null` normalizes to `"hadamard"` |
| `do_flip` | `True` | Enable greedy code-level refinement |
| `n_flip_iters` | `256` | Nonnegative maximum sweep count |
| `fast_flip` | `True` | Active-set sweep |
| `compile_flip` | `True` | Compile sweeps on NVIDIA CUDA with a standard GIL-enabled Python build or on ROCm `gfx1201` with either Python build. Other targets use eager sweeps. |
| `ridge` | `1.0` | Nonnegative multiplier of the mean Hessian diagonal added to the flip metric |
| `pre_mode` | `"balance"` | `"balance"` or `"none"` |
| `pre_alpha` | `0.75` | D1 exponent in `[0, 1]` |
| `exp_screen` | `True` | Hessian-weighted exponent search |
| `exp_offsets` | `(1, 0, -1)` | Nonempty exponent-offset sequence; serialized as a list |
| `rounding` | `"reference"` | E2M1 midpoint rule. Use `"rne"` for OCP round-to-nearest-even on weights and Torch/Triton W4A4 activations. |
| `activation_precision` | `"w4a4"` | `"w4a4"` or `"w4a16"` |

`lm_head=True` is rejected. `dynamic` supports exclusions and per-module overrides of `had_block`, `rotation`, `do_flip`, `n_flip_iters`, `fast_flip`, `compile_flip`, `ridge`, `pre_mode`, `pre_alpha`, `exp_screen`, `exp_offsets`, `rounding`, and `activation_precision`. Other dynamic keys raise; bits, symmetric packing, and MXFP4 scale-block size are not per-module knobs.

The Python option remains `rotation`, but checkpoint configuration serializes this per-layer choice as `macaq_rotation` and writes the shared model-wide `rotation` key as `null`. Loaders and the `QuantizeConfig` factory restore `macaq_rotation` to the MACaQ setting, including `"none"`; it must not request a second model-wide rotation.

At an exact E2M1 midpoint, `rounding="reference"` chooses the smaller magnitude for weights and the larger magnitude for Torch and Triton W4A4 activations. Older checkpoints without a `rounding` field use this default.

Use `MacaqConfig(rounding="rne")` to choose the even magnitude code for weight encoding, including exponent screening, and for Torch and Triton W4A4 activations. For example, a scaled magnitude of 0.75 rounds to 1 and 1.25 also rounds to 1. MLX uses its own W4A4 activation conversion for either setting. [E2M1 midpoint rounding](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/macaq.md#e2m1-midpoint-rounding)

#### Rotation-free weight-only MXFP4

```python
from gptqmodel.quantization import MacaqConfig

config = MacaqConfig(
    rotation="none",
    pre_mode="none",
    activation_precision="w4a16",
)
```

This keeps calibrated Hessian-weighted exponent screening and optional flips while removing the activation rotation and D1 pass. It trades the default transform's accuracy benefit for less runtime work; evaluate that tradeoff on your model. `rotation` here selects a per-layer transform, not the model-wide rotation used by GPTQ. Keeping `pre_mode="balance"` with `rotation="none"` applies D1 only. W4A4 still quantizes activations and generally benefits more from rotation than W4A16.

With `rotation="none"` and `pre_mode="none"`, the Triton W4A4 path packs activations directly. If D1 prescaling is enabled without a rotation, the kernel uses an identity for its fused transform and packing pass. [Triton W4A4 dispatch](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/nn_modules/qlinear/macaq.py)

| Settings | Saved format | Transform buffers |
| --- | --- | --- |
| `rotation="none"`, `pre_mode="none"` | `FORMAT.MXFP4` / `"mxfp4"` | Neither `BH` nor `pre_scale` |
| Any enabled transform | `FORMAT.MXFP4_MACAQ` / `"mxfp4_macaq"` | `BH` for Hadamard; `pre_scale` for balance |

The config chooses `mxfp4` only when the base settings and every non-excluded dynamic override disable both transforms; an explicit `format` does not override this decision. Both formats retain `method="macaq"`. A bare `format="mxfp4"` without that method still resolves to GGUF.

When loading with `GPTQModel.load(source, backend=BACKEND.MLX)`, a transform-free **W4A16** layer becomes stock `mlx.nn.QuantizedLinear(mode="mxfp4", group_size=32, bits=4)`. Packed codes and E8M0 scales transfer without requantization. W4A4 and layers retaining transforms use the custom `MlxMACaQLinear` runtime. See [checkpoint conversion](MLX-Apple-Silicon#checkpoint-conversion-and-target-model-sanitization) and the [source guide](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/macaq.md#rotation-free-weight-only-mxfp4).

#### Backends and packed storage

| Backend | Runtime and limits |
| --- | --- |
| `MACAQ_TORCH` / `macaq_torch` | Portable Torch reference; FP16/BF16/FP32 activations, no training. Temporary reconstruction is limited to the current forward; no dense weight cache. |
| `MACAQ_TRITON` / `macaq_triton` | NVIDIA CUDA or ROCm **gfx1201** with Triton. W4A4 uses activation packing and `tl.dot_scaled` on packed E2M1 tiles. Other ROCm architectures are not qualified for this path. |
| `HUMMING` / `humming` | Opt-in NVIDIA CUDA W4A16 for plain OCP `mxfp4` with `rotation="none"`, `pre_mode="none"`, and E8M0 block-32 scales. [Humming requirements](Inference-Backends#humming-cuda-gemm) |
| `MLX` / `mlx` | Apple Silicon/Metal packed transfer into stock `QuantizedLinear` for transform-free W4A16, otherwise `MlxMACaQLinear`; FP16/BF16 checkpoint holders, no adapters or training. See [native MLX execution](MLX-Apple-Silicon#native-macaq-and-nf12-inference). |

Quantization preflight resolves AUTO to Triton on eligible configured CUDA/ROCm targets, otherwise Torch; an explicit Torch request remains Torch. Triton validation checks the selected GPU ordinal. The Torch/Triton modules require input width divisible by both 32 and `had_block`, support any output width, and do not auto-pad. Recognized Triton compilation, loading or device-access failures trigger a warning and switch the affected module to Torch. An out-of-memory error allows a later Triton retry, although the current Torch fallback may also run out of memory. Other errors, including invalid shapes and assertion failures, propagate to the caller and leave Triton enabled.

MACaQ backend discovery can run under `torch.device("meta")`. The static E2M1 lookup tables are explicitly created on CPU, so discovering the backend with a meta model shell does not require reading values from a meta tensor.

`MacaqLinear` (`MACAQ_TORCH`) permits Transformers static-cache compilation when the model's other kernels and generation settings allow it. Its eager forward copies a table from host to device, so eager CUDA-graph capture is unsupported. See [kernel capabilities](Kernel-Backends-Reference#compile-and-cuda-graph-capabilities).

The Torch forward accepts FP16, BF16, or FP32 activations, with a fixed activation dtype for each loaded module. `compute_dtype` is not a permanent override of the input dtype. Reload to change the run's activation dtype; see [Loading and Inference](Loading-and-Inference#activation-dtype).

When decoded MXFP4 weights could overflow or underflow in the activation dtype, the Torch fallback keeps weight decode and reduction in FP32 with autocast disabled for the reduction and rounds the final output to the input dtype. The quantization loss divides by the actual positive reference energy. For zero reference energy it reports zero if error energy is also zero and positive infinity otherwise. [Torch decode range](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/nn_modules/qlinear/macaq.py) · [Quantization loss](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/macaq.py)

Packing and direct `load_state_dict()` calls preserve the bias dtype independently of the model dtype. Casting the module to FP16 or BF16 before its first forward keeps an FP32 bias in FP32. After the first forward, loading a bias with a different dtype raises an error. Torch and the Triton W4A16 helper add a wider stored bias to the FP32 reduction before casting the output, rather than first rounding the bias to the activation dtype. This protects cancellation without retaining decoded weights.

The Triton W4A16 helper decodes temporary weights directly into the matmul's operand dtype. When stored scales can put reconstructed MXFP4 weights outside the activation dtype's range, it decodes into FP32 and uses FP32 operands through the matmul and bias addition before rounding the result. [W4A16 range check](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/nn_modules/qlinear/macaq.py) · [Triton helper](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/utils/macaq_triton.py)

Checkpoint buffers are `W_packed` (`uint8`, `[out_features, in_features / 2]`), `W_scales` (E8M0 bytes, `[out_features, in_features / 32]`), optional `bias`, and only the enabled transform buffers: `pre_scale` for balance and `BH` for Hadamard. MLX repacks the same nibble codes to uint32 words without changing E8M0 bytes. The custom runtime skips absent transforms; for W4A4 it uses `mx.qqmm` through 16 flattened rows, while larger calls explicitly quantize/dequantize activations before `mx.quantized_matmul`. W4A16 uses packed-weight matmul directly. Torch W4A16 also skips disabled transform passes; Triton W4A4 uses an in-memory identity block when no `BH` is stored so its fused activation pack remains available. Runtimes restore the input activation dtype and retain only quantized weights between calls.

### Scope and troubleshooting

- The Torch and Triton MACaQ layers raise `ValueError` during checkpoint loading if `W_scales` contains the reserved E8M0 NaN byte `0xFF` (255), or if any stored `pre_scale`, `BH`, or `bias` value is NaN or infinite. The error identifies the affected layer and buffer. [Checkpoint validation](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/nn_modules/qlinear/macaq.py)
- A usable calibration Hessian is required for the calibrated solve. When the configured low-sample `fallback` threshold triggers, the port instead uses MXFP4 RTN with an identity metric, no D1 pre-scale, and no flips. Configured exponent screening remains active under that identity metric, choosing by plain squared error. Without a triggered fallback, an unusable Hessian raises. This recovery path does not make the normal workflow calibration-free; see the [fallback implementation](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/macaq.py#L1119-L1159).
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
| `ValueError` for non-finite MACaQ weights | Check source weights for NaN or infinity. If the error names transformed weights, inspect the range after pre-scaling or Hadamard rotation. |

**Next:** validate on held-out data with [Evaluation](Evaluation), then choose a matching [Inference Backend](Inference-Backends).

At the smallest E8M0 scale (`2^-127`, byte 0), Triton W4A4 activation packing multiplies by `2^127` before E2M1 rounding. This preserves the midpoint rule even for tiny blocks. With `rounding="reference"`, a value of `3.5 × 2^-127` rounds to `4 × 2^-127`.

Finite nonzero MXFP4 blocks use their actual peak to choose an E8M0 exponent in `[-127, 127]`. This preserves tiny representable weights and W4A4 activation values. Exact-zero blocks keep their existing scale byte. Weight quantization raises `ValueError` for NaN or infinite source weights, including with `pre_mode="none"` and low-sample fallback. It also raises if pre-scaling or Hadamard rotation produces non-finite weights. W4A4 activation quantization propagates a non-finite activation block through the E8M0 NaN byte `0xFF`, including when the non-finite value appears after rotation. [Activation and decode source](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/utils/macaq_triton.py) · [Weight quantizer](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/macaq.py)

## Source files

- [Config and validation](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/config.py)
- [Quantizer](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/quantization/macaq.py) and [processor](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/looper/macaq_processor.py)
- [Torch/Triton modules](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/nn_modules/qlinear/macaq.py) and [Triton primitives](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/utils/macaq_triton.py)
- [MLX runtime](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/gptqmodel/nn_modules/qlinear/mlx_macaq.py)
- [Port scope, measured validation, and upstream credits](https://github.com/ModelCloud/GPTQModel/blob/0df23ef0a7cea28d2ed2682f92708077970a28e4/docs/macaq.md)

## See also

- [QuantizeConfig Reference](QuantizeConfig-Reference)
- [Packing Formats and Compatibility](Packing-Formats-and-Compatibility)
- [Inference Backends](Inference-Backends)
- [MLX and Apple Silicon](MLX-Apple-Silicon)
