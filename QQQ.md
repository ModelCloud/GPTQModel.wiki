# QQQ ⚡

<!-- navigation:start -->
[🏠 Home](Home) · [🧭 Choose a method](Choosing-a-Method-and-Dtype) · [🚀 Quickstart](Installation-and-Quickstart) · [🧰 Help](Troubleshooting-and-FAQ)

<details>
<summary>On this page</summary>

- [Overview](#overview)
- [Usage and configuration](#usage-and-configuration)
- [Workflow at a glance](#workflow-at-a-glance)
- [Concepts](#concepts)
- [⚙️ Advanced configuration](#-advanced-configuration)
- [Checkpoint restore](#checkpoint-restore)
- [Convert a QQQ checkpoint to dense weights](#convert-a-qqq-checkpoint-to-dense-weights)
- [Rotation and QQQ](#rotation-and-qqq)
- [Implementation internals](#implementation-internals)
- [GSQ refinement](#gsq-refinement)
- [Pitfalls and edge cases](#pitfalls-and-edge-cases)
- [Source files](#source-files)
- [See also](#see-also)

</details>
<!-- navigation:end -->

QQQ combines compact INT4 weights with dynamic INT8 activation operands for W4A8 inference. **For model authors who want to explore weight-and-activation quantization:** start here if your deployment can read QQQ's own packed layout, then compare quality and runtime behavior against weight-only GPTQ/AWQ.

<a id="qqq"></a>

## Overview

### 🧭 Is QQQ the right experiment?

| Choose this when… | Consider another path when… |
| --- | --- |
| You want W4A8 with dynamic per-token INT8 activation scaling and a QQQ-aware runtime | You want floating-point activation operands → ordinary [GPTQ](GPTQ) or [AWQ](AWQ) |
| You can collect calibration and meet symmetric 4-bit, contiguous group `128`/whole-row, and tile constraints | You need arbitrary bits, activation ordering, or a GPTQ `g_idx` checkpoint → [GPTQ](GPTQ) |
| You can validate native NVIDIA CUDA execution or accept a compatible portable runtime's trade-offs | You require a specific serving engine or device: verify its QQQ support first; a format name alone is insufficient |

**Your route:** 🧭 [Choose the method](#overview) · 🚀 [Quantize and load](#usage-and-configuration) · 🔬 [Math and scale hierarchy](#concepts) and [backend contracts](#kernelbackend-reference).


QQQ is a calibration-based, 4-bit weight quantization method with dynamically quantized 8-bit activations at inference. The project cites **QQQ: Quality Quattuor-Bit Quantization for Large Language Models** ([paper](https://arxiv.org/abs/2406.09904), [reference implementation](https://github.com/HandH1998/QQQ)). GPT-QModel supplies its own quantizer, looper processor, packed checkpoint format, native GPU runtime, portable Torch runtime, and Apple-silicon paths. Native device declarations and actual extension requirements are distinguished in the backend reference below.

QQQ's quality optimization uses activation statistics and a quadratic, Hessian-weighted error model. It is not simply a different name for ordinary GPTQ INT4 storage: the packed weights, scale hierarchy, and INT8 activation arithmetic have their own contract.

**Rotation is not automatically provided by this implementation.** Although rotation-based preprocessing is relevant to low-bit quantization, the QQQ quantizer and QQQ checkpoint do not implement a QQQ-specific rotation transform. The shared `rotation` configuration is inherited, but the loader currently accepts rotated checkpoints only for GPTQ/GPTQ_V2 and selected GPTQ backends. Leave `rotation=None` for QQQ. See [Rotation and QQQ](#rotation-and-qqq) before applying a rotation recipe.

| Identifier | Value | Meaning |
| --- | --- | --- |
| `METHOD.QQQ` | `"qqq"` | Calibration/quantization algorithm |
| `FORMAT.QQQ` | `"qqq"` | QQQ packed weight and scale checkpoint layout |
| `BACKEND.QQQ` | `"qqq"` | Native INT8-by-INT4 runtime |
| `BACKEND.QQQ_TORCH` | `"qqq_torch"` | Portable runtime consuming the same layout |
| `BACKEND.MLX` | `"mlx"` | Packed-weight transfer and MLX inference, subject to MLX compatibility checks |

For the surrounding model lifecycle, see [Quantization Lifecycle](Quantization-Lifecycle). For ordinary GPTQ checkpoints, see [GPTQ](GPTQ).

Implementation contracts on this page are checked against public source revision [`f692e07a2`](https://github.com/ModelCloud/GPTQModel/tree/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25); other releases and the reference implementation may differ.

## Usage and configuration

### ✅ Before you start

Install GPT-QModel and obtain access to a supported model. Budget for calibration activations and a dense Hessian/factorization workspace separately from the saved checkpoint size.

For **native NVIDIA CUDA** inference, plan for Linux, compute capability ≥ 8.0, FP16 or BF16 inputs, and a working QQQ JIT extension/toolchain. **AMD ROCm** uses compatible `QQQ_TORCH` operations rather than the CUDA-PTX native kernel. The portable class supports FP16, BF16, and FP32 and does not impose the native SM80 floor, but retains QQQ's shape/format constraints. Apple silicon has a separate [MLX path](#apple-silicon-two-distinct-mlx_qqq-components).

Keep `sym=True`, `desc_act=False`, and `rotation=None`. Verify tile and group compatibility before an expensive run; [the backend table](#kernelbackend-reference) lists those limits. The source of this distinction is [`QQQLinear` versus `QQQTorchLinear`](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/gptqmodel/nn_modules/qlinear/qqq.py), not the shared PyTorch `cuda` device spelling.


### Quantize and save a model

The example follows the repository's QQQ recipe. The model must be accessible to your Hugging Face account; substitute an accessible supported model if necessary. Calibration strings are tokenized through the model's tokenizer.

```python
import torch
from datashoal.hf_compat import load_dataset
from gptqmodel import CalibrationConfig, GPTQModel, QQQConfig

model_id = "meta-llama/Llama-3.2-1B-Instruct"
output_path = "Llama-3.2-1B-Instruct-QQQ-4bit"

dataset = load_dataset(
    "allenai/c4",
    data_files="en/c4-train.00001-of-01024.json.gz",
    local_only=False,
    split="train",
    streaming=True,
)
calibration = [row["text"] for row in dataset.take(256)]

qcfg = QQQConfig(
    bits=4,
    group_size=128,
    desc_act=False,
    mse=2.4,
)
model = GPTQModel.load(model_id, qcfg, dtype=torch.float16)
model.quantize(CalibrationConfig(dataset=calibration, batch_size=1, concat_size=2048))
model.save(output_path)
```

`mse=2.4` and the 256-record, 2,048-token choices follow the public example; they are **not constructor defaults or an accuracy guarantee**. Match calibration to your deployment and evaluate held-out data. For whole-row quantization, change `group_size` to `-1`. Both layouts require symmetric weights and disabled activation ordering.

Llama 3 checkpoints with RoPE type `"llama3"` exclude BOS attention sinks from QQQ calibration statistics by default. The forward still processes those tokens. Set `attention_sink=()` in `CalibrationConfig` to keep BOS in the Hessian. See the [calibration policy](Quantization-Lifecycle#calibrationconfig-data-and-policy) and the [Llama definition](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/gptqmodel/models/definitions/llama.py).

### Load for inference

Select a QQQ-aware backend, not a GPTQ backend:

```python
import torch
from gptqmodel import GPTQModel
from gptqmodel.utils.backend import BACKEND

# Linux, supported NVIDIA CUDA GPU and native QQQ extension:
model = GPTQModel.load(
    "Llama-3.2-1B-Instruct-QQQ-4bit",
    device="cuda:0",
    backend=BACKEND.QQQ,
    dtype=torch.float16,
)
```

```python
from gptqmodel import GPTQModel
from gptqmodel.utils.backend import BACKEND

# Portable implementation, including CPU inference:
model = GPTQModel.load(
    "Llama-3.2-1B-Instruct-QQQ-4bit",
    device="cpu",
    backend=BACKEND.QQQ_TORCH,
)
```

The default QQQ packing route in `quantize()` uses `BACKEND.QQQ_TORCH` on AMD ROCm, CPU, and NPU. On other targets, `BACKEND.AUTO` can fall back to `QQQ_TORCH` when the native kernel fails validation for the device, model dtype, or runtime. The QQQ processor uses the portable class on Darwin. Both backends enforce QQQ's packed-shape restrictions. [Packing backend selection](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/gptqmodel/models/base.py)

See [Loading and Inference](Loading-and-Inference) for generation, tokenizer, and placement APIs.

<!-- workflow:start -->
## Workflow at a glance

![Calibrated W4 weights and dynamic A8 execution. Weight preparation and native inference have different responsibilities.](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/qqq.svg)

**Reading the diagram:** Independent preparation and execution concerns; neither uses model rotation. QQQ_TORCH and MLX have separate execution paths.

<details>
<summary>Text version of the workflow</summary>

- **Weight preparation:** Collect Gram statistics → Damp and factor → Quantize 4-bit weights → Pack QQQ state.
- **Native QQQ forward:** Use FP16 or BF16 input → Quantize rows to INT8 → Run packed W4A8 GEMM → Restore output contract.

</details>

[Open full-size SVG](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/qqq.svg)
<!-- workflow:end -->

## Concepts

### Quadratic error compensation

The intuition is the same local error-compensation idea used by GPTQ: round a weight column, estimate how that perturbs observed outputs, and adjust columns still to be rounded. QQQ adds its own grouped weight-scale representation for the W4A8 runtime.

With row-token inputs `X ∈ ℝ^(T×K)`, original weights `W ∈ ℝ^(N×K)`, reconstructed weights `Ŵ`, and `H = (2/T) XᵀX`, the layerwise reconstruction target is:

```math
\min_{\widehat W}\;\|XW^T-X\widehat W^T\|_F^2
=\frac{T}{2}\operatorname{tr}\!\left((W-\widehat W)H(W-\widehat W)^T\right).
```

Here `T` is the captured row/token count, `K` the input width, and `N` the output width. The actual solve damps `H` and performs sequential approximations on a constrained quantization grid; it does not find a global full-model optimum. Runtime INT8 operand rounding introduces another error source beyond this weight-reconstruction objective.


For Linear and Transformers `Conv1D` layers, `QQQ.add_batch()` flattens all leading activation dimensions, including 4-D multi-head latent attention (MLA) captures. It accumulates an input Gram matrix on each input device and counts the resulting rows. `materialize_hessian()` merges those partials in FP32 and scales their sum by `2 / total_samples`.

Materialization is repeatable: previously finalized statistics and newly captured partials merge by sample count, on the requested target device, without discarding earlier batches or renormalizing twice. Ungrouped `nn.Conv1d` and `nn.Conv2d` capture unfolds the actual convolution inputs, including numeric/`same`/`valid` padding and supported nonzero padding modes; grouped convolutions (`groups != 1`) raise before calibration. This capture support does not imply every packed linear inference backend can execute a convolution.

The quantization pass:

1. Copies the weight to an FP32 working matrix, transposing Transformers `Conv1D` weights and flattening `Conv2d` weights when necessary.
2. Neutralizes dead input columns in the Hessian/weight pair before fitting the initial per-channel grid.
3. Adds `damp_percent * mean(diag(H))` to the diagonal.
4. Computes an upper Cholesky factor of the inverse damped Hessian.
5. Quantizes successive columns and propagates their scaled errors into the remaining columns, processing 128-column blocks by default.

The quadratic objective accounts for which weight errors matter to the layer's observed inputs. Calibration coverage therefore matters; it is not interchangeable with weight-only round-to-nearest quantization. Some compatible CUDA cases use the shared fused GPTQ block-update kernel instead of issuing a small eager operation for each column. That optimization does not change the QQQ checkpoint format.

The Torch solver keeps FP32 loss scratch for one column block at a time. Both the eager and fused paths reduce each block to a device scalar before processing the next block. [QQQ loss memory](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/docs/quantization-memory.md#9-qqq-reduces-its-loss-inside-each-block)

### Whole-row and grouped weight quantization

For Transformers `Conv1D`, QQQ uses logical `[out_features, in_features]` order for fitting per-output scales and packing. The source module's temporary replay weight uses its original `[in_features, out_features]` order. [QQQ packing](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/gptqmodel/nn_modules/qlinear/qqq.py)

`group_size` refers to contiguous input columns within an output channel, not the calibration batch size.

| Setting | Quantization representation | Packed runtime interpretation |
| --- | --- | --- |
| `group_size=-1` | One symmetric quantizer per output row; signed 4-bit codes | Signed nibbles are represented in the runtime's INT8 domain with a factor of 16; `s_channel` supplies the output-channel scale and `s_group` is empty |
| `group_size=128` | Contiguous groups of 128 input columns; grouped codes use the centered unsigned 4-bit representation | `s_group` supplies the group-to-channel scale ratio; grouped values are rounded/clamped into the signed INT8 domain and `s_channel` supplies the channel scale |

The scalar quantization helper distinguishes symmetric whole-row quantization from grouped quantization. `sym=True` remains the supported *runtime contract* in both cases; grouped unsigned storage does not mean `sym=False` checkpoints are supported.

Symmetric range fitting centers every group on zero, including groups whose weights are all nonnegative. The Torch quantizer and MLX fixed-parameter/dynamic-group paths use the mirrored range rather than fitting `[0, max]` against a fixed midpoint zero. This repairs excessive positive clipping without changing bits, group sizes, or the checkpoint layout.

When you restore a Torch QQQ `Quantizer` with `load_state_dict()`, `ready()` reflects the loaded scales. If every scale is nonzero, `quantize()` can use the restored grid immediately. The load also recomputes `code_lo` and `code_hi` from the restored grid using the destination quantizer’s most recent `value_limit` from `find_params()` (default `None`). [QQQ grid restoration](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/gptqmodel/quantization/qqq.py)

In Torch QQQ, the grouped affine fit, affine MSE shrink candidates, and affine weight-only fallback grids use the shared overflow-safe scale calculation. If subtracting two finite endpoints overflows, such as for a BF16 group spanning `-2**127` to `2**127`, the fit divides each endpoint by `maxq` before subtracting. Groups whose span is finite keep the usual arithmetic. [QQQ quantizer](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/gptqmodel/quantization/qqq.py)

QQQ also bounds selected codes by the finite range of the source weight dtype. For example, a grouped FP16 fit with an absolute maximum of `61440` can otherwise select code zero, which reconstructs to `-65536` and becomes `-inf` on cast. The bound applies to eager and fused column updates and to weight-only fallback fits, including when smoothing is enabled. [Finite-range fitting](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/docs/quantization-scale-storage.md#the-qqq-solvers)

The local `Quantizer.fit_weight(weight, limits)` requires a `FitLimits` instance derived from the source module or replay dtype and returns a `WeightGrid` containing `scale`, `zero`, `code_lo`, and `code_hi`. Whole-row, dynamic-group, static-group, CPU OOM fallback, and RTN fallback fits use this entry point. Smoothed RTN fallback derives limits using the block's restoration factor. Eager and fused consumers read the current quantizer buffers, which update together on refitting and follow device moves. [Weight-grid contract](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/docs/quantization-grid-bounds.md)

The affine fallback strategies `MIDPOINT`, `MEAN`, `MEDIAN`, and `STDCLIP` apply the block’s `FitLimits.scale_floor` before choosing codes. With smoothing, the floor accounts for the factor that restores the original weight range. [Affine fallback](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/gptqmodel/quantization/fallback_smooth.py)

QQQ’s local `Quantizer.fit_weight()` applies `FitLimits.max_abs_value` during fitting. Grouped storage uses FP16 `s_group = scale / s_channel`, so `FitLimits.scale_floor` is unused by this local quantizer. [QQQ quantizer](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/gptqmodel/quantization/qqq.py)

Grouped quantization also computes an additional whole-row 8-bit scale (`scale_extra` in the quantizer result, `s_extra` at packing). It is fitted to the **quantized** weight `Q`, not the original dense weight: error propagation can expand `max(abs(Q))`, and using the original range would saturate exported INT8 codes. This is necessary for the QQQ W4A8 runtime. Do not drop it when implementing a packer or calling `pack()` directly. Internally, `group_size=-1` becomes `K` in the linear module, and the module treats any effective `group_size == K` as whole-row storage (empty `s_group`). In particular, `K=128, group_size=128` takes that storage branch; it is not a distinct one-group grouped layout. The quantizer likewise omits the extra scale when its resolved group size equals `K`.

The INT8 channel-scale fit also uses `fit_weight(Q, FitLimits.for_module(layer))`, applying the source module's finite reconstruction limit to this post-processing step. [Channel-scale fitting](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/gptqmodel/quantization/qqq.py)

### Dynamic activation quantization

For activation row `a_t`, the idealized row quantizer is `s_t = max_j |a_tj| / 127`, `q_tj = clip(round(a_tj / s_t), -128, 127)`, and `â_tj = s_t q_tj`. A zero row uses `s_t=1`. The scale is recomputed for each current row, so a saved static activation-scale tensor is unnecessary. The formulas describe the operand representation; external layer inputs/outputs can still be FP16/BF16.


For each flattened input row/token, the runtime computes an absolute maximum, divides by 127 to obtain an activation scale, rounds scaled activations, clamps to `[-128, 127]`, and converts to `torch.int8`. Matrix multiplication is followed by activation and output-channel rescaling and optional bias/adapter application.

The Torch path applies the activation and channel scales to the FP32 reduction. If the usual order produces a non-finite result, it retries those elements with the other scale applied first, preserving finite results that would otherwise overflow in an intermediate product. [Scale application](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/gptqmodel/nn_modules/qlinear/_numerics.py)

This is runtime activation quantization. There is no static activation-scale calibration artifact to supply separately. Also, it does not turn `FORMAT.QQQ` into a generic GPTQ checkpoint: the QQQ packed representation must still be interpreted correctly.

`QQQLinear.dynamic_quant()` computes the maximum and division by 127 in FP32, so tiny nonzero scales are not narrowed to FP16 before activation quantization. A zero row uses scale `1.0` and produces zero INT8 codes. Eligible contiguous CUDA inputs use an operation-local Triton quantizer; other inputs use the FP32 Torch implementation. The native CUDA backend quantizes FP16 and BF16 inputs directly. The activation scale arithmetic stays in FP32, and the epilogue writes the original activation dtype. The Triton row quantizer propagates an input NaN through the row's FP32 scale, so INT8 conversion cannot silently hide it as a finite activation. The MLX runtime preserves FP16, BF16, and FP32 inputs before the Metal quantizer reads the values in FP32. Other dtypes fall back to FP16 before quantization. The result is returned in the original input dtype.

Direct callers of `gptqmodel/nn_modules/qlinear/qqq_triton.py::dynamic_quant()` may pass strided activation views: the helper makes a contiguous copy before row-wise quantization. The higher-level `QQQLinear.dynamic_quant()` dispatch still requires contiguous input for its Triton branch and otherwise uses Torch; the helper fix does not change that selection rule.

Torch and Triton reserve the unit scale for rows with an absolute maximum of exactly zero. If a positive maximum divided by 127 rounds to zero in FP32, they use the least positive FP32 subnormal, `2**-149`, so the row can retain nonzero codes. The Metal quantizer has no corresponding floor and its behavior at this boundary is unverified. [QQQ activation grid contract](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/docs/qqq-activation-grid.md)

The Torch branch also packs its quantized INT8 result contiguously before passing it to native `qqq_gemm`, which reads row-major activations without a stride argument. Column-strided or transposed 16-bit inputs therefore preserve their logical values instead of silently producing incorrect native output. The temporary copy contains INT8 activations; packed weights and the activation-scale rule are unchanged. See the [native activation boundary](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/gptqmodel/nn_modules/qlinear/qqq.py).

## ⚙️ Advanced configuration

### `QQQConfig` reference

`QQQConfig` is a dataclass derived from `GPTQConfig`. Its own field declarations and method defaults are:

```python
@dataclass
class QQQConfig(GPTQConfig):
    method: METHOD = field(default=METHOD.QQQ)
    format: FORMAT = field(default=FORMAT.QQQ)
```

The following table distinguishes normalized defaults from runtime restrictions. Inherited constructor fields are not evidence that every GPTQ feature is implemented for QQQ.

| Field | Default after normalization | QQQ behavior/constraints |
| --- | --- | --- |
| `method` | `METHOD.QQQ` | Only QQQ is allowed by this config class |
| `format` | `FORMAT.QQQ` | QQQ's supported export format |
| `bits` | `4` | Both QQQ kernels support only 4-bit weights |
| `group_size` | `128` | Runtime supports only `128` and `-1` |
| `sym` | `True` | `QQQConfig` raises `ValueError` at construction for `sym=False` at the top level or in a `dynamic` layer override |
| `desc_act` | `False` | `True` normalizes to `False` with `group_size=-1` and raises for grouped layouts. |
| `act_group_aware` | `False` | `True` raises at config construction, including in dynamic overrides |
| `gptaq` | `None` | QQQ configs and dynamic overrides reject a non-`None` GPTAQ setting |
| `damp_percent` | `0.05` | Applied relative to the mean Hessian diagonal; validated as strictly between 0 and 1. Raised from 0.005; explicit saved/caller values remain authoritative. |
| `damp_auto_increment` | `0.001` | Additive damping increment for Hessian recovery. A value of `0` makes one attempt at `damp_percent` and disables numerical recovery. |
| `static_groups` | `False` | Precomputes group parameters for positive group sizes; excludes the MLX quantization fast path. Do not combine with `group_size=-1`: the implementation iterates `range(0, columns, groupsize)` without resolving `-1` first |
| `mse` | `MSEConfig(norm=0.0, grid_budget=None, clip_grid_budget=None)` | A positive `norm` enables scale shrink-grid search; a number such as `2.4` is normalized to that norm |
| `dynamic` | `None` | Processor handles layer exclusion and inherited override lookup. For `desc_act`, validation uses each rule's effective `group_size`. |
| `pack_dtype` | `torch.int32` | Only supported packed dtype |
| `pack_impl` | `"auto"` | Shared packing hint; QQQ uses its own packer/layout rather than generic GPTQ `qweight/qzeros` |
| `true_sequential` | `True` | Shared sequential quantization lifecycle |
| `lm_head` | `False` | Output head is not quantized unless requested and supported by the model definition |
| `rotation` | `None` | Keep unset for supported QQQ loading; see below |
| `fallback` | `Fallback(strategy=FallbackStrategy.RTN, threshold="0.5%", smooth=None)` | Low-coverage fallback before Hessian error propagation, also consulted on inverse failure; zero-sample modules always use RTN, including with `fallback=None` |
| `device` | `None` | Resolved by the model/device-placement lifecycle |
| `offload_to_disk` | `True` | Shared quantization offload behavior |

With `static_groups=False` and grouped weights, QQQ fits each group's scales from the working weights after the preceding groups have propagated their error. Processing blocks stop at group boundaries, including on the eligible fused update path. [QQQ solver](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/gptqmodel/quantization/qqq.py)

`MSEConfig.grid_budget` sizes candidate chunks in the shrink-grid search. It accepts bytes or a size string such as `"256M"`. `None` chooses the device-derived budget and `0` requests single-candidate chunking. Use only `norm` and `grid_budget` in QQQ configs. The AWQ-only `clip_grid_budget` raises when set on QQQ.

```python
from gptqmodel import QQQConfig
from gptqmodel.quantization import MSEConfig

qcfg = QQQConfig(
    group_size=128,
    mse=MSEConfig(norm=2.4, grid_budget="256M"),
)
```

The remaining shared placement, offload, adapter, telemetry, and Hessian configuration fields are documented in [QuantizeConfig Reference](QuantizeConfig-Reference). Their presence on the base config must not be read as a promise that QQQ consumes GPTQ-specific options such as GPTAQ or FOEM.

## Checkpoint restore

QQQ packed modules can be reconstructed inside a `torch.device("meta")` context during checkpoint restore. Their fixed packing/unpacking permutations are inverted as Python lists and materialized explicitly on CPU, even while checkpoint weight buffers remain meta. This avoids attempting `tolist()` or copying data from a meta permutation tensor; the runtime moves real permutation metadata to the packed weight's device when needed. The metadata is not a dense weight cache, and this fix does not widen the supported checkpoint/resume model or processor set.

If an older revision fails in `QQQLinear._get_perms()` while restoring packed modules, upgrade rather than editing packed checkpoint tensors. See the [restore contract](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/docs/quantization-lifecycle-contracts.md#qqq-permutation-tables-during-checkpoint-restore) and [checkpoint troubleshooting](Troubleshooting-and-FAQ#checkpoint-resume-and-interruption-recovery).

When packed `QQQLinear` modules are rehomed to `QQQTorchLinear`, the target's failed-shape cache is initialized lazily before clearing it. Class switching therefore no longer assumes the portable constructor already ran, and the packed buffers remain intact for the first portable forward.

## Convert a QQQ checkpoint to dense weights

Use the checkpoint dequantizer to turn a local QQQ safetensors checkpoint into a dense Transformers checkpoint. It runs on CPU by default and accepts single-file and sharded checkpoints.

```python
from gptqmodel.utils.model_dequant import dequantize_model

dequantize_model("/models/qqq", "/models/qqq-dense")
```

The decoder supports symmetric 4-bit layers with `group_size=128` or `-1` (whole-row), including per-layer overrides saved in `dynamic`. It reconstructs floating-point weights from the packed QQQ buffers and carries over saved biases for dense inference. See [conversion and migration paths](Packing-Formats-and-Compatibility#conversion-and-migration-paths) for output directory, dtype, and resume options. [Decoder source](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/gptqmodel/utils/model_dequant.py)

## Rotation and QQQ

Rotation, activation ordering, and packed-layout permutations are three different operations:

| Operation | Implementation | QQQ status |
| --- | --- | --- |
| Orthogonal model rotation | Shared `fuse_layer_norms()` / `rotate_model()` in the model quantization lifecycle; `rotation` choices `"hadamard"` and `"random"` | Not a supported QQQ checkpoint-loading path: loader requires GPTQ/GPTQ_V2 and selected GPTQ backends |
| GPTQ activation ordering | Reordering input columns by Hessian diagonal, normally represented with group-index metadata | Explicitly rejected: QQQ's runtime has contiguous group scales and no stored `g_idx` mapping |
| QQQ packing permutation | Nibble interleave and scale permutations in `QQQLinear.pack()` | Required representation transform, not an orthogonal/model rotation |

`gptqmodel/quantization/qqq.py` does **not** call `rotate_model()` or store rotation matrices. The shared model quantization code can enter rotation setup when the inherited field is set, but that is not an end-to-end QQQ compatibility guarantee: quantization then restricts the backend to `GPTQ_TORCH`, `GPTQ_TRITON`, `GPTQ_W4AFP8`, or `GPTQ_W4A_NVFP4`, and loading also requires `FORMAT.GPTQ` or `FORMAT.GPTQ_V2`. These restrictions exclude the normal QQQ backends and format.

Consequently, do not advertise `QQQConfig(rotation="hadamard")` as a supported round-trip recipe, and do not confuse the packer's permutations with automatic outlier-removing rotation. If experimenting with externally rotated models, rotation-aware model/runtime reconstruction is your responsibility; saving QQQ weights alone does not establish that compatibility. See [Rotation, Smoothing, and Norm Tuning](Rotation-Smoothing-and-Norm-Tuning).

## Implementation internals

The native workspace uses one lock per 64 output columns for each parallel batch-64 problem. This covers narrow `N=64` and `N=192` projections without the underallocation from the old `N // 128 * 16` formula. Direct `mul()` callers must supply zeroed scratch of at least `ceil(N / 64) * max_par` INT32 entries; feature widths still obey the native 64-column alignment.

### Quantizer API and results

Eager QQQ keeps the within-block error product and subtraction in FP32 under ambient autocast. [QQQ quantizer](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/gptqmodel/quantization/qqq.py)

The principal source signatures are:

```python
# gptqmodel/quantization/qqq.py — QQQ methods
def __init__(self, module: nn.Module, qcfg: Optional[QuantizeConfig] = None):
    ...
def add_batch(self, inp, out):
    ...
def materialize_hessian(self, target_device: Optional[torch.device] = None) -> torch.Tensor:
    ...
def quantize(
        self,
        blocksize=128,
):
    ...
```

`Quantizer` in the same file implements parameter search, MSE search, and pseudo-quantization. In low-level `trits=True` mode, MSE evaluates three-level grids by shrinking their positive and negative endpoints. `QQQ` owns calibration statistics and the sequential error-compensation pass. With `sym=True`, its weight-only fallback centers the strategy-selected endpoints at zero using the larger absolute endpoint as the radius.

`quantize()` returns the tuple consumed by `QQQProcessor.process()`:

```python
(wq, q_scales, q_zeros, q_g_idx, duration, avg_loss,
 damp, q_scales_extra, nsamples)
```

`wq` is a floating pseudo-quantized weight for replay and packing. The remaining tensors are quantization metadata, not an already packed inference layer. Although the quantizer returns zeros/group indices through the common interface, the final QQQ runtime stores `B`, `s_channel`, and `s_group`, not a generic GPTQ `g_idx` buffer.

The seventh result reports the selected damping fraction times the original mean Hessian diagonal. The dedicated fallback routine returns `0.0` in that slot. Normal-path numeric loss is the summed Hessian-scaled column error divided by the captured token count. Fallback paths may return a descriptive string instead.

QQQ raises `ValueError` if the source weights or calibration Hessian contain NaN or infinity. This check also covers the Hessian diagonal supplied to fallback. Before returning, both the main solver and fallback check the reconstructed weights, scales, zero points and any extra channel scales. The error identifies which tensor contains non-finite values.

When calibration spans devices, QQQ combines Hessian partials in device type and index order. GSQ uses the same order for its Hessian and cross moments, so worker completion order cannot change the order of floating-point additions.

QQQ first probes `damp_percent` using the shared GPTQ recovery policy. If factorization fails and `damp_auto_increment` is positive, it can probe a bounded additive grid below 1, then try diagonal-floor recovery. A classified allocation failure on a CUDA-namespace device, including HIP-backed ROCm, restores the original diagonal and reruns the recovery policy on CPU. This includes solver workspace errors such as `CUSOLVER_STATUS_ALLOC_FAILED` and `HIPSOLVER_STATUS_ALLOC_FAILED`. The retry moves working weights and static-group scales/zeros to CPU and refits the active quantizer. The solver releases the dense Hessian before the block pass. [QQQ solver](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/gptqmodel/quantization/qqq.py)

If **no calibration samples** reach a module, QQQ warns and forces data-independent RTN before treating zero Hessian columns as dead. This also applies with `fallback=None`, a disabled threshold, or a different configured strategy, preventing an unvisited expert from becoming all-zero solely because it was not routed. The guard releases its Hessian state and returns through `_fallback_quantize()`.

For **nonzero but insufficient coverage**, QQQ checks `Fallback.threshold` before using the Hessian for error propagation, not only after a factorization failure. An observed count strictly below the resolved absolute/percentage threshold releases Hessian state and uses the configured fallback strategy; equality does not trigger fallback. `fallback=None` or a disabled threshold bypasses this early low-sample policy, but not the mandatory zero-sample RTN guard.

With `Fallback(smooth=SmoothMSE())`, the fallback shrink search runs only if the effective group size meets the smoother's threshold. QQQ can use the Hessian diagonal saved before releasing the full Hessian to weight reconstruction error by measured input-channel energy. See [smoother behavior](Rotation-Smoothing-and-Norm-Tuning#fallback_smoothpy-numerical-contract).

In the ordinary Hessian solve, QQQ uses the same [in-place block error propagation](GPTQ#4-block-and-column-loop) as GPTQ. It accumulates each block's error directly into the trailing columns without allocating a separate product buffer. [QQQ solver](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/gptqmodel/quantization/qqq.py)

If numerical recovery finds no valid factor, QQQ uses the selected fallback strategy when the configured coverage threshold permits it. Otherwise it raises a linear algebra error naming the module and damping settings. `mock_quantization=True` bypasses the Hessian solve and selects the data-independent RTN grid without changing the QQQ checkpoint layout. The NaN-loss retry uses the same path.

For Conv2d calibration, GPTQ and QQQ preserve height/width padding order before unfolding activation rows, including rectangular `same` kernels, unequal per-axis padding and grouped convolutions. The captured rows follow the convolution's receptive fields rather than swapping its spatial padding axes.

### `QQQProcessor` lifecycle

| Stage | Work performed |
| --- | --- |
| Preprocess | Selects the QQQ linear class, clones config for the module, handles dynamic exclusions/override lookup, creates a `QQQ` task, resolves fallback/expected calibration tokens, configures the scalar quantizer |
| Calibration hook | Passes captured layer inputs/output to `add_batch()`; per-device partials avoid repeatedly moving all activations to one device |
| Process | Calls `quantize()`, frees task statistics, moves scales/zeros/group indices and extra scales to CPU, records logs/results, and installs the pseudo-quantized weight for subsequent calibration replay |
| Submodule finalization | Creates the actual QQQ quantized module, packs replay weights and scales, replaces the original layer and releases its full-precision weight |
| Finalization | Marks the model quantized and sets `METHOD.QQQ`; `FORMAT.QQQ` comes from the config. Then performs shared cleanup |

The processor configures its `Quantizer` from the module's cloned, dynamically resolved config: bits, symmetry, MSE norm, and group size agree with the task's solve and packing layout. A per-module `group_size=-1` therefore uses whole-row quantization instead of retaining the global grouped quantizer. This does not relax QQQ's 4-bit, symmetric, `-1`/`128` group-size contract or make unsupported values valid inside `dynamic`.

See [Looper Processors](Looper-Processors) for processor ordering, replay, and adapter interactions.

### `FORMAT.QQQ` storage and packing

For a layer with input width `K` and output width `N`:

| Tensor | Shape | Dtype | Meaning |
| --- | --- | --- | --- |
| `B` | `(K // 16, N * 2)` | `torch.int32` | Permuted 4-bit weights; eight nibbles per word |
| `s_channel` | `(1, N)` | `torch.float32` | Per-output-channel scale |
| `s_group` | `(K // group_size, N)` when the effective group size differs from `K`; `(0,)` otherwise | `torch.float16` | Group-scale ratios in QQQ order |
| `bias` | `(N,)` when present | Source or checkpoint dtype | Linear bias. Packing and state-dict reload preserve its dtype and range. |
| `workspace` | `ceil(N / 64) * max_par` elements (`max_par=16`) | `torch.int32` | Retained non-persistent compatibility buffer; native forwards use fresh per-call locks of this size |

Native accumulation scratch is allocated per call with `torch.empty`: `_reduce_scratch()` returns a contiguous `(max_par * 64, N)` INT32 tensor, with `max_par=16`, for both eager and `torch.compile` execution. The kernel writes each scratch slice before reading it, so zero-initialization is unnecessary. `_split_k_locks()` separately allocates a fresh zeroed INT32 lock array of `ceil(N / 64) * max_par` entries for every forward. The kernel no longer reads the registered `workspace` buffer, so overlapping calls cannot corrupt each other's shared split-K counters. Each call releases its scratch to the Torch caching allocator after use; allocator-reserved memory may remain reusable. Neither scratch allocation is part of the saved packed-weight payload. See [kernel scratch lifetime](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/docs/kernel-scratch-lifecycle.md).

On checkpoint continuation, GPT-QModel restores persistent packed tensors from the safetensors artifact with `load_state_dict(assign=True)`. It then materializes a non-persistent compatibility `workspace` still on meta as zeroed CPU storage. The workspace stays outside the saved state. See [resume materialization](Memory-Offload-and-Multi-GPU#completed-module-disk-offload).

The portable CPU packed path builds its INT4 kernel layout and unpermuted scales, then verifies that it can reconstruct `B`, `s_group`, and `s_channel` with matching shapes, dtypes, and values. On success, it releases those checkpoint buffers and retains only their descriptors alongside the packed cache, avoiding duplicate resident weight layouts. Scale caches keep their checkpoint dtypes; the kernel call widens group scales as needed. An unverified inverse keeps the checkpoint buffers. `state_dict()` reconstructs the canonical tensors on demand. When `GPTQModel.save()` materializes those tensors, it releases the derived packed cache rather than retaining both layouts. The next eligible CPU forward rebuilds the cache and drops the checkpoint copy only after verifying the inverse again. Cache clearing and device/dtype moves restore the checkpoint tensors before changing the layout. No dense or expanded inference weight cache is retained. [CPU layout and serialization source](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/gptqmodel/nn_modules/qlinear/qqq.py).

GPT-QModel saves a named, zero-element `s_group` tensor for every per-channel layer, including any layer whose effective group size spans the input. The loader accepts older checkpoints that omitted this key when the layer expects an empty tensor. It still raises `ValueError` naming any missing `B`, `s_channel`, or nonempty grouped `s_group` buffers. [Checkpoint validation](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/gptqmodel/utils/model.py)

A QQQ layer moved to the portable CPU backend after quantization initializes its own runtime state without requiring a save and reload. Concurrent first forwards serialize the packed-cache build so no caller reads checkpoint tensors after the packed layout has replaced them.

`post_init()` normalizes channel scales to FP32 and group scales to FP16. `pack()` applies the QQQ weight/nibble and scale permutations and packs bounded chunks rather than retaining an expanded inference weight matrix. Its signature is:

```python
def pack(self, linear: torch.nn.Module, scales: torch.Tensor, s_extra=None):
    ...
```

When a group spans the full input row, packing and loading require one finite, nonnegative channel scale per output. The stored `s_channel` shape is `(1, out_features)`. Packing accepts a zero scale only for an all-zero weight row and encodes that row with nibble 0.

Grouped packing requires one finite, positive FP32 `s_extra` per output channel. It stores `raw_group_scale / s_channel` in FP16 and raises `ValueError` if the cast yields a non-finite ratio or rounds a nonzero group scale to zero. A zero raw scale is valid for an all-zero weight group. On load, both native and Torch QQQ check grouped scale buffers and accept a zero ratio only when the corresponding codes all represent zero (stored nibble 8). [Scale packing and load validation](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/gptqmodel/nn_modules/qlinear/qqq.py)

Both runtimes consume the same saved buffers. QQQ configuration serialization retains `bits` and also writes `wbits`, which the vLLM QQQ config loader expects. Serving support still depends on the engine and model architecture. See [Packing Formats and Compatibility](Packing-Formats-and-Compatibility) and [Serving](Serving).

### Kernel/backend reference

| Contract | `QQQLinear` / `BACKEND.QQQ` | `QQQTorchLinear` / `BACKEND.QQQ_TORCH` |
| --- | --- | --- |
| Method/format | QQQ / QQQ | QQQ / QQQ |
| Bits/group sizes | `4`; `-1`, `128` | Same |
| Symmetry/ordering | `sym=True`, `desc_act=False` | Same |
| Declared devices | NVIDIA CUDA | CPU, NVIDIA CUDA, AMD ROCm, Intel XPU, NPU, Apple MPS; subject to available operations |
| Declared platforms | Linux | All |
| Activations/output | FP16 and BF16, with matching output dtype | FP16, BF16, and FP32, with matching output dtype |
| Runtime dependencies | QQQ `torch.ops` extension | Portable operations, with optional Triton GPU and packed CPU acceleration |
| Padding | No automatic padding | No automatic padding |
| Packing | `torch.int32` | `torch.int32` |
| Training | Not supported | Not supported |
| Adapter declaration | `Lora` | `Lora` |

Both classes declare input/output widths divisible by 64 and use the inherited QQQ pairwise tile validation: at least one of `(64, 256)`, `(128, 128)`, `(128, 64)`, `(64, 128)` must divide `(K, N)`. A width pair that is merely divisible by 64 may therefore still be rejected. Grouped packing must also fit contiguous 128-column groups.

The processor checks each selected module's tile geometry during preprocessing, before its quantization task is created. An unsupported shape raises `ValueError` naming the module, dimensions, and accepted tiles, with a suggestion to exclude it using a `-:` dynamic rule. For example, Mamba's `8192 -> 288` projection cannot use these tiles. The portable QQQ reader has the same shape restriction; QQQ does not silently leave that projection dense or wait until final packing to report the error. Capture-only and dynamically excluded modules are not packed.

**Native NVIDIA CUDA:** `QQQLinear.validate_device()` requires compute capability **at least 8.0**. Native ROCm is rejected before probing the Marlin-derived CUDA-PTX extension. **Portable Torch:** `QQQTorchLinear` sets `MARLIN_DEVICE_RESTRICTIONS=False` and overrides `validate_once()`; it does not inherit the native SM80 floor or native ROCm rejection. It declares AMD ROCm explicitly and avoids the QQQ GPU extension, subject to Torch operation, dtype, and QQQ tile checks. AUTO can select this portable class when the native candidate fails validation. These declarations are not benchmark or actual-device qualification. See [the pinned source](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/gptqmodel/nn_modules/qlinear/qqq.py).

The native `qqq_gemm` raises an error before launching if packed weights, accumulators, output, scales, optional bias, or workspace have incompatible sizes, storage layouts, dtypes, or devices. Grouped calls require one scale row per 128 input features. Whole-row calls pass an empty FP16 group-scale tensor. [Native GEMM validation](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/gptqmodel_ext/qqq/qqq_gemm.cu)

`BACKEND.QQQ_TORCH` permits [automatic static-cache compilation](Loading-and-Inference#static-cache-generation-and-compilation). Native `BACKEND.QQQ` and MLX QQQ leave it off by default. The policy does not change backend selection.

The Torch forward path tries these routes in order:

1. A fused Triton W4A8 GEMM for eligible FP16/BF16 calls on NVIDIA Ada and Blackwell or AMD RDNA4. It supports whole-row and 128-column groups with the existing QQQ shape and INT32 reduction limits. Triton must be available. Under `torch.compile`, eligible calls keep the fused GEMM. The graph reuses packed operands from an eager warmup when available. On a cold trace it builds graph-local operands and leaves the shared cache untouched.
2. A packed INT4 CPU kernel when CPU activations/weights, AVX512-BF16 detection, extension availability, and input-width limits permit it. It skips `K > 131071`, the worst-case safe limit for an INT32 sum of INT8 products.
3. Temporary INT8 weight reconstruction and CPU `torch._int_mm()` when supported. Above that width limit, it uses chunks of up to 65,536 terms and sums the partials in INT64 before converting to FP32, avoiding silent INT32 wraparound. Failed shapes are remembered without disabling the route for other shapes.
4. FP32 `torch.matmul()` over temporarily reconstructed quantized values.

The fused GPU route decodes weight tiles from cached packed INT4 words and consumes dynamically quantized INT8 activations. It accumulates in INT32, then applies scales and any bias before casting to the activation dtype. The cache holds packed INT4 and unpermuted scales alongside the checkpoint tensors. Expanded weight operands are temporary. The CPU route also caches a packed INT4 layout and scale metadata. [Triton GEMM implementation](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/gptqmodel/nn_modules/qlinear/qqq_gemm_triton.py)

The Triton route chooses launch tiles based on activation row count and GPU family. RDNA4 tunes grouped and whole-row weights separately. [Triton launch tiles](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/gptqmodel/nn_modules/qlinear/qqq_gemm_tiles.py)

The portable fallback unpacks nibbles with INT32 shifts into a UINT8 plane, avoiding full INT64 lane temporaries. Whole-row weights convert signed codes directly to transient INT8; grouped weights use an in-place FP32 scale product before INT8 conversion, broadcasting group scales when the input width divides evenly into groups. These expanded operands live only for the current call; the checkpoint layout is unchanged.

The portable CPU QQQ kernel builds its packed INT4 cache and scales as normal tensors even if the first forward runs under `torch.inference_mode()`. A later grad-mode forward can therefore use the same cache without an inference-tensor error. This does not add training support.

### Native extension: `utils/qqq.py`

The grouped native CUDA pipeline stages each tile's group scale in that tile's own slot, advancing the global scale row only after the last tile of the group. Earlier revisions could overwrite a scale while a peer tile still read it when a group spanned multiple K tiles, such as `thread_k=64` with `group_size=128`, causing different outputs on identical calls. The kernel also synchronizes all warps before reduction scratch reuses activation-stage memory. This is a runtime correctness fix for existing QQQ checkpoints; it does not require a new checkpoint format. See the [pipeline implementation](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/gptqmodel_ext/qqq/qqq_gemm.cu) and [scale-staging reference](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/docs/qqq-group-scale-staging.md).

The native `qqq_gemm` dispatch enters the CUDA context of its activation tensor (`A.device()`) for the call and restores the caller's context afterward. A QQQ module on `cuda:1` can therefore run while the calling thread's current device is `cuda:0`, including sharded models; earlier revisions could launch in the wrong context and produce NaNs or illegal memory accesses. This fixes device-context selection, not tensor-parallel execution or the other dtype/shape/device requirements above. Regression coverage is in `tests/test_qqq_jit.py`.

Native QQQ adds bias to the complete, scaled FP32 result before one cast to the activation dtype. This preserves cancellation when the matmul result alone would overflow FP16. The module keeps the checkpoint bias dtype and supplies a contiguous FP32 bias for the call. Direct callers of `qqq_gemm()` or `mul()` can pass `bias=None` or a contiguous FP32 tensor of shape `(N,)` on the activation device, in output-column order. [CUDA epilogue](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/gptqmodel_ext/qqq/qqq_gemm.cu) · [QQQ wrapper](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/gptqmodel/nn_modules/qlinear/qqq.py)

The portable fallback disables ambient autocast around its FP32 dot over the activation and weight codes, then applies the quantization scales. [Portable QQQ forward](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/gptqmodel/nn_modules/qlinear/qqq.py)

`TorchOpsJitExtension` registers extension `gptqmodel_qqq_ops`, namespace `gptqmodel_qqq`, required operation `qqq_gemm`, and the sources `gptqmodel_ext/qqq/qqq.cpp` and `qqq_gemm.cu`. Its CUDA include resolver explicitly checks for `cusparse.h`. `requires_cuda=True` checks Torch's CUDA-facing availability API, not the GPU vendor; the shared loader's ROCm handling does not by itself establish portability of these native kernels.

```python
def clear_qqq_extension_cache() -> None:
    ...
def qqq_runtime_available() -> bool:
    ...
def qqq_runtime_error() -> str:
    ...
def prewarm_qqq_extension() -> bool:
    ...
def qqq_gemm(
    A,
    B,
    C,
    D,
    s1,
    s2,
    s3,
    workspace,
    thread_k=-1,
    thread_n=-1,
    sms=-1,
    max_par=16,
    bias=None,
):
    ...
```

| Control | Meaning |
| --- | --- |
| `GPTQMODEL_QQQ_BUILD_ROOT` | Override native extension build directory |
| `GPTQMODEL_QQQ_FORCE_REBUILD` | Extension force-rebuild control |
| `GPTQMODEL_EXT_VERBOSE` | Verbose extension build output |

Availability checks and prewarming go through the central extension registry. `prewarm_qqq_extension()` returns whether loading succeeded; `qqq_runtime_error()` is empty when available and otherwise reports the registry error or a fallback diagnostic. The native wrapper raises if the required operation is unavailable. A supported GPU plus a runtime-only PyTorch installation is not sufficient to guarantee JIT compilation: a working compiler/toolkit, headers, Ninja, and compatible device build targets are required.

The source dependency baseline is Python `>=3.11` and PyTorch `>=2.15.0`; consult the checked-out `pyproject.toml` and `requirements.txt` rather than using an older QQQ package's installation requirements.

### Apple silicon: two distinct `mlx_qqq` components

**Calibration-time acceleration** lives in `gptqmodel/quantization/mlx_qqq.py`. The internal selector requires all of the following:

- Darwin on arm64 with MLX importable, and debugging disabled.
- CPU or MPS working weights, with the inverse-Hessian factor on the same device.
- At least `4_194_304` weight elements and `blocksize=128`.
- Group size `-1` or `128`; grouped input width divisible by 128.
- Symmetric quantization, no MSE scale search, no static groups, and matching scalar-quantizer group/code-range settings.

Thus the recommended `mse=2.4` recipe deliberately does **not** use this MLX fast path.

The public helper signatures are:

```python
def qqq_quantize_weight_mlx(weight, inverse_hessian, *, group_size=128):
    ...
def qqq_quantize_weight_mlx_with_loss(
    weight, inverse_hessian, *, group_size=128
):
    ...
```

They accept nonempty rank-2 MLX weights in FP16/BF16/FP32 and an FP32 inverse-Hessian factor matching the input width. They return pseudo-quantized weights, scales, zeros, extra scales, and optionally aggregate loss. Inputs are already ordered; neither activation ordering nor MSE search is performed inside the helper. The result is **not** a packed QQQ inference module.

Grouped MLX replay restricts its integer codes before reconstruction so the pseudo-weights stay finite in the source dtype, including groups near the FP16 or BF16 limits. [Grouped Metal quantizer](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/gptqmodel/quantization/mlx_qqq.py)

**Inference transfer** uses `QQQMlxQuantLinear` in `nn_modules/qlinear/mlx.py` and `MlxQQQLinear` in `nn_modules/qlinear/mlx_qqq.py`. The holder declares Darwin/MPS, 4-bit QQQ source weights, group sizes `-1`/`128`, FP16 source compatibility, no adapters/training, and 64-divisible dimensions, then checks the exact source buffer layout.

Whole-row signed nibbles transfer to MLX affine **4-bit** storage without requantizing their values. Grouped QQQ transfers its rounded effective INT8 values into affine **8-bit** storage; that transfer preserves QQQ arithmetic but is not a 4-bit-memory claim for the MLX runtime. `MlxQQQLinear` preserves FP16/BF16/FP32 activation operands before dynamic per-token quantization, whose scale arithmetic reads FP32. Both its fused finalizer and ordinary MLX path apply input/channel scales and bias in the wide product dtype, then cast once to the original activation dtype; no intermediate FP16 output rounding remains. Transfer fails rather than silently requantizing incompatible packed QQQ state.

See [MLX on Apple Silicon](MLX-Apple-Silicon) for installation, model conversion, and runtime entry points.

## GSQ refinement

GSQ captures its Gram and teacher cross moments in FP32 with autocast disabled. Row-chunked refinement sums raw errors before dividing by the total projection-wide teacher energy. A chunk with a zero teacher target can contribute error without adding teacher energy. [QQQ GSQ implementation](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/gptqmodel/quantization/gsq_qqq.py)

`QQQConfig.gsq` refines QQQ's 4-bit packing against captured calibration moments. It requires `FORMAT.QQQ` export and fixed scales — `learn_scales` is rejected — and skips non-`nn.Linear` or tensor-parallel-padded modules. Staged `gsq_training` is unsupported for QQQ. See [GSQ](GSQ).

GSQ and the Torch branch of `QQQLinear.dynamic_quant()` share the same per-token INT8 quantizer. Calibration reconstructs rows from the INT8 codes and FP32 scales before computing the Hessian and teacher cross moment. Earlier calibration rounded the scale in FP16 and could reject small finite inputs when their scale underflowed. See the [activation grid contract](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/docs/qqq-activation-grid.md).

## Pitfalls and edge cases

Both the packing path and checkpoint reload validate QQQ against the requested activation dtype, device, and available runtime. A compatible native NVIDIA CUDA runtime supports FP16 and BF16. AUTO can select `QQQ_TORCH` when the native kernel fails validation, including for FP32 activations. [Selection flow and native epilogue](https://github.com/ModelCloud/GPTQModel/blob/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25/docs/qqq-kernel-selection.md)

| Symptom or misconception | Explanation/action |
| --- | --- |
| `desc_act=True` fails on grouped QQQ | Use `False`, including in dynamic rules. Per-channel checkpoints (`group_size=-1`) written by v7.6.0 and earlier can carry `desc_act=True`. The loader normalizes that flag to `False`. |
| Arbitrary GPTQ bits/group sizes fail | QQQ runtime is 4-bit, symmetric, groups `-1` or `128`, with strict tile checks |
| Rotation fails during quantization or loading | QQQ backends are excluded by the shared rotation backend check, and the loader also excludes `FORMAT.QQQ`; leave the inherited field unset |
| Cholesky error | Check module calibration coverage, `damp_percent`, and `damp_auto_increment`. After numerical recovery is exhausted, sample-count fallback requires a matching coverage threshold. |
| An expert receives no calibration samples | QQQ warns and forces RTN even with `fallback=None`; inspect routing and improve calibration coverage before judging quality |
| Poor MoE expert quality | Review routed-token counts and fallback logs rather than treating a calibration dataset's total token count as every expert's sample count |
| Native kernel unavailable | Inspect `qqq_runtime_error()`, toolchain/headers, Linux/device capability, and build diagnostics; use `QQQ_TORCH` where appropriate |
| FP32 activations | Use `QQQ_TORCH` or AUTO. The native kernel has FP16 and BF16 output epilogues. |
| Unexpected CPU speed or memory use | The portable fallback may reconstruct INT8/FP32 values temporarily; only the packed AVX512 path avoids that whole fallback route |
| Apple-silicon run does not enter the MLX quantizer | Check the full selector, especially MSE, matrix size, static groups, and inverse-Hessian device |
| Generic GPTQ code expects `qweight/qzeros/g_idx` | `FORMAT.QQQ` has different buffer names, scales, and permutations; do not relabel it as GPTQ |

## Source files

The behavior above follows the implementation at [f692e07a2](https://github.com/ModelCloud/GPTQModel/commit/f692e07a20854ae4cb2f5c9a4d8fa1f6ef17cb25). Relevant paths in the repository:

| Path | Responsibility |
| --- | --- |
| `gptqmodel/quantization/config.py` | `METHOD`, `FORMAT`, `QQQConfig`, inherited config normalization and serialization |
| `gptqmodel/quantization/qqq.py` | Scalar `Quantizer`, `QQQ`, calibration, error compensation, fallback, acceleration dispatch |
| `gptqmodel/quantization/qqq_activation.py` | Shared INT8 activation quantizer for the Torch runtime and GSQ calibration |
| `gptqmodel/quantization/gptq.py` | Related GPTQ implementation; not the QQQ quantizer entry point |
| `gptqmodel/quantization/mlx_qqq.py` | MLX pseudo-quantization Metal helpers |
| `gptqmodel/looper/qqq_processor.py` | Calibration/replay/packing lifecycle |
| `gptqmodel/looper/stage_subset.py` | Calibration coverage policy and uncovered-module handling |
| `gptqmodel/nn_modules/qlinear/qqq.py` | `QQQLinear`, `QQQTorchLinear`, packing, dynamic activation quantization |
| `gptqmodel/nn_modules/qlinear/qqq_gemm_triton.py` | Fused packed W4A8 GEMM for eligible `QQQ_TORCH` calls |
| `gptqmodel/utils/qqq.py` | Native extension configuration and operation wrappers |
| `gptqmodel/utils/model_dequant.py` | QQQ checkpoint conversion to dense Transformers weights |
| `gptqmodel_ext/qqq/qqq.cpp`, `qqq_gemm.cu`, `qqq_gemm.h` | Native QQQ operation and kernel |
| `tests/test_qqq_jit.py` | Native extension and non-current-device dispatch regressions |
| `gptqmodel/extension.py` | Central extension registration |
| `gptqmodel/nn_modules/qlinear/mlx.py` | QQQ packed-source compatibility and MLX transfer |
| `gptqmodel/nn_modules/qlinear/mlx_qqq.py` | MLX QQQ inference wrapper |
| `gptqmodel/utils/mlx.py` | Model-level packed-weight conversion |
| `gptqmodel/models/base.py`, `gptqmodel/models/loader.py` | Quantization dispatch, loading, shared rotation restrictions |
| `gptqmodel/quantization/rotation/rotation.py` | Shared model rotation implementation, not QQQ-local rotation |
| `gptqmodel/utils/backend.py`, `gptqmodel/utils/importer.py` | Backend names and kernel selection |
| `README.md`, `pyproject.toml`, `requirements.txt` | QQQ example, paper citation, installation baseline |

## See also

**Next:** [evaluate the saved checkpoint](Evaluation), confirm your [deployment backend](Inference-Backends), or compare [methods and dtypes](Choosing-a-Method-and-Dtype).

- [What Is Quantization](What-Is-Quantization)
- [GPTQ](GPTQ)
- [VPTQ](VPTQ)
- [GSQ](GSQ)
- [QuantizeConfig Reference](QuantizeConfig-Reference)
- [Quantization Lifecycle](Quantization-Lifecycle)
- [Looper Processors](Looper-Processors)
- [Kernel Backends Reference](Kernel-Backends-Reference)
- [Packing Formats and Compatibility](Packing-Formats-and-Compatibility)
- [Rotation, Smoothing, and Norm Tuning](Rotation-Smoothing-and-Norm-Tuning)
- [MLX on Apple Silicon](MLX-Apple-Silicon)
- [Troubleshooting and FAQ](Troubleshooting-and-FAQ)
