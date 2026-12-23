# ⚡ FP8 and NVFP4: Pick the Right Path

<!-- navigation:start -->
[🏠 Home](Home) · [🧭 Choose a method](Choosing-a-Method-and-Dtype) · [🚀 Quickstart](Installation-and-Quickstart) · [🧰 Help](Troubleshooting-and-FAQ)

<details>
<summary>On this page</summary>

- [Overview](#overview)
- [Workflow at a glance](#workflow-at-a-glance)
- [🚀 Use it](#-use-it)
- [🧠 Go deeper](#-go-deeper)
- [Source files](#source-files)
- [See also](#see-also)

</details>
<!-- navigation:end -->

<a id="fp8-and-nvfp4"></a>

## Overview

This guide covers quantizing four-bit NVFP4 weights, loading existing FP8/FP4 checkpoints, and reducing activation precision with GPTQ W4A policies on supported NVIDIA GPUs.

GPT-QModel has several distinct floating-point quantization paths. They differ in what is stored in the checkpoint, whether activations are quantized, and which runtime is required. The word “FP8” alone is not enough to choose a configuration or backend.

| Path | Saved weights | Activation contract | Configuration/runtime |
| --- | --- | --- | --- |
| Existing FP8 checkpoint (load-only) | Source-format FP8 weights and scales | W8A16 by default for `TorchFP8Linear`; compatible layers can explicitly opt into per-token W8A8 | `GPTQModel.load()`, `BACKEND.FP8_TORCH`, or the native-source decoder for specialized layouts |
| [NVFP4 weight-only quantization](#nvfp4-weight-only-quantization) | Packed E2M1 weights, E4M3 block scales, FP32 tensor multiplier | FP16, BF16, or FP32 | `QuantizeConfig(method="nvfp4")`, `BACKEND.NVFP4_TORCH` |
| Existing third-party NVFP4 weight checkpoint | Source-format E2M1 weights and scales | Ordinary floating inputs | `TorchFP4Linear` or the native-source decoder for compatible layouts |
| [Inkling 2 Mini packed experts](#inkling-2-mini-packed-experts) | NVFP4 and MXFP8 routed experts | Ordinary floating inputs | Model-specific Triton decode and matmul on NVIDIA CUDA and AMD ROCm, with a Torch fallback |
| GPTQ W4A-FP8 | Native GPTQ INT4 `qweight`, `qzeros`, `scales`, `g_idx` | E4M3 codes with one FP32 scale per token | `activation="w4afp8"`, `BACKEND.GPTQ_W4AFP8` |
| GPTQ W4A-NVFP4 | Native GPTQ INT4 weights, plus activation-policy metadata/scalars | Packed E2M1 codes, E4M3 block-16 scales, FP32 global scale | `activation="w4a_nvfp4"`, `BACKEND.GPTQ_W4A_NVFP4` |

The W4A paths do **not** save FP8 or FP4 weight checkpoints. They execute native GPTQ INT4 weights through floating tensor-core operands at runtime. Conversely, `FP8Config` is not a switch for the GPTQ W4A activation stream.

This page describes [source revision f19c8b258](https://github.com/ModelCloud/GPTQModel/tree/f19c8b2584b1160e2de8d7e8a865009aa160b5b6). Hardware and optional Torch/Triton APIs are checked at runtime; format recognition is not a promise of native execution on every device.

### 🧭 Choose and understand

| Choose this when… | Consider another path when… |
| --- | --- |
| You want four-bit floating-point weights from a dense source with representative calibration | Use [NVFP4 weight-only](#nvfp4-weight-only-quantization) or compare [MACaQ](MACaQ) for MXFP4 |
| You already have a native FP8/NVFP4 checkpoint that satisfies the [source-layout contract](#native-fp8-and-fp4-checkpoint-sources) | Your checkpoint's layout is unsupported; metadata detection alone does not qualify direct execution |
| You want **GPTQ INT4 weights with FP8 activations** via `activation="w4afp8"` on NVIDIA Ada or newer | Your model or runtime fails the Llama stream/model/API gates |
| You want **GPTQ INT4 weights with NVFP4 activations** via `activation="w4a_nvfp4"` | You lack NVIDIA SM12.1+ or the listed Torch FP4 APIs |
| You need AMD ROCm inference | Use `NVFP4_TORCH` for GPT-QModel NVFP4 weights or a compatible Torch FP8 loader for existing FP8 checkpoints |
| You need the MLX backend on Apple Silicon | See [MLX checkpoint compatibility](MLX-Apple-Silicon) for formats it can load |

> **Keep the nouns separate.** FP8/NVFP4 describe number representations and scaling. `FP8Config` describes existing FP8 weights. GPTQ is a calibrated weight solve. W4A is an activation/runtime policy. A backend is the implementation that executes a compatible checkpoint.

Start with [quantizing NVFP4 weights](#nvfp4-weight-only-quantization), [loading FP8 weights](#load-and-select-a-backend), or [configuring a GPTQ activation stream](#configure-an-activation-stream). For a broader comparison, see [Choosing a Method and Dtype](Choosing-a-Method-and-Dtype) and [Dtypes and Formats](Dtypes-and-Formats).

<!-- workflow:start -->
## Workflow at a glance

![Choose the floating-point quantization path. Weight format, source decoding and activation policy are different choices.](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/fp8-and-nvfp4.svg)

**Reading the diagram:** FP8 weights are load-only. NVFP4_TORCH supports CPU, NVIDIA CUDA, and AMD ROCm. GPTQ W4A activation streams require compatible NVIDIA hardware.

<details>
<summary>Text version of the workflow</summary>

- **NVFP4 weight-only quantization:** Select NVFP4 → Calibrate and solve → Run packed weights.
- **GPTQ with a W4A policy:** Set activation policy → Calibrate and solve → Save INT4 weights → Run encoded activations.
- **Native source inference:** Inspect source metadata → Map source tensors → Use the source runtime.
- **Native FP8 re-quantization:** Choose a fresh target → Decode module weights → Calibrate target weights.

</details>

[Open full-size SVG](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/fp8-and-nvfp4.svg)
<!-- workflow:end -->

## 🚀 Use it

### NVFP4 weight-only quantization

Select `QuantizeConfig(method="nvfp4")` and supply representative calibration data. GPT-QModel collects input Hessians and uses GPTQ-style sequential error feedback to quantize the selected weights. The default `scale_selector="schur_replay"` scores candidate E4M3 scales by replaying each 16-column block under its conditional curvature. Set `scale_selector="max"` for the max-scaled baseline with the same error-feedback solve.

`half_window` sets the number of E4M3 grid points on either side of the proposal. Schur Replay considers the incoming scale and `2 * half_window + 1` proposal-centered entries per row, for 10 candidates at the default of 4. The config, `gptq_nvfp4_quantize()`, and `schur_replay_group()` require an integer from 0 through 32. The upper bound caps the temporary replay tensor at 66 candidates per row and 16 columns per candidate. [NVFP4 solver](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/nvfp4.py)

Both selectors zero weight columns whose calibration Hessian diagonal is zero before computing the global scale and initial E4M3 block scales. This keeps outliers from unobserved input channels from reducing precision for channels that carry calibration signal. [NVFP4 weight solver](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/nvfp4.py)

The weight solver symmetrizes its Hessian in FP32 before applying damping. On Torch MPS it can then factor the damped matrix with the [Metal inverse-Cholesky path](MLX-Apple-Silicon#metal-hessian-factorization-in-torch-quantization).

```python
import torch

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, QuantizeConfig


def quantize_and_reload_nvfp4(source, calibration_texts, output_dir, device):
    config = QuantizeConfig(method="nvfp4", device=device)
    model = GPTQModel.load(source, quantize_config=config, dtype=torch.bfloat16)
    model.quantize(CalibrationConfig(dataset=calibration_texts, batch_size=1, min_length=1))
    model.save(output_dir)
    return GPTQModel.load(
        output_dir, device=device, dtype=torch.bfloat16, backend=BACKEND.NVFP4_TORCH
    )
```

Each selected projection needs an input width divisible by 16. The format uses four-bit weights, fixed 16-column groups, and no activation reordering. The LM head stays dense. See [NVFP4Config](QuantizeConfig-Reference#nvfp4config) for selector controls and validation.

For weights, `nvfp4_global_scale(amax)` requires a finite, nonnegative maximum and returns 1 for an all-zero tensor. The Torch helpers `project_e4m3_scale()` and `encode_e4m3_codes()` require finite, nonnegative effective scales and a finite, strictly positive `global_scale` after conversion to FP32. Invalid inputs raise `ValueError`. Both helpers map zero to the smallest positive effective scale, even when a subnormal `global_scale` causes the first grid entries to round to zero. Finite requests above the grid saturate at its maximum (E4M3 code 126). [Scale projection and encoding](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/nvfp4.py)

The saved checkpoint uses `quant_method="nvfp4"` and `FORMAT.NVFP4`. Each packed projection stores `weight` as E2M1 nibbles, `weight_scale` as raw E4M3 bytes, and `weight_scale_2` as a scalar FP32 multiplier. Load it through `GPTQModel.load()` with `NVFP4_TORCH`, which supports FP16, BF16, and FP32 inputs on CPU, NVIDIA CUDA, and AMD ROCm. `NVFP4Linear` declares eager execution and disables CUDA graph capture. [Checkpoint layout](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/docs/nvfp4.md) · [Compile support](Kernel-Backends-Reference#fp8-fp4-and-w4a-activation-families)

During shard conversion, `convert_nvfp4_shard()` checks the decoded block scales, the optional `weight_scale_2` multiplier and the resulting effective scales before dequantizing the weights. A NaN or infinity raises `ValueError` identifying the scale and weight key. [Shard conversion](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/utils/model_dequant.py)

At checkpoint load, `NVFP4_TORCH` requires `weight_scale_2` to contain one finite, strictly positive value and every `weight_scale` byte to be in the range 0–126. An invalid scale raises `ValueError` with the affected projection's name. Codes 1–126 represent positive finite scales. The portable decoder maps code 0 to the smallest positive value (2⁻⁹) and returns NaN for code 127 and the sign-bit encodings 128–255. [Layer validation](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/nn_modules/qlinear/nvfp4.py) · [Scale decoding](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/nvfp4.py)

#### NVFP4 weight-only inference

To inspect a loaded projection, call `NVFP4Linear.effective_weight()`. It applies the scales to the packed codes in FP64 tiles before rounding to the requested `dtype` (default FP32). The result is a dense matrix of shape `[out_features, in_features]`. [Weight decoder](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/nn_modules/qlinear/nvfp4.py#L393)

Use `BACKEND.NVFP4_TORCH` to load weight-only NVFP4 checkpoints. The public MLX checkpoint converter rejects `FORMAT.NVFP4` at this revision. [NVFP4 Metal kernel and loading limits](MLX-Apple-Silicon#nvfp4-sinq-and-twla-metal-kernels)

`NVFP4_TORCH` automatically uses the fused W4A16 Triton GEMM for nonempty FP16/BF16 inputs when Triton is available on NVIDIA CUDA or AMD ROCm and the input, packed weights, scales, and any bias share a device. The GEMM decodes one input-channel tile at a time. CPU, FP32 inputs and calls outside the fused path’s requirements use the Torch tile decoder. [Dispatch source](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/nn_modules/qlinear/nvfp4.py)

NVFP4 checkpoints accept FP16, BF16, FP32 and FP64 bias. Both paths normally accumulate in FP32. With FP64 bias, both use FP64 for the reduction, global scaling and bias addition before rounding to the input dtype. This preserves small residuals when the bias nearly cancels the product.

For GPT-QModel NVFP4 checkpoints, both the fused Triton path and the portable path interpret an E4M3 block-scale byte of zero as byte one. ModelOpt callers use the raw E4M3 scale. [Fused block-scale decode](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/utils/nvfp4_triton.py)

If an FP32 result is nonfinite, the fused path retries the affected output tile in FP64 through global scaling and bias. The portable path also retries in FP64 through bias, using bounded decoded output tiles. Both then round to the activation dtype. [NVFP4 inference range handling](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/docs/nvfp4.md)

With autograd enabled, the Torch tile decoder preserves gradients if the input, bias or `weight_scale_2` requires them. Even a trainable bias alone bypasses both the fused GEMM and the Triton range repair. If the FP32 result is nonfinite, Torch repeats the tiled computation in FP64.

On supported GPUs, the portable FP32 tile path can check for nonfinite outputs and retry on the device. The on-device retry also handles a strided bias on the same device when the packed weights and block scales are contiguous and none of these operands needs gradients. [Portable NVFP4 dispatch](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/nn_modules/qlinear/nvfp4.py)

The repository benchmark used a 0.5B decoder in FP16 at batch size 1. It measured 512-token prefill and a separate 64-token greedy decode. Rates below are in tokens per second. The benchmark script accepts `--portable` to measure the Torch path. [Measured throughput](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/docs/nvfp4.md#measured-throughput) · [Benchmark script](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/scripts/benchmark_nvfp4_throughput.py)

| Device family | Torch decode | Fused decode | Torch prefill | Fused prefill |
| --- | ---: | ---: | ---: | ---: |
| NVIDIA CUDA | 28.10 | 86.83 | 11,925 | 44,117 |
| AMD ROCm | 11.70 | 72.24 | 4,910 | 31,658 |

#### NVFP4 weight solver performance

The Torch solver caches the E2M1 and E4M3 lookup tables, computes all E2M1 codes from the rounded values in one pass before packing, and keeps Schur Replay diagnostics on the device until the solve finishes. The E2M1 lookup thresholds encode round-to-nearest-even ties. For both scale selectors, the solver clamps the inverse factor’s diagonal once and propagates each column’s error only to later columns, reducing per-column kernel launches. The buffer for rounded values increased peak solver allocation by about 11 MB for the 896 × 896 case. [NVFP4 solver source](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/nvfp4.py)

Schur Replay rescales each row's residuals and the curvature matrix before evaluating the quadratic error. The same positive factors apply to every candidate in a row, so very large or small finite values can still be ranked when unscaled FP32 arithmetic would overflow or lose the curvature signal. Scale proposals and candidate ranking run in FP32 even under autocast. The solver restores the reported scores to their original units in FP64. [Candidate scoring](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/nvfp4.py)

During calibration, projections sharing a captured input Hessian can reuse its inverse factor when the solve device and damping match. Projections sharing the same capture also share a read-only covariance per solve device. The low-sample RTN fallback rounds blocks independently without allocating or factoring a Hessian. It finds the peak across the whole projection, then encodes rows in tiles using one global scale. Only the current tile needs an FP32 copy of the source weights. This bounds temporary memory on wide layers. [NVFP4 calibration workflow](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/docs/nvfp4.md#quantization-flow)

If NVFP4 capture resumes after a covariance has been materialized, the next merge combines new partials with the saved covariance. This also applies to a projection that adopted its cohort leader's covariance. A new merge leaves any previously shared snapshot intact. [NVFP4 covariance capture](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/nvfp4.py)

On one CUDA host, the reported weight solve was 4.1–4.3× faster with `max` and 2.9–3.1× faster with `schur_replay` across three synthetic layer shapes. For an 896 × 4864 weight matrix (output × input), `schur_replay` fell from 3556.5 ms to 1164.4 ms. The comparison interleaved the two solver revisions on identical inputs and took the median of 10 runs after three warmups. [Full results](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/docs/nvfp4.md#quantization-performance) · [Solver benchmark script](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/scripts/benchmark_nvfp4_quantize.py)

### FP8 usage and configuration

<a id="weight-only-quantization"></a>
<a id="gsq-refinement"></a>

FP8 weight checkpoints are **load-only**. `FP8Config` describes an existing checkpoint; passing it to a fresh quantization run raises `ValueError` before calibration. The legacy `WeightOnlyMethod.FP8` export route and FP8 GSQ refinement were removed. The GPTQ W4A activation policies below are unchanged.

Supported source paths include FineGrainedFP8 and DeepSeek/Qwen block scales, NVIDIA ModelOpt per-tensor scales, and device-dependent MXFP8/NVFP8 decoding. See [source detection](#native-fp8-and-fp4-checkpoint-sources) for the distinction between direct inference and decoding for requantization.

#### Load and select a backend

```python
from gptqmodel import GPTQModel, BACKEND

model = GPTQModel.load(
    "/path/to/existing-fp8-checkpoint",
    device="cuda:0",
    backend=BACKEND.FP8_TORCH,
)
```

Use `device="cpu"` for the Torch CPU fallback. `BACKEND.MLX` rejects FP8 checkpoints because the Metal FP8 encoder and runtime were removed. `BACKEND.FP8_TORCH` is separate from the MLX backend; device and source-layout checks still apply.

For supported E4M3 weight-only checkpoints on NVIDIA CUDA, select `backend=BACKEND.HUMMING` explicitly. Tensor, per-output-channel, and complete block scale grids are supported. [Humming requirements](Inference-Backends#humming-cuda-gemm)

Use the same `GPTQModel.load()` path for older GPT-QModel exports marked `quant_method="gptqmodel_fp8"` or `quant_method="fp8"` with `weight_scale_semantics="inverse"`. The private name is accepted on load only and normalizes to `fp8`; it does not by itself choose the scale convention. After `import gptqmodel`, Transformers refuses both legacy markers and directs you to `GPTQModel.load()`. Ordinary multiplier-scale FineGrainedFP8 checkpoints are not affected. See the [FP8 compatibility contract](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/docs/fp8-load-only.md).

For eligible block-FP8 safetensors loads with a bound `Placement`, GPT-QModel reads source shards directly, applies any key conversion during placement, and restores packed weights from their original bytes. The direct path avoids temporary remap shards and preserves the packed FP8 dtype. An in-place load without placement or a placement that needs disk offload uses the copy path. Configure offload through [device placement](Loading-and-Inference#device-placement). See the [checkpoint loader](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/utils/model.py).

### GPTQ W4A-FP8 and W4A-NVFP4

#### Configure an activation stream

**Check eligibility first:** these streams require NVIDIA CUDA on Linux, FP16/BF16 model activations, symmetric GPTQ INT4, group size 128, `desc_act=False`, `lm_head=False`, and complete supported Llama decoder layers. Selected projection output widths must divide by 128. FP8 requires SM8.9+ and the grouped GEMM's Triton/Gluon API; NVFP4 requires SM12.1+ and the listed Torch FP4 APIs. AMD ROCm is rejected. Read the [full hardware gates](#hardware-and-dependency-gates) and [model restrictions](#configuration-and-model-restrictions) before a costly solve.

**API demo only:** the short strings below show the call sequence. Replace them with representative calibration data and evaluate on a disjoint corpus.

```python
from gptqmodel import CalibrationConfig, GPTQModel
from gptqmodel.quantization import GPTQConfig

qcfg = GPTQConfig(
    bits=4,
    group_size=128,
    sym=True,
    desc_act=False,
    lm_head=False,
    activation="w4afp8",
    device="cuda:0",
)
model = GPTQModel.load("/path/to/supported-llama-model", quantize_config=qcfg)
model.quantize(
    CalibrationConfig(dataset=[
        "This example document contains several complete sentences about the kinds "
        "of questions and explanations that the model will encounter during deployment.",
        "Use many real documents from the intended domain for an actual run, keeping "
        "the calibration corpus separate from the data used to evaluate quality.",
    ]),
)
model.save("/path/to/gptq-w4afp8-model")
```

This is a calibrated GPTQ solve with activation policy replay and a saved encoded-stream contract. Replace the illustrative strings with a representative corpus whose tokenized samples survive the minimum-length filter. Loading the saved model with `AUTO` binds the matching W4A backend through `backend_for_activation()`. Explicitly requesting a different backend raises an error rather than silently discarding the activation policy. An ordinary GPTQ checkpoint without this policy is not automatically assigned W4A execution merely because the backend supports GPTQ packing.

For an explicit FP8-attention / NVFP4-MLP split:

```python
from gptqmodel.quantization import GPTQConfig

qcfg = GPTQConfig(
    bits=4,
    group_size=128,
    sym=True,
    desc_act=False,
    lm_head=False,
    device="cuda:0",
    activation={
        "mode": "w4a_nvfp4",
        "recipe": "least_squares",
        "attention": {"mode": "w4afp8"},
        # Optional promotion of selected MLP layers to FP8:
        "mlp": {"mode": "w4afp8", "layers": [0, 1]},
    },
)
```

Use layer indices that exist in the target model. The example promotes the first two MLP layers; it is not a universal accuracy prescription. Without an `attention` override, the installer uses the stream mode for attention too. The default `ActivationAttentionConfig.mode="w4afp8"` does not imply that the optional object is automatically created for every NVFP4 stream.

## 🧠 Go deeper

### Concepts

#### Method, format family, and actual FP8 dtype

| Identifier | Value | Meaning |
| --- | --- | --- |
| `METHOD.FP8` | `"fp8"` | Load-only FP8 checkpoint method |
| `FORMAT.FP8` | `"fp8"` | FP8 checkpoint/backend family |
| `FP8Config.format` | Default `"float8_e4m3fn"` | Actual canonical Torch FP8 dtype name |
| `BACKEND.FP8_TORCH` | `"fp8_torch"` | Torch FP8 weight runtime |
| `BACKEND.GPTQ_W4AFP8` | `"gptq_w4afp8"` | GPTQ INT4 weights with FP8 activations |
| `BACKEND.GPTQ_W4A_NVFP4` | `"gptq_w4a_nvfp4"` | GPTQ INT4 weights with NVFP4 activations |

`FP8Config._resolve_checkpoint_format()` normalizes its dtype-valued `format` and returns `FORMAT.FP8` for backend selection. Thus a serialized `format="float8_e5m2"` still belongs to the FP8 family; it is not a second quantization method.

#### Inverse scales versus direct scales

Production FP8 checkpoints such as FineGrainedFP8 and DeepSeek/Qwen block layouts reconstruct weights as `fp8_weight.float() * stored_scale`, even when the tensor is named `weight_scale_inv`. That is the default when scale semantics are absent. Legacy inverse-scale weights use `fp8_weight.float() / stored_scale` and require explicit `weight_scale_semantics="inverse"`. Use the checkpoint's actual convention; renaming a tensor does not convert its scales.

The W4A activation helpers use their own scale conventions: FP8 token scales and NVFP4 local/global scales are **multiplicative decoding scales**. Do not pass them as `weight_scale_inv` merely because they are called scales.

#### Scale layouts

For a weight matrix shaped `(out_features, in_features)`:

| Method | `weight_scale_inv` shape | Regions |
| --- | --- | --- |
| `"tensor"` | Scalar `()` | One scale for the entire matrix |
| `"row"` | `(out_features,)` | One scale for each output row |
| `"block"` | `(out_features // block_rows, in_features // block_cols)` | One scale for each rectangular weight block |

Block dimensions follow weight storage order, not activation order: `[block_rows, block_cols]` means `[output_rows, input_columns]`. Both dimensions of the matrix must divide exactly by the corresponding block size; the Torch FP8 backend does not automatically pad them.

#### 🔬 What E4M3, E5M2, and E2M1 mean

The names count **exponent** and **fraction** bits; a sign bit is separate. For a normal finite binary floating-point value,

$$
v=(-1)^s\,2^{e-b}\left(1+\frac{m}{2^p}\right),
$$

where $s$ is the sign bit, $e$ the stored exponent, $b$ its bias, $m$ the integer fraction field, and $p$ the number of fraction bits. Zero, subnormal, and special-value encodings need their format-specific rules.

| Representation | Per-value bits | Practical meaning |
| --- | --- | --- |
| E4M3FN | 1 sign + 4 exponent + 3 fraction | More fraction precision than E5M2; maximum finite magnitude 448 |
| E5M2 | 1 sign + 5 exponent + 2 fraction | Wider exponent range; maximum finite magnitude 57,344 |
| E2M1 | 1 sign + 2 exponent + 1 fraction | Only signed magnitudes $\{0,0.5,1,1.5,2,3,4,6\}$; block/global scales provide range |
| E8M0 | Scale encoding, not an ordinary signed FP8 weight grid | Used by microscaling formats and recognized for decoding |

The `fnuz` variants have different zero, special-value, and exponent conventions. Use the exact saved dtype. The safetensors reader recognizes `F8_E4M3FNUZ` and `F8_E5M2FNUZ` as one-byte floating-point formats and maps them to `torch.float8_e4m3fnuz` and `torch.float8_e5m2fnuz` when those dtypes are available in Torch. See [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433), the [OCP MX specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf), the [public dtype decoder](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/dtype.py), and the [safetensors reader](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/weight_loader/reader.py).

NVFP4 is more than E2M1 nibbles: it combines block-16 E4M3 scales with an FP32 global scale. OCP MXFP4 instead uses block-32 E8M0 scales; BitsAndBytes FP4 has its own codebook and state. These are separate checkpoint/runtime contracts.

The shared Torch E8M0 decoder computes powers of two in FP32 on the scale tensor's device. This avoids an illegal memory access when decoding on another GPU while the current CUDA device differs. See the [E8M0 decoder](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/dtype.py).

### 🎛️ FP8 configuration details

#### FP8Config fields

`FP8Config` subclasses `PreProcessorConfig`, so shared device, dynamic, smoother, and preprocessing controls remain available. These fields describe how to read a checkpoint, not how to create one:

| Field | Declared type | Default | Validation/normalization |
| --- | --- | --- | --- |
| `bits` | `int` | `8` | Must equal 8 |
| `method` | `METHOD` | `METHOD.FP8` | Must be `fp8` |
| `format` | `Optional[str]` | `"float8_e4m3fn"` | Normalized to an available Torch dtype name |
| `group_size` | `int` | `-1` | Forced to `-1`; not used for FP8 weight scaling |
| `desc_act` | `Optional[bool]` | `False` | Forced to `False` |
| `sym` | `bool` | `True` | Forced to `True` |
| `weight_scale_method` | `str` | `"tensor"` | `tensor`, `row`, or `block` |
| `weight_block_size` | `Optional[Union[List[int], Tuple[int, int]]]` | `None` | Positive two-item block dimensions; stored as a list in normalized config |
| `weight_scale_semantics` | `str` | `"multiplier"` | `multiplier` or `inverse` |

`allowed_quant_methods()` returns `(METHOD.FP8,)`. `quant_linear_init_kwargs()` passes `format`, `weight_scale_method`, `weight_block_size`, and `weight_scale_semantics` to the runtime module. These same normalized settings are added to serialized output. `is_load_only()` returns `True`; its weight-only classification does not enable packing.

#### All FP8 normalization helpers

The format helper has this signature:

```python
def _normalize_fp8_fmt(value: Optional[str]) -> str:
```

| Accepted aliases | Canonical dtype name |
| --- | --- |
| `e4m3`, `float8_e4m3`, `float8_e4m3fn` | `float8_e4m3fn` |
| `e5m2`, `float8_e5m2` | `float8_e5m2` |
| `e4m3fnuz`, `float8_e4m3fnuz` | `float8_e4m3fnuz` |
| `e5m2fnuz`, `float8_e5m2fnuz` | `float8_e5m2fnuz` |
| `e8m0`, `e8m0fnu`, `float8_e8m0`, `float8_e8m0fnu` | `float8_e8m0fnu` |
| `None`, empty string, `"fp8"`, or `FORMAT.FP8` | `float8_e4m3fn` |

Strings are stripped and lowercased. Other `FORMAT` enum members, unknown aliases, and canonical dtypes missing from the installed PyTorch build raise `ValueError`.

`float8_e8m0fnu` is recognized for decoding existing weights when available in Torch. Encoding new FP8 weights is not supported for any subtype.

```python
def _normalize_fp8_weight_block_size(value: Optional[Union[List[int], Tuple[int, int]]]) -> Optional[Tuple[int, int]]:
```

This helper accepts `None` or a two-item list/tuple, converts each entry with `int()`, requires both results to be positive, and returns a tuple. It validates the block **specification**, not divisibility of a particular matrix; divisibility is checked by the runtime.

```python
def _normalize_fp8_weight_scale_method(
    value: Optional[str],
    *,
    weight_block_size: Optional[Tuple[int, int]],
) -> str:

def _normalize_fp8_scale_semantics(value: Optional[str]) -> str:
```

| Helper/input | Result |
| --- | --- |
| Scale method `None` with a block size | `"block"` |
| Scale method `None` without a block size | `"tensor"` |
| Explicit `tensor`, `row`, `block` | Stripped/lowercased and checked |
| `block` without a block size | Error |
| Non-block method with a block size | Error |
| Unknown method | Error |
| Scale semantics `None` | `"multiplier"` |
| Explicit semantics string | Stripped/lowercased; only `multiplier` or `inverse` is accepted |

The constructor defaults to `weight_scale_method="tensor"`. Specify `weight_scale_method="block"` when passing a block size directly. A normalized checkpoint dictionary can infer block scaling from a block size when the method is omitted.

`_normalize_fp8_kwargs(payload)` handles dictionary/legacy inputs: it recognizes legacy `fmt`, normalizes the canonical `format`, block size, and scale method, and extracts legacy weight-only smoothing settings when no modern smoother/smooth field was supplied. Use `format=...` in new Python calls rather than assuming the dataclass has a `fmt` constructor parameter.

```python
def _normalize_fp8_kwargs(payload: Dict[str, Any]) -> Dict[str, Any]:
```

#### Dynamic layer settings

This example uses the registered paths in GPT-QModel's bundled Llama decoder.

```python
from gptqmodel.quantization import FP8Config

qcfg = FP8Config(
    format="e4m3",
    weight_scale_method="row",
    dynamic={
        r".*\.mlp\.down$": {"format": "e5m2"},
        r".*\.self_attn\.q$": {"weight_scale_method": "tensor"},
    },
)
```

Checkpoint `dynamic` entries can describe per-module format and scaling. An override must keep `bits=8` and `group_size` at `-1` or `None`. The loader resolves the effective per-module format, block dimensions, and scale semantics; a row/tensor override does not inherit the global block size.

### 🎛️ W4A contract details

#### Configuration and model restrictions

**NVIDIA only:** both `GPTQ_W4AFP8` and `GPTQ_W4A_NVFP4` reject AMD/ROCm during validation, and direct FP8 GEMM, INT4-to-E4M3, and NVFP4 packing entry points also reject HIP before compilation/launch. The FP8 path emits NVIDIA MMA/PTX; HIP's `torch.cuda` namespace and synthetic capability values do not establish support. On ROCm, load the original packed GPTQ weights with `BACKEND.GPTQ_TORCH` and no W4A activation policy, or requantize without that policy. This restriction does not remove the separate portable FP8 **weight-only** backend.

| Constraint | Required value/behavior |
| --- | --- |
| Method and checkpoint family | GPTQ; `FORMAT.GPTQ` or `FORMAT.GPTQ_V2` |
| Runtime zero-point convention | `REQUIRES_FORMAT_V2=True`; GPTQ-v1 serialized zero points are converted by the loader before post-initialization |
| Weight layout | 4-bit, symmetric, group size 128, `desc_act=False` |
| Packing | `torch.int32` |
| Head | `lm_head=False` |
| Dynamic weight-layout overrides | Overrides of `bits`, `sym`, `group_size`, or `desc_act` are rejected; exclusion remains possible subject to stream completeness |
| Stream model support | Current installer requires a Llama decoder (`LlamaDecoderLayer`), not every model with similarly named projections |
| Selected decoder layer | All seven attention/MLP projections must be W4A modules |
| Projection outputs for stream transport | Width divisible by 128; stricter than the individual linear class's divisor 32 |
| Reinstallation | A different policy cannot silently replace an installed stream |

The runtime stream installer resolves all seven attention and MLP projections by role, including the bundled Llama decoder's `self_attn.{q,k,v,out}` and `mlp.{gate,up,down}`. A selected layer needs all seven projections and consistent scale and rotation contracts for shared encoded operands. [Stream installer](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/nn_modules/qlinear/w4a_llama_stream.py)

The W4A calibration replay installer resolves projections from either naming layout and uses the decoder's registered token embedding to determine replay dtype. [Replay installer](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/nn_modules/qlinear/w4a_llama_replay.py)

#### Hardware and dependency gates

On Ada (SM 8.9), eligible W4A-FP8 forwards with 1–16 flattened rows and input and output widths of at least 4,096 read INT32-packed GPTQ weights directly and expand each tile to E4M3 inside the GEMM. [Packed W4A-FP8 decode](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/nn_modules/qlinear/w4a_floatx.py)

| Requirement | W4A-FP8 | W4A-NVFP4 |
| --- | --- | --- |
| Backend | `GPTQ_W4AFP8` | `GPTQ_W4A_NVFP4` |
| Class | `W4AFP8Linear` | `W4ANVFP4Linear` |
| Minimum compute capability checked | `(8, 9)` — Ada or newer FP8 tensor cores | `(12, 1)` — GB10 / SM12.1 floor at this source snapshot |
| Device/platform declaration | CUDA / Linux | CUDA / Linux |
| Input/model dtypes | FP16, BF16 | FP16, BF16 |
| Matrix divisors in class | Input 128, output 32 | Input 128, output 32 |
| Optional APIs | Triton; the grouped FP8 GEMM needs the Gluon `mma_v2` import (first shipped in Triton 3.6.0) | Triton (the packer is a plain `tl.jit` kernel — no Gluon); `torch.float4_e2m1fn_x2`; `F.scaled_mm`, `F.ScalingType`, `F.SwizzleType` |
| Training/adapters/auto-padding | Not supported | Not supported |
| Checkpoint shards | Supported | Supported |

Do not summarize NVFP4 eligibility as “all Blackwell” or “all SM12x.” The implementation's minimum is **12.1**, and API/driver validation still applies. The FP8 lane of a mixed recipe being Ada-compatible does not make its NVFP4 lane Ada-compatible. Older comments in generic backend declarations are less specific than the executable class validation.

At this source snapshot the repository requires `torch>=2.15.0` and `torchao>=0.18.0`. The W4A Triton helpers import on any Triton build: `w4a_triton` imports the Gluon pieces lazily, and only the grouped FP8 GEMM is written in Gluon — the token quantizer and the NVFP4 packer are plain `tl.jit` kernels. On a Triton without `mma_v2` (the API first appears in Triton 3.6.0), activation packing still works, but `fp8_linear_prepacked` raises `native_fp8_gemm_error()`, which names the required and installed versions. A mixed NVFP4 recipe that steps the attention lane down to FP8 reports the same floor when it runs; pure NVFP4 does not need Gluon. Successful installation of the base package does not replace the per-backend API and capability checks.

#### ActivationConfig schema

`ActivationConfig.from_value(value)` returns `None` for `None`, returns an existing `ActivationConfig` unchanged, and constructs an `ActivationConfig` from a mode string or dictionary. `"w4a_nvfp4"` supplies `recipe="least_squares"`. The enclosing quantization config stores the validated policy as a canonical dictionary using `to_dict()`.

| Field | Default | Meaning |
| --- | --- | --- |
| `mode` | `"w4afp8"` on the dataclass | `w4afp8` or `w4a_nvfp4`; required in a dictionary |
| `recipe` | `None`; resolves to `least_squares` for NVFP4 | NVFP4 block-scale recipe; forbidden for FP8 |
| `attention` | `None` | Optional attention-group policy; only refines an NVFP4 stream |
| `mlp` | `None` | Optional per-layer FP8 MLP promotion; only refines an NVFP4 stream |
| `global_scales` | `None` | Calibrated producer-to-FP32-scale mapping for NVFP4 |

An attention dictionary permits only `mode` and `recipe`. FP8 attention forbids an NVFP4 recipe; NVFP4 attention inherits the stream recipe when omitted. An MLP dictionary requires `mode="w4afp8"` and a nonempty list/tuple of unique, nonnegative integer layer indices; booleans and duplicates are rejected and indices are sorted. The stream installer separately checks decoder depth. Unknown fields are rejected instead of being ignored.

`global_scales` requires an NVFP4 stream and cannot be combined with the legacy headroom recipes. It must be a nonempty dictionary with string keys starting with `model.layers.` and positive finite numeric values; booleans are rejected. Each value is rounded through FP32 and must remain positive and finite after that conversion. The stream installer checks exact producer coverage against the active attention/MLP policy, so an arbitrary label with the right prefix is not sufficient.

For the bundled Llama decoder, use keys such as `model.layers.0.self_attn.out.input` and `model.layers.0.mlp.down.input` when those producers use NVFP4. Calibration replay and stream installation map the legacy `o_proj.input` and `down_proj.input` suffixes to the registered projection names before checking coverage. Supplying both names for the same producer with different scales raises `ValueError`. [Producer scale keys](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/nn_modules/qlinear/w4a_boundary.py)

The stream installer signature is:

```python
def install_w4a_llama_stream(model: torch.nn.Module, mode: str,
                             recipe: str | None = None,
                             global_scales: dict[str, float] | None = None,
                             attention_mode: str | None = None,
                             attention_recipe: str | None = None,
                             mlp_fp8_layers: tuple[int, ...] | None = None,
                             fused_norms: bool = False) -> None:
```

This is an internal installation entry point in `w4a_llama_stream.py`, not a replacement for the saved `GPTQConfig.activation` policy. Its default `attention_mode=None` resolves to the stream mode; a mixed policy must request FP8 attention explicitly. `fused_norms` defaults to `False`.

### FP8 weight implementation

#### TorchFP8Linear contract

The constructor in `gptqmodel/nn_modules/qlinear/fp8.py` is:

```python
def __init__(
    self,
    bits: int,
    group_size: int,
    sym: bool,
    desc_act: bool,
    in_features: int,
    out_features: int,
    bias: bool = False,
    pack_dtype: torch.dtype = torch.int32,
    adapter: Adapter = None,
    register_buffers: bool = True,
    format: str = "float8_e4m3fn",
    weight_scale_method: str = "row",
    weight_block_size: Optional[Tuple[int, int]] = None,
    weight_scale_semantics: str = "inverse",
    activation_quant_method: str = "none",
    **kwargs,
):
```

| Capability | Source declaration |
| --- | --- |
| Backends/methods/formats | `FP8_TORCH`; `METHOD.FP8`; `FORMAT.FP8` |
| Bits | 8 |
| Devices | CPU, CUDA, ROCm, XPU, MPS |
| Platforms | All |
| Activation/model dtypes | FP16, BF16, FP32 |
| Feature divisibility | 1 in general; block and fast-path restrictions apply separately |
| Automatic padding | Disabled |
| Shards | Supported |
| Training declaration | `SUPPORTS_TRAINING=True` |
| Adapters | LoRA |
| Pack dtype declarations | `int8`, `int16`, `int32`, `int64`; these do not change FP8 `weight` storage |

The backend deliberately excludes NPU: the source notes that exposing FP8 dtypes on CPU through torch-npu does not establish CANN support for device FP8 tensors. `validate_once()` requires a PyTorch build exposing FP8 dtypes.

Persistent buffers are FP8 `weight`, FP32 `weight_scale_inv`, and optional `bias`. `dequantize_weight(*, device=None, dtype=None)` defaults to FP32 and returns the **transposed** contiguous matrix `(in_features, out_features)` for multiplication by flattened inputs.

For PEFT LoRA, `qweight` is a read/write alias of the same packed `weight` tensor on `TorchFP8Linear`. It does not add a second checkpoint key or a dense weight copy. See [PEFT adapter compatibility](HuggingFace-Integration#peft-lora-training-and-adapter-interchange).

The layer constructor retains its low-level legacy defaults (row scaling and inverse semantics). The checkpoint loader supplies the effective values from metadata. The `pack`, `pack_original`, `pack_block`, and `pack_gpu` entry points raise `ValueError`; they do not encode FP8 weights.

The model loader preserves inverse scales and FP8/GGUF bias in FP32 when loading with FP16 or BF16 model dtype. It also restores `TorchFP8Linear.weight` directly in the configured packed FP8 dtype, preserving E5M2 bytes instead of round-tripping them through the model dtype. A missing/mismatched slot, meta destination, or wrong packed source dtype raises rather than silently accepting damaged storage. Module-wide `.to()`, `.half()`, and `.bfloat16()` move FP8 weights, inverse scales, and bias without changing their stored dtypes or bytes. These protections do not change activation dtype. See the [packed-storage lifecycle](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/docs/fp8-packed-weight-lifecycle.md).

| Forward route | Eligibility and behavior |
| --- | --- |
| `torch._scaled_mm` | Explicit `activation_quant_method="per_token"`; CUDA-facing device; nonempty input; tensorwise or rowwise weight scales; `_scaled_mm` present and has a positive row-scale verdict for the requested output dtype; FP16/BF16 input; matching width; input/output dimensions divisible by 16; not E8M0; not previously disabled; no active input/weight/scale gradient requirement; ROCm additionally requires no bias |
| CUDA/ROCm W8A16 (row/tensor) | Eligible FP16/BF16 forwards cast FP8 codes directly and apply scale and bias to the FP32 matmul output. ROCm must pass the native cast probe for that device and dtype pair. |
| NVIDIA CUDA W8A16 (block) | Triton can fuse block scaling into small-row FP16/BF16 products without a decoded weight matrix, or decode once into a call-local weight for the FP32-reduced matmul. |
| Dequantize + matmul | General fallback; reconstructs for the current multiplication rather than retaining a dense weight cache |
| Compiled CPU fallback | Explicit `optimize(backend="inductor", mode=None, fullgraph=False)` on CPU when Torch compilation is available |

`TorchFP8Linear` defaults to `activation_quant_method="none"`: weight-only W8A16 reconstructs weights for the current multiplication and does not silently quantize FP16/BF16 activations. For a direct layer, pass `activation_quant_method="per_token"` at construction or call `layer.set_activation_quant_method("per_token")` to opt into W8A8; `"none"` restores weight-only execution. This is a layer API, not an `FP8Config` field or a persisted activation-stream policy. Other mode strings, including per-tensor activation quantization, are rejected.

The opted-in `_scaled_mm` route uses the weight's FP8 dtype, one activation scale per token (`tokens × 1`), and one direct weight scale per output channel (`1 × out_features`); tensorwise weight scales are expanded to that shape. A token's activation scale therefore does not depend on other rows in its batch. Blockwise weight scales remain on the weight-only fallback. See [FP8 dispatch](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/docs/fp8-weight-only-dispatch.md).

By default, before using W8A8, GPT-QModel checks that `_scaled_mm` applies both row-wise scales correctly against an FP32 reference. The result is cached per process, GPU ordinal, and requested output dtype. A mismatch or exception sends that combination to W8A16. This covers silent scaling errors such as the FP16 output observed on sm_121 with Torch 2.11.0+cu130. The guarded production call still checks the actual layer, including its weight encoding. For example, the source records OCP `float8_e4m3fn`/`float8_e5m2` working on gfx1201 while the AMD-native `fnuz` encodings fail on the same build. See the [FP8 runtime](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/nn_modules/qlinear/fp8.py).

To skip the probe, pass `kernel=KernelConfig(fp8_scaled_mm=False)` to `GPTQModel.load()` for W8A16 fallback, or use `True` if you have verified row scaling on the target device. The override sets only the row-scale verdict. The other W8A8 requirements and runtime error handling still apply. The probe reads the process-wide kernel policy. The default `None` enables automatic checking. The retired `GPTQMODEL_FP8_SCALED_MM` variable triggers a warning and has no effect. [Kernel settings](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/utils/kernel.py)

If `_scaled_mm` raises, the module disables that route for subsequent forwards and uses dequantize + matmul. Explicitly setting the activation mode resets that disable flag. An empty activation deliberately bypasses `_scaled_mm` without disabling it, so a later eligible nonempty forward can still use it. Compiled CPU errors log a warning, invalidate compilation, and fall back to eager execution. Device/dtype application and state loading invalidate compiled state. NVIDIA CUDA requests FP32 scaled-mm output when bias is present, then adds bias before the final cast. ROCm's rowwise scaled-mm emits BF16 and casts back to the input dtype; biased ROCm layers bypass it and use W8A16.

For an otherwise eligible W8A8 layer, a finite stored inverse scale can still yield an infinite FP32 reciprocal. The Torch fallback keeps per-token FP8 activation quantization, reduces the unscaled FP8 codes in FP32, and applies activation scales, weight scales, and any bias in FP64 before casting to the input dtype. It also serves eligible calls when the multiplier check cannot be resolved during tracing or capture. [W8A8 fallback](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/nn_modules/qlinear/fp8.py)

Layer post-initialization, device/dtype moves, and explicit activation-mode changes warm the eligible row-scale verdicts, multiplier check, and decoded-weight range bound in eager code. If the row-scale probe is unavailable, the current call uses W8A16 and a later eager call can still probe. If the decoded-weight range bound is unavailable, the reference decoder uses the wider FP32 path for that call. [Runtime initialization](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/nn_modules/qlinear/fp8.py)

The lean row/tensor W8A16 path avoids a full FP32 weight temporary and a contiguous transpose copy. It applies scales to the FP32 output before adding bias and casting once to the activation dtype. ROCm can use the lean Torch route when the native FP8-to-FP16/BF16 cast matches the CPU reference across all 256 codes. Non-NaN results must match bit for bit; NaN signs and payloads may differ, but the set of codes that decode to NaN must match. The verdict is cached per process, GPU ordinal, FP8 dtype, and activation dtype. A mismatch or a verdict unavailable during tracing or graph capture leaves that call on the dequantize-and-matmul path. This check is separate from the W8A8 `_scaled_mm` probe and does not enable Triton block launches on ROCm. See the [cast probe](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/nn_modules/qlinear/fp8.py).

With BF16 input, a row with very large activations can overflow the unscaled FP32 reduction even when the scaled result fits. The lean path bounds that reduction by shifting large activations by a power of two. It also computes a separate contribution for small values in the same row so they survive the shift. For shifted rows, it restores both contributions, applies the weight scale, and adds bias in FP64 before casting the result to BF16. [BF16 reduction guard](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/nn_modules/qlinear/fp8.py)

For block-scaled E4M3FN/E5M2, the automatic Triton path is NVIDIA CUDA only. Both block kernels require compute capability **8.9 or newer** for `float8_e4m3fn`. The FP8 operand check adds no minimum for `float8_e5m2`. The fused route needs an exact block grid with 128 input columns per block, compatible scales, and FP16 or BF16 inputs. It handles up to 64 flattened activation rows, or 192 when the projection has at least 2,048 output features. It also requires that the call have no active gradient requirement. Other eligible block layouts use a single-pass decode into FP16, BF16, or FP32 followed by an FP32-reduced matmul.

Both routes check the decoded-weight bound against the finite maximum of the target dtype before using FP16 or BF16. When the bound is unsafe or unavailable, the reference path decodes and multiplies in FP32 and casts the result to the input dtype. Autocast also selects the reference path with autocast disabled for the product. ROCm and Torch tracing or export use Torch paths. [Block-scale dispatch](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/docs/fp8-block-scale-decode.md)

With autograd enabled, a trainable bias alone is enough to bypass the fused block-scaled GEMV. An eligible call instead uses the differentiable decode and matmul path so the bias receives a gradient. A frozen bias does not by itself disable fusion.

For a weight of shape `[out_features, in_features]` with blocks `[br, bc]`, the loader keeps the compact `weight_scale_inv` grid of shape `[ceil(out_features / br), ceil(in_features / bc)]`, including partial edge blocks. The Torch fallback expands scales only for the current decode. Eager block dispatch and range checks refresh when scales are replaced or a version-tracked scale tensor is edited in place. On eligible NVIDIA decode calls, the Triton GEMV reuses its compiled launcher. [FP8 scale storage and dispatch](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/nn_modules/qlinear/fp8.py) · [Triton launcher](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/utils/fp8_block_triton.py)

The reference path uses temporary FP32 weights and matmul with autocast disabled when the call does not qualify for activation-dtype reconstruction, such as non-CUDA execution, active autocast, or an unsafe decoded-weight range. Otherwise it reconstructs in the activation dtype with an FP32 GEMM reduction. Bias joins before the final cast. FP16 and BF16 eligibility use a conservative bound from the FP8 code limit and scales. The cached bound invalidates when packed state is replaced, loaded, or moved. Decoded weights are call-local.

During Torch tracing or CUDA graph capture, the FP8 path uses the range information prepared eagerly by post-initialization or a device/dtype move. If that information is unavailable, it keeps the wide decode path. [FP8 range checks](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/nn_modules/qlinear/fp8.py)

The wrapper then applies any adapter and restores the original leading input dimensions. See [numeric epilogues and input gradients](Inference-Backends#numeric-epilogues-and-input-gradients).

On the eligible NVIDIA Triton path for block-scaled FP8, nonfinite BF16 outputs trigger an on-device FP64 retry. The retry can recover a finite output when large intermediate products cancel. [Block-scaled FP8 range handling](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/docs/fp8-block-scale-decode.md)

In the reference decoder, older CUDA devices without native FP8 support dequantize on CPU before transferring the temporary weight for the operation. E8M0 uses the validated CPU lookup table.

### Native FP8 and FP4 checkpoint sources

#### Source detection and fresh quantization

`native_floatx_source_format(config, *, model_local_path=None)` in `models/loader.py` inspects source metadata rather than a model-name suffix:

| Source metadata | Detection behavior |
| --- | --- |
| `config.quantization_config` | Inspect a dictionary when present |
| Optional `hf_quant_config.json` | Read its `quantization` object, or the sidecar itself; supports older ModelOpt exports lacking model-config metadata |
| `quant_algo`, `quant_format`, `format`, `quant_method` | Collect string algorithm identifiers, lowercased |
| `config_groups[*].format` and Quark floatx metadata | Include format declarations from those layouts |
| Qwen native FP8 exports | Recognize `quant_method: "fp8"` rather than requiring ModelOpt's `quant_algo` key |

Detected families include `fp8`, `nvfp4`, `mxfp8`, `mxfp4`, `nvfp8`, and `mixed-mx`; MiMo mixed sources have a separate detector and `mimo_mixed` label. Detection precedence distinguishes mixed MX from single-format sources. These are **source labels**, not additional `FP8Config` formats that can all use one ordinary FP8 GEMM.

For a fresh `METHOD.GPTQ`, `METHOD.ADMMQ`, or `METHOD.AWQ` quantization, `configure_native_floatx_source_quantization()` enables module-local decoding:

1. Decode each projection in the resolved model dtype (FP16 or BF16). The target device must have validated linear support for that dtype. An explicit `AutoModuleDecoderConfig.target_dtype` must match it or loading raises `ValueError`. MiMo mixed sources reject AWQ.
2. Keep GPTQ Hessian staging in FP32, overriding a lower staging dtype if necessary.
3. Probe validated native E4M3 or packed-FP4 linear support for eligible source families.
4. Add `AutoModuleDecoderConfig` when one is not already present.
5. Enable checkpoint-backed `offload_to_disk` loading so CheckpointSource preserves original source bytes/scales rather than coercing them into the shell model's floating dtype.

An indexless device such as `torch.device("cuda")` resolves to the calling thread's current GPU for dtype checks. The support cache uses the concrete device ordinal, so workers on GPUs with different capabilities get separate FP8 and FP4 support results. [Device dtype support](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/dtype.py)

The shell stays on `meta`; one selected module at a time is decoded for its weight solve. A transient `_native_floatx_forward_plan` records whether Hessian forwards can use native operands or must decode. This plan is not part of the exported GPTQ/AWQ config. MX and other special layouts can use format-specific decoding even when the ordinary FP8 forward wrapper is inapplicable.

For MiMo-V2 mixed sources, GPTQ calibration replay recognizes both the released and canonical runtime names for MXFP4 experts and the FP8 fused QKV projection. Replay uses each expert's E8M0 scales and preserves the rank-local Q/K/V scale layout when decoding the fused projection. [MiMo calibration replay](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/docs/fp8-block-scale-decode.md#mimo-v2-source-keys-during-calibration-replay)

```python
import torch
from gptqmodel import CalibrationConfig, GPTQModel
from gptqmodel.quantization import GPTQConfig

# This is a fresh INT4 GPTQ solve from a native FP8 source checkpoint.
target = GPTQConfig(bits=4, group_size=128, device="cuda:0")
model = GPTQModel.load(
    "/path/to/native-fp8-source",
    quantize_config=target,
    dtype=torch.bfloat16,
)
model.quantize(
    CalibrationConfig(dataset=[
        "This example document contains several complete sentences about the kinds "
        "of questions and explanations that the model will encounter during deployment.",
        "Use many real documents from the intended domain for an actual run, keeping "
        "the calibration corpus separate from the data used to evaluate quality.",
    ]),
)
model.save("/path/to/new-gptq-model")
```

This does not recover the original pre-FP8 weights. The quantizer receives the source checkpoint's reconstructed weights. Requantization and direct inference of that source are different operations. These strings illustrate the API, not a sufficient calibration corpus; dataset preparation removes samples with at most `CalibrationConfig.min_length` tokens (default `10`).

#### Convert released block-FP8 checkpoints to INT4

The standalone `gptqmodel_torch.checkpoint.quantize_checkpoint()` accepts local safetensors with dynamic block-scaled E4M3FN weights, including DeepSeek V3 (`deepseek_v3`), Kimi K2 (`kimi_k2`), GLM-5 through 5.2 (`glm_moe_dsa`), and MiMo-V2-Flash and Flash-Base (`mimo_v2_flash`). Source metadata declares `quant_method="fp8"`, `activation_scheme="dynamic"`, and `weight_block_size`. The converter multiplies each FP8 projection by the stored FP32 `weight_scale_inv` blocks and rounds to BF16 before packing. MiMo-V2-Flash uses head-aligned scale blocks for its full-attention key projections. Use the default AWQ GEMM layout for weight-only conversion, or choose a GPTQ layout. To calibrate these models, pass token IDs as `calibration_data` with `checkpoint_format="gptq_v2"` or `"gptq"`. [FP8 reader](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel_torch/fp8_checkpoint.py) · [MiMo-V2-Flash decoder](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel_torch/mimo_v2_flash.py) · [Standalone calibrated GPTQ](GPTQ#calibrate-a-local-checkpoint)

The block-FP8 converter also supports A.X-K2 (`axk2`), LongCat Flash (`longcat_flash`), and the fused MiMo-V2.5 checkpoints (`mimo_v2`). MiMo uses a separate FP8 scale grid for each rank-local Q/K/V group and writes the packed projection in Q/K/V order. The LongCat Flash reader can find the matching scale tensors even when the shard index omits them. [FP8 reader](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel_torch/fp8_checkpoint.py) · [MiMo-V2 decoder](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel_torch/mimo_v2.py)

Dots3 Note Preview also accepts dynamic block-FP8 source weights. The converter packs the causal text projections and preserves the dense media towers in the conditional layout. See [Dots3 Note prepared media](Loading-and-Inference#dots3-note-prepared-media).

The same converter also accepts the causal Beam 1.0 (`beam`) per-output-channel FP8 release. It reads the `compressed-tensors` weight metadata and multiplies each E4M3FN row by its BF16 `weight_scale` before weight-only INT4 packing. Use `checkpoint_format="gemm"` or `"gptq_v2"` to produce a checkpoint for the standalone INT4 decoder. [Converter](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel_torch/checkpoint.py) · [Beam workflow](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/docs/standalone-transformers-coverage.md#decode-beam-10-text)

Hy3-FP8 (`hy_v3`) uses static per-tensor E4M3FN weights. The converter expands bounded weight slices to BF16 with one BF16 scalar `weight_scale` per projection. The source activation and KV-cache scales belong to the original FP8 runtime. Use AWQ GEMM or GPTQ v2 output for standalone INT4 inference. [FP8 reader](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel_torch/fp8_checkpoint.py)

Intern-S2 Preview 35B and 397B (`intern_s2_preview`) convert from BF16 or from the released E4M3 FP8 checkpoints with FP32 scales for `128 × 128` blocks. The reader handles fused 35B expert banks and split 397B projections. GLM-5.3-Flash (`glm5_next`) also converts from its block-FP8 release. Use group size 128 for GLM-5.3-Flash. Both routes support weight-only AWQ GEMM or GPTQ v2 output. [Intern-S2 Preview layouts](Loading-and-Inference#more-prepared-image-and-video-routes) · [GLM-5.3-Flash](Loading-and-Inference#glm-53-flash-muse-glimmer-and-sensenova-loop) · [Conversion](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel_torch/checkpoint.py)

#### FP8 forward wrapper and scale conversion

The bundled Beam port accepts released split MoE tensors named `gate_proj`, `up_proj`, and `down_proj` and assembles them into expert banks in expert index order. It also accepts canonical and fused checkpoint layouts. [Beam checkpoint loading](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/docs/weight-loader.md#beam-split-expert-checkpoint-ingress)

`BaseQModel._build_fp8_forward_module()` handles compatible linear source modules and resolves checkpoint scale semantics once for both inference and dense decoding. A historical `weight_scale_inv` name alone does **not** imply division: absent explicit metadata, HF/DeepSeek-style checkpoints use multiplier semantics (`weight.float() * stored_scale`). Explicit `weight_scale_semantics="inverse"` requests division; `"multiplier"` requests multiplication. Direct `weight_scale` or `scale` tensors are treated as multipliers. The wrapper infers tensorwise, rowwise, or blockwise layout and constructs `TorchFP8Linear` without repacking source weights.

`TorchFP8Linear` honors both scale conventions in its native scaled-MM, portable fallback, and explicit dequantization paths. CPU and native inverse-weight reconstruction divide directly in FP32. The CPU path does not first form a reciprocal that could overflow for a tiny finite scale and turn a representable decode into Inf or NaN. The scaled-MM path still takes multiplicative scales.

For per-axis scales, the native CPU paths in `dequantize_f8_e4m3()` and `dequantize_f4_e2m1()` accept negative axes. On a matrix, `axis=-1` selects columns and `axis=-2` selects rows. Both default to `axis=0`. The CPU decoder caps `KernelConfig.floatx_cpu_threads` at 32 and the host CPU count, caching the first valid count. [FloatX decoders](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/dtype.py)

The public `dequantize_f8_e4m3(..., scale_semantics="multiplier")` decoder defaults to multiplication. It also accepts `"inverse"` and an explicit legacy `"heuristic"` mode; the ordinary checkpoint loader no longer guesses arithmetic from scale magnitudes. All paths retain packed FP8 weights/scales rather than a dense cache. Resaving a loaded quantized module preserves its checkpoint bias dtype instead of forcing FP16.

It returns no ordinary FP8 wrapper for declared MXFP8/NVFP8 formats, non-linear targets, missing scale metadata, or incompatible layouts. Padded/special source layouts can therefore fall back to module-local dense decoding even when the GPU supports FP8. The per-module checks are necessary in addition to the device probe.

#### TorchFP4Linear and native NVFP4 weights

`TorchFP4Linear` can use the native packed W4A16 projection on supported NVIDIA GPUs for eligible FP16 or BF16 inference. This route requires block size 16, row-major E2M1 packed weights, E4M3 scales, and CUDA autocast disabled. [Packed CUDA dispatch](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/nn_modules/qlinear/fp4.py)

The packed projection's `scaled_wxa16_available()` device probe can trace under `torch.compile(fullgraph=True)` when called with the CUDA tensor's device. Direct eager calls still reject an out-of-range CUDA ordinal. [NVFP4 capability probe](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/utils/nvfp4_triton.py)

The dense checkpoint exporter combines the NVFP4 block and global scales and multiplies by the decoded E2M1 value in FP64 when the requested output is FP64 or the scale product is outside the safe FP32 range. It then rounds once to the requested dtype. Resuming dense export regenerates output written with the earlier scale-product policy. [Dense NVFP4 export](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/docs/nvfp4.md#dense-checkpoint-export-scale-precision)

`gptqmodel/nn_modules/qlinear/fp4.py` defines:

```python
def __init__(
    self,
    *,
    in_features: int,
    out_features: int,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_block_size: int,
    orig_dtype: torch.dtype,
    bias: Optional[torch.Tensor] = None,
) -> None:
```

`TorchFP4Linear` registers packed `weight`, `weight_scale`, and optional bias. On CPU with CPU weights, it decodes the live E2M1 buffers through `dequantize_f4_e2m1()` for the current operation. E4M3 scale tensors are eligible for activation-dtype decode. For FP16 or BF16 activations with other scale dtypes, the CPU checks that the E2M1 products fit the activation dtype exactly. For compatible packed block layouts, the check can ignore the scales of blocks whose packed bytes are all zero. ModelOpt's folded `weight_scale_2` can produce effective scales outside the E4M3 range. When wide decode is needed, the ordinary block-scaled layout decodes bounded output-channel tiles to FP32 (FP64 for FP64 input or bias), reduces and adds bias with autocast disabled, then casts the final output once. [CPU decode precision](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/nn_modules/qlinear/fp4.py)

On NVIDIA, range-safe inputs matching `orig_dtype` can use a TorchAO `NVFP4Tensor` view with `F.linear()`. An unsafe range, a different activation dtype, or bias requiring a wide epilogue bypasses that wrapper for a temporary wide product. The native route requires importable TorchAO support and compatible device/runtime APIs; its source path is `torchao.prototype.mx_formats.nvfp4_tensor`. ROCm does not advertise FP4 at all — the TorchAO NVFP4 forward has no HIP kernel, so `_advertised_rocm_linear_dtypes()` excludes it and FP4 passthrough checkpoints stay on the decode path on AMD GPUs, CDNA included.

CPU forwards inspect live scales on each call. Eager accelerator execution refreshes the range decision after versioned scale writes or moves; compilation and captured graphs reuse the recorded load-time decision. Rebuild the graph after changing scales that affect that decision.

This class is a forward wrapper for already-packed weights, not a generic `FP4Config` quantizer and not the W4A-NVFP4 INT4-weight backend. It explicitly declares CPU and NVIDIA CUDA only; the TorchAO NVFP4 route is not validated for ROCm. BitsAndBytes' `fp4` format is another distinct representation; see [BitsAndBytes](BitsAndBytes).

The wrapper preserves the stored bias rather than blindly casting it to FP16/BF16. If a wider or incomparable bias cannot narrow exactly to the activation dtype, both CPU and NVIDIA execution use a call-local decode with autocast disabled. The product and bias addition use FP64 for FP64 bias and FP32 otherwise, followed by one cast to the activation dtype. This also bypasses the TorchAO wrapper for that call. An exactly representable bias can retain the normal narrow/native path; the check reads current values on each call rather than caching an answer. During compilation or CUDA graph capture it conservatively selects the wide route instead of synchronizing for the value check. Packed weights remain unchanged and no dense weight cache is retained. See [low-precision bias epilogues](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/docs/low-precision-bias-epilogue.md).

`TorchFP4Linear` enforces the [forward dtype contract](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/contracts/kernel/forward-dtype.md) on both CPU and accelerator paths. Its first eager forward locks the activation dtype. Use a new module or reload to change dtype afterward; casting a locked weight or buffer is not supported.

#### Inkling 2 Mini packed experts

The `inkling2_loop` definition uses per-layer expert formats read from the checkpoint's `hf_quant_config.json` when `text_config.experts_formats` is absent. The released checkpoint uses NVFP4 in layers 0–19 and MXFP8 in layers 20–23. Both packed payloads and their decode scales retain their checkpoint dtypes at load time.

| Expert format | Weight storage | Scaling along the input dimension |
| --- | --- | --- |
| NVFP4 | Two E2M1 values per byte. The even column occupies the low nibble. | One E4M3 scale per 16 weights, with an FP32 factor derived from the per-expert amax and the outer-scale denominator. |
| MXFP8 | One E4M3 value per byte. | One E8M0 scale per 32 weights. |

In both formats, the fused gate/up payload alternates one gate row and one up row per intermediate channel. The scale rows follow the same order. Splitting the checkpoint into per-projection views selects even rows for gate and odd rows for up. Re-fusion of an unchanged packed layer restores the original interleaved order. Expert execution multiplies the softcapped SwiGLU result by the routing weight in FP32, then casts to the activation dtype before the down projection. This applies to dense experts and to both fused and split packed experts. See the [expert implementation](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/models/ports/inkling2_loop/experts.py).

On supported NVIDIA CUDA and AMD ROCm devices with Triton available, the W4A16 and W8A16 kernels decode a weight tile inside the matmul, normally accumulate in FP32, and return the input dtype without materializing a dense expert weight. CPU and runtimes without Triton use the Torch decode-and-matmul fallback. This dispatch belongs to the model's packed expert modules. See the [Inkling 2 Mini calibration and save behavior](Multimodal-and-MoE-Models#inkling-2-mini) and [Triton kernel source](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/utils/nvfp4_triton.py).

For MXFP8 W8A16, Triton uses FP64 for the whole output tile if any E8M0 scale byte falls outside the safe range for the dot product (112–134 for FP16, 3–246 for BF16, 0–246 for FP32, inclusive). With BF16 or FP32 inputs, it also retries the tile in FP64 if the FP32 accumulator is non-finite after adding any bias. This lets large terms cancel before the final cast.

#### ModelOpt activation metadata limitation

Direct loading of a ModelOpt checkpoint with activation quantization metadata is rejected by `_configure_modelopt_runtime()`. The error explicitly distinguishes supported dense-activation weight-only variants such as W8A16/FP8 and W4A16/FP4 from unsupported ModelOpt activation-quantized runtime execution.

A ModelOpt FP8/NVFP4 checkpoint can still be a **source** for fresh weight-only GPTQ/AWQ quantization when the auto-module decoder is active; its original activation metadata is not used as the runtime policy. This exception does not mean ModelOpt activation quantization and GPT-QModel's own `activation` stream are interchangeable.

### Activation mathematics and kernels

#### FP8 per-token policy

`activation_floatx.py` defines `FP8_E4M3_MAX = 448.0` and:

```python
def fp8_token_qdq(x: torch.Tensor) -> torch.Tensor:
```

For each last-axis input row it computes `amax`, uses direct scale `amax / 448`, rounds/clamps to `torch.float8_e4m3fn`, and decodes back to the original dtype. If the computed scale is zero, including division underflow for a tiny nonzero FP32 row, it uses scale 1. Such tiny values round to zero without producing `0/0` NaNs; the Triton token packer uses the same fallback. Empty inputs return unchanged; non-finite input values raise an error. This is the Torch quantize/dequantize policy used for replay/reference behavior, not the persistent encoded carrier itself.

The Triton W4AFP8 token packer propagates a NaN input through that row's FP32 scale instead of letting `tl.max` ignore it and clamping the resulting codes to finite values. Its policy is NaN propagation; the Torch replay/reference above rejects non-finite inputs explicitly. Neither path treats a non-finite activation row as valid finite data.

`w4a_triton.py` supplies `fp8_pack()`, `fp8_linear()`, and `fp8_linear_prepacked()`. Packing produces E4M3 codes and one FP32 direct scale per token. The grouped MMA kernel multiplies E4M3 input codes by centered INT4 weight codes represented exactly in E4M3, accumulates each 128-input group in FP32, applies GPTQ group scales, then token scales and bias.

`fp8_linear_prepacked()` normalizes strided activation codes, row scales, E4M3 weight operands, GPTQ group scales, and optional bias before its dense-offset GEMM. `unpack_int4_to_e4m3(packed, out)` instead passes both tensors' row/column strides into the unpack kernel, so it can read strided packed words and write a non-contiguous destination without overwriting its surrounding storage. Neither correction changes INT4 code values or checkpoint packing.

`_to_e4m3_rn()` emits direct nearest-even `cvt.rn.satfinite.e4m3x2.f32` conversion. The source explains that a plain Triton cast on SM8.9 can double-round through truncated FP16; the explicit conversion avoids architecture-dependent code/scale bytes. The launch-device guard selects the operands' CUDA device rather than assuming the process's current device matches a sharded layer.

#### NVFP4 values and two-level scaling

E2M1 magnitudes are `0, 0.5, 1, 1.5, 2, 3, 4, 6`, with a sign bit. The reference uses nearest-even rounding and finite saturation. Each 16-element activation block has an E4M3 local scale; one FP32 global scale is shared by the operand tensor:

```python
decoded_block = e2m1_values * local_e4m3_scale.float() * global_scale
```

The two principal reference signatures are:

```python
def nvfp4_global_scale(amax: torch.Tensor | float, *, grid_dtype: torch.dtype | None = None,
                       recipe: str = "least_squares") -> torch.Tensor:

def nvfp4_block_qdq(x: torch.Tensor, global_scale: torch.Tensor | float,
                    recipe: str = "least_squares") -> torch.Tensor:
```

`nvfp4_global_scale()` requires finite, nonnegative maxima. For a nonzero maximum, it divides by `448 * 6` for NVIDIA/headroom recipes and by `448 * 4` for the other optimized recipes. If the positive quotient rounds to zero in FP32, it uses the smallest positive FP32 subnormal (`2**-149`). Zero maxima use scale 1. An optional source-dtype grid may be FP16, BF16, or FP32. If rounding to that grid would underflow to zero or overflow to infinity, the helper keeps the positive finite FP32 scale.

`nvfp4_block_qdq()` requires width divisible by 16, finite values, and a positive finite global scale. It returns the original dtype after blockwise rounding. The runtime packer has the stricter width divisor 128 required by GPTQ grouping and scale swizzling.

#### NVFP4 recipes

For the native quantizer, initial scales, Schur replay candidates, and packed scale codes share the E4M3 grid derived from the validated global scale for that projection. Fixed-code proposals normalize each row before accumulation, and the optional reconstruction metric evaluates one output-row panel at a time. [NVFP4 scale selection and metrics](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/docs/nvfp4.md)

The GPTQ solver computes the maximum weight magnitude on the device and checks it when finalizing the result. If Hessian factorization fails, the solver checks the maximum first so a non-finite weight maximum still raises `ValueError`.

For large finite weights, both GPTQ feedback selectors use a power-of-two rescaling to avoid intermediate FP32 overflow. The quantizer restores the block scales before replay and reports Schur scores in the original units. [Wide-range GPTQ feedback](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/docs/nvfp4.md#gptq-feedback-for-wide-weight-ranges)

| Recipe | Local block algorithm | Global/calibration distinction |
| --- | --- | --- |
| `nvidia` | Max-scaled E2M1 using maximum 6 | Full E2M1 range |
| `nvidia_headroom` | Same local algorithm as `nvidia` | Legacy calibrated activation-headroom policy |
| `four_six` | Evaluate candidates using maxima 4 and 6, keep the lower block SSE | Compatibility recipe retained for older checkpoints |
| `least_squares` | Refine both 4/6 assignments with least-squares scales rounded back to real E4M3, then refine the winning assignment | Default recipe |
| `least_squares_headroom` | Same local refinement as `least_squares` | Legacy activation-headroom policy |
| `least_squares_grid` | Least-squares refinement plus bounded E4M3-bit-grid search | Search radius 8 around the selected positive finite E4M3 encoding |

Legacy strings `lsq`, `lsq_headroom`, and `lsq_grid` normalize to their `least_squares*` names. These are bounded scale-fitting recipes, not learned-scale QAT. The reference clamps positive local scales to the E4M3 hardware range from `2**-9` through `448` and retains refinements only when true block squared error improves.

The Torch NVFP4 candidate search compares squared errors after normalizing each block by a power of two. The least-squares recipes also use that normalization for the block values and global scale while solving for the local scale. This keeps the least-squares numerator finite for large activations and allows the search to consider the refined E4M3 candidate. Zero or nonfinite reconstructed scales cannot win. If a block has no finite candidate, quantization raises `ValueError` with `NVFP4 block-scale search produced no finite candidate`. [Least-squares refinement](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/docs/gptq-w4a-gb10.md#least-squares-refinement-in-the-scaled-coordinates)

On CUDA, the Torch candidate search scopes `torch.ldexp` to the activation tensor's device. This keeps block normalization safe on a non-current GPU and preserves exact scaling for subnormal blocks. See the [Torch NVFP4 candidate search](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/activation_floatx.py).

`NVFP4ActivationHeadroom` collects a bounded histogram of maxima of 16-value blocks rather than retaining activation tensors. Its defaults are `anchor_percentile=1.0`, `upper_percentile=99.99`, `rho=16384.0`, `num_bins=512`, `log2_min=-40.0`, and `log2_max=40.0`. It validates percentiles in `(0,100]` and `rho` in `(0,28672)`. It tracks the running minimum and maximum of nonzero blocks and records each histogram tail's count and extrema. Tail percentiles interpolate in log space over the observed tail range, so a constant tail returns its actual value. In-range bin estimates are clamped to the observed extrema. The collector rejects non-finite input and requires nonzero observed blocks before computing a calibrated maximum. If requested headroom does not exceed the calibrated upper percentile it warns and uses the upper value.

In Llama W4A replay, the headroom probe measures the MLP product before activation rounding. Both the probe and the capture pass feed the down projection in FP32, so a packed calibration stand-in sees a consistent input dtype even when the loaded model uses BF16. Plain replay linears disable ambient autocast for the decoded FP32 projection. [Llama replay implementation](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/nn_modules/qlinear/w4a_llama_replay.py)

#### Runtime staging and exact INT4 representation

At this source snapshot, `W4AFP8Linear.forward()` runs eagerly through a compiler-disabled boundary because its Gluon GEMM launch is not safely code-generated by Inductor. Surrounding graphs may break there; a working eager backend does not establish full-graph `torch.compile` support. See the [forward boundary](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/nn_modules/qlinear/w4a_floatx.py).

`W4AFP8Linear.post_init()` reads native GPTQ packing and validates the layout once — contiguous `g_idx` groups and symmetric zero point 8, through `_check_native_weight_layout()` — but stages no operand. `forward()` materializes the E4M3 operand per call through `fp8_weight_operand()`: on CUDA a fused Triton `unpack_int4_to_e4m3` reads the packed words and writes E4M3 in one pass with no intermediate plane; on CPU/meta the Torch whole-layer uint8-view decode is the fallback and the reference the kernel is pinned against. All centered INT4 integers are exactly representable in this E4M3 operand; GPTQ scales remain separate.

Readiness is keyed on a token of the `qweight`/`qzeros`/`g_idx` identities and version counters, so an in-place mutation or replacement still invalidates the cached check. `pack()`, `_load_from_state_dict()`, and every `post_init()` first run `_invalidate_weight_cache()`, so a failed re-initialization leaves `forward()` unusable rather than serving operands decoded from a stale layout. Inference tensors carry no version counter, so `invalidate_weight_layout()` is the explicit hook after mutating them. `pack()` and the block/GPU/original pack entry points all record logical zero-point format 2; GPTQ-v1 serialization conversion is handled separately and reversed by the loader, which also marks `format=2` on native `GPTQ_V2` checkpoint loads.

`W4ANVFP4Linear` cannot represent every centered INT4 integer with one E2M1 value. It builds two exact integer planes:

```python
high = floor((centered + 2.0) / 4.0)
low = centered - 4.0 * high
centered = low + 4.0 * high
```

The two planes are E2M1-encoded and packed along K, concatenated into `_weight_both`, and multiplied with unit E4M3 weight scales in `_unit_weight_scales`. These packed alternate operands may remain resident, marked non-persistent; the saved weights remain native GPTQ INT4. Mixed FP8 attention now uses the inherited `fp8_weight_operand()` per forward rather than retaining an expanded `_weight_e4m3` plane. **Do not equate the 4-bit checkpoint size with resident runtime memory:** the two packed E2M1 planes together occupy 1 byte per logical weight, in addition to native GPTQ buffers, scales, and per-call scratch. They are not an additional serialized weight format.

`W4ANVFP4Linear.post_init()` skips `W4AFP8Linear.post_init()` because it stages its own operand caches, so it runs the shared `_check_native_weight_layout()` itself — rejecting a `desc_act` group map or a non-symmetric zero point before `_centered_int4_codes` decodes — after first calling `_invalidate_weight_cache()`. A failed re-`post_init()` therefore leaves `forward()` unusable instead of serving operands staged from a layout that no longer matches the weights.

Here `persistent=False` only excludes operands from `state_dict()`; it does not make them per-forward temporaries. Only `_weight_both` and `_unit_weight_scales` are retained as packed weight operands. NVFP4 checks the native-weight layout token before both its NVFP4 and mixed FP8 paths; observable mutation/replacement since initialization raises an error requiring `post_init()` to rebuild those packed planes rather than silently using stale weights. Inference-mode tensors still require explicit invalidation after unobservable mutation. The two packed E2M1 planes are exact alternate operands, not a lossy replacement of the saved INT4 weights.

`activation_global_scale_bits` stores the FP32 calibration scalar as exact INT32 bits so generic model-dtype casting cannot change it. The property `activation_global_scale` views those bits as FP32. Post-initialization requires it to be positive and finite. Device/dtype application preserves staged hardware operand bytes rather than casting FP8/FP4 codes into the model precision; packing/loading invalidate staging and require appropriate `post_init()` rebuilding.

For each 128-input GPTQ group, NVFP4 forward calls `F.scaled_mm()` with `ScalingType.BlockWise1x16` and `SwizzleType.SWIZZLE_32_4_4`. The accumulation kernel recombines low/high products, multiplies the GPTQ group scale, accumulates in FP32, and applies the activation global scale, optional token rescaling, and bias before output conversion.

During quantization replay, an empty NVFP4 operand uses a scalar FP32 global scale of `1.0` on the operand's device rather than reducing a nonexistent maximum. This applies to both activation rounding and the wide replay operand; it does not change the nonempty scaling recipe or permit an empty calibration corpus.

#### Triton packing and encoded transport

The NVFP4 carrier's dynamic global scale and the internal code-preserving RMSNorm multiplier stay on the activation device. An explicit invalid global scale still raises in eager mode. During CUDA graph replay the carrier checks it on the device and marks invalid inputs with a NaN scale. The short-input Triton route can pack only the real rows while keeping the same swizzled scale layout. [Carrier validation](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/nn_modules/qlinear/w4a_activation.py) · [NVFP4 Triton packing](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/nn_modules/qlinear/w4a_nvfp4_triton.py)

| File/component | Responsibility |
| --- | --- |
| `w4a_nvfp4_triton.py` | E2M1 packing, recipe-specific scale search, fused scale swizzling, decode at nonlinear consumers, and low/high-plane accumulation |
| `nvfp4_pack_and_swizzle(x, global_scale, *, recipe="least_squares")` | CUDA rank-2 input with K divisible by 128; returns packed E2M1 and all per-group swizzled E4M3 scales |
| `nvfp4_decode(...)` | Validate packed/scales layout and reconstruct an activation at a consumer requiring ordinary arithmetic |
| `nvfp4_accumulate_group(...)` | Fuse two exact weight-plane products with the group/global/token scales |
| `W4AActivation` in `w4a_activation.py` | Scale-aware carrier for mode, codes, scales, shape, model dtype, optional global scale/recipe and rotation state |
| `w4a_llama_replay.py` | Calibration replay policy before final encoded-stream installation |
| `w4a_llama_stream.py`, `w4a_boundary.py` | Llama boundary policies and runtime transport through decoder operations |

For an input `(rows, K)`, the NVFP4 packer returns FP4 storage shaped `(rows, K // 2)` and scales shaped `(K // 128, padded_rows * 8)`, where `padded_rows` rounds rows up to a multiple of 128. Eight block-16 scales belong to each 128-input group. Scale padding/swizzling is a kernel operand layout, not padding of the logical model width.

The Triton `four_six` and least-squares recipes compare candidate squared errors in the same per-block power-of-two units as Torch calibration replay. This avoids false ties when squared residuals overflow to infinity or underflow to zero in FP32. Least-squares refinement also solves for the local scale in those normalized units. The chosen E4M3 scales and E2M1 codes use the existing packed layout. [Triton packing implementation](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/nn_modules/qlinear/w4a_nvfp4_triton.py)

For `rows=0`, it returns shapes `(0, K // 2)` and `(K // 128, 0)` without a kernel launch. The low-level packer validates rank, CUDA placement, K divisibility, and recipe; unlike the Torch QDQ reference, it does not itself scan the input/global scale for non-finite values. Do not treat successful packing as a finite-value validation step.

For nonempty inputs, all NVFP4 packing recipes normalize strided activation views before reading dense rows. `nvfp4_decode()` likewise normalizes packed codes and swizzled block scales before decoding. Transposed or padded-row storage therefore follows the same logical values as a contiguous operand; scale layout, global-scale semantics, and NVIDIA-only hardware gates are unchanged.

An encoded operand is not just a low-precision tensor: losing its token/block/global scales changes the computation. W4A linears validate mode, width, device, and rotation state. Where the installed stream requires encoded input, a plain tensor raises `TypeError`. Rotated operands cannot be reused across incompatible linear contracts; the runtime may decode, rotate, and repack when needed. Mixed W4A-NVFP4 linears can consume FP8 carriers for the attention lane without changing the checkpoint weights.

The NVFP4 low/high-plane accumulator uses a 64-bit `rows * output_width` bounds check, avoiding signed-32-bit overflow that could mask off output writes at `2**31` elements or more. Available device memory and the other kernel/shape gates still apply; this is not a promise that such a tensor fits on a particular GPU.

#### Calibrate producer scales after loading

The model wrapper exposes:

```python
def calibrate_activations(self, samples: List[torch.Tensor], *, progress=None) -> Dict[str, Any]:
```

This is a separate calibration operation for an already-quantized, installed NVFP4 stream, not another GPTQ weight solve. The model must be in evaluation mode. Samples are unpadded, nonempty one-dimensional token-ID tensors; capture must run without KV cache. Calibration data must be disjoint from downstream evaluation data. The implementation updates runtime producer scales and the configuration subsequently used by `save()`.

Producer calibration rejects legacy headroom recipes and requires the installed policy and saved quantization config to match. Shared boundaries and all required NVFP4 producers must be valid; arbitrary partial producer maps are not a substitute for this procedure. Capture uses the model's active input embedding, and per-layer calibration follows the device of the packed query projection resolved by role. [Producer calibration](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/activation_calibration.py) · [Evaluation](Evaluation)

```python
# `model` is an already-quantized model loaded with an NVFP4 activation policy.
# Use unpadded token-ID vectors from a calibration-only corpus.
model.model.eval()
report = model.calibrate_activations(calibration_token_vectors)
model.save("/path/to/calibrated-gptq-nvfp4-model")
```

The returned dictionary contains:

| Report field | Value/meaning |
| --- | --- |
| `algorithm` | `"producer_maximum"` |
| `recipe` | Stream-level NVFP4 recipe |
| `global_scales` | Producer-to-scale mapping |
| `boundaries` | Per-producer measurements listed below |
| `upstream_activations` | `"calibrated_encoded_carriers"` |
| `weight_updates` | `0` |

Each entry in `boundaries` contains:

| Producer report field | Meaning |
| --- | --- |
| `recipe` | Effective attention/MLP recipe for that producer |
| `amax` | Maximum observed absolute producer value |
| `global_scale` | Frozen positive FP32 global decoding scale |
| `tokens` | Number of observed token rows |
| `samples` | Number of observations at that producer |

The implementation calibrates producers in topological order using maximum calibration and each producer's runtime block-scale recipe. It caches one layer's sample state on CPU, then propagates calibrated carriers into the next layer. On failure it restores prior producer scales and policy/config metadata; the procedure does not update GPTQ weights.

For samples observed on the same device, the running absolute maximum stays on that device. Calibration reads it back and checks that it is finite when it finalizes each producer's scale. A NaN or infinity in any observed sample causes calibration to fail before it installs that scale. [Producer maximum collector](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/activation_calibration.py#L47-L85)

### Pitfalls and edge cases

| Symptom or assumption | Explanation/action |
| --- | --- |
| `FP8Config(bits=4)` | Invalid; FP8 weight config requires 8. Use the appropriate native FP4 source or GPTQ activation policy |
| Trying to create an FP8 checkpoint or use FP8 GSQ | FP8 is load-only; use an existing checkpoint or choose a supported export method |
| Block size supplied with the default tensor scaling | Set `weight_scale_method="block"` explicitly |
| FP8 block dimensions do not divide a selected matrix | No automatic padding; choose compatible blocks or module-specific settings |
| Native tensor-core throughput expected from all `FP8_TORCH` loads | The opt-in scaled-mm gate accepts tensor or row scales on compatible NVIDIA CUDA/AMD ROCm runtimes; the guarded call may fall back to decode and matmul |
| Inverse and direct scales mixed | FP8 weight decoding divides by inverse scales; source direct scales and activation scales multiply |
| FP8 bytes on an old GPU | Storage support is not native arithmetic support; CPU decoding can be used |
| W4A-FP8 backend assumed SM12x-only | The executable FP8 gate is SM8.9+; NVFP4 is the stricter SM12.1+ path |
| SM12.0 assumed sufficient for W4A-NVFP4 | The current minimum check is `(12,1)` plus required Torch FP4 APIs |
| Generic model assumed supported by W4A | Current full stream requires Llama decoder layers and all seven projections |
| Individual linear validates output divisor 32, stream still rejects it | Encoded stream transport requires selected projection output widths divisible by 128 |
| Bare `w4a_nvfp4` assumed to mean FP8 attention automatically | Request `attention={"mode":"w4afp8"}` explicitly for the mixed split |
| W4A checkpoint assumed usable through any GPTQ backend | Saved activation policy binds its matching backend; incompatible explicit backends error |
| ModelOpt activation-quantized artifact treated as the same stream | Direct execution is rejected; fresh source requantization is a different supported path |
| W4A forward says weight cache absent | Load/pack native GPTQ tensors and complete `post_init()`; do not treat staged operands as serialized tensors |
| Dense CPU FP4 fallback assumed to require TorchAO | CPU decoding uses the local dtype utility; the non-CPU NVFP4Tensor route needs TorchAO |
| Runtime memory estimated only from serialized INT4 size | Account for the W4A staged E4M3/FP4 operands and activation scales/workspaces |

**Next:** evaluate with [Evaluation](Evaluation) and inspect the selected [Inference Backend](Inference-Backends). Report the saved weight format, activation policy, device/runtime, and whether a fallback ran; “FP8 worked” does not capture those choices.

W4A-NVFP4 Triton activation quantizers explicitly detect a NaN/Inf within each activation block and write a NaN local scale instead of hiding it behind finite FP4 codes. This applies to the four/six scale-selection variants and NVIDIA path; a non-finite input is not silently repaired. It does not change the finite-input recipe or expand hardware support. [Activation quantization source](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/nn_modules/qlinear/w4a_nvfp4_triton.py).

## Source files

- [FP8 load-only behavior](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/docs/fp8-load-only.md) — supported source layouts and removed export paths.

- [gptqmodel/quantization/config.py](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/config.py) — FP8 enums/config/normalization; activation schema, validation, and serialization.
- [gptqmodel/quantization/dtype.py](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/dtype.py) — FP8/FP4 decoding, block inference, and device/dtype capability maps.
- [gptqmodel/nn_modules/qlinear/fp8.py](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/nn_modules/qlinear/fp8.py) — Torch FP8 loader buffers, fast path, fallback, and CPU compilation.
- [gptqmodel/nn_modules/qlinear/fp4.py](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/nn_modules/qlinear/fp4.py) — native packed FP4 forward wrapper.
- [gptqmodel/utils/mlx.py](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/utils/mlx.py) — whole-model MLX conversion.
- [gptqmodel/quantization/activation_floatx.py](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/activation_floatx.py) — FP8/NVFP4 QDQ references, recipes, global scales, headroom calibration.
- [gptqmodel/nn_modules/qlinear/w4a_floatx.py](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/nn_modules/qlinear/w4a_floatx.py) — GPTQ W4A-FP8 backend, validation, and operand staging.
- [gptqmodel/nn_modules/qlinear/w4a_triton.py](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/nn_modules/qlinear/w4a_triton.py) — token FP8 packing and grouped tensor-core products.
- [gptqmodel/nn_modules/qlinear/w4a_nvfp4.py](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/nn_modules/qlinear/w4a_nvfp4.py) — exact two-plane INT4 staging and native block-scaled FP4 forward.
- [gptqmodel/nn_modules/qlinear/w4a_nvfp4_triton.py](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/nn_modules/qlinear/w4a_nvfp4_triton.py) — NVFP4 pack/swizzle/decode/accumulation.
- [gptqmodel/nn_modules/qlinear/w4a_activation.py](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/nn_modules/qlinear/w4a_activation.py), `w4a_boundary.py`, `w4a_llama_stream.py`, `w4a_llama_replay.py` — scale-aware carriers, supported-model boundaries, and replay.
- [gptqmodel/quantization/activation_calibration.py](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/quantization/activation_calibration.py) — loaded-stream producer calibration.
- [gptqmodel/models/loader.py](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/models/loader.py), `base.py` — native-source detection, decoder/native plans, forward wrappers, ModelOpt restrictions, and public entry points.
- [gptqmodel/utils/backend.py](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/utils/backend.py) — backend identifiers and activation-to-backend binding.
- [gptqmodel/models/writer.py](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/gptqmodel/models/writer.py) — checkpoint/config serialization.
- [requirements.txt](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/requirements.txt), [pyproject.toml](https://github.com/ModelCloud/GPTQModel/blob/f19c8b2584b1160e2de8d7e8a865009aa160b5b6/pyproject.toml) — current dependencies and MLX extras.

## See also

- [What Is Quantization?](What-Is-Quantization)
- [QuantizeConfig Reference](QuantizeConfig-Reference)
- [GPTQ](GPTQ)
- [AWQ](AWQ)
- [GSQ](GSQ)
- [BitsAndBytes](BitsAndBytes)
- [Packing Formats and Compatibility](Packing-Formats-and-Compatibility)
- [Kernel Backends Reference](Kernel-Backends-Reference)
- [Loading and Inference](Loading-and-Inference)
- [MLX / Apple Silicon](MLX-Apple-Silicon)
- [Quantization Lifecycle](Quantization-Lifecycle)
- [Rotation, Smoothing, and Norm Tuning](Rotation-Smoothing-and-Norm-Tuning)
- [Evaluation](Evaluation)
- [Troubleshooting and FAQ](Troubleshooting-and-FAQ)
