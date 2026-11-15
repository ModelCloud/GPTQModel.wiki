# MACaQ: MXFP4 Weights and Activations

<!-- navigation:start -->
[Documentation home](Home) · [Quickstart](Installation-and-Quickstart) · [Lifecycle](Quantization-Lifecycle)

<details>
<summary>On this page</summary>

- [Method, format, and lifecycle](#method-format-and-lifecycle)
- [Quantize, save, and reload](#quantize-save-and-reload)
- [Configuration reference](#configuration-reference)
- [Backends and packed storage](#backends-and-packed-storage)
- [Scope and troubleshooting](#scope-and-troubleshooting)
- [Source files](#source-files)
- [See also](#see-also)

</details>
<!-- navigation:end -->

GPT-QModel includes a native port of Huawei CSL's [MACaQ](https://github.com/huawei-csl/MACaQ), a calibrated quantizer for low-precision weights and activations. This page describes source revision [`1acb30fe9`](https://github.com/ModelCloud/GPTQModel/tree/1acb30fe920ce097a0a04686f1ba2dee84416287).

## Method, format, and lifecycle

| Choice | Value | Meaning |
| --- | --- | --- |
| Method | `METHOD.MACAQ` / `"macaq"` | Calibration-based MACaQ solve, not a GPTQ variant or calibration-free conversion |
| Config | `MacaqConfig` | Exported from `gptqmodel` and `gptqmodel.quantization` |
| Format | `FORMAT.MXFP4_MACAQ` / `"mxfp4_macaq"` | Native packed MXFP4 weights plus MACaQ transform state |
| Default activation precision | `"w4a4"` | MXFP4 weights and runtime MXFP4 activations |
| Alternative | `"w4a16"` | Same 4-bit weights with non-MXFP4 activations |

The per-Linear solve captures a calibration Hessian, computes an activation-aware diagonal pre-scale (D1), applies a block-Hadamard rotation, rounds weights to OCP MXFP4, screens E8M0 exponent offsets using the Hessian, and optionally refines E2M1 levels with greedy flips. Calibration uses a combined block subset; packed W4A4 replay supplies inputs to later blocks. MACaQ shares calibration infrastructure with GPTQ, but uses a different grid, solve, checkpoint, and runtime.

OCP MXFP4 uses E2M1 values and one E8M0 scale byte per 32 values: nominally **4.25 bits/weight**, before pre-scale, Hadamard, bias, and other model state. `mxfp4_macaq` is a checkpoint contract, not a new number system. Generic MXFP4 or GGUF MXFP4 checkpoints are not interchangeable with it: the tensor layout and `pre_scale`/`BH` state must also match.

## Quantize, save, and reload

```python
import torch
from gptqmodel import BACKEND, GPTQModel, MacaqConfig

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

The two short strings illustrate the API, not a quality recipe. Use a representative corpus and evaluate the resulting model. Save uses safetensors. On a compatible Apple Silicon MLX model, reload with `backend=BACKEND.MLX`; install the [MLX extra](MLX-Apple-Silicon) first.

## Configuration reference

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
| `ridge` | `1.0` | Nonnegative ridge for the flip Hessian |
| `pre_mode` | `"balance"` | `"balance"` or `"none"` |
| `pre_alpha` | `0.75` | D1 exponent in `[0, 1]` |
| `exp_screen` | `True` | Hessian-weighted exponent search |
| `exp_offsets` | `(1, 0, -1)` | Nonempty exponent-offset sequence; serialized as a list |
| `activation_precision` | `"w4a4"` | `"w4a4"` or `"w4a16"` |

`lm_head=True` is rejected. `dynamic` supports exclusions and per-module overrides of `had_block`, `do_flip`, `n_flip_iters`, `fast_flip`, `compile_flip`, `ridge`, `pre_mode`, `pre_alpha`, `exp_screen`, `exp_offsets`, and `activation_precision`. Other dynamic keys raise; bits, symmetric packing, and MXFP4 scale-block size are not per-module knobs.

## Backends and packed storage

| Backend | Runtime and limits |
| --- | --- |
| `MACAQ_TORCH` / `macaq_torch` | Portable Torch reference; FP16/BF16/FP32 activations, no training. Temporary reconstruction is limited to the current forward; no dense weight cache. |
| `MACAQ_TRITON` / `macaq_triton` | NVIDIA CUDA or ROCm **gfx1201** with Triton. W4A4 uses activation packing and `tl.dot_scaled` on packed E2M1 tiles. Other ROCm architectures are not qualified for this path. |
| `MLX` / `mlx` | Apple Silicon/Metal packed transfer into `MlxMACaQLinear`; FP16/BF16 checkpoint holders, no adapters or training. See [native MLX execution](MLX-Apple-Silicon#native-macaq-and-nf12-inference). |

Quantization preflight resolves AUTO to Triton on eligible configured CUDA/ROCm targets, otherwise Torch; an explicit Torch request remains Torch. Triton validation checks the selected GPU ordinal. The Torch/Triton modules require input width divisible by both 32 and `had_block`, support any output width, and do not auto-pad. A Triton execution exception disables Triton for that module and uses its Torch forward; inspect warnings instead of assuming every call stayed native.

Checkpoint buffers are `W_packed` (`uint8`, `[out_features, in_features / 2]`), `W_scales` (E8M0 bytes, `[out_features, in_features / 32]`), `pre_scale`, `BH`, and optional `bias`. MLX repacks the same nibble codes to uint32 words without changing E8M0 bytes or dropping the transforms. It uses `mx.qqmm` for W4A4 through 16 flattened rows; larger calls explicitly quantize/dequantize activations before `mx.quantized_matmul`. W4A16 uses the packed-weight matmul directly. Both restore the input activation dtype and retain only quantized weights between calls.

## Scope and troubleshooting

- Empty or nonfinite calibration Hessians are rejected; MACaQ is not a calibration-free RTN mode.
- W4A16 avoids the additional runtime activation-quantization error; it does not change the saved 4-bit weight grid.
- This port does not include the upstream MoE-specific kernels, W4A8 FP8 lane, cuDNN/CUTLASS backend, Diffusers/TTS pipelines, GGUF writer, or vLLM plugin. Do not infer those integrations from the method name.
- Report output quality separately from speed. Repository measurements are model/device/recipe-specific, not guaranteed performance or quality for another workload.

## Source files

- [Config and validation](https://github.com/ModelCloud/GPTQModel/blob/1acb30fe920ce097a0a04686f1ba2dee84416287/gptqmodel/quantization/config.py)
- [Quantizer](https://github.com/ModelCloud/GPTQModel/blob/1acb30fe920ce097a0a04686f1ba2dee84416287/gptqmodel/quantization/macaq.py) and [processor](https://github.com/ModelCloud/GPTQModel/blob/1acb30fe920ce097a0a04686f1ba2dee84416287/gptqmodel/looper/macaq_processor.py)
- [Torch/Triton modules](https://github.com/ModelCloud/GPTQModel/blob/1acb30fe920ce097a0a04686f1ba2dee84416287/gptqmodel/nn_modules/qlinear/macaq.py) and [Triton primitives](https://github.com/ModelCloud/GPTQModel/blob/1acb30fe920ce097a0a04686f1ba2dee84416287/gptqmodel/utils/macaq_triton.py)
- [MLX runtime](https://github.com/ModelCloud/GPTQModel/blob/1acb30fe920ce097a0a04686f1ba2dee84416287/gptqmodel/nn_modules/qlinear/mlx_macaq.py)
- [Port scope, measured validation, and upstream credits](https://github.com/ModelCloud/GPTQModel/blob/1acb30fe920ce097a0a04686f1ba2dee84416287/docs/macaq.md)

## See also

- [QuantizeConfig Reference](QuantizeConfig-Reference)
- [Packing Formats and Compatibility](Packing-Formats-and-Compatibility)
- [Inference Backends](Inference-Backends)
- [MLX and Apple Silicon](MLX-Apple-Silicon)
