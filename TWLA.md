# TWLA

<!-- navigation:start -->
[🏠 Home](Home) · [🧭 Choose a method](Choosing-a-Method-and-Dtype) · [🚀 Quickstart](Installation-and-Quickstart) · [🧰 Help](Troubleshooting-and-FAQ)

<details>
<summary>On this page</summary>

- [Quantize, save, and load](#quantize-save-and-load)
- [Configuration](#configuration)
- [Checkpoint and inference](#checkpoint-and-inference)
- [Source and further reading](#source-and-further-reading)

</details>
<!-- navigation:end -->

TWLA is a calibrated post-training quantization method for linear projections. Each weight uses a ternary code (`-1`, `0`, or `1`) with a scale and shift shared by an input group within an output row. The ternary alphabet has about 1.58 bits of capacity per weight. The checkpoint stores each code in a two-bit lane and adds group and rotation metadata.

## Quantize, save, and load

Supply representative text in `calibration_texts`. The example applies four-bit activation quantization to the packed projections. Use `TWLAConfig()` to keep activations in the model dtype.

```python
import torch
from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, TWLAConfig

model = GPTQModel.load(
    "Qwen/Qwen2.5-1.5B-Instruct",
    quantize_config=TWLAConfig(act_bits=4),
    device="cuda",
    dtype=torch.float16,
)
model.quantize(CalibrationConfig(dataset=calibration_texts))
model.save("qwen2.5-1.5b-twla")

quantized = GPTQModel.load(
    "qwen2.5-1.5b-twla",
    backend=BACKEND.TWLA_TORCH,
    device="cuda",
    dtype=torch.float16,
)
```

## Configuration

Use `TWLAConfig(...)` or `QuantizeConfig(method="twla", ...)`. The format requires `bits=2`, `sym=False`, and `desc_act=False`. Selected projections must be `torch.nn.Linear` with input width divisible by 16.

Packed TWLA also requires an input width that factors into two integers no larger than 1,024. For example, 65,584 is divisible by 16, but its most balanced pair is 16 × 4,099. Quantization and checkpoint loading reject that width. The limit applies even with `kotms=False` because each layer still stores two dense FP32 identity matrices. [Width check](https://github.com/ModelCloud/GPTQModel/blob/5fdd53ee2808843da9d8ef8c5ceb47184d57e463/gptqmodel/quantization/twla.py#L117-L134)

| Field | Default | Behavior |
| --- | --- | --- |
| `group_size` | `128` | A positive multiple of 16, or `-1` for one group per output row. |
| `e2m_iters` | `15` | Number of metric-aware relocation iterations in the ternary fit. |
| `kotms`, `kotms_guard` | `True`, `True` | Learn a Kronecker rotation to shape weights for ternarization. The guard keeps it when its reconstruction error is at most the error without the rotation. |
| `kotms_iters`, `kotms_lr` | `100`, `0.01` | Maximum rotation optimization steps and learning rate. |
| `kotms_tol` | `1e-3` | Finite, nonnegative threshold for absolute improvement in the TriGMM objective. Set to `0` to run all `kotms_iters` steps. |
| `kotms_patience` | `5` | KOTMS counts consecutive steps without an improvement greater than `kotms_tol` over the best recorded objective. It updates the count every step and stops on an even-numbered step if the count has reached this threshold. Use a positive integer. |
| `kotms_pi0`, `kotms_rho`, `kotms_beta` | `1/3`, `1/3`, `0.1` | Center-component mixture weight, target center-component responsibility, and balance penalty weight. |
| `kotms_sigma_min`, `kotms_sigma0_ratio`, `kotms_sigma1_ratio` | `1e-6`, `0.25`, `0.25` | Minimum standard deviation and relative widths of the center and outer mixture components. |
| `act_bits` | `16` | `16` leaves activations in the model dtype. Choose `2`, `4`, `6`, or `8` for fixed-width activation quantization. |
| `act_clip` | `1.0` | Per-group activation clipping multiplier in `(0, 1]`. |
| `ila_amp` | `False` | Search for a bit width per decoder layer after weight packing. |
| `ila_amp_candidates`, `ila_amp_baseline_bits` | `(2, 4, 6, 8)`, `8` | Candidate widths and the baseline width used when scoring. The baseline must be a candidate. |
| `ila_amp_avg_bits`, `ila_amp_pair_beta` | `4.0`, `1.0` | Average bit budget across decoder layers and the weight given to adjacent-layer interactions. |
| `ila_amp_rows`, `ila_amp_seq_len` | `4`, `1024` | Maximum number of calibration sequences used to score the assignments and maximum tokens per sequence. |

Omit `kotms_seed` from new configurations. KOTMS initializes both rotation parameters to zero. Older checkpoints load with the unused seed ignored.

The weight solve uses a calibration Hessian to fit ternary codes and compensate for errors in later input groups. For layer-wise mixed precision, try `TWLAConfig(ila_amp=True, ila_amp_avg_bits=4.0)`. Leave `act_bits=16` so the search can choose each width. Enabling ILA-AMP disables quantization disk offload. The search scores the packed model on one device and needs the model materialized there.

ILA-AMP validation scores next-token negative log-likelihood only when both the source and target positions are unmasked. This excludes the transition from left padding to the first real token. A one-dimensional attention mask on a single pretokenized row is preserved when the row is batched for validation. [TWLA processor](https://github.com/ModelCloud/GPTQModel/blob/5fdd53ee2808843da9d8ef8c5ceb47184d57e463/gptqmodel/looper/twla_processor.py)

TWLA disables ambient autocast around the calibration solve. [TWLA solver](https://github.com/ModelCloud/GPTQModel/blob/5fdd53ee2808843da9d8ef8c5ceb47184d57e463/gptqmodel/quantization/twla.py)

Stage I of the E2M-ATQ weight fit uses FP64 internally when an FP32 intermediate could overflow. The fit raises `ValueError` if its input weights are non-finite or its final scales, shifts, or reconstruction cannot be represented as finite FP32 values.

During quantization with GPTQ error feedback, TWLA tries to build and load a native column update on CPU, CUDA and ROCm. Set `GPTQMODEL_TWLA_FEEDBACK_BUILD_ROOT` to choose a writable build directory. TWLA uses the Torch loop when the extension is unavailable or when a CUDA or ROCm feedback block exceeds 1,024 columns. [Extension settings](https://github.com/ModelCloud/GPTQModel/blob/5fdd53ee2808843da9d8ef8c5ceb47184d57e463/gptqmodel/utils/twla_feedback.py) · [Dispatch](https://github.com/ModelCloud/GPTQModel/blob/5fdd53ee2808843da9d8ef8c5ceb47184d57e463/gptqmodel/quantization/twla.py#L642-L657)

When KOTMS runs with the guard enabled and GPTQ error feedback is unavailable, TWLA reuses the guard's winning E2M block fit as the final fit. This also applies when a calibration Hessian is present but its inverse is unavailable. [TWLA block pass](https://github.com/ModelCloud/GPTQModel/blob/5fdd53ee2808843da9d8ef8c5ceb47184d57e463/gptqmodel/quantization/twla.py#L1139-L1191)

## Checkpoint and inference

For dense export, use `TwlaTorchLinear.effective_weight()`. With KOTMS enabled, `dequantize_weight()` returns the weight in the rotated basis, while `effective_weight()` folds in the input rotation so the matrix accepts unrotated inputs. The default output is FP32. Pass `dtype=torch.float64` for FP64 decoding and rotation. Bias and activation quantization remain separate forward operations. [Weight decoder](https://github.com/ModelCloud/GPTQModel/blob/5fdd53ee2808843da9d8ef8c5ceb47184d57e463/gptqmodel/nn_modules/qlinear/twla.py#L462)

The packed TWLA runtime keeps the affected row wide when rotation would overflow FP16 or round a nonzero coefficient to zero before the projection. [TWLA runtime numerics](https://github.com/ModelCloud/GPTQModel/blob/5fdd53ee2808843da9d8ef8c5ceb47184d57e463/docs/twla.md)

The safetensors checkpoint saves method and format `twla`. Each packed projection stores an INT32 `qweight` with 16 lanes per word, FP16 `scales` and `shifts`, the `g_idx` group map, FP32 Kronecker factors, and the saved rotation and activation settings.

Packing and checkpoint initialization require the canonical `g_idx` map. Each entry is its input column divided by the group size with integer truncation. For `group_size=-1`, every entry is zero. The last group can be shorter than the configured group size. [TWLA checkpoint validation](https://github.com/ModelCloud/GPTQModel/blob/5fdd53ee2808843da9d8ef8c5ceb47184d57e463/gptqmodel/nn_modules/qlinear/twla.py)

The weight solve raises `ValueError` if a nonzero scale or shift would round to zero or overflow in the checkpoint's FP16 metadata. [Weight and activation quantizers](https://github.com/ModelCloud/GPTQModel/blob/5fdd53ee2808843da9d8ef8c5ceb47184d57e463/gptqmodel/quantization/twla.py)

Packing and loading raise `ValueError` with the offending buffer name if `scales`, `shifts`, `twla_l`, `twla_r`, or `act_clip` contain NaN or infinity.

On load, every two-bit lane in `qweight` must use code 0, 1, or 2. The unused code 3 raises `ValueError` with the position of the first affected packed word. [TWLA load validation](https://github.com/ModelCloud/GPTQModel/blob/5fdd53ee2808843da9d8ef8c5ceb47184d57e463/gptqmodel/nn_modules/qlinear/twla.py)

Use `GPTQModel.load` with `BACKEND.AUTO`, `BACKEND.TWLA_TORCH`, or its method-specific `BACKEND.TORCH` alias. `TwlaTorchLinear` supports CPU, NVIDIA CUDA, and AMD ROCm with FP16, BF16, or FP32 activations. It applies the saved rotation and optional activation quantization before the matrix multiplication.

On Apple Silicon, the internal MLX layer automatically fuses packed ternary decode and FP32 accumulation through 48 flattened activation rows with `group_size=-1`, or through 16 with a positive group size. Larger calls decode one weight group at a time for MLX matmul. Both paths apply the saved rotation and activation settings before the product and return the input dtype. The public MLX checkpoint converter rejects `FORMAT.TWLA` at this revision. Use `BACKEND.TWLA_TORCH` explicitly on a supported device. [Metal dispatch and loader support](MLX-Apple-Silicon#nvfp4-sinq-and-twla-metal-kernels)

When Triton is available, eager inference on NVIDIA Ada or Blackwell and AMD RDNA4 automatically fuses packed ternary decode and matrix multiplication into a single launch. The kernel applies the saved group scales and shifts while reading the packed weights. CPU, other GPU families, and Dynamo traces use the portable Torch loop, which decodes one group at a time and normally accumulates in FP32. Large BF16 or FP32 activations can dispatch to FP64 so group products remain finite through cancellation. Both paths add the bias once and return the activation dtype. [Dispatch implementation](https://github.com/ModelCloud/GPTQModel/blob/5fdd53ee2808843da9d8ef8c5ceb47184d57e463/gptqmodel/nn_modules/qlinear/twla.py) · [Decode and prefill benchmarks](https://github.com/ModelCloud/GPTQModel/blob/5fdd53ee2808843da9d8ef8c5ceb47184d57e463/docs/twla.md#per-shape-throughput)

For lower-bit activations, `quantize_activation` clamps inputs and reconstructed values to the narrower of the input dtype’s finite range and the FP32 working range. This lets the helper accept FP64 inputs, including values beyond FP32 limits, and return FP64 results. It computes each group’s span in FP64. Small nonzero grid steps use FP64 through activation rounding, and constant groups return their clipped minimum. The range fit reads complete groups and the actual tail without adding padded values to the extrema. NaNs propagate. [TWLA activation quantizer](https://github.com/ModelCloud/GPTQModel/blob/5fdd53ee2808843da9d8ef8c5ceb47184d57e463/gptqmodel/quantization/twla.py)

`TwlaTorchLinear` declares opt-in Inductor compilation through `model.optimize()`. On CPU, the default `kotms=True`, `act_bits=16` path passed Dynamo, AOT Eager, and Inductor probes without graph breaks. Lower-bit activation paths can break full-graph tracing on `Tensor.item()`. Static-cache generation stays eager by default, and the kernel declares no eager CUDA-graph capture support. See the [kernel compile matrix](Kernel-Backends-Reference#compile-and-cuda-graph-capabilities).

With FP16 input and KOTMS enabled, activation rotation uses FP32. The portable path keeps the wide activations through its product. Both routes add bias before output rounding. [TWLA forward implementation](https://github.com/ModelCloud/GPTQModel/blob/5fdd53ee2808843da9d8ef8c5ceb47184d57e463/gptqmodel/nn_modules/qlinear/twla.py)

To keep Triton compilation time down on wide layers, the fused path converts rotated activations to FP16 in tiles of at most 4,096 columns. If any tile contains a value that overflows FP16 or a nonzero value that rounds to zero, the kernel recomputes the entire row using the FP32 activations. [Triton rotation and row recovery](https://github.com/ModelCloud/GPTQModel/blob/5fdd53ee2808843da9d8ef8c5ceb47184d57e463/gptqmodel/nn_modules/qlinear/twla_gemm_triton.py#L248-L287)

## Source and further reading

- [TWLA implementation guide and benchmark results](https://github.com/ModelCloud/GPTQModel/blob/5fdd53ee2808843da9d8ef8c5ceb47184d57e463/docs/twla.md)
- [Configuration source](https://github.com/ModelCloud/GPTQModel/blob/5fdd53ee2808843da9d8ef8c5ceb47184d57e463/gptqmodel/quantization/config.py#L9056-L9117) · [Torch kernel](https://github.com/ModelCloud/GPTQModel/blob/5fdd53ee2808843da9d8ef8c5ceb47184d57e463/gptqmodel/nn_modules/qlinear/twla.py)
