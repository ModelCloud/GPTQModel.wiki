# FITQ trellis quantization

<!-- navigation:start -->
[🏠 Home](Home) · [🧭 Choose a method](Choosing-a-Method-and-Dtype) · [🚀 Quickstart](Installation-and-Quickstart) · [🧰 Help](Troubleshooting-and-FAQ)

<details>
<summary>On this page</summary>

- [Quantize, save, and reload](#quantize-save-and-reload)
- [Code rates and encoder settings](#code-rates-and-encoder-settings)
- [Inference backends](#inference-backends)
- [Checkpoint layout](#checkpoint-layout)
- [Sources](#sources)

</details>
<!-- navigation:end -->

FITQ (Fewest-Instruction Trellis Quantization) compresses linear weights into 16 × 16 trellis-coded tiles in a Hadamard-rotated basis. It supports seven rates from 2 to 6 bits per weight, including 2.5 and 3.5. Each output row has an FP16 scale in addition to the tile bitstream.

Choose FITQ when you have representative calibration data and want to compare a low-bit trellis checkpoint with alternatives such as [EXL3](EXL3). Both dimensions of every quantized projection must be multiples of 16. FITQ kernels require aligned projections and have no automatic padding.

## Quantize, save, and reload

Use `FITQConfig` or `QuantizeConfig(method="fitq", ...)`. Leave `static_groups=False` (default). FITQ uses fixed 16 × 16 tiles and rejects `static_groups=True`. Pass representative calibration texts or tokenized rows as `calibration` in the example.

```python
from gptqmodel import CalibrationConfig, FITQConfig, GPTQModel

model = GPTQModel.load(
    "ibm-granite/granite-3.1-1b-a400m-instruct",
    quantize_config=FITQConfig(bits=3),
)
model.quantize(CalibrationConfig(dataset=calibration, batch_size=4))
model.save("granite-fitq-t3")

reloaded = GPTQModel.load("granite-fitq-t3")
```

FITQ uses the calibration inputs to estimate a Hessian and feeds each 16-column block’s quantization error into the remaining columns. GPT-QModel uses a beam search to choose the trellis codes. Leave `CalibrationConfig.attention_sink` at its default or pass `attention_sink=()`. FITQ rejects sink exclusion and weighting.

To quantize entirely on a CPU, use `FITQConfig(bits=3, device="cpu")` in the same workflow. The JIT-built FITQ CPU extension encodes tiles in parallel and selects AVX-512, AVX2, or scalar execution according to the host CPU. If the extension fails to build, the Torch reference encoder takes over.

To cap the CPU encoder at AVX2, import `KernelConfig` from `gptqmodel.utils.kernel` and use `FITQConfig(bits=3, device="cpu", kernel=KernelConfig(fitq_cpu_isa=1))`. The default `None` selects the best available path. The caps are `0` (scalar), `1` (AVX2), and `2` (AVX-512). A cap above the host's capabilities still uses the best available path. Direct callers of `encode_tiles()` can pass `isa=` with the same values or `-1` for automatic selection. [Tile encoder](https://github.com/ModelCloud/GPTQModel/blob/bfebe3aa9f4ca77aea10dc8d73ecec31b07e5171/gptqmodel/quantization/fitq.py)

On macOS, the CPU extension builds with Apple Clang's `-Xpreprocessor -fopenmp` flags and links against `libomp`. The JIT build needs access to that OpenMP library to use the native path. [FITQ CPU extension](https://github.com/ModelCloud/GPTQModel/blob/bfebe3aa9f4ca77aea10dc8d73ecec31b07e5171/gptqmodel/utils/fitq_cpu.py)

## Code rates and encoder settings

The FITQ solve keeps its working precision under ambient autocast. The scale grid and row refits can select positive FP16 subnormal scales as small as `2**-24`. [FITQ encoder](https://github.com/ModelCloud/GPTQModel/blob/bfebe3aa9f4ca77aea10dc8d73ecec31b07e5171/gptqmodel/quantization/fitq.py)

| `bits` | Code | Default beam width when `keep=None` |
| --- | --- | --- |
| `2` | `t2` | 2048 |
| `2.5` | `t2p5` | 512 |
| `3` (default) | `t3` | 128 |
| `3.5` | `t3p5` | 1024 |
| `4` | `t4` | 1024 |
| `5` | `t5` | 1024 |
| `6` | `t6` | 1024 |

`FITQConfig.supported_bit_widths()` returns all seven rates as `(2, 2.5, 3, 3.5, 4, 5, 6)`.

The Torch reference encoder breaks equal path costs by candidate index. If a tie spans the beam-width cutoff, the earlier candidates survive. This gives CPU and GPU the same beam selection for identical candidate costs on the Torch path. [FITQ codec](https://github.com/ModelCloud/GPTQModel/blob/bfebe3aa9f4ca77aea10dc8d73ecec31b07e5171/gptqmodel/quantization/fitq_codec.py)

For mixed rates, use a dynamic rule such as `dynamic={r"+:.*\.mlp\.down$": {"bits": 3.5}}` for the down projection in a bundled Llama decoder. Per-module overrides accept only `bits`. Use exclusion rules to skip modules.

Start with the default encoder settings. `scale_grid` supplies positive multipliers of the rotated row RMS and defaults to `(1.0,)`. With `scale_search="two-stage"` (the default), FITQ uses a beam width of 4 and Hessian-diagonal error to rank the candidates, then runs the full encoder and scores the best `scale_topk` candidates (default `4`). It uses this shortcut when the effective beam width exceeds 4 and the number of valid candidates exceeds `scale_topk`. If a shortlisted candidate's full error is more than 2% lower than the proxy winner's full error, FITQ also scores the rest of the grid. Set `scale_search="full"` to fully score every valid candidate.

`refit_scales=True` also tries a closed-form scale update for each fully scored candidate when Hessian feedback is available. The refit is off by default. It processes whole rows in chunks targeting at most 1,048,576 weight elements per chunk, with a minimum of one row. This limits FP64 temporary storage while keeping the full Hessian available. Check held-out model quality before using it. See the [config reference](QuantizeConfig-Reference#fitqconfig) for all FITQ-specific fields.

FITQ skips a scale-grid candidate or optional refit if converting any of its row scales to FP16 produces a non-finite value. If every grid candidate fails, quantization raises a row-scale error. Keep the projection dense or choose a format with wider scales.

FITQ scores candidates in FP64 using the ratio of Hessian-weighted reconstruction error to the actual reference energy. A zero-energy input channel has its weight column zeroed and uses the mean live diagonal only for the solve. Candidate ranking and the optional scale refit use the observed calibration Hessian with that placeholder removed. If every valid-scale candidate has a non-finite score, quantization raises a Hessian error. [FITQ quantizer](https://github.com/ModelCloud/GPTQModel/blob/bfebe3aa9f4ca77aea10dc8d73ecec31b07e5171/gptqmodel/quantization/fitq.py)

The encoder uses an FP16 scale floor of 2⁻¹⁴ and encodes an all-zero projection exactly with zero row scales. For other projections, FITQ measures the final squared weight reconstruction error divided by the squared source weight norm. Quantization raises if the ratio is non-finite or exceeds `max_weight_relative_error` (default `0.3`). Set a positive finite limit on `FITQConfig`. The saved quantization config preserves the limit. For example, `QuantizeConfig.from_quant_config(config.to_dict())` restores a custom threshold instead of reverting to `0.3`. Successful layers report the ratio in `stats["weight_relative_error"]`.

If the error mentions the scale floor, some rows had scaled RMS values below 2⁻¹⁴. Keep the affected projection dense or use another quantization method. For other error-limit failures, check the calibration Hessian and held-out quality before raising the limit.

During quantization, the encoder reuses the decoded weight buffer for error feedback and updates the remaining columns in chunks. This reduces peak scratch memory on wide projections. [FITQ encoder](https://github.com/ModelCloud/GPTQModel/blob/bfebe3aa9f4ca77aea10dc8d73ecec31b07e5171/gptqmodel/quantization/fitq.py)

### Low-coverage fallback

Set the run-level `fallback` to control how FITQ handles projections that see few calibration tokens. With the default `Fallback(threshold="0.5%")`, a projection that sees fewer than 0.5% of the run's calibration tokens takes the fallback path. With an absolute threshold such as `Fallback(threshold=32)`, the comparison uses the captured token count.

The fallback rotates the weights and uses the FITQ trellis encoder for every `Fallback.strategy` value. It encodes each 16-column block independently, skipping Hessian rotation, factorization, error feedback across blocks, and the optional `refit_scales` step. It scores scale-grid candidates by reconstruction error with an identity metric. Outside the low-coverage path, an unusable Hessian is replaced with an identity Hessian for the calibrated solve. See [Fallback settings](QuantizeConfig-Reference#fallback-and-smoothing).

## Inference backends

During FP16 or BF16 prefill, `fitq_cuda` keeps the input rotation in FP32. It skips nonzero values below the activation dtype’s smallest normal magnitude in the narrow multiplication and adds their contributions back from the FP32 rotation and packed codes. If narrowing produces a nonfinite value, it recomputes the affected row’s products from the FP32 rotation. This protects small contributions through output rotation and bias addition. [Native rotation and recovery](https://github.com/ModelCloud/GPTQModel/blob/bfebe3aa9f4ca77aea10dc8d73ecec31b07e5171/docs/fitq.md#activation-range-before-the-native-output-rotation)

Automatic selection prefers `fitq_cpu` on CPU and `fitq_cuda` on eligible Linux GPUs. The GPU backend supports NVIDIA SM80 (compute capability 8.0) or newer and AMD RDNA4 `gfx1200`/`gfx1201`. Both native backends can fall back to Torch decoding when their extensions are unavailable.

| Backend | Execution |
| --- | --- |
| `fitq_cpu` | CPU-only eager inference. The JIT-built C++ decoder expands one tile of output rows at a time to FP32 in the rotated basis, and Torch multiplies it and releases it before decoding the next tile. |
| `fitq_cuda` | For 1–8 input rows, decodes tiles in registers for GEMV with FP32 accumulation. For 9–64 rows with FP16 or BF16 activations, fuses tile decode with tensor-core GEMM in the activation dtype. Above 64 rows, FP16 and BF16 use vendor GEMM on centered codes with FP32 output, then apply row scales. FP32 uses vendor GEMM on decoded, scaled FP32 weights from 9 rows onward. [Native dispatch](https://github.com/ModelCloud/GPTQModel/blob/bfebe3aa9f4ca77aea10dc8d73ecec31b07e5171/gptqmodel_ext/fitq/fitq_kernels.cu) |
| `fitq_torch` | Portable Torch path for CPU, CUDA, ROCm, XPU, and MPS. Decodes FP32 tiles of output rows in the rotated basis during each forward and releases each tile after multiplication. |
| `mlx` | Packed Metal inference on compatible MLX-LM architectures, with kernels tuned for Apple M5 Ultra and M6. Uses fused trellis decode and GEMV for 1–8 rows, then a temporary decoded workspace and MLX matmul from 9 rows onward. |

These paths accept FP16, BF16, and FP32 activations. Request the CPU backend with `GPTQModel.load("granite-fitq-t3", device="cpu", backend="fitq_cpu")`. Select `backend="fitq_torch"` to use the portable eager path directly.

When an input has zero logical rows, `fitq_cuda` returns an empty tensor with shape `x.shape[:-1] + (out_features,)` and the input's dtype and device. It skips the native kernel launch. [FITQ forward](https://github.com/ModelCloud/GPTQModel/blob/bfebe3aa9f4ca77aea10dc8d73ecec31b07e5171/gptqmodel/nn_modules/qlinear/fitq.py)

The CPU and portable Torch paths keep weights packed between forwards. They target 16 MiB of decoded FP32 weights per tile, with a minimum tile size of 16 output rows. Explicit `dequantize_weight()` calls return a dense matrix to the caller. [CPU decoder](https://github.com/ModelCloud/GPTQModel/blob/bfebe3aa9f4ca77aea10dc8d73ecec31b07e5171/gptqmodel_ext/fitq_cpu/fitq_cpu_decode.cpp)

On NVIDIA GB10 (SM 12.1), `fitq_cuda` tunes split-K for small token batches and sizes the 9–64-row FP16/BF16 fused GEMM to the actual row count. With a visible SM 12.1 device and a CUDA 13+ PyTorch build, the JIT build can add a native `sm_121` target alongside Torch's resolved targets. The tuning applies automatically. See the [GB10 layer benchmarks](https://github.com/ModelCloud/GPTQModel/blob/bfebe3aa9f4ca77aea10dc8d73ecec31b07e5171/docs/fitq.md#gb10-sm-121).

For Apple Metal inference, use `GPTQModel.load(checkpoint, backend="mlx")` with a model architecture supported by MLX-LM. A single checkpoint-wide rate can use any FITQ rate, including 2.5 and 3.5 bits. The MLX conversion check rejects fractional rates in nonempty dynamic rules. Use `fitq_torch` for those checkpoints. See [MLX setup and FITQ transfer](MLX-Apple-Silicon#native-fitq-inference).

On M5 Ultra, MLX automatically raises the GEMV split target from 64 to 160 threadgroups. In the [single-layer benchmark](https://github.com/ModelCloud/GPTQModel/blob/bfebe3aa9f4ca77aea10dc8d73ecec31b07e5171/docs/fitq.md#apple-silicon-mlx-metal), a synthetic 4096 × 4096 `t3` layer with BF16 activations went from 0.410 to 0.291 ms at one token and from 0.500 to 0.325 ms at eight tokens.

## Checkpoint layout

`model.save()` writes a GPT-QModel safetensors checkpoint with the `fitq` format. Reload the checkpoint directory with `GPTQModel.load()`. Standalone `.fitq` export is unavailable.

| Buffer | Content |
| --- | --- |
| `fitq_streams` | INT32 trellis words, with one row per 16 × 16 tile in row-major tile order and the word count fixed by the code |
| `fitq_s_row` | One FP16 scale per output row, stored as INT16 bit patterns |
| `fitq_sign_in`, `fitq_sign_out` | One-dimensional INT32 sign masks with one word per 32 entries in the corresponding projection dimension, rounded up |
| `fitq_meta` | A length-four INT32 vector for the code index, input and output rotation widths, and FP32 decode-unit bits |

`FITQLinear.pack()` stores the source layer’s optional bias in FP32. It raises `ValueError` if conversion would change a value, including an FP64 value that falls between two FP32 numbers.

During loading, the `fitq_torch`, `fitq_cpu`, and `fitq_cuda` layers validate the shape and dtype of all five buffers before interpreting their contents. A missing buffer or a shape or dtype mismatch raises `ValueError` identifying the buffer. The code index must be in range and match the configured code, the decode unit must be positive and finite, and each rotation width must be a power of two that divides the corresponding projection dimension. All three backends reject input rotation blocks (`rot_in`) above 4096 and output rotation blocks (`rot_out`) above 128, even when the width divides evenly. Row scales must decode to finite, nonnegative FP16 values. Before the first forward, changing the layer's execution dtype preserves the saved bias values and dtype. [FITQ layer](https://github.com/ModelCloud/GPTQModel/blob/bfebe3aa9f4ca77aea10dc8d73ecec31b07e5171/gptqmodel/nn_modules/qlinear/fitq.py)

For an interrupted FITQ quantization run, use `CheckpointConfig` to resume at a saved layer boundary on an eligible source. Resume can rebuild completed FITQ projections and checks the packed buffers' shapes and dtypes before restoring them. See [quantization checkpoint requirements](Quantization-Lifecycle#9-checkpoints-and-continuationresume).

## Sources

- [FITQ format specification](https://github.com/Morrowmake/fitq/blob/main/FORMAT.md)
- [GPT-QModel FITQ implementation guide and Granite measurements](https://github.com/ModelCloud/GPTQModel/blob/bfebe3aa9f4ca77aea10dc8d73ecec31b07e5171/docs/fitq.md)
- [Encoder](https://github.com/ModelCloud/GPTQModel/blob/bfebe3aa9f4ca77aea10dc8d73ecec31b07e5171/gptqmodel/quantization/fitq.py) · [Codec](https://github.com/ModelCloud/GPTQModel/blob/bfebe3aa9f4ca77aea10dc8d73ecec31b07e5171/gptqmodel/quantization/fitq_codec.py) · [Linear implementations](https://github.com/ModelCloud/GPTQModel/blob/bfebe3aa9f4ca77aea10dc8d73ecec31b07e5171/gptqmodel/nn_modules/qlinear/fitq.py) · [Native device checks](https://github.com/ModelCloud/GPTQModel/blob/bfebe3aa9f4ca77aea10dc8d73ecec31b07e5171/gptqmodel/utils/fitq.py)
- [CPU encoder and decoder extension](https://github.com/ModelCloud/GPTQModel/blob/bfebe3aa9f4ca77aea10dc8d73ecec31b07e5171/gptqmodel/utils/fitq_cpu.py) · [MLX Metal kernels](https://github.com/ModelCloud/GPTQModel/blob/bfebe3aa9f4ca77aea10dc8d73ecec31b07e5171/gptqmodel/nn_modules/qlinear/mlx_fitq.py)
