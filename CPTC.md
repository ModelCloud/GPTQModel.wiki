# Computed Permutation Trellis Coding (CPTC)

<!-- navigation:start -->
[🏠 Home](Home) · [🧭 Choose a method](Choosing-a-Method-and-Dtype) · [🚀 Quickstart](Installation-and-Quickstart) · [🧰 Help](Troubleshooting-and-FAQ)

<details>
<summary>On this page</summary>

- [Quantize, save, and reload](#quantize-save-and-reload)
- [Optional YAQA calibration](#optional-yaqa-calibration)
- [Backend selection](#backend-selection)
- [Encoding and checkpoint layout](#encoding-and-checkpoint-layout)

</details>
<!-- navigation:end -->

CPTC is a lossy weight quantization method. It encodes blocks of weights with a shared codebook at integer rates from 1 to 6 bits per weight. Direct packing needs no calibration data. You can opt into two-sided YAQA calibration when you have representative samples and room for a dense teacher pass. Inference uses native kernels on NVIDIA SM80+ or AMD RDNA4 when available, with a PyTorch fallback.

CPTC was introduced by Muhammed Fatih Balın. Its encoder uses the tail-biting bitshift trellis construction from QTIP by Albert Tseng, Qingyao Sun, David Hou, and Christopher De Sa. [CPTC paper](https://arxiv.org/abs/2611.22019) · [QTIP paper](https://arxiv.org/abs/2406.11235)

This page follows [source revision `c89e0a071`](https://github.com/ModelCloud/GPTQModel/tree/c89e0a071a95822302276786d47c42bda23bd946). See the [implementation notes](https://github.com/ModelCloud/GPTQModel/blob/c89e0a071a95822302276786d47c42bda23bd946/docs/cptc.md) for algorithm details and research measurements.

## Quantize, save, and reload

```python
from gptqmodel import BACKEND, CPTCConfig, GPTQModel

cfg = CPTCConfig(bits=4, device="cuda:0")
model = GPTQModel.load("path/to/dense-model", quantize_config=cfg)
model.quantize()
model.save("path/to/cptc-checkpoint")

reloaded = GPTQModel.load(
    "path/to/cptc-checkpoint",
    device="cuda:0",
    backend=BACKEND.CPTC,
)
```

PyTorch uses the `cuda:0` device spelling for both NVIDIA CUDA and ROCm. Set `device="cpu"` in the config to encode on CPU, or in the reload call to run inference on CPU. A smaller `trellis_depth` reduces the number of states the encoder searches. For the complete field constraints and per-layer bit overrides, see [CPTCConfig](QuantizeConfig-Reference#cptcconfig).

Load existing CPTC safetensors checkpoints with `GPTQModel.load()` and set `device="cpu"` for CPU inference. `cptc` is a GPT-QModel-only `quant_method`. Transformers' `AutoModelForCausalLM.from_pretrained()` can warn about an unknown quantization type and leave the packed layers unloaded. GPT-QModel warns about this when saving the checkpoint. See [Transformers checkpoint compatibility](HuggingFace-Integration#-loader-contract-and-model-ports).

On CPU, direct packing, codebook fitting, and the optional YAQA path use the JIT-built `cptc_cpu` encoder when `trellis_depth > bits`. The package includes the C++ sources. The encoder runs the two-pass Viterbi search across independent blocks in parallel and selects AVX-512 or AVX2 on supported x86 CPUs, NEON on ARM64 (including Apple Silicon), or the scalar path. If the extension cannot build, GPT-QModel logs a warning and uses the FP32 Torch encoder. Call `gptqmodel.extension.load("cptc_cpu")` to build or load it explicitly and surface build errors. When `trellis_depth == bits`, CPU quantization skips the JIT load and Torch selects the nearest codebook entry for each independent symbol. CPU inference uses the Torch tiled decoder. [Encoder dispatch](https://github.com/ModelCloud/GPTQModel/blob/c89e0a071a95822302276786d47c42bda23bd946/docs/cptc.md#encoder-dispatch) · [Package manifest](https://github.com/ModelCloud/GPTQModel/blob/c89e0a071a95822302276786d47c42bda23bd946/MANIFEST.in) · [Extension API](https://github.com/ModelCloud/GPTQModel/blob/c89e0a071a95822302276786d47c42bda23bd946/gptqmodel/extension.py)

The CPU encoder JIT build works without OpenMP or a separate `libomp` installation, including with Apple Clang. It uses PyTorch's `at::parallel_for` to distribute the Viterbi search across CPU threads. [CPU extension build](https://github.com/ModelCloud/GPTQModel/blob/c89e0a071a95822302276786d47c42bda23bd946/gptqmodel/utils/cptc_cpu.py) · [CPU encoder](https://github.com/ModelCloud/GPTQModel/blob/c89e0a071a95822302276786d47c42bda23bd946/gptqmodel_ext/cptc_cpu/cptc_cpu_encode.cpp)

CPU packing uses faster Torch reductions when the Viterbi fallback runs, and the exact parity search for `instream_log8` reuses its index table across search steps. These paths produce the same packed bitstream for fixed inputs. [Torch encoder and packing](https://github.com/ModelCloud/GPTQModel/blob/c89e0a071a95822302276786d47c42bda23bd946/gptqmodel/quantization/cptc.py) · [Parity search](https://github.com/ModelCloud/GPTQModel/blob/c89e0a071a95822302276786d47c42bda23bd946/gptqmodel/quantization/cptc_parity.py)

During `model.quantize()`, CPTC groups eligible CPU projections across a layer's subsets and encodes them in worker processes before the first subset finalizes. This applies to direct packing and YAQA. A batch needs at least two projections, so a one-projection subset can still use the pool as part of a larger layer batch. The quantizing process installs the packed tensors in module order and copies shared worker buffers into storage owned by the CPU module. [CPTC packing pipeline](https://github.com/ModelCloud/GPTQModel/blob/c89e0a071a95822302276786d47c42bda23bd946/docs/cptc.md#finalize-packing-pipeline)

If layer-wide packing is unavailable, finalization tries eligible subsets individually and packs the remaining projections in the quantizing process. Accelerator encoding runs in the quantizing process. Selecting an accelerator as the quantization device skips CPU pool startup. The prewarmed pool shuts down when quantization ends, including on a calibration error before packing. An exception during worker setup or encoding logs a warning and leaves the fallback available. Set `cpu_pack_workers` to `0` or `1` in `KernelConfig` to force in-process packing. [CPU packing worker defaults](Memory-Offload-and-Multi-GPU#devicethreadpool-and-auxiliary-workers) · [CPTC packing implementation](https://github.com/ModelCloud/GPTQModel/blob/c89e0a071a95822302276786d47c42bda23bd946/gptqmodel/looper/weight_only_processor.py)

## Optional YAQA calibration

The calibrated path uses Sketch B and two-sided adaptive rounding from Yet Another Quantization Algorithm (YAQA), introduced by Albert Tseng, Zhaofeng Sun, and Christopher De Sa. [YAQA paper](https://arxiv.org/abs/2505.22988) · [YAQA reference implementation](https://github.com/Cornell-RelaxML/yaqa-quantization)

```python
from gptqmodel import CPTCConfig, CalibrationConfig, GPTQModel

cfg = CPTCConfig(bits=3, block_size=256, yaqa=True, yaqa_seed=2718, device="cuda:0")
model = GPTQModel.load("path/to/dense-model", quantize_config=cfg)
model.quantize(CalibrationConfig(dataset=calibration_samples))
model.save("path/to/calibrated-cptc")
```

With `yaqa=True`, supply a nonempty `CalibrationConfig.dataset`. GPT-QModel runs the dense model on the quantization device and samples target tokens from its own predictions. Backpropagation accumulates two FP32 curvature sketches per selected linear projection, one for the input and one for the output. YAQA disables autocast for the sketch computation. For both short and long sequences, YAQA checks whether the FP32 contraction risks losing gradient energy in an input or output feature. When it does, YAQA recomputes the contraction in bounded FP64 panels before updating the sketches. Budget for the complete dense model and these square sketch matrices on the same device. `yaqa_seed` defaults to zero and controls both teacher sampling and the per-projection Hadamard signs. [YAQA gradient precision](https://github.com/ModelCloud/GPTQModel/blob/c89e0a071a95822302276786d47c42bda23bd946/docs/cptc.md#preserving-small-yaqa-weight-gradient-directions)

YAQA rotates the weights and sketches with signed Hadamard transforms, then uses two-sided block LDL error feedback to choose targets for the same Viterbi encoder. Tiles are 8 output rows × 16 input columns at `block_size=128`, or 16 × 16 at `block_size=256`. Both projection widths must support a Hadamard transform and be divisible by their respective tile dimensions. Dynamic rules can exclude incompatible projections. Reload the checkpoint as above; inference needs no calibration dataset.

For conditional MLPs such as Qwen3-MoE, the module tree lists both the dense and routed-expert layouts. YAQA collects sketches for the eligible projections present in each layer, including the routed experts in MoE layers. [YAQA sketch collector](https://github.com/ModelCloud/GPTQModel/blob/c89e0a071a95822302276786d47c42bda23bd946/gptqmodel/quantization/cptc_hessian.py)

For contiguous CPU matrices whose two dimensions are powers of two, YAQA uses a Hadamard rotation that reuses buffers across butterfly stages. [YAQA rotation](https://github.com/ModelCloud/GPTQModel/blob/c89e0a071a95822302276786d47c42bda23bd946/gptqmodel/quantization/cptc_yaqa.py)

On RTX 4090, RTX 5090, and Radeon AI PRO R9700, eligible YAQA calibration can use a fused feedback kernel that writes FP32 feedback directly from the FP64 Cholesky factor. See [GPU feedback eligibility](Kernel-Backends-Reference#cuda-and-hip-linear-algebra).

On Apple Silicon with `device="cpu"`, YAQA can factor its damped FP64 Hessian sketches and run eligible batched triangular solves for block feedback on MLX's CPU stream. The Cholesky path requires at least 2048 rows. Both paths require MLX, Torch MPS, and enabled MLX linear algebra. [Apple Silicon dispatch and fallback](MLX-Apple-Silicon#cptc-yaqa-fp64-cholesky)

## Backend selection

`BACKEND.CPTC` is the Torch checkpoint backend and chooses its execution path on the actual device ordinal. Activations and outputs use FP16, BF16, or FP32. Choose the dtype before the first forward and keep it fixed for that module.

| Path | When it runs |
| --- | --- |
| Fused CUDA MMA or ROCm WMMA | Resident packed weights in `fitted_bf16` or `e2m5` and 1–16 flattened BF16 or FP16 activation rows without input-gradient tracking. FP16 requires exactly representable codebook entries. Requires the native extension on NVIDIA SM80+ or ROCm `gfx1200`/`gfx1201`. |
| Fused CUDA MMA on NVIDIA Ada (SM89) | Exactly 17 flattened BF16 activation rows, 4096 input features, and either 4096 or 11008 output features. Requires resident packed weights with `fitted_bf16`, `bits=4`, `trellis_depth=16`, `block_size=128`, `table_q=6`, and `yaqa=False`. The native extension must be available and the input must meet the same gradient condition. [PR #8215](https://github.com/ModelCloud/GPTQModel/pull/8215) |
| Native tiled decode and FP32 matmul | In-stream scales, larger prefills, FP32 inputs, or other inputs ineligible for fusion on the same GPUs when the extension is available. |
| Torch tiled decode and FP32 matmul | CPU, other CUDA or ROCm architectures, or a native extension build failure. |

Both tiled routes decode temporary FP32 weight tiles. The fused route applies block scales in FP32. YAQA rotates inputs in FP32. Before fused execution, YAQA checks the cast to FP16 or BF16. If any result is nonfinite or the cast changes a component whose magnitude is below the smallest normal value of the target dtype, tiled decoding keeps the FP32 rotation. This preserves tiny components that would round to zero. Exactly representable subnormals remain eligible for fusion. Compiled and graph-captured YAQA calls skip this check and use tiled decoding.

The normal path adds bias in FP32 before the final cast. If a fused or tiled projection produces nonfinite entries, CPTC recomputes the affected values in FP64 and keeps finite entries intact. This recovers representable BF16 results when the dot product overflows FP32 before a cancelling bias is added. On ROCm, the native repair kernel converts FP64 results directly to FP16 with one rounding step. This fixes a HIP build failure on the missing CUDA `__double2half` intrinsic. With YAQA, repair precedes the inverse rotation and bias addition. The native encoder and inference operators build on first use, and a build failure logs a warning before falling back to Torch. The declared execution level is eager, with no graph capture support. [Backend implementation](https://github.com/ModelCloud/GPTQModel/blob/c89e0a071a95822302276786d47c42bda23bd946/gptqmodel/nn_modules/qlinear/cptc.py) · [Native extension dispatch](https://github.com/ModelCloud/GPTQModel/blob/c89e0a071a95822302276786d47c42bda23bd946/gptqmodel/utils/cptc.py)

On a host with a supported GPU, call `gptqmodel.extension.load("cptc")` to build or load the native operators explicitly and surface build errors. [Extension API](https://github.com/ModelCloud/GPTQModel/blob/c89e0a071a95822302276786d47c42bda23bd946/gptqmodel/extension.py)

The internal Apple Silicon MLX runtime can execute both direct-packed CPTC and YAQA. For YAQA it uses the saved sign vectors and Hadamard transforms around an MLX matmul. The public `GPTQModel.load(..., backend="mlx")` converter still rejects both CPTC layouts. Load either layout with `BACKEND.CPTC` on CPU, NVIDIA CUDA, or AMD ROCm. [Metal dispatch](MLX-Apple-Silicon#cptc-metal-kernels)

The internal Metal path supports the scalar anchor for `instream_log8`. Compact CPTC prefill uses an FP32-accurate matmul and decodes weights in row tiles for large projections. [Metal scale handling](https://github.com/ModelCloud/GPTQModel/blob/c89e0a071a95822302276786d47c42bda23bd946/gptqmodel/quantization/mlx_cptc.py) · [Compact prefill](https://github.com/ModelCloud/GPTQModel/blob/c89e0a071a95822302276786d47c42bda23bd946/gptqmodel/nn_modules/qlinear/mlx_cptc.py)

## Encoding and checkpoint layout

Offline Gaussian codebook fitting supports `torch.use_deterministic_algorithms(True)` on CUDA and ROCm through a deterministic cell-sum reduction. Fitted Lloyd updates can use bounded cell accumulators, and the cached L16 FP16 native encoder reuses a prepared table across encode waves. [CPTC codebook and encoder](https://github.com/ModelCloud/GPTQModel/blob/c89e0a071a95822302276786d47c42bda23bd946/docs/cptc.md)

Direct packing splits each output row into contiguous input blocks and pads the final block with zeros. Direct packing and YAQA use a two-pass Viterbi search to choose a bitstream with overlapping states. The last states wrap around to the start of the same block. During decode, two multiplication constants map states into codebook entries.

YAQA disables ambient autocast for the weight rotation and calibrated pack step, so the search uses FP32 weights even if the outer quantization call runs under autocast. [YAQA weight packing](https://github.com/ModelCloud/GPTQModel/blob/c89e0a071a95822302276786d47c42bda23bd946/gptqmodel/quantization/cptc_yaqa.py)

Select the storage layout through `CPTCConfig(codebook=CPTCodebookConfig(format=...))`. Both classes are exported by `gptqmodel`. The option applies to direct packing and YAQA.

| `codebook.format` | Codebook and scales |
| --- | --- |
| `"fitted_bf16"` (default) | Fits one table of absolute BF16 weight levels per projection. It starts from a Gaussian table scaled to the projection RMS, updates the levels using sampled weight blocks, and selects the final table using held-out weight blocks. The checkpoint stores no separate scales. |
| `"e2m5"` | Uses a Gaussian E2M5 lookup table and an FP32 scale per block or YAQA tile. Existing checkpoints without a codebook marker load with this layout. |
| `"instream_log8"` | Uses the E2M5 table and encodes one 8-bit logarithmic scale per 64 weights through trellis parity. It keeps the configured bitstream size and stores one FP32 scale anchor per projection. |

When fitting a custom E2M5 codebook with `fit_gaussian_table()`, each fit builds one FP32 rounding grid on the selected device and reuses it across candidate tables. CPU fits materialize the grid from a fixed table of scalar levels. Accelerator fits build it on the calling stream. [E2M5 rounding grid](https://github.com/ModelCloud/GPTQModel/blob/c89e0a071a95822302276786d47c42bda23bd946/docs/cptc.md#e2m5-rounding-grid)

Both direct packing and YAQA raise `ValueError` during quantization if a selected code would reconstruct a non-finite FP32 weight. Use a different quantization method or exclude the affected projection to keep it dense. [Block encoder](https://github.com/ModelCloud/GPTQModel/blob/c89e0a071a95822302276786d47c42bda23bd946/gptqmodel/quantization/cptc.py)

The checkpoint uses `METHOD.CPTC` and `FORMAT.CPTC`, both serialized as `"cptc"`. Each packed projection preserves the following tensors.

| Tensor | Dtype and shape |
| --- | --- |
| `cptc_packed` | `uint8`, `[out_features, blocks, block_bytes]` for direct packing or `[row_tiles, column_tiles, block_bytes]` for YAQA, with `block_bytes = block_size * bits / 8` |
| `cptc_table` | `2**table_q` entries. `int16` carrying BF16 bits for `fitted_bf16`, or `uint8` E2M5 codes for the other layouts. |
| `cptc_coeffs` | `int32`, two 16-bit multiplication constants |
| `cptc_scale_bits` | `e2m5` only. `int32` carrying FP32 scale bits, with the same first two dimensions as `cptc_packed`. |
| `cptc_scale_anchor_bits` | `instream_log8` only. Scalar `int32` carrying the FP32 anchor bits. |
| `cptc_input_signs` / `cptc_output_signs` | YAQA only: `int8` vectors of lengths `in_features` and `out_features` |
| `bias` | Optional, in the original bias dtype (FP16, BF16 or FP32) |

`CPTCLinear` raises `ValueError` for unsupported bias dtypes at construction, packing, state-dict loading and forward execution. An FP64 bias fails even when its values fit in FP32.

Loading checks that the table contains finite values and the coefficients match the configured trellis. E2M5 block scales must be finite and nonnegative. The in-stream anchor must be positive, finite, and within FP32 range after scaling. For YAQA, both sign buffers contain only +1 and −1. [Load validation](https://github.com/ModelCloud/GPTQModel/blob/c89e0a071a95822302276786d47c42bda23bd946/gptqmodel/nn_modules/qlinear/cptc.py)

The quantization config records the layout under `codebook.format`. For YAQA it also records `yaqa` and `yaqa_seed`. Inference transforms the input before multiplying by the rotated weights and inverts the output transform before adding bias and casting to the activation dtype.

When an older checkpoint's tensor names map to renamed runtime modules, loading carries over the effective `dynamic` rule for each affected CPTC projection. This preserves per-module bit widths, codebooks, and exclusions. If rules need translating, re-saving writes exact rules for the canonical module names. [CPTC checkpoint loader](https://github.com/ModelCloud/GPTQModel/blob/c89e0a071a95822302276786d47c42bda23bd946/gptqmodel/models/loader.py)

When resuming an eligible quantization run, each completed CPTC projection is rebuilt with its saved codebook, trellis, block, and YAQA settings. GPT-QModel checks the stored tensor shapes and dtypes against the resulting layout. See [quantization checkpoint requirements](Quantization-Lifecycle#9-checkpoints-and-continuationresume).

With `e2m5`, the scale adds 0.25 bits per weight for a full 128-value block or 0.125 for a full 256-value block. End padding for direct packing, sign vectors for YAQA, per-projection tables, coefficients, bias, and unquantized tensors contribute to total checkpoint size. [Codec implementation](https://github.com/ModelCloud/GPTQModel/blob/c89e0a071a95822302276786d47c42bda23bd946/gptqmodel/quantization/cptc.py)

### Direct encoder storage device

In `gptqmodel.quantization.cptc.quantize_weight()`, `device` selects where the trellis search runs. The optional `storage_device` (`torch.device` or string) selects where the returned packed blocks, codebook, coefficients, and any scales live. It defaults to `weight.device`, so a CPU weight can be encoded on a GPU while the payload stays on CPU. This low-level function defaults to `codebook_format="e2m5"`. Its fourth return value is the block scales for `e2m5`, a scalar anchor for `instream_log8`, or `None` for `fitted_bf16`.

If the weight and encoder are on different CUDA or ROCm device ordinals, pass `storage_device` explicitly. Use `storage_device=device` to keep the payload on the encoder or `storage_device=weight.device` to store it with the input weight. Omitting it in this case or passing a `meta` storage device raises `ValueError`. The returned payload owns a copy of any supplied codebook, so refitting that codebook leaves previously encoded weights intact. The model's direct packing path uses the layer's resolved storage device automatically. [Storage device contract](https://github.com/ModelCloud/GPTQModel/blob/c89e0a071a95822302276786d47c42bda23bd946/docs/cptc.md#storage-device-contract).
