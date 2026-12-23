# Tetra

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

Tetra uses calibration data to compress each full block of 24 weights into a 48-bit code. It rotates the weights and the calibration Hessian, then uses the Hessian to compensate for each block's quantization error in later columns. The last partial block stays unquantized in the rotated basis. Row scales, shared gain centroids, and the tail add overhead beyond the two bits per weight in the full blocks.

## Quantize, save, and load

```python
import torch
from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
from gptqmodel.quantization import TetraConfig

model = GPTQModel.load(
    "Qwen/Qwen2.5-0.5B-Instruct",
    quantize_config=TetraConfig(search_effort="balanced"),
    device="cuda",
    dtype=torch.bfloat16,
)
model.quantize(CalibrationConfig(dataset=calibration_texts))
model.save("qwen2.5-0.5b-tetra")

quantized = GPTQModel.load(
    "qwen2.5-0.5b-tetra",
    backend=BACKEND.TETRA_TORCH,
    device="cuda",
    dtype=torch.bfloat16,
)
```

Supply representative text in `calibration_texts`. See [calibration data and policy](Quantization-Lifecycle#calibrationconfig-data-and-policy).

Gain-centroid fitting is deterministic for the same weights and configuration. Above 262,144 eligible block gains, the encoder samples evenly across the sorted gains independently of the global random-number generator.

During fitting, Tetra computes block norms in tiles of whole blocks, which limits temporary FP64 weight storage to 16 MiB even for very wide rows. The fit still holds one gain per block for filtering and sorting. [Gain-centroid fit](https://github.com/ModelCloud/GPTQModel/blob/6068c14fa5ac82fbbc03abd86d3ba21546f03b84/gptqmodel/quantization/tetra.py)

Tetra keeps each row's RMS scale down to the smallest positive FP32 value and fits gains against that stored scale. An exactly zero row uses a positive placeholder scale and encodes zero. [Tetra scale fitting](https://github.com/ModelCloud/GPTQModel/blob/6068c14fa5ac82fbbc03abd86d3ba21546f03b84/gptqmodel/quantization/tetra.py)

For projections with at least one full block, the reported reconstruction loss divides the squared error by the original weight energy. It compares against the source weights before zeroing columns with no calibration signal. Both reductions run in FP64, widening up to 256 output rows at a time to bound temporary memory during quantization. [Tetra quantizer](https://github.com/ModelCloud/GPTQModel/blob/6068c14fa5ac82fbbc03abd86d3ba21546f03b84/gptqmodel/quantization/tetra.py)

## Configuration

Use `TetraConfig(...)` or `QuantizeConfig(method="tetra", ...)`. Tetra fixes `bits=2`, `group_size=-1`, `desc_act=False`, and `sym=True`. Each code covers 24 weights regardless of the `group_size` sentinel. Leave `static_groups=False` (default). Tetra rejects `static_groups=True`.

Each selected projection must have a positive input width whose odd factor is at most 255. Compute the odd factor by dividing the width by the largest power of two that divides it. For example, width 4,096 has odd factor 1 and width 4,080 has odd factor 255, while width 4,095 exceeds the limit. Tetra checks this before constructing the rotation, and both Torch and Triton backends enforce it during kernel validation. The bound limits the dense `k × k` rotation matrix stored per projection and its QR construction cost. Use `dynamic` exclusions to keep incompatible projections dense. [Rotation width validation](https://github.com/ModelCloud/GPTQModel/blob/6068c14fa5ac82fbbc03abd86d3ba21546f03b84/gptqmodel/quantization/tetra_codec.py)

Set Tetra options on the run-level config. To keep a projection dense, use a `dynamic` exclusion such as `dynamic={"-:proj": {}}`. New configs reject per-module override values. Loading an older config discards those values and preserves the matching rules.

| Field | Default | Behavior |
| --- | --- | --- |
| `search_effort` | `"balanced"` | `"fast"` searches one trial scale. `"balanced"` uses two. `"paper"` uses two scales and a wider shrink grid. |
| `rotation_seed` | `1234` | Integer seed for the deterministic rotation. Booleans and floating-point values raise `TypeError`. The checkpoint stores the rotation tensors used at reload. |
| `percdamp` | `0.01` | Hessian damping fraction in `[0, 1)`. |
| `damp_auto_increment` | `0.0` | Nonnegative damping increment used by the Hessian solver when retrying. |

### Low-coverage fallback

Set the run-level `fallback` to control how Tetra handles projections that see few calibration tokens. The default `Fallback(threshold="0.5%")` applies when a projection sees fewer than 0.5% of the run's calibration tokens. The fallback rotates the weights and uses the Tetra encoder for every `Fallback.strategy` value. It encodes each 24-column block independently, skipping Hessian rotation, factorization, and error feedback across blocks. Outside the low-coverage path, an unusable Hessian is replaced with an identity Hessian for the calibrated solve. See [Fallback settings](QuantizeConfig-Reference#fallback-and-smoothing).

For calibrated projections, a zero Hessian diagonal marks an input channel with no observed activation energy. Tetra zeros its weight column and uses the mean live diagonal as its factorization placeholder. This preserves the live-channel mean used for damping. [Tetra solver](https://github.com/ModelCloud/GPTQModel/blob/6068c14fa5ac82fbbc03abd86d3ba21546f03b84/gptqmodel/quantization/tetra.py)

For FP32 quantization rows whose unnormalized Hadamard butterfly can overflow, Tetra recomputes the affected rows in FP64 and applies normalization before casting back to FP32. This preserves coefficients whose normalized values fit in FP32. [Tetra rotation](https://github.com/ModelCloud/GPTQModel/blob/6068c14fa5ac82fbbc03abd86d3ba21546f03b84/gptqmodel/quantization/tetra.py)

## Checkpoint and inference

Use `TetraLinear.effective_weight()` to recover the dense `[out_features, in_features]` matrix. The decoder combines lattice blocks with any tail columns and reverses the rotation in FP64 tiles. It returns FP32 by default or the requested `dtype`. [Weight decoder](https://github.com/ModelCloud/GPTQModel/blob/6068c14fa5ac82fbbc03abd86d3ba21546f03b84/gptqmodel/nn_modules/qlinear/tetra_torch.py#L456)

Tetra reports reconstruction error against the original source weights, including the weights in channels that calibration did not exercise. [Tetra reconstruction metric](https://github.com/ModelCloud/GPTQModel/blob/6068c14fa5ac82fbbc03abd86d3ba21546f03b84/gptqmodel/quantization/tetra.py)

CUDA prefill shares packed weight decoding across four-row tiles when the call has at least 16 rows and the padded rotation width is at most 4096. Decode and ROCm use single-row tiles. [Packed Tetra inference](https://github.com/ModelCloud/GPTQModel/blob/6068c14fa5ac82fbbc03abd86d3ba21546f03b84/docs/tetra.md)

The safetensors checkpoint uses method and format `tetra`. Each packed linear requires `codes` (six bytes per full block per output row), `row_scales`, `gain_centroids`, `rotation_signs`, and `rotation_small`. The loader also requires `tail` for projections whose input width is not a multiple of 24 and `bias` for biased projections. The save-time compatibility warning directs you to `GPTQModel.load`. File-based dense checkpoint dequantization does not support Tetra.

Packing and loading validate the packed buffer shapes and check that the row scales and gain centroids are finite and positive, the rotation signs are +1 or −1, the small rotation matrix entries are within ±1 up to a numerical tolerance, and the optional tail is finite. Invalid buffers raise `ValueError` and identify the offending buffer.

For an interrupted quantization run, Tetra supports layer-boundary continuation with `CheckpointConfig` on eligible sources. See [checkpoint requirements and usage](Quantization-Lifecycle#9-checkpoints-and-continuationresume).

Select `BACKEND.TETRA_TORCH` explicitly to load a Tetra checkpoint on Apple Silicon. This source revision can select the new Tetra Metal holder automatically on compatible MPS targets, but the public MLX checkpoint converter rejects format `tetra`. [Apple Silicon lattice kernels](MLX-Apple-Silicon#llvq-and-tetra-metal-kernels)

The portable Torch kernel declares CPU, NVIDIA CUDA, AMD ROCm, XPU, NPU, and MPS support with FP16, BF16, or FP32 activations. Even under autocast, it rotates the input, decodes weights, and computes the linear reduction and bias addition in FP32 before casting the output to the input dtype. Set the activation dtype before the first forward. Generation stays eager by default. The kernel declares opt-in Inductor support on CPU.

Tetra also disables ambient autocast during lattice quantization, preserving FP32 weight-fitting and code selection regardless of the caller's autocast policy. [Tetra weight quantization](https://github.com/ModelCloud/GPTQModel/blob/6068c14fa5ac82fbbc03abd86d3ba21546f03b84/gptqmodel/quantization/tetra.py)

Casting the model to FP16 or BF16 before its first forward preserves FP32 storage for the Tetra row scales, gain centroids, rotation tensors, and optional tail and bias.

On accelerators, `BACKEND.TETRA_TORCH` uses a vectorized gather to decode tiles of output rows. Each tile targets 16 MiB of temporary FP32 weights, with a minimum of one row. If the packed portion fits in one tile, the kernel decodes it in one pass. For larger projections, it multiplies each tile by the rotated activations and releases the decoded weights before decoding the next tile. [Portable decoder](https://github.com/ModelCloud/GPTQModel/blob/6068c14fa5ac82fbbc03abd86d3ba21546f03b84/docs/tetra.md#portable-decoder)

On CPU, the Torch kernel targets 4 MiB of decoded weights per tile (at least one row) with up to eight PyTorch intra-op threads. Larger thread pools decode the full packed portion in one pass. For multi-tile CPU calls, the decoder looks up canonical points in blocks of up to 1,024 packed words to bound the gather-index scratch. It builds the FP32 point matrix once and scales it in place using the gain centroid and row scale. [Runtime codec](https://github.com/ModelCloud/GPTQModel/blob/6068c14fa5ac82fbbc03abd86d3ba21546f03b84/gptqmodel/quantization/tetra_codec.py)

On NVIDIA CUDA or AMD ROCm with the `triton` package installed, set `backend=BACKEND.TETRA_TRITON` (or `backend="tetra_triton"`) in the reload example to opt into the fused kernel. It reads the same checkpoint and combines activation rotation, 48-bit code decoding, and matrix multiplication in one launch. It accepts FP16, BF16, and FP32 activations, accumulates in FP32, and returns the input dtype. This backend runs eagerly. A layer falls back to the portable Torch kernel if its padded input width exceeds 8,192 columns or its rotation requires more than 128 padded chunks.

The Triton projection reads strided bias views using their actual stride and adds the bias to the FP32 accumulator. [Tetra Triton kernel](https://github.com/ModelCloud/GPTQModel/blob/6068c14fa5ac82fbbc03abd86d3ba21546f03b84/gptqmodel/quantization/tetra_triton_kernel.py)

Pass the same `backend` argument to `model.quantize(...)` to select the Triton runtime for the newly packed layers in the live model.

The encoder uses lexicographic rank order to break ties at the code table cutoff. It keeps the zero code whenever its reconstruction error is smallest.

## Source and further reading

- [Tetra implementation guide and benchmark results](https://github.com/ModelCloud/GPTQModel/blob/6068c14fa5ac82fbbc03abd86d3ba21546f03b84/docs/tetra.md)
- [Tetra quantizer](https://github.com/ModelCloud/GPTQModel/blob/6068c14fa5ac82fbbc03abd86d3ba21546f03b84/gptqmodel/quantization/tetra.py), [Torch kernel](https://github.com/ModelCloud/GPTQModel/blob/6068c14fa5ac82fbbc03abd86d3ba21546f03b84/gptqmodel/nn_modules/qlinear/tetra_torch.py), and [Triton kernel](https://github.com/ModelCloud/GPTQModel/blob/6068c14fa5ac82fbbc03abd86d3ba21546f03b84/gptqmodel/nn_modules/qlinear/tetra_triton.py)
