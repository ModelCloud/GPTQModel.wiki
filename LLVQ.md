# LLVQ

<!-- navigation:start -->
[🏠 Home](Home) · [🧭 Choose a method](Choosing-a-Method-and-Dtype) · [🚀 Quickstart](Installation-and-Quickstart) · [🧰 Help](Troubleshooting-and-FAQ)

<details>
<summary>On this page</summary>

- [Quantize, save, and load](#quantize-save-and-load)
- [Configuration](#configuration)
- [Checkpoint and inference](#checkpoint-and-inference)

</details>
<!-- navigation:end -->

LLVQ uses the Leech lattice for calibrated 2-bit weight quantization. It rotates each projection into a basis where it can encode full blocks of 24 weights as one 48-bit shape–gain word. The quantizer uses the calibration Hessian to compensate for each block's error in later columns. Rotation data, row scales, gain centroids, and a final partial block add storage beyond the nominal two bits per weight. [Original paper](https://arxiv.org/abs/2603.11021) · [BibTeX citation](https://github.com/ModelCloud/GPTQModel/blob/6068c14fa5ac82fbbc03abd86d3ba21546f03b84/docs/citations.md#citations)

## Quantize, save, and load

```python
from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, LLVQConfig

config = LLVQConfig(device="cpu")
model = GPTQModel.load("./dense-model", quantize_config=config)
model.quantize(CalibrationConfig(dataset=calibration_texts))
model.save("./model-llvq")

quantized = GPTQModel.load("./model-llvq", backend=BACKEND.LLVQ_TORCH, device="cpu")
```

Use a supported dense checkpoint and representative text in `calibration_texts`. Install from the documented source revision to use LLVQ. [Calibration data and policy](Quantization-Lifecycle#calibrationconfig-data-and-policy)

## Configuration

Quiet-column equalization computes medians over output rows with nonzero weights. The fit still counts a zero entry within a live row. The reference is the median of positive column magnitudes. When no column has a positive median, the fit uses unit multipliers. [LLVQ equalization](https://github.com/ModelCloud/GPTQModel/blob/6068c14fa5ac82fbbc03abd86d3ba21546f03b84/gptqmodel/quantization/llvq_codec.py)

Import `LLVQConfig` and `CodeBookSearchConfig` from `gptqmodel` or `gptqmodel.quantization`. Both method and serialized format are `llvq`. The format fixes `bits=2`, `group_size=-1`, `desc_act=False`, and `sym=True`. LLVQ uses fixed blocks of 24 weights and rejects `static_groups=True`. Leave `static_groups=False` (default). The defaults are `rotation_seed=1234`, `percdamp=0.01`, and `damp_auto_increment=0.0`. Configure these options globally. Use `dynamic` rules to exclude entire projections.

| `codebook_search.preset` | Trial shells | Golay candidates per parity and shell |
| --- | --- | --- |
| `"fast"` | 12, 6 | 1 |
| `"balanced"` (default) | 12, 11, 9, 6 | 4 |
| `"all_shells"` | 12 down to 2 | 8 |

To search all eleven shell radii, construct `LLVQConfig(codebook_search=CodeBookSearchConfig(preset="all_shells"))`. The checkpoint config records this as `"codebook_search": {"preset": "all_shells"}`. Replace the earlier `search_effort="paper"` quantization setting with this preset.

For each selected input width, divide out its largest power-of-two factor. The remaining odd factor must be at most 255. Exclude projections that exceed the limit. [Configuration source](https://github.com/ModelCloud/GPTQModel/blob/6068c14fa5ac82fbbc03abd86d3ba21546f03b84/gptqmodel/quantization/config.py) · [Quantizer](https://github.com/ModelCloud/GPTQModel/blob/6068c14fa5ac82fbbc03abd86d3ba21546f03b84/gptqmodel/looper/llvq_processor.py)

## Checkpoint and inference

Use `LLVQLinear.effective_weight()` to inspect a dense projection in the original input basis. The result includes the column scaling folded into the rotation. Decoding uses FP64 tiles and returns FP32 by default. Pass `dtype=torch.float64` to retain FP64. [Weight decoder](https://github.com/ModelCloud/GPTQModel/blob/6068c14fa5ac82fbbc03abd86d3ba21546f03b84/gptqmodel/nn_modules/qlinear/tetra_torch.py#L456)

Each `shell_codes` word occupies six little-endian bytes. Its high bit selects one of two gain centroids and the lower 47 bits select a lattice point in GPT-QModel's index order. The decoder normalizes the point and applies the gain centroid and row scale. The `tail` stores columns that do not fill a complete block, in the rotated basis. The `rotation_signs` tensor also carries the inverse scales used to compensate for unusually small input columns. Checkpoints with unit rotation magnitudes remain readable. [Index ordering and numerical results](https://github.com/ModelCloud/GPTQModel/blob/6068c14fa5ac82fbbc03abd86d3ba21546f03b84/docs/llvq.md)

The `llvq_torch` backend checks packed words during checkpoint loading and before decoding. An `invalid shell index` error means the lower 47 bits encode a reserved index (111,043,117,458,001 or higher). An `invalid gain index` error means the gain falls outside the centroid table. Eager decoding raises `ValueError` and identifies the offending field.

With `torch.compile`, validation stays in the graph and checks each batch before decoding. Either failure produces the combined message `LLVQ decode received an invalid shell or gain index.` [Full-graph validation tests](https://github.com/ModelCloud/GPTQModel/blob/6068c14fa5ac82fbbc03abd86d3ba21546f03b84/tests/test_llvq_codec.py)

`GPTQModel.load()` supports `backend="llvq_torch"` on CPU, NVIDIA CUDA, and AMD ROCm with FP16, BF16, or FP32 inputs. With Triton installed, both NVIDIA CUDA and AMD ROCm use Triton to reconstruct packed lattice coordinates during inference. Quantization can also use Triton for candidate shortlisting, integer ranking, and reconstruction during Hessian feedback. CPU and GPU installations without Triton use the portable Torch codec. All paths read the same LLVQ layout. [Runtime backend](https://github.com/ModelCloud/GPTQModel/blob/6068c14fa5ac82fbbc03abd86d3ba21546f03b84/gptqmodel/nn_modules/qlinear/llvq_torch.py) · [Codec dispatch](https://github.com/ModelCloud/GPTQModel/blob/6068c14fa5ac82fbbc03abd86d3ba21546f03b84/gptqmodel/quantization/llvq_codec.py)

The Triton decoder uses the high 12 bits of the 47-bit shape index to look up the first candidate coset in a 16 KiB directory, then checks nearby offsets before reconstructing the coordinates. It builds the directory from existing offsets and reads the same checkpoints. [CUDA and ROCm coset lookup](https://github.com/ModelCloud/GPTQModel/blob/6068c14fa5ac82fbbc03abd86d3ba21546f03b84/docs/llvq.md#cuda-and-rocm-coset-lookup)

The Apple Silicon Metal kernel reads the same packed shell words. This source revision registers an LLVQ holder for MLX, but the public MLX checkpoint converter rejects format `llvq`. Use `BACKEND.LLVQ_TORCH` to load the checkpoint. [Apple Silicon lattice kernels](MLX-Apple-Silicon#llvq-and-tetra-metal-kernels)

On NVIDIA CUDA, `llvq_torch` declares Dynamo full-graph tracing. On CPU it declares eager execution. Static-cache generation stays eager, and eager CUDA graph capture is disabled. [Kernel compile capabilities](Kernel-Backends-Reference#llvq-shell-decoding)
