# 📚 VPTQ

<!-- navigation:start -->
[🏠 Home](Home) · [🧭 Choose a method](Choosing-a-Method-and-Dtype) · [🚀 Quickstart](Installation-and-Quickstart) · [🧰 Help](Troubleshooting-and-FAQ)

<details>
<summary>On this page</summary>

- [Overview](#overview)
- [Workflow at a glance](#workflow-at-a-glance)
- [Usage and configuration](#usage-and-configuration)
- [Concepts](#concepts)
- [🧰 Configuration and alternative recipes](#-configuration-and-alternative-recipes)
- [Implementation internals](#implementation-internals)
- [`FORMAT.VPTQ` and packed storage](#formatvptq-and-packed-storage)
- [Inference backends](#inference-backends)
- [Checkpoint compatibility and limitations](#checkpoint-compatibility-and-limitations)
- [Validation and benchmarking tools](#validation-and-benchmarking-tools)
- [Pitfalls and edge cases](#pitfalls-and-edge-cases)
- [Source files](#source-files)
- [See also](#see-also)

</details>
<!-- navigation:end -->

<a id="vptq"></a>

Store a short vector of weights as a codebook index, with an optional residual lookup for extra detail. **For:** readers exploring very low index rates who can calibrate a model and deploy GPT-QModel’s VPTQ checkpoint layout.

## Overview

VPTQ (**Vector Post-Training Quantization**) compresses a linear layer with learned vector codebooks rather than independently rounding every scalar weight. Each small weight vector is represented by an index into a table of centroids; an optional residual codebook refines the reconstruction. GPT-QModel learns these tables from model weights and calibration activations, then applies GPTQ-style Hessian error compensation across input columns.

The implementation follows the recipe described by [microsoft/VPTQ](https://github.com/microsoft/VPTQ) and [VPTQ: Extreme Low-bit Vector Post-Training Quantization for Large Language Models](https://arxiv.org/abs/2409.17066). It contains a Torch quantizer, a calibration looper processor, a portable Torch runtime, and a hybrid native CUDA runtime. No external VPTQ package or pre-generated Hessian files are required by this implementation.

Both VPTQ runtimes consume the same checkpoint layout. The method is **calibration-based**, even though the inference layer is a weight-only representation and its base class is named `WeightOnlyQuantLinear`. `VPTQConfig.uses_weight_only_lifecycle()` explicitly returns `False`.

### 🗺️ Pick your reading depth

| Your goal | Start here |
| --- | --- |
| Choose and understand | The decision table below; compare [methods and dtypes](Choosing-a-Method-and-Dtype) |
| Use it | [Quantize, save, and reload](#usage-and-configuration) |
| Go deeper | [Concepts](#concepts) · [Inference backends](#inference-backends) · [Troubleshooting](#pitfalls-and-edge-cases) |

### 🧭 Is VPTQ the right path?

| Choose this when… | Consider another path when… |
| --- | --- |
| You want learned vector codebooks and optional residual refinement | You need a scalar GPTQ/AWQ layout accepted by another engine: compare [GPTQ](GPTQ) and [AWQ](AWQ) |
| You can trade calibration and codebook-learning work for a compact representation | You need no-calibration packing: see [GGUF](GGUF) |
| You can measure total checkpoint and peak runtime memory, not just the nominal `bits` label | You need a strict whole-model bit budget from `bits=2` alone; centroid tables add storage |

### ✅ Before you start

- Install [GPT-QModel](Installation-and-Quickstart); the quantizer is included. No separate VPTQ package, offline Hessian file, or pre-learned codebook is required.
- Use supported linear projections and representative calibration text. The quantizer needs FP64 Hessian accumulation and Cholesky support; portable **inference** device declarations are not quantization-device qualification.
- For native inference, use **NVIDIA CUDA** plus the extension toolchain. **AMD ROCm** uses `VPTQ_TORCH`, not `VPTQ_CUDA`; CPU and other Torch devices depend on the required operators/dtypes.
- Budget for dense Hessians (quadratic in input width) and codebook learning. A low packed index rate does not make quantization or temporary reconstruction memory tiny.

<!-- workflow:start -->
## Workflow at a glance

![One codebook stream or residual refinement. Residual settings change the vector recipe, not the calibration requirement.](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/vptq.svg)

**Reading the diagram:** Alternative recipes using calibration. Residuals are disabled with num_res_centroids=[-1, -1]; outlier residual codebooks are unsupported.

<details>
<summary>Text version of the workflow</summary>

- **Residual disabled:** Learn main codebooks → Assign and compensate → Pack main indices.
- **Residual enabled: default:** Learn main codebooks → Run first pass → Fit residual codebooks → Rerun and pack.

</details>

[Open full-size SVG](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/vptq.svg)
<!-- workflow:end -->

## Usage and configuration

### Quantize, save, and reload

Start with the default vector recipe, reload the saved directory, and evaluate held-out quality against the dense source using [Evaluation](Evaluation). The C4 selection below is a public API recipe, not a universal calibration-accuracy prescription; use your deployment domain and check token/route coverage.

Switching between Torch and native NVIDIA CUDA inference does not relearn codebooks. Check **flattened activation rows**, activation/codebook dtypes, and the bias path before interpreting a latency result; the native runtime is hybrid, not fused for every call. Do not equate the derived `bits` label with measured file size.

This uses a supported model from the repository's VPTQ example. Access to the model may require accepting its upstream license and authenticating with Hugging Face.

```python
import torch
from datashoal.hf_compat import load_dataset
from gptqmodel import CalibrationConfig, GPTQModel
from gptqmodel.quantization import VPTQConfig
from gptqmodel.utils.backend import BACKEND

model_id = "meta-llama/Llama-3.2-1B-Instruct"
output_path = "Llama-3.2-1B-Instruct-VPTQ"

dataset = load_dataset(
    "allenai/c4",
    data_files="en/c4-train.00001-of-01024.json.gz",
    local_only=False,
    split="train",
    streaming=True,
)
calibration = [row["text"] for row in dataset.take(256)]

qcfg = VPTQConfig(
    vector_lens=[-1, 8],
    num_centroids=[-1, 4096],
    num_res_centroids=[-1, 16],
    group_size=-1,
    kmeans_mode="hessian",
    device="cuda:0",  # NVIDIA CUDA quantization example.
)
model = GPTQModel.load(model_id, qcfg, dtype=torch.float16)
model.quantize(CalibrationConfig(dataset=calibration, batch_size=1), backend=BACKEND.VPTQ_TORCH)
model.save(output_path)

# Release the quantization model before loading a deployment copy.
del model
# Native NVIDIA CUDA inference consumes the same saved codebooks/indices.
cuda_model = GPTQModel.load(
    output_path, device="cuda:0", backend=BACKEND.VPTQ_CUDA
)
```

For portable or CPU inference:

```python
from gptqmodel import GPTQModel
from gptqmodel.utils.backend import BACKEND

model = GPTQModel.load(
    "Llama-3.2-1B-Instruct-VPTQ",
    device="cpu",
    backend=BACKEND.VPTQ_TORCH,
)
```

The quantization lifecycle uses `VPTQProcessor` and packs `VPTQLinear` with `BACKEND.VPTQ_TORCH`. Choosing a CUDA inference backend later does not require relearning the codebooks. For generation and tokenizer usage, see [Loading and Inference](Loading-and-Inference).

## Concepts

### Vectors, centroids, and codebooks

A linear weight is treated as `[out_features, in_features]`. For each input column, VPTQ splits the output-feature axis into vectors of `vector_lens[1]` elements. With vector length 8, each index reconstructs eight adjacent output weights from one centroid, rather than one scalar weight.

| Term | Meaning in GPT-QModel |
| --- | --- |
| Vector | A slice down one input column along `out_features`; the last slice is zero-padded when necessary |
| Centroid | A learned floating vector of the same length as the weight vector |
| Codebook | The table of centroids shared by vectors in one input-channel group |
| Main index | The integer selecting a main-codebook centroid |
| Residual centroid/index | An optional second table/index representing the remaining vector error after the main centroid |
| Group | Contiguous input columns that share a codebook, not a group of scalar quantization scales |
| Outlier group | A leading set of input columns with its own vector length and codebook |

Conceptually, a vector is reconstructed as `main_codebook[main_index]`, or as `main_codebook[main_index] + residual_codebook[residual_index]` when residual quantization is enabled. Normalization and input permutation, if configured, are reversed during reconstruction.

Residual quantization is optional but **enabled by default**: `num_res_centroids=[-1, 16]` adds a 16-entry residual codebook for each main input-channel group. Use `num_res_centroids=[-1, -1]` to disable it. This removes the residual codebook/index stream, not calibration or Hessian compensation; a one-entry residual codebook is rejected rather than treated as disabled.

Vector length is along the **output axis**. `group_size` is along the **input axis**. Confusing the two produces an incompatible layout.

### Nominal bits versus actual storage

`VPTQConfig.bits` is derived, not an independent scalar quantization width. Let `C` be the main centroid count, `R` the residual count when enabled, and `L` the main vector length. The index-only rate is:

```text
index_bits_per_vector = log2(C) + (log2(R) if residual is enabled else 0)
index_only_bits_per_weight = index_bits_per_vector / L
bits = clamp(ceil(index_only_bits_per_weight), 1, 8)
```

The default `C=4096`, `R=16`, `L=8` uses 12 main-index bits plus 4 residual-index bits per eight-weight vector: 2 index bits per weight. A 4096-centroid codebook without residuals over length-8 vectors has a 1.5-bit index rate, but its integer `bits` label is still 2.

**Neither number includes codebook storage, word padding, outlier indices, normalization tensors, or bias.** Small layers and configurations with many codebooks can have substantial centroid overhead. `bits=2` alone does not prove a two-bit total checkpoint size.

To choose the compression recipe, set `vector_lens`, `num_centroids`, and `num_res_centroids`. Passing a contradictory `bits` value logs that it is ignored and replaces it with the derived label. Labels are restricted to `(1, 2, 3, 4, 5, 6, 7, 8)`; combined index width is independently limited to 32 bits.

### Groups and outliers

The two entries in each paired configuration mean **`[outlier, main]`**. `-1` disables an optional component.

| Configuration | Result |
| --- | --- |
| `group_size=-1, group_num=-1` | One main codebook for all non-outlier input channels |
| Positive `group_size`, `group_num=-1` | Enough codebooks to cover the non-outlier channels with that input-channel group size; last group may be padded |
| `group_size=-1`, positive `group_num` | Requested number of main codebooks; group width is resolved from the input width and outlier policy |
| Both positive | Rejected |

Outliers are enabled only when `npercent > 0`, the outlier vector length is positive, and the outlier centroid count is greater than one. The initial outlier size is `ceil(npercent / 100 * in_features)`, clamped to the input width. `npercent=1.0` means **one percent**, not a fraction of one.

With an active outlier codebook and explicit `group_num`, remainder columns are added to the outlier set so every main group has equal width. Without an outlier codebook, the helper keeps `outlier_size=0` and rounds the group width up; the runtime drops trailing padding during reconstruction. It does not silently create an outlier codebook merely to absorb a remainder. Keep every requested group nonempty: `group_num <= remaining_columns` alone does not guarantee a nonempty final group after rounding. See [Group-count edge case](#group-count-edge-case).

The quantizer assigns the *leading* columns in its working order to the outlier group. `enable_perm=True` orders input columns by descending Hessian diagonal first; without it, the leading columns retain their original order. `npercent` alone is not an independent magnitude-based outlier search. Residual codebooks for the outlier group are not supported.

### Calibration, normalization, and permutation

Calibration captures the per-module input Gram matrix `H = mean(xᵀx)`. The accumulator uses FP64 and counts flattened input tokens, not dataset rows. This is built online: pass ordinary calibration data to `model.quantize()` instead of a `hessian_path`.

The optional transforms are distinct:

| Option | Effect |
| --- | --- |
| `kmeans_mode="hessian"` | Uses Hessian-diagonal importance as sample weights when learning centroids |
| `kmeans_mode=""` | Uniform k-means weighting; does not disable the later Hessian compensation pass |
| `enable_perm=True` | Sorts input columns by descending Hessian diagonal, preserving original column order for ties. The Hessian follows the same permutation, and the inverse restores the original layout. |
| `enable_norm=True, norm_dim=0` | Per-input-column min/range normalization across output rows |
| `enable_norm=True, norm_dim=1` | Per-output-row min/range normalization across input columns |

VPTQ's `enable_perm` is its own stored reconstruction feature. It is not an orthogonal model rotation and is not a reason to enable the unrelated shared `rotation` field.

With `enable_norm=True` and `norm_dim=1`, VPTQ chooses main and residual codes by scoring reconstruction error in the original weight units. It normalizes the targets using the stored scales and offsets, then weights each component's error by its output row's scale before squaring. Padding contributes zero to the distance. [VPTQ hard assignment](https://github.com/ModelCloud/GPTQModel/blob/b6018b0852c6863a74dc341159e9f6f7a7b30e9f/gptqmodel/quantization/vptq.py)

### 🧮 Codebook learning and reconstruction error

Without row normalization, for length-`L` real weight vectors `vᵢ`, length-`L` codebook entries `cⱼ`, and assignments `aᵢ`, weighted k-means approximately minimizes

```math
\sum_i \alpha_i\|v_i-c_{a_i}\|_2^2.
```

Here `L` is the vector length down the output axis. In Hessian mode, `αᵢ` comes from the input column’s Hessian diagonal; uniform mode uses equal weights. A residual table adds a selected residual centroid `r[bᵢ]` to the selected main centroid: `v̂ᵢ = c[aᵢ] + r[bᵢ]`. Lloyd iteration and nearest-centroid assignment are local optimization steps, not proof of a global optimum.

With `enable_norm=True` and `norm_dim=1`, both main and residual codebook training use the same distance as final assignment. Each component difference is multiplied by its stored output-row scale before squaring. This measures error in reconstructed weights, giving larger-range rows more influence when choosing a centroid.

Nearest-centroid assignment preserves exact codebook matches even when another centroid differs by one storage ULP. Earlier expanded-distance arithmetic could erase that gap, store the neighboring index, and report a zero residual despite the mismatch. Assignment now uses direct squared differences for small problems and rechecks ambiguous candidates in larger searches. True ties choose the lowest codebook index, and the returned squared distance is computed directly from the selected centroid. Re-quantize from the source model to regenerate codebooks and indices affected by the earlier behavior. See the [assignment implementation](https://github.com/ModelCloud/GPTQModel/blob/b6018b0852c6863a74dc341159e9f6f7a7b30e9f/gptqmodel/quantization/vptq.py).

With row normalization, each Lloyd update weights each vector component by `αᵢ` times the square of its stored row scale. Each centroid component uses its own total weight as the divisor, even when that total is tiny. For subnormal totals, it rescales the weights and divisor together to reduce underflow in the weighted products. A component with no positive total weight, such as a padded row, retains its previous value. This fixes shrunken centroids when Hessian-weighted calibration assigns very small positive weights to a bucket. Re-quantize from the source model to regenerate affected codebooks. See the [weighted k-means implementation](https://github.com/ModelCloud/GPTQModel/blob/b6018b0852c6863a74dc341159e9f6f7a7b30e9f/gptqmodel/quantization/vptq.py).

For real activation matrix `X` of shape `T × n`, weights `W` and reconstructed weights `Ŵ` of shape `m × n`, `H = XᵀX / T`, and `E = Ŵ − W`, the sequential compensation pass uses the input Hessian to account for error across columns. The reported normalized reconstruction loss is

```math
\frac{\operatorname{tr}(EHE^T)}
{\left|\operatorname{tr}(WHW^T)\right|},
```

where `T` counts captured activation/token rows, `n` is the input width, and `m` is the output width. The loss uses the actual positive reference energy. When reference and error energies are both zero, the loss is zero. With zero reference energy and positive error energy, `quantize_weight()` raises `ValueError`. Hessian preprocessing, normalization, and damping are described in the internals below. This loss is not perplexity, and disabling residuals does not disable Hessian compensation. See the [weighted k-means, sequential pass, and loss implementation](https://github.com/ModelCloud/GPTQModel/blob/b6018b0852c6863a74dc341159e9f6f7a7b30e9f/gptqmodel/quantization/vptq.py).

Weighted k-means uses a local deterministic segment reduction for centroid sums and counts: stable bucket sorting followed by `torch.segment_reduce(..., "sum", lengths=...)` in FP64, rounded once to the source dtype. Each bucket reduces independently without floating-point atomics or a floating CUDA `cumsum`, which is itself nondeterministic. It does not toggle PyTorch's process-wide deterministic-algorithm setting, so a concurrent quantization worker's policy is preserved. With fixed inputs and seeds, repeated codebooks are bitwise reproducible on the same device; CUDA and ROCm codebooks need not match because their device `randperm` streams can differ. No new `VPTQConfig` option is required. See the [quantizer](https://github.com/ModelCloud/GPTQModel/blob/b6018b0852c6863a74dc341159e9f6f7a7b30e9f/gptqmodel/quantization/vptq.py).

### Method, format, and runtime identifiers

| Identifier | Value | Purpose |
| --- | --- | --- |
| `METHOD.VPTQ` | `"vptq"` | Quantization algorithm |
| `FORMAT.VPTQ` | `"vptq"` | Codebooks, indices, and reconstruction metadata stored in checkpoints |
| `BACKEND.VPTQ_TORCH` | `"vptq_torch"` | Portable reference inference |
| `BACKEND.VPTQ_CUDA` | `"vptq_cuda"` | Fused CUDA small-row inference; CUDA dequantization plus GEMM for other cases |
| `BACKEND.TORCH` | `"torch"` | Method-aware alias resolved to `VPTQ_TORCH` for VPTQ |

## 🧰 Configuration and alternative recipes

### Configuration reference

`VPTQConfig` derives from `GPTQConfig`; these are its method-specific fields and defaults. List defaults are independently created for each config instance.

| Field | Default | Meaning/validation |
| --- | --- | --- |
| `method` | `METHOD.VPTQ` | Only VPTQ accepted by this class |
| `format` | `FORMAT.VPTQ` | Only VPTQ export layout |
| `bits` | `2`, derived | Replaced by the main/residual index-rate calculation; labels 1 through 8 |
| `vector_lens` | `[-1, 8]` | `[outlier_vector_len, main_vector_len]`; main positive, outlier `-1` or positive |
| `num_centroids` | `[-1, 4096]` | `[outlier, main]` counts; main must be a power of two at least 2 |
| `num_res_centroids` | `[-1, 16]` | Main residual `-1` disables it; enabled count must be a power of two at least 2. Outlier residual must remain `-1` |
| `npercent` | `0.0` | Nonnegative percentage of input channels for the outlier codebook; positive values require a usable outlier vector/codebook |
| `group_size` | `-1` | Input channels per main codebook; `-1` lets `group_num`/single-group layout decide |
| `group_num` | `-1` | Number of main codebooks; otherwise positive; cannot be set together with `group_size` |
| `kmeans_mode` | `"hessian"` | Only `"hessian"` and `""` accepted |
| `kmeans_iters` | `100` | Maximum Lloyd iterations; at least 1 |
| `kmeans_tol` | `1e-5` | Relative inertia-change tolerance; strictly between 0 and 1 |
| `kmeans_seed` | `0` | Seed for device-local centroid initialization |
| `enable_norm` | `False` | Min/range normalization before learning/quantizing vectors |
| `norm_dim` | `0` | Only 0 or 1 accepted |
| `enable_perm` | `False` | Hessian-diagonal input ordering with saved permutation |
| `block_size` | `128` | Input-column block size for error propagation; at least 1 |
| `percdamp` | `0.01` | Inverse-Hessian damping fraction; `0 <= percdamp < 1` |

All three paired fields must be two-item lists/tuples. Centroid counts are `-1` or positive powers of two, subject to the stricter main/outlier requirements above. A one-entry main residual table is rejected because it would have no index bits. Main plus residual index width must be at most 32.

`vptq_group_setting()` additionally requires positive input width, `group_size=-1` or positive, `group_num=-1` or positive, and positive resolved group width/count. An explicit group count cannot exceed the initial non-outlier channel count. An outlier percentage leaving no main channels is therefore unusable even though the config validates `npercent` primarily as nonnegative. Without outliers, the helper also rejects a requested group count whose rounded width would leave empty trailing codebooks, before quantization or packing begins.

| Shared/inherited field | Default or relevant rule | VPTQ interpretation |
| --- | --- | --- |
| `desc_act` | `False` after normalization | Use `enable_perm`, not GPTQ activation ordering, for VPTQ's saved permutation |
| `sym` | `True` | Not a selector between scalar symmetric/asymmetric VPTQ codebooks |
| `pack_dtype` | `torch.int32` | Runtime-supported packed index dtype |
| `dynamic` | `None` | Layer exclusion can be honored; nonempty per-layer override dictionaries are rejected |
| `fallback` | `Fallback(strategy=FallbackStrategy.RTN, threshold="0.5%", smooth=None)` | VPTQ interprets insufficient coverage as Hessian-free **vector** quantization, not scalar RTN |
| `true_sequential` | `True` | Shared sequential replay lifecycle |
| `lm_head` | `False` | Shared output-head selection |
| `offload_to_disk` | `True` | Shared quantization memory management |
| `rotation` | `None` | Not the VPTQ permutation feature; keep unset for this recipe |
| `mse`, `damp_percent`, `damp_auto_increment`, `static_groups`, GPTAQ/FOEM options | Inherited GPTQ-family surface | Not the VPTQ codebook-learning controls. VPTQ uses its own k-means fields, `block_size`, and `percdamp` |

The runtime validator deliberately does not apply the scalar GPTQ group-size, symmetry, or activation-order contract to VPTQ. It checks the VPTQ format contract, shared device/dtype/adapter constraints, and nominal bit labels instead. See [QuantizeConfig Reference](QuantizeConfig-Reference) for the shared config surface.

### Group-count edge case

For `K` input channels and resolved `(O, S, G) = (outlier_size, group_size, group_num)`, every main group needs at least one real column:

```text
(G - 1) * S < K - O <= G * S
```

For `K=5, group_num=4, group_size=-1` without outliers, the rounded width would be `S=2`, leaving the fourth group beyond the matrix. The helper now raises `ValueError` immediately and suggests `group_num=3`, or `group_size=2` with `group_num=-1`. Both alternatives cover the input with three nonempty groups. Choose a layout valid for every selected layer; automatic padding covers partial groups, not empty codebooks.

### Alternative recipes

Disable main residual quantization explicitly:

```python
from gptqmodel.quantization import VPTQConfig

qcfg = VPTQConfig(
    vector_lens=[-1, 8],
    num_centroids=[-1, 4096],
    num_res_centroids=[-1, -1],
)
# Index-only rate: 12/8 = 1.5 bits/weight; nominal qcfg.bits is 2.
```

The repository guide also gives this larger-codebook, three-bit index-rate recipe:

```python
qcfg = VPTQConfig(
    vector_lens=[-1, 8],
    num_centroids=[-1, 65536],
    num_res_centroids=[-1, 256],
    enable_perm=True,
    enable_norm=True,
    kmeans_mode="hessian",
)
# (16 + 8) / 8 = 3 index bits/weight, before codebooks and metadata.
```

Larger codebooks increase centroid storage and distance-search work; this is not a free accuracy upgrade. For a concrete outlier/grouped layout:

```python
qcfg = VPTQConfig(
    vector_lens=[4, 8],
    num_centroids=[256, 4096],
    num_res_centroids=[-1, 16],
    npercent=1.0,
    group_size=128,
    group_num=-1,
    enable_perm=True,
)
```

The actual group/outlier sizes are resolved separately for each layer's input width. The `bits` label continues to describe the main index-rate recipe, not an outlier-weighted checkpoint-size estimate.

## Implementation internals

### Quantizer APIs

`materialize_hessian(target_device=None)` is cumulative and repeatable: it merges pending per-device sums with the sample-weighted finalized `H2` rather than discarding prior capture or normalizing twice. Repeated calls with no new samples preserve statistics; a different target device receives a moved result without relocating the cached matrix. This also applies to QQQ's corresponding Hessian API. See [calibration materialization](https://github.com/ModelCloud/GPTQModel/blob/b6018b0852c6863a74dc341159e9f6f7a7b30e9f/docs/calibration-hessian-materialization.md).

The source exposes these `VPTQ` method signatures:

<details>
<summary>Developer API signatures (not a runnable example)</summary>

```python
def __init__(self, module: nn.Module, qcfg: Optional[VPTQConfig] = None):
    ...
def add_batch(self, inp: torch.Tensor, out: Optional[torch.Tensor] = None) -> None:
    ...
def materialize_hessian(self, target_device: Optional[torch.device] = None) -> torch.Tensor:
    ...
def quantize(self) -> Tuple[VPTQQuantResult, float, float]:
    ...
def quantize_weight(
    self,
    weight: torch.Tensor,
    hessian: torch.Tensor,
    target_dtype: Optional[torch.dtype] = None,
    *,
    owns_hessian: bool = False,
) -> Tuple[VPTQQuantResult, float]:
    ...
```

</details>

These are signatures for methods in `gptqmodel/quantization/vptq.py`, not standalone runnable definitions. `quantize()` returns `(result, duration_seconds, hessian_weighted_loss)`. `quantize_weight()` operates on `[out_features, in_features]` weights and a matching input Hessian and returns `(result, loss)`.

Direct `quantize_weight()` calls preserve the caller's Hessian by default. `owns_hessian=True` transfers ownership only when that buffer is already on the weight's device in the quantizer's FP64 Hessian dtype; the method can then normalize it in place. Other device/dtype combinations still take a private copy. The normal `quantize()` lifecycle releases its capture references and transfers its materialized Hessian through this path to avoid an extra input-width-squared copy.

`VPTQ` accepts `nn.Linear` and Transformers `Conv1D`. The latter stores its weight transposed, so quantization and replay explicitly convert layouts. Actual `nn.Conv1d` and `nn.Conv2d` modules are rejected: reconstructing a dense `F.linear` weight would not preserve their convolution semantics.

Quantization needs FP64 Hessian accumulation and Cholesky support on its execution devices. The portable inference-device declarations do not guarantee that every such device can execute calibration and quantization.

### Learning and sequential quantization

| Step | Implementation behavior |
| --- | --- |
| Capture | Flatten inputs into tokens, accumulate FP64 `xᵀx` under a lock in per-device buffers, then merge/divide by sample count |
| Coverage/dead channels | Reject non-finite Hessians. Use the identity matrix for an all-zero diagonal or when the coverage threshold triggers. For calibrated channels with a zero Hessian diagonal, zero the weight column and use the live diagonal mean for the solve. |
| Scale Hessian | Normalize by its mean diagonal |
| Normalize and permute | Apply optional weight min/range normalization and reorder the input columns and Hessian when requested. Derive Hessian k-means weights in the coordinates used by the sequential pass. |
| Main codebooks | Split each group's columns into output-axis vectors and run weighted Lloyd k-means |
| First pass | Quantize successive input columns using nearest centroids and update unprocessed columns with the upper inverse-Hessian Cholesky factor |
| Residual codebooks | When enabled, learn main-group residual centroids from first-pass error and rerun the pass with main-plus-residual lookup |
| Reconstruction | Restore original input order, undo normalization, and round consistently with stored codebook/model dtype |
| Reporting | Return reconstructed replay weights, codebooks/indices/metadata, normalized Hessian-weighted loss, and stats |

With `enable_norm=True`, VPTQ computes the difference between the maximum and minimum weights in FP64. The scale must remain finite and positive in the target dtype, and the normalization bias must remain finite. For example, a range from −65,504 to +65,504 spans 131,008. Both endpoints fit in FP16, but storing that scale in FP16 raises `ValueError`.

With `enable_norm=True, norm_dim=0`, both sequential error-feedback passes use the transformed Hessian `D H D`, where `D` contains the per-input-channel normalization scales in the same order as any input permutation. With `kmeans_mode="hessian"`, main and residual codebook training use the diagonal of that same metric and give zero weight to input channels with zero calibration energy. [VPTQ quantizer](https://github.com/ModelCloud/GPTQModel/blob/b6018b0852c6863a74dc341159e9f6f7a7b30e9f/gptqmodel/quantization/vptq.py)

`_weighted_kmeans()` seeds a device-local generator, initializes from a random permutation of training vectors, assigns nearest centroids in chunks, and updates centroids with weighted means. Empty clusters retain their previous centroids. The stopping condition compares inertia change to `kmeans_tol * max(abs(previous_inertia), epsilon)`.

When a layer has fewer training vectors than requested centroids, initialization repeats vectors so the stored codebook still has exactly the configured number of entries. This preserves the layout contract; it does not reduce the codebook's storage cost. The algorithm is seeded, but that is not a guarantee of bitwise-identical floating arithmetic across devices.

For small assignment problems (`rows * centroids * vector_len <= 2**22`), direct FP64 squared differences decide every row. Larger searches shift rows and centroids by the codebook mean, then screen candidates with a wide floating-point product. If the best score's gap to the runner-up falls within the rounding-error bound, the row is reassigned using direct FP64 differences against the whole codebook. This also handles close neighbors in codebooks containing far-away outliers.

Screening sizes row chunks against a fixed 256 MiB workspace target. The direct-difference pass tiles both rows and candidates against a 64 MiB target. Hessian-weighted loss evaluation also sizes row chunks against a fixed 64 MiB target. Dense Hessians still scale quadratically with input width, and weights, codebooks, indices, and other temporaries consume additional memory beyond these internal chunk targets.

Each sequential pass reuses one FP32 buffer for error updates within a block. For a weight matrix with `m` output rows and `n` input columns, this buffer takes `4 × m × (min(block_size, n) − 1)` bytes. Reducing `block_size` shrinks this workspace once the block is narrower than the input. Updates to later blocks accumulate directly into the working weights. [Column updates](https://github.com/ModelCloud/GPTQModel/blob/b6018b0852c6863a74dc341159e9f6f7a7b30e9f/gptqmodel/quantization/vptq.py) · [Block updates](https://github.com/ModelCloud/GPTQModel/blob/b6018b0852c6863a74dc341159e9f6f7a7b30e9f/gptqmodel/quantization/gptq.py)

Within each screening chunk, `torch.addmm(..., alpha=-2.0)` forms the score buffer directly. Screening scores and sequential column feedback keep their working precision under ambient autocast. The buffer is released before the direct recheck and residual evaluation. Quantization computes the damped inverse-Hessian Cholesky factor once for both the first and residual passes. On the standard Torch path, its factorization helper releases the damped copy before inversion and reuses the factor buffer for inversion and the upper Cholesky result. [VPTQ quantization implementation](https://github.com/ModelCloud/GPTQModel/blob/b6018b0852c6863a74dc341159e9f6f7a7b30e9f/gptqmodel/quantization/vptq.py)

`_inverse_hessian_cholesky()` adds `percdamp * mean(diag(H))` to the diagonal before computing the upper Cholesky factor of the inverse. If the damped matrix is not positive definite, the error explicitly recommends increasing `percdamp` or supplying more calibration data. There is no adaptive damping retry loop here.

On macOS, FP64 CPU factorization at side lengths of at least 1024 obtains the upper factor by transposing the lower factor in place. [macOS CPU Hessian factorization](MLX-Apple-Silicon#macos-cpu-hessian-factorization)

The inverse helper can use Metal for eligible FP32 Hessians on CPU or MPS. On MPS it also computes damping in FP32. Full VPTQ calibration and the weight solve still require FP64 operations. [Metal Hessian factorization](MLX-Apple-Silicon#metal-hessian-factorization-in-torch-quantization) · [VPTQ quantizer](https://github.com/ModelCloud/GPTQModel/blob/b6018b0852c6863a74dc341159e9f6f7a7b30e9f/gptqmodel/quantization/vptq.py)

The reported loss is the ratio of summed Hessian-weighted squared reconstruction error to the corresponding reference energy. VPTQ computes it in FP64 after undoing normalization and any permutation, with the solve-only diagonal placeholders removed. For zero reference energy, `hessian_weighted_error()` returns zero if the error energy is zero and positive infinity otherwise. `quantize_weight()` raises `ValueError` for any non-finite loss. It also rejects non-finite input weights, codebooks, or reconstructed weights, including overflow when converting the reconstruction to the target dtype.

### `VPTQQuantResult`

The intermediate result is a dataclass, not the saved module itself:

| Field | Contents |
| --- | --- |
| `centroids`, `indices` | Dictionaries for main/outlier centroid tensors and unpacked vector indices |
| `res_centroids`, `res_indices` | Dictionaries for optional main residual tables and indices |
| `weight_scale`, `weight_bias` | Optional normalization reversal tensors; `None` when disabled |
| `perm` | Optional input permutation; `None` when disabled |
| `outlier_size`, `group_size`, `group_num` | Resolved layer-specific layout |
| `index_bits`, `res_index_bits` | Main/residual widths per vector index |
| `stats` | Includes loss, sample count, duration, and fallback reporting as populated by the quantizer |
| `quantized_weight` | Temporary floating replay weight, not a persistent inference weight cache |

Dictionary key `0` is reserved for the outlier codebook when active; `1..group_num` identify main groups.

### `VPTQProcessor` lifecycle

| Stage | Behavior |
| --- | --- |
| Construction | Receives calibration data/tokenizer/preparation controls; requires calibration forwards |
| Dataset verification | Rejects missing calibration data; the processor does not support replacing its captured calibration dataset later |
| Preprocess | Honors a layer exclusion, deep-copies config, creates `VPTQ`, resolves fallback and expected token count |
| Forward hook | Passes captured input/output into `add_batch()` |
| Process | Calls `quantize()`, releases task statistics, moves codebooks/indices/scales/permutation to CPU, logs duration/loss/sample counts, and installs reconstructed weights for replay |
| Conv1D replay | Transposes the quantized linear-layout weight back to Transformers `Conv1D` storage order |
| Submodule finalization | Creates `VPTQLinear` using `qcfg.quant_linear_init_kwargs()`, then calls `pack(linear=..., vptq_result=result)` |
| Finalization | Marks `model.quantized=True` and sets method/format to VPTQ, then invokes shared finalization |

The original dense weight and intermediate result are released as the packed module takes ownership of codebooks and indices. See [Looper Processors](Looper-Processors) and [Memory Offload and Multi-GPU](Memory-Offload-and-Multi-GPU).

### Coverage fallback is still vector quantization

`quantize_weight()` checks the entire calibration Hessian before evaluating coverage. A NaN or infinity anywhere in the matrix, including off the diagonal, raises `ValueError` naming the module. This also applies when the sample count falls below the fallback threshold.

VPTQ substitutes an identity Hessian when the finite Hessian has an all-zero diagonal or the configured coverage threshold triggers. That keeps vector-codebook quantization available without inter-column Hessian compensation and avoids zeroing an entirely unvisited layer as if all its input channels were individually dead. The quantizer sets its `fallback_used` attribute and stores the value in `result.stats["fallback"]`.

This is **not scalar RTN**, regardless of the shared fallback object's default strategy name. The VPTQ algorithm uses the threshold/coverage policy to choose Hessian-free vector quantization; it does not switch to QQQ/GPTQ scalar fallback math.

If fallback is disabled with `fallback=None`, the surrounding subset executor can remove never-invoked modules from quantization and record exclusions. Do not assume every MoE expert received the full dataset's token count. Review capture counts and exclusions when auditing coverage.

The inherited default fallback is enabled. Under that default, an unvisited module can still be packed using identity-Hessian vector quantization; pruning uncovered modules is specifically the disabled-fallback policy, not an unconditional behavior.

## `FORMAT.VPTQ` and packed storage

### Index stream

Main indices use a contiguous **little-endian bitstream** stored in signed `torch.int32` words. Residual indices share the same stream:

```text
merged = (residual_index << index_bits) | main_index
words_per_row = ceil(group_size * (index_bits + res_bits) / 32)
```

Indices may cross word boundaries. Signed int32 word values are storage containers for unsigned bit patterns; a negative packed word is not a negative centroid index. The layout matches the reference VPTQ bitstream, but bitstream compatibility alone is not full model-checkpoint compatibility.

`pack_vptq_indices()` packs in blocks using 32-bit word boundaries. This preserves the bitstream layout while avoiding temporary tensors with one int64 value per bit of every input index.

The helpers are defined in `gptqmodel/utils/vptq.py`:

<details>
<summary>Developer API signatures (not a runnable example)</summary>

```python
def vptq_index_bits(num_centroids: int) -> int:
    ...
def vptq_packed_words(num_elements: int, total_bits: int) -> int:
    ...
def vptq_group_setting(
    in_features: int,
    *,
    npercent: float,
    group_size: int,
    group_num: int,
    enable_outlier: bool = True,
) -> Tuple[int, int, int]:
    ...
def pack_vptq_indices(
    indices: torch.Tensor,
    index_bits: int,
    *,
    res_indices: Optional[torch.Tensor] = None,
    res_bits: int = 0,
) -> torch.Tensor:
    ...
def unpack_vptq_indices(
    packed: torch.Tensor,
    index_bits: int,
    num_elements: int,
    *,
    res_bits: int = 0,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    ...
```

</details>

| Helper | Contract |
| --- | --- |
| `vptq_index_bits` | Computes `ceil(log2(num_centroids))`; count must be positive |
| `vptq_packed_words` | Computes the int32 word count; element count nonnegative and total bits positive |
| `vptq_group_setting` | Returns `(outlier_size, resolved_group_size, resolved_group_num)` |
| `vptq_outlier_enabled` | Checks positive percentage/vector length and more than one outlier centroid |
| `vptq_group_for_column` | Returns 0 for outlier columns and 1-based main group ids thereafter |
| `pack_vptq_indices` | Validates index ranges/shapes, optional residual width, and total width no greater than 32 |
| `unpack_vptq_indices` | Reconstructs requested main indices and optional residual indices from packed words |

For example, the default 12-bit main and 4-bit residual indices round-trip as follows:

```python
import torch
from gptqmodel.utils.vptq import pack_vptq_indices, unpack_vptq_indices

main = torch.tensor([[0, 17, 4095]], dtype=torch.int64)
residual = torch.tensor([[1, 2, 15]], dtype=torch.int64)
packed = pack_vptq_indices(main, 12, res_indices=residual, res_bits=4)
decoded_main, decoded_residual = unpack_vptq_indices(
    packed, 12, num_elements=3, res_bits=4
)
assert torch.equal(main, decoded_main)
assert torch.equal(residual, decoded_residual)
```

### Runtime state

Let `G` be resolved main group count, `S` resolved group size, `N` output width, `L` main vector length, `C` main centroid count, and `R` enabled residual centroid count. `I = ceil(N / L)` and `P = ceil(S * (index_bits + res_bits) / 32)`.

| State | Shape | Storage |
| --- | --- | --- |
| `centroids.weight` | `(G, C * L)` | Floating, frozen embedding parameter; viewed as `(G, C, L)` during reconstruction |
| `res_centroids.weight` | `(G, R * L)` when enabled | Floating, frozen embedding parameter |
| `indices` | `(G, I, P)` | Packed `torch.int32` main/residual indices |
| `outlier_centroids.weight` | `(1, outlier_centroids * outlier_vector_len)` when enabled | Floating, frozen embedding parameter |
| `outlier_indices` | `(1, ceil(N / outlier_vector_len), outlier_size)` | **Unpacked** `torch.int32` indices; not a 16-bit buffer |
| `weight_scale`, `weight_bias` | `(in_features,)` for `norm_dim=0`, `(out_features,)` for `norm_dim=1` | Floating normalization metadata when enabled |
| `perm` | `(in_features,)` | Persistent `torch.int32` permutation when enabled |
| `inverse_perm` | `(in_features,)` | Non-persistent `torch.int32`, rebuilt from `perm` |
| `bias` | `(out_features,)` when present | FP32 linear bias, independent of codebook dtype |

Padding of output vectors and the last input group is removed during dequantization. Outlier indices use int32 to avoid wrapping codebook entries above the signed-int16 range. Codebooks and normalization metadata are stored in the module's codebook dtype, not universally FP32.

Bias buffers are allocated in FP32. The model loader keeps them in FP32 when loading with FP16 or BF16 model dtype. `load_quant_result(..., bias=...)` rejects values that cannot be represented exactly by the FP32 destination, rather than silently narrowing them. Reloading a quantization result also clears derived runtime state.

`VPTQLinear.pack()` requires a quantization result; it does not learn centroids merely from the dense `linear` argument:

```python
def pack(self, linear: nn.Module = None, *, vptq_result=None, **kwargs):
    ...
def load_quant_result(self, result, bias: Optional[torch.Tensor] = None) -> None:
    ...
def dequantize(
    self, dtype: Optional[torch.dtype] = None, *, device: torch.device | None = None,
    index_start: int = 0, index_end: Optional[int] = None,
) -> torch.Tensor:
    ...
def forward(self, x: torch.Tensor) -> torch.Tensor:
    ...
```

`dequantize()` returns the codebook storage dtype by default. Pass `dtype=torch.float64` for FP64 reconstruction. An explicit `device` moves the packed operands before decoding.

By default, `dequantize()` returns the full matrix. To decode part of it, pass a half-open range `[index_start, index_end)` in main codebook index rows. Each index row covers `vector_len` output rows. For example, with vector length 8, `index_start=1, index_end=3` selects output rows 8 through 23, trimming any final padding. An empty range returns shape `(0, in_features)`. Bounds must satisfy `0 <= index_start <= index_end <= num_indices`, with `None` resolving to `num_indices` for the end.

Before copying into module buffers, `load_quant_result()` checks that main, residual and outlier codebooks remain finite in the codebook dtype. Normalized layers require a finite, positive `weight_scale` and a finite `weight_bias` after conversion. If supplied, `quantized_weight` and `stats["loss"]` must also be finite.

Packing rejects missing group codebooks, required residual codebooks and indices, and a missing required permutation. On load, `post_init()` checks the packed index shape, codebook and normalization buffer sizes, outlier index bounds, and packed indices for codebooks with unused bit patterns. With `enable_perm=True`, both `perm` and `inverse_perm` must have shape `(in_features,)`. The integer `perm` must contain each input index from `0` through `in_features - 1` exactly once. Duplicate or out-of-range entries raise `ValueError` before `post_init()` rebuilds the inverse permutation with a stable sort. [Load-time validation](https://github.com/ModelCloud/GPTQModel/blob/b6018b0852c6863a74dc341159e9f6f7a7b30e9f/gptqmodel/nn_modules/qlinear/vptq_torch.py)

For developers constructing `VPTQLinear` directly, its low-level defaults are not the `VPTQConfig` recipe: the constructor defaults to `vector_lens=(8, 8)`, `num_centroids=(4096, 4096)`, `num_res_centroids=(-1, -1)`, and `kmeans_mode=""`. The model lifecycle passes `qcfg.quant_linear_init_kwargs()` explicitly; do the same instead of assuming the default config and default runtime constructor select identical codebooks. The constructor uses FP16 codebooks unless `dtype` is one of FP16/BF16/FP32.

## Inference backends

### Shared contract and portable Torch

| Property | `VPTQLinear` / `VPTQ_TORCH` | `VPTQCudaLinear` / `VPTQ_CUDA` |
| --- | --- | --- |
| Method/format | VPTQ / VPTQ | Same |
| Nominal labels | 1 through 8 | Same |
| Packed dtype | `torch.int32` | Same |
| Floating dtypes | FP16, BF16, FP32 | Same declared contract |
| Devices | All Torch device types, subject to available operations | NVIDIA CUDA only; not AMD ROCm |
| Platforms | All declared | Inherits same declaration; requires usable CUDA extension/toolchain |
| Feature divisibility | 1; automatic padding supported | Same layout/padding support |
| Shards | Supported | Supported |
| Training | Not supported | Not supported |
| Adapters | `Lora` | `Lora` |

For **1–16 flattened activation rows**, portable Torch decodes large projections in output-row tiles. It multiplies each tile by the input, adds the matching bias slice and concatenates the output columns before applying the adapter once. The layer narrows the stored FP32 bias only when the conversion is exact.

Tile sizing targets 96 MiB of decode scratch based on padded input width and estimated bytes per element. It rounds down to a multiple of `vector_len` with a minimum of one vector and a target ceiling of 4,096 output rows. Output storage, compiler temporaries and GEMM workspace can raise peak memory above that target.

Torch decodes the full weight in one pass when the layer fits one tile or the input exceeds 16 rows. On NVIDIA CUDA, projections without residual codes, normalization, outliers or permutation also use a single group-major lookup and GEMM. Empty inputs skip decoding. [Portable Torch tiling](https://github.com/ModelCloud/GPTQModel/blob/b6018b085/docs/vptq.md#portable-torch-forward-tiling)

The Torch reader normally sums codebooks in FP32. With FP16 codebooks and BF16 activations, it rounds directly to BF16. A conservative range check covers centroid sums, outliers, normalization, the rounding dtype and the activation dtype. For example, two FP16 centroids of 32,768 sum to 65,536. Rounding that sum back to FP16 would produce infinity even with FP32 activations. [Torch VPTQ reader](https://github.com/ModelCloud/GPTQModel/blob/b6018b0852c6863a74dc341159e9f6f7a7b30e9f/gptqmodel/nn_modules/qlinear/vptq_torch.py)

If the bound reaches an overflow threshold, the Torch reader reconstructs weights, multiplies and adds bias in FP64 before casting the output to the activation dtype. CPU and CUDA devices perform this fallback locally. Other devices send packed operands to the CPU and receive the result back on the activation device. [Portable VPTQ reconstruction](https://github.com/ModelCloud/GPTQModel/blob/b6018b0852c6863a74dc341159e9f6f7a7b30e9f/gptqmodel/nn_modules/qlinear/vptq_torch.py)

Layer-local `optimize()` compiles the dequantization graph, **not its dense output**. It chooses `inductor` by default except on MPS (`aot_eager`). It skips the layer-local compile on NPU and when Python's GIL is actually disabled, avoiding a Dynamo cache race between layers. If the GIL is enabled on a free-threaded build, this gate does not skip compilation. Every forward still reconstructs weights from the live packed indices/codebooks without retaining a dense cache.

Portable `BACKEND.VPTQ_TORCH` still permits model-level `optimize()` and [automatic static-cache compilation](Loading-and-Inference#static-cache-generation-and-compilation) of model decoding when layer-local compilation is skipped. If called inside an outer trace, a layer's compile wrapper inlines the dequantization body. Native `BACKEND.VPTQ_CUDA` leaves automatic compilation off even though it supports eager CUDA graph capture.

### CUDA dispatch

`BACKEND.AUTO` prefers `VPTQ_CUDA` on a compatible NVIDIA device: its VPTQ format priority is **110**, above portable Torch's **100**. Validation probes the native runtime before selection, so an unavailable JIT extension falls back to `VPTQ_TORCH` during loading instead of failing on the first forward. Placements that require CPU execution use the portable implementation. Explicit `BACKEND.VPTQ_TORCH` remains available for reference comparisons; both backends read the same checkpoint. See [runtime selection](https://github.com/ModelCloud/GPTQModel/blob/b6018b0852c6863a74dc341159e9f6f7a7b30e9f/docs/vptq.md#inference-and-checkpoint-compatibility).

`VPTQCudaLinear.validate_once()` rejects ROCm with an actionable `NotImplementedError` pointing at `VPTQ_TORCH`: the extension is built from CUDA sources and CUDA-only intrinsics that hipcc cannot compile, and because ROCm exposes the CUDA device namespace, `torch.cuda.is_available()` alone cannot be the gate. AUTO on AMD GPUs therefore selects the portable `VPTQ_TORCH`.

`VPTQCudaLinear` subclasses the Torch layer and reuses its state/packing. Its `optimize()` marks the layer optimized without compiling the portable decoder, because native inference does not use that graph.

The dispatch counts **flattened activation rows**, so `[batch, sequence, hidden]` contributes `batch * sequence` rows:

| Condition | Route |
| --- | --- |
| Zero rows | Empty-output fast path |
| Non-CUDA activations | Runtime error recommending `VPTQ_TORCH` |
| Activations and main VPTQ buffers on different CUDA devices | Runtime error |
| At or below the packed row limit, matching activation and centroid dtypes, and bias absent, FP32, or the activation dtype | Fused `vptq_linear` native kernel |
| Above the packed row limit, or incompatible dtypes | Native `vptq_dequantize` and matmul with the shared bias epilogue |

The packed kernel handles up to **four rows** by default. The following limits apply only to projections with 4096 input features, FP16 centroids and outliers disabled. Each limit includes the last row count shown. [CUDA row limits](https://github.com/ModelCloud/GPTQModel/blob/b6018b0852c6863a74dc341159e9f6f7a7b30e9f/gptqmodel/nn_modules/qlinear/vptq_cuda.py)

| GPU | Vector length | Output features | Maximum packed rows |
| --- | --- | --- | --- |
| Ada (SM 8.9) | 4 | 1024 | 8 |
| Ada (SM 8.9) | 4 | 1025–2304 | 6 |
| Ada (SM 8.9) | 4 | 2305–4096 | 5 |
| Ada (SM 8.9) | Other than 4 | 1024–1280 | 2 |
| Ada (SM 8.9) | Other than 4 | 1281–4096 | 1 |
| Blackwell (SM 12.0) | 4 | 1024–4096 | 8 |
| Blackwell (SM 12.0) | 8 | 4096 | 3 |

Packed CUDA adds the stored FP32 or activation-typed bias after reduction and before rounding in eager execution and graph replay. The packed kernel for four-value code vectors accumulates BF16 activations in FP64 through the bias addition. CUDA also keeps exceptional finite FP16 codebook sums wide when they exceed the FP16 coefficient range. Prepared layers can validate packed values on the CUDA stream during both packed decode and dense prefill. Direct native calls validate synchronously by default. Replacing or mutating an index or permutation tensor returns the layer to synchronous validation until it is prepared again. For BF16 activations over FP16 codebooks, dense CUDA prefill rounds the FP32 reconstruction directly to BF16. If the rounding target or activation is FP16 and the range check fails, prefill keeps overflowing finite coefficients in FP32 while preserving ordinary rounding for the others. Dense prefill passes the stored bias to the reduction at its original precision. [Packed kernel](https://github.com/ModelCloud/GPTQModel/blob/b6018b0852c6863a74dc341159e9f6f7a7b30e9f/gptqmodel_ext/vptq/vptq_kernel.cu) · [CUDA decode validation](https://github.com/ModelCloud/GPTQModel/blob/b6018b0852c6863a74dc341159e9f6f7a7b30e9f/docs/vptq.md#cuda-decode-validation) · [Dense CUDA prefill](https://github.com/ModelCloud/GPTQModel/blob/b6018b0852c6863a74dc341159e9f6f7a7b30e9f/docs/vptq.md#dense-cuda-prefill-validation-and-bias)

The fused route reads packed indices/codebooks without first materializing a persistent full weight. The larger-row route temporarily reconstructs a dense weight once for that forward so GEMM can reuse it across rows. It does **not** cache the dense result between calls. Do not describe the backend as fused for every batch size or as uniformly avoiding temporary dense allocations.

`VPTQ_CUDA` is a CUDA backend, not a declared ROCm backend. On other accelerators use `VPTQ_TORCH` where the required Torch operations are available. The VPTQ Python contract does not specify a QQQ/Marlin-style minimum `sm_80` capability check; a working target-compatible build of the native extension is still required.

### Native extension and diagnostics

`gptqmodel/utils/vptq_cuda.py` defines `TorchOpsJitExtension` named `gptqmodel_vptq_ops`, namespace `gptqmodel_vptq`, with required operations `vptq_dequantize` and `vptq_linear`. Its native sources are `gptqmodel_ext/vptq/vptq.cpp` and `vptq_kernel.cu`. The central registry exposes `vptq` with `vptq_cuda` as an alias.

The helper and registry build gates require an available **NVIDIA CUDA** device, not merely Torch's CUDA-facing device namespace. On ROCm or CPU-only hosts, runtime checks and prewarming return `False` without trying a native build; direct registry loading reports an unsupported-host error. Use `BACKEND.VPTQ_TORCH` for portable inference.

```python
def clear_vptq_extension_cache() -> None:
    ...
def vptq_cuda_runtime_available() -> bool:
    ...
def vptq_cuda_runtime_error() -> str:
    ...
def prewarm_vptq_extension() -> bool:
    ...
```

| Function/control | Behavior |
| --- | --- |
| `vptq_cuda_runtime_available()` | Returns `False` on ROCm or without an available NVIDIA CUDA device; otherwise asks the extension registry |
| `vptq_cuda_runtime_error()` | Reports that NVIDIA CUDA is required on ROCm/CPU-only hosts, empty string when available, or the registry/runtime diagnostic |
| `prewarm_vptq_extension()` | Returns `False` on ROCm or without NVIDIA CUDA; otherwise loads registry extension `vptq` and returns its status |
| `clear_vptq_extension_cache()` | Clears the extension helper's cache |
| `GPTQMODEL_VPTQ_BUILD_ROOT` | Overrides build location |
| `GPTQMODEL_VPTQ_FORCE_REBUILD` | Force-rebuild control |
| `GPTQMODEL_EXT_VERBOSE` | Verbose extension build output |

The operation wrappers `vptq_cuda_dequantize()` and `vptq_cuda_linear()` forward packed state plus keyword-only layout dimensions to the central registry. A representative source signature is:

<details>
<summary>Developer API signatures (not a runnable example)</summary>

```python
def vptq_cuda_linear(
    x,
    indices,
    centroids,
    res_centroids,
    outlier_indices,
    outlier_centroids,
    inverse_perm,
    weight_scale,
    weight_bias,
    bias,
    *,
    group_size: int,
    in_features: int,
    out_features: int,
    vector_len: int,
    outlier_size: int,
    outlier_vector_len: int,
    num_centroids: int,
    num_res_centroids: int,
    index_bits: int,
    res_bits: int,
    norm_dim: int,
):
    ...
```

</details>

These are internal kernel wrappers, not codebook-learning APIs. The CUDA entry points check tensor placement, contiguity, sizes, dtypes, and required tensor pairs. They also check inverse-permutation and codebook index ranges, including bounds for outlier and packed residual indices. During CUDA graph capture, value checks use assertions on the CUDA stream. Use the quantized module for ordinary inference. [Native CUDA validation](https://github.com/ModelCloud/GPTQModel/blob/b6018b0852c6863a74dc341159e9f6f7a7b30e9f/gptqmodel_ext/vptq/vptq_kernel.cu)

The repository's dependency baseline is Python `>=3.11` and PyTorch `>=2.15.0`. Portable VPTQ does not require the native CUDA extension; CUDA inference additionally requires an appropriate compiler/toolkit, Ninja, and a successfully built/loaded extension. Refer to [Installation and Quickstart](Installation-and-Quickstart) for the supported installation procedure.

### Apple Silicon Metal execution

The internal converter can transfer packed `int32` indices, the main codebooks, and any residual, outlier, normalization, and input-permutation state to `MlxVPTQLinear`.

With FP16 main centroids and 1–48 flattened activation rows, the layer automatically uses fused Metal GEMV. The kernel reads packed indices and codebook values during FP32 accumulation, including any residual and outlier contributions. Calls with 49 or more rows or another main centroid dtype reconstruct a temporary weight matrix for MLX matmul. Both paths return the input activation dtype (FP16, BF16, or FP32). [Dispatch](https://github.com/ModelCloud/GPTQModel/blob/b6018b0852c6863a74dc341159e9f6f7a7b30e9f/gptqmodel/nn_modules/qlinear/mlx_vptq.py) · [Packed kernel](https://github.com/ModelCloud/GPTQModel/blob/b6018b0852c6863a74dc341159e9f6f7a7b30e9f/gptqmodel/quantization/mlx_vptq.py)

For `GPTQModel.load()`, select `BACKEND.VPTQ_TORCH` on CPU or `BACKEND.VPTQ_CUDA` on compatible NVIDIA hardware. The public MLX converter's format allowlist excludes `FORMAT.VPTQ`. [MLX checkpoint converter](https://github.com/ModelCloud/GPTQModel/blob/b6018b0852c6863a74dc341159e9f6f7a7b30e9f/gptqmodel/utils/mlx.py)

## Checkpoint compatibility and limitations

| Concern | Current behavior |
| --- | --- |
| Torch versus CUDA | Same `FORMAT.VPTQ`; choose the runtime at load time |
| Configuration persistence | VPTQ serializes its vector/centroid/group/k-means/normalization/permutation/block/damping fields so the layer can reconstruct the same layout |
| Generic GPTQ loaders | Not compatible: these are codebooks and indices, not GPTQ scalar `qweight/qzeros/scales` |
| External VPTQ checkpoints | A compatible per-row index bitstream alone does not establish complete checkpoint compatibility; use the layout and metadata expected by GPT-QModel |
| Stock Transformers/vLLM/SGLang | The repository guide does not expose these as supported VPTQ checkpoint runtimes; load through GPT-QModel's VPTQ backends |
| Mid-quantization checkpoint/resume | Not available for the VPTQ processor chain; it is absent from the supported checkpoint adapter chains |
| Dynamic mixed recipes | Nonempty per-layer overrides rejected; configure codebooks globally or use supported layer exclusion |
| Training | Not supported by either VPTQ kernel contract; adapter application at inference is separate |

The implementation has no separate persistent Hessian-file requirement or external VPTQ calibration phase. Normal model saving after a completed quantization is supported; that is different from resuming an interrupted quantization run.

### Export a VPTQ checkpoint to dense weights

Call the checkpoint dequantizer with your local VPTQ checkpoint directory and a new destination:

```python
from gptqmodel.utils.model_dequant import dequantize_model

dequantize_model("/models/vptq", "/models/dense")
```

VPTQ saves include `vptq_weight_shapes.json` with each quantized projection's logical dimensions and its dense orientation when transposed. The converter requires this sidecar because the packed vector indices include padding. If an older checkpoint lacks it, load and re-save the VPTQ checkpoint with a version that writes it before exporting. The converter reconstructs the weights from the codebooks and indices, keeps the bias, and writes dense safetensors without the quantization metadata. [Dense export options](Packing-Formats-and-Compatibility#conversion-and-migration-paths) · [VPTQ decoder for export](https://github.com/ModelCloud/GPTQModel/blob/b6018b0852c6863a74dc341159e9f6f7a7b30e9f/gptqmodel/utils/model_dequant.py)

## Validation and benchmarking tools

`docs/vptq.md` is the repository-local companion guide. It covers the same algorithm/configuration, recipes, module restrictions, backend dispatch, and checkpoint limitations, and documents two benchmark entry points:

| Script | Purpose |
| --- | --- |
| `scripts/benchmark_vptq_cuda.py` | Compare dispatch, direct fused native inference, native reconstruction plus GEMM, and portable Torch on identical layer state/activations |
| `scripts/benchmark_vptq.py` | Model-level dense/VPTQ/GPTQ comparison, including perplexity and optional ARC/speed measurements |
| `tests/test_vptq.py` | Independent quantization/index-layout oracles and runtime coverage |

For a CUDA checkpoint/backend comparison:

```bash
python scripts/benchmark_vptq_cuda.py /path/to/checkpoint --dtype float16
```

For seeded synthetic packed layers without a model download:

```bash
python scripts/benchmark_vptq_cuda.py \
  --synthetic \
  --shapes 2048x2048,4096x4096 \
  --batch-sizes 1,8,32,128 \
  --dtype bfloat16 \
  --output ./vptq-backend-bf16.json
```

The script reports synchronized GPU-event timing and wall-clock latency, including median/minimum/p90 by layer and row count. Run FP16 and BF16 separately when comparing those deployment dtypes; retain the same codebook/activation state for backend comparisons. Synthetic performance is not a model-quality result. For model quality and baseline methodology, see [Evaluation](Evaluation).

## Pitfalls and edge cases

| Problem | Explanation/action |
| --- | --- |
| Setting only `bits` does not change compression | Choose vector length and centroid counts; `bits` is derived |
| Actual checkpoint is larger than the nominal rate | Include centroid tables, outlier indices, padding, normalization, and bias in storage accounting |
| `group_num` plus `group_size` fails | Set only one; leave the other `-1` |
| Outliers unexpectedly consume extra channels | Explicit group count with enabled outliers moves remainder columns into the outlier group |
| Nondivisible width creates a remainder | Without outliers, the final main group is padded and trimmed; no implicit outlier codebook is invented |
| Packing reports a missing codebook despite `group_num <= in_features` | Explicit group count without outliers can leave an empty trailing group after width rounding; use positive `group_size` or satisfy the [nonempty-group invariant](#group-count-edge-case) |
| Outlier residual configuration fails | Keep `num_res_centroids[0] = -1` |
| `nn.Conv1d`/`nn.Conv2d` fails | Only linear and Transformers `Conv1D` module semantics are supported |
| Cholesky factorization fails | Increase VPTQ `percdamp` or improve calibration coverage; inherited GPTQ damping controls are not its retry mechanism |
| Unvisited/rare MoE expert | Inspect counts, fallback stats, and exclusions; Hessian-free vector fallback differs from scalar RTN |
| CUDA path unexpectedly calls GEMM | Expected for more than four flattened rows or mismatched activation/codebook dtypes |
| CUDA device mismatch | Keep all packed state/metadata and activations on the same CUDA device |
| Portable inference uses substantial temporary memory | Check the flattened row count and [tiling conditions](#shared-contract-and-portable-torch). Prefill above 16 rows reconstructs the full weight |
| Codebook count exceeds training-vector count | Duplicate initial centroids preserve configured table size; overhead can dominate small layers |
| Attempting interrupted-run resume | VPTQ does not implement the quantization checkpoint adapter chain |

## Source files

Configuration and backend behavior were checked against [`b6018b085`](https://github.com/ModelCloud/GPTQModel/tree/b6018b0852c6863a74dc341159e9f6f7a7b30e9f/). Source citations use that implementation revision; they do not establish current hardware benchmark qualification. Key source paths:

| Path | Responsibility |
| --- | --- |
| `gptqmodel/quantization/config.py` | `VPTQConfig`, derived bit labels, method/format values, validation and persistence |
| `gptqmodel/quantization/vptq.py` | `VPTQ`, `VPTQQuantResult`, Hessian collection, weighted k-means, error compensation, loss |
| `gptqmodel/looper/vptq_processor.py` | Calibration, quantization/replay, packed-module replacement |
| `gptqmodel/looper/stage_subset.py` | Calibration coverage and uncovered-module policy |
| `gptqmodel/nn_modules/qlinear/vptq_torch.py` | `VPTQLinear`, codebook/index state, pack/load/dequantize/Torch inference |
| `gptqmodel/nn_modules/qlinear/vptq_cuda.py` | `VPTQCudaLinear`, small-row fused/native-GEMM dispatch |
| `gptqmodel/utils/vptq.py` | Index packing/unpacking, bit counts, input grouping and outlier helpers |
| `gptqmodel/utils/vptq_cuda.py` | Extension definition, diagnostics, native operation wrappers |
| `gptqmodel_ext/vptq/vptq.cpp`, `vptq_kernel.cu`, `vptq.h` | Native operation registration, validation, dequantization, and linear kernels |
| `gptqmodel/extension.py` | Extension registry and `vptq_cuda` alias |
| `gptqmodel/utils/backend.py`, `gptqmodel/utils/importer.py` | Backend names, alias normalization, kernel selection |
| `gptqmodel/models/base.py` | VPTQ processor dispatch and quantization entry point |
| `gptqmodel/looper/gptq_checkpoint.py` | Supported mid-quantization checkpoint processor chains |
| `docs/vptq.md` | Repository guide and recipes |
| `scripts/benchmark_vptq.py`, `scripts/benchmark_vptq_cuda.py` | Quality and backend benchmarks |
| `tests/test_vptq.py` | Reference/oracle and integration coverage |
| `pyproject.toml`, `requirements.txt` | Dependency baseline |

## See also

- [What Is Quantization](What-Is-Quantization)
- [GPTQ](GPTQ)
- [QQQ](QQQ)
- [QuantizeConfig Reference](QuantizeConfig-Reference)
- [Quantization Lifecycle](Quantization-Lifecycle)
- [Looper Processors](Looper-Processors)
- [Inference Backends](Inference-Backends)
- [Kernel Backends Reference](Kernel-Backends-Reference)
- [Packing Formats and Compatibility](Packing-Formats-and-Compatibility)
- [Memory Offload and Multi-GPU](Memory-Offload-and-Multi-GPU)
- [EoRA](EoRA)
- [Evaluation](Evaluation)
- [Developer Guide](Developer-Guide)
- [Troubleshooting and FAQ](Troubleshooting-and-FAQ)
