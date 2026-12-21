# 🧰 BitsAndBytes: FP4, NF4, and INT8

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

<a id="bitsandbytes"></a>

## Overview

BitsAndBytes is a practical way to pack model weights without collecting an activation-calibration corpus. This guide is for readers choosing between four-bit FP4/NF4 and rowwise INT8, creating a checkpoint, or checking whether an existing one will load.

GPT-QModel supports BitsAndBytes weight-only checkpoints with four-bit **FP4** or **NF4** weights and eight-bit **INT8** weights. `BitsAndBytesConfig` selects the quantization representation; `BACKEND.BITSANDBYTES` executes it through the BitsAndBytes package on supported CPU, NVIDIA CUDA, or AMD ROCm installations. The kernel explicitly declares AMD support as `DEVICE.ROCM`; HIP tensors still use Torch's `cuda` device namespace. Apple Silicon has a separate packed MLX execution route.

This is a distinct quantization method, not a four-bit GPTQ packing variant. Its codebooks, block maxima, nested statistics, and state tensors must stay together. A nominal bit width alone does not identify a compatible checkpoint.

This page describes [source revision 6d710de9d](https://github.com/ModelCloud/GPTQModel/tree/6d710de9d71c73f0af4bfb7618805b55b7ebcc3f). GPT-QModel's `BitsAndBytesConfig` is its own configuration class; it is not `transformers.BitsAndBytesConfig` and does not accept an interchangeable set of constructor arguments.

### 🧭 Choose and understand

| Choose this when… | Consider another path when… |
| --- | --- |
| You want a calibration-free four-bit checkpoint with a named codebook | You want a calibration-driven weight solve: compare [GPTQ](GPTQ), [AWQ](AWQ), or [MACaQ](MACaQ) |
| NF4 matches the representation you intend to evaluate | You expected NF4 by default: explicitly set `format="nf4"`; the public four-bit default is **FP4** |
| You want rowwise INT8 weights instead of four-bit codebook weights | You need all LLM.int8 outlier-routing options; this implementation does not expose them |
| Your producing library/checkpoint uses the documented GPT-QModel state schema | You only know it is “a BNB checkpoint”: [check compatibility](#hfhub-checkpoint-loading-and-compatibility-boundaries) first |
| You want inference through a supported BNB build or packed Apple Silicon MLX route | You need adapters or training in this backend; neither is declared supported |

> **Three different FP4s:** BitsAndBytes `fp4`, NVIDIA NVFP4, and OCP MXFP4 use different code/scale/layout contracts. Four bits per value does not make them interchangeable. See [Dtypes and Formats](Dtypes-and-Formats).

**Read in three passes:** [install and use](#installation-and-backend-requirements) → [understand codebooks and scales](#concepts) → [tune the config](#configuration-reference). Compare alternatives in [Choosing a Method and Dtype](Choosing-a-Method-and-Dtype).

<!-- workflow:start -->
## Workflow at a glance

![Persist the state that each BnB format needs. Four-bit codebooks and rowwise INT8 have different checkpoint contracts.](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/bitsandbytes.svg)

**Reading the diagram:** The packing lanes are alternatives and do not consume calibration data. block_size is not GPTQ group_size; INT8 does not use FP4/NF4 codebook state.

<details>
<summary>Text version of the workflow</summary>

- **FP4 or NF4 packing:** Choose codebook and block → Quantize weight blocks → Persist four-bit state.
- **INT8 packing:** Select rowwise INT8 → Scale and round rows → Persist INT8 state.
- **Checkpoint loading:** Validate format metadata → Restore packed payload → Select a valid runtime.

</details>

[Open full-size SVG](https://raw.githubusercontent.com/wiki/ModelCloud/GPTQModel/assets/diagrams/bitsandbytes.svg)
<!-- workflow:end -->

## 🚀 Use it

### Installation and backend requirements

| Path | Requirements and advertised contract |
|---|---|
| Project Python requirement | `>=3.11` |
| Optional Transformers parity tests | `transformers[chat-template]>=5.26.0` in `requirements/test.txt` |
| Project extra | `pip install 'gptqmodel[bitsandbytes]'`; the pinned metadata declares `bitsandbytes>=0.50.2` |
| Torch kernel import gate | Accepts BitsAndBytes `>=0.49.0`; the source error hint recommends a recent `0.49.x`, for example `>=0.49.3` |
| Torch runtime | CPU, NVIDIA CUDA, or AMD ROCm through HIP with a compatible BitsAndBytes build; FP16/BF16/FP32 compute declarations; no automatic padding, no training support, no adapters |
| CPU packed four-bit optimization | Explicit opt-in, available BNB private packing helpers, AVX512-BF16 support, BF16 compute, compatible row/weight/thread geometry, and accuracy gate |
| MLX runtime | Apple Silicon (`Darwin`, `arm64`), Metal, `mlx`, and `mlx_lm`; install `gptqmodel[mlx]` |
| MLX extra versions | `mlx>=0.32.4` and `mlx_lm>=0.32.2` |

The package-extra minimum and the kernel's internal compatibility floor are deliberately reported separately. A class declaring CPU/CUDA/ROCm and all platforms does not guarantee that every upstream BitsAndBytes build implements every device/dtype/operation. ROCm uses the CUDA-facing device namespace and the same `BACKEND.BITSANDBYTES`, not a separate backend name. The fused RDNA4 path still needs a working BitsAndBytes installation for packing and state handling; verify upstream HIP wheel/build support.

The MLX checkpoint holder inherits BitsAndBytes state handling and quantization machinery. Installing MLX alone is not a guarantee that the BitsAndBytes dependency can be omitted from the checkpoint setup path.

### Usage

**Before you start:** install the matching extra, choose an unquantized supported HF source model, and confirm that the BNB build supports your device. These examples use local model directories; replace them with your own. No calibration corpus is required. Save the complete config and quantization state together.

#### Quantize, save, and reload an HF model

```python
from gptqmodel import GPTQModel
from gptqmodel.quantization import BitsAndBytesConfig
from gptqmodel.utils.backend import BACKEND

config = BitsAndBytesConfig(
    bits=4,
    format="nf4",
    block_size=64,
    compress_statistics=True,
)

model = GPTQModel.load("/models/source-hf", quantize_config=config)
model.quantize(backend=BACKEND.BITSANDBYTES)
model.save("/models/bnb-nf4")

loaded = GPTQModel.load(
    "/models/bnb-nf4",
    backend=BACKEND.BITSANDBYTES,
)
```

The source must be an unquantized, supported HF model. This method uses the weight-only lifecycle, not GPTQ Hessian/error-feedback quantization. Call `quantize()` without calibration; a supplied calibration dataset is ignored. Configured preprocessing is planned without forward passes, and optional smoothing acts on weight blocks. This lifecycle rejects adapter/EoRA generation, GPTAQ, and FOEM rather than adding a calibration pass for them.

For rowwise INT8, replace the config with:

```python
config = BitsAndBytesConfig(bits=8, format="int8")
```

For an already packed, compatible checkpoint on Apple Silicon:

```python
model = GPTQModel.load("/models/bnb-nf4", backend=BACKEND.MLX)
```

MLX additionally validates model/module compatibility and Metal availability. It is not selected by setting a BNB compute dtype to `mps`.

#### HF/Hub checkpoint loading and compatibility boundaries

`GPTQModel.load(...)` recognizes supported quantization metadata, including the `bitsandbytes` method, and dispatches to the quantized loader. The loader restricts `FORMAT.BITSANDBYTES` to `AUTO`, `BITSANDBYTES`, or `MLX`; `AUTO` becomes `BITSANDBYTES`.

GPT-QModel's saved `quant_method="bitsandbytes"` layout is distinct from HF's own BitsAndBytes checkpoints. Transformers 5 registers only `bitsandbytes_4bit`/`bitsandbytes_8bit`, so the plain name is listed in `REFUSED_HF_QUANT_METHODS`. GPT-QModel no longer installs a Transformers guard for it: load GPT-QModel's layout with `GPTQModel.load()`, and expect the writer's save-time `hf_compat_warnings` entry to say so. Adding HF `load_in_4bit`/`load_in_8bit` flags does not translate a GPT-QModel checkpoint's `weight_scb`/`weight_absmax`/`weight_quant_map` tensors. See [GPT-QModel-only methods](HuggingFace-Integration#gpt-qmodel-only-quant_method-names).

Hub location does not define a storage schema. The reviewed GPT-QModel kernels consume the following module-local state:

| Representation | Required/potential state keys under a module prefix |
|---|---|
| Four-bit codes | `weight` |
| Four-bit state | `weight_absmax`, `weight_quant_map`, `weight_quant_state` |
| Compressed four-bit statistics | `weight_nested_absmax`, `weight_nested_quant_map`, plus packed metadata for the offset/nested state |
| Eight-bit codes/scales | `weight`, `weight_scb` |
| Bias, where present | `bias` |

The helper `_packed_state_key_to_buffer_name(...)` maps BitsAndBytes' `QuantState.as_dict(packed=True)` keys into these buffers: `quant_state.bitsandbytes__<format>` becomes `weight_quant_state`, and the scale/map entries become their corresponding `weight_*` buffers. `_quant_state_payload()` reconstructs the dictionary for `QuantState.from_dict(...)` on the current device.

| Buffer/schema detail | Source behavior |
|---|---|
| Four-bit buffer shapes/dtypes | `_buffer_spec_4bit(...)` quantizes a CPU zero template and uses the installed BNB `QuantState.as_dict(packed=True)` schema; do not hard-code the packed metadata length |
| INT8 `weight` | `(out_features, in_features)`, `torch.int8` |
| INT8 `weight_scb` | `(out_features,)`, `torch.float32` |
| Optional `bias` | `(out_features,)`. NF4 and FP4 preserve the source/checkpoint dtype. INT8 uses FP32. |

Four-bit schema allocation therefore has a temporary dense CPU template of the layer's weight shape. Packed checkpoint storage does not imply that layer construction has no dense temporary allocation.

Four-bit inference uses a wide reduction when the saved bias cannot narrow exactly to the compute dtype. It adds the saved bias before converting the result to the activation dtype. [BitsAndBytes bias handling](https://github.com/ModelCloud/GPTQModel/blob/6d710de9d71c73f0af4bfb7618805b55b7ebcc3f/gptqmodel/nn_modules/qlinear/bitsandbytes.py)

`_load_from_state_dict(...)` resizes the packed quant-state buffer to the serialized tensor shape, restores canonical CPU packing state before loading, and resets the CPU-packing-disabled flag. `post_init()` force-rebuilds four-bit `QuantState`; normal inference also refreshes it when required. `_save_to_state_dict(...)` restores the canonical packed layout before serialization. Private CPU execution packing is not the checkpoint representation.

The public `GPTQModel.load(...)` path also sizes `weight_quant_state` from the checkpoint before the checkpoint loader assigns buffers: its serialized JSON-byte length can differ from the constructor template, including with compressed statistics. After loading, all five four-bit state buffers listed above are restored from the checkpoint at their stored dtypes, keeping FP32 floating statistics/maps and byte metadata intact even when model compute uses FP16 or BF16. This prevents shape-mismatch reloads and single-token `gemm_4bit` failures caused by narrowed `absmax`; changing compute dtype does not authorize casting the saved quantization state. See the [checkpoint loader](https://github.com/ModelCloud/GPTQModel/blob/6d710de9d71c73f0af4bfb7618805b55b7ebcc3f/gptqmodel/utils/model.py) and [public reload regressions](https://github.com/ModelCloud/GPTQModel/blob/6d710de9d71c73f0af4bfb7618805b55b7ebcc3f/tests/test_bitsandbytes.py).

**Do not assume arbitrary Transformers BNB checkpoints are directly interchangeable.** Recognition of `quant_method="bitsandbytes"` is metadata recognition, not a generic translation of all Transformers `load_in_4bit`/`load_in_8bit` arguments, BNB config keys, or alternative tensor-key layouts. The verified GPT-QModel loader/state-dict path expects the schema above. Incompatible external checkpoints require a schema-aware conversion or loading/dequantization in their producing library first; changing metadata alone does not convert packed state.

#### Dequantization to dense HF safetensors

`gptqmodel/utils/model_dequant.py` detects this schema through `weight_quant_state` or `weight_scb`. `convert_bitsandbytes_shard(...)` reconstructs four-bit `QuantState` and calls `bnb.functional.dequantize_4bit`, or calls `int8_vectorwise_dequant` for eight-bit weights. Auxiliary state tensors are dropped from the dense output.

The file-oriented conversion entry point is:

```python
def dequantize_model(
    model_path: Path | str,
    output_path: Path | str,
    *,
    target_dtype: torch.dtype = torch.bfloat16,
    device: Optional[str] = None,
    resume: bool = False,
) -> None:
    ...
```

Convert a local BitsAndBytes checkpoint to a dense Transformers directory:

```python
from gptqmodel.utils.model_dequant import dequantize_model

dequantize_model("/models/bnb-nf4", "/models/bnb-dense")
```

The input must have config metadata and safetensors shards. Use a [separate output directory](Packing-Formats-and-Compatibility#conversion-and-migration-paths): it may not overlap the source, and it may already exist only with `resume=True`. Decoding packed 4-bit or 8-bit weights requires the optional `bitsandbytes` package; copying dense or ignored layers alone does not import it. The explicit GPU device path requires CUDA. With no `target_dtype`, the model-level converter resolves the source checkpoint's floating dtype and falls back to BF16. The result reconstructs quantized weights at that dtype; it does not recover the original pre-quantization weights. `GPTQModel.export()` has been removed; use `dequantize_model()` directly.

## 🧠 Go deeper

### Concepts

| Identifier | Value | Meaning |
|---|---|---|
| `METHOD.BITSANDBYTES` | `"bitsandbytes"` | Weight-only quantization method |
| `FORMAT.BITSANDBYTES` | `"bitsandbytes"` | Checkpoint family used for loader/kernel selection |
| Config `format` | `"fp4"`, `"nf4"`, or `"int8"` | Concrete weight representation, constrained by `bits` |
| `BACKEND.BITSANDBYTES` | `"bitsandbytes"` | BitsAndBytes-based Torch runtime |
| `BACKEND.MLX` | `"mlx"` | Packed Apple Silicon runtime after compatible state transfer |

`format="bitsandbytes"` is a family/default request; it normalizes to `fp4` at four bits or `int8` at eight bits. It is not a fourth numerical representation.

#### Formats, scales, and block sizes

| Bits | Format | Quantized representation | Scale granularity |
|---:|---|---|---|
| 4 | `fp4` | Two four-bit codebook indices per byte | Absolute maximum per flat block |
| 4 | `nf4` | Two indices per byte into the NF4 codebook | Absolute maximum per flat block |
| 8 | `int8` | Signed INT8 row codes with `weight_scb` | One absolute maximum per output row |

NF4 and FP4 have different nonlinear codebooks and are not interchangeable. INT8 is the direct vectorwise path with no outlier-column routing in this implementation; it is not a promise to reproduce every LLM.int8 mixed-precision configuration. Its rank-2 native quantization/matmul kernels receive flattened activation rows, then restore all leading dimensions: `[batch, sequence, K]` produces `[batch, sequence, N]` for FP16, BF16 and FP32 activations, rather than reducing the wrong scale axis for batched inputs.

Supported `block_size` values are **32, 64, 128, 256, 512, 1024, 2048, 4096**, with default **64**. This controls four-bit block quantization, not GPTQ `group_size`. The INT8 packer uses row-wise scales instead of these four-bit blocks. `compress_statistics` controls nested four-bit scale quantization; it is not an INT8 weight-compression switch.

Four-bit reconstruction is conceptually `codebook[code] * block_absmax`. The exact codebook, state dtype, nested offset/scales, and implementation rounding matter. Eight-bit reconstruction in the Torch helper is:

```python
weight.to(torch.float32) * (weight_scb.to(torch.float32) / 127.0).unsqueeze(1)
```

#### 🔬 What the codes represent

For a four-bit weight block $b$, let $a_b=\max_{j\in b}|w_j|$ and let $C$ be the chosen 16-entry FP4 or NF4 codebook. Ignoring floating-point edge cases, packing chooses a code near the normalized value,

$$
q_j\approx\operatorname*{arg\,min}_{c\in\{0,\ldots,15\}}
\left|w_j/a_b-C_c\right|,\qquad
\widehat{w}_j=\widehat{a}_b\,C_{q_j}.
$$

The saved scale is $\widehat{a}_b$: with compressed statistics, the maxima themselves are quantized and reconstructed from nested state. Codebook, scale state, offset, and shape therefore belong to the weight representation. Changing the format string after saving cannot transform the codes.

NF4's uneven levels are motivated by normally distributed weights; that motivation does not guarantee that NF4 beats FP4 for your model. FP4 uses a different floating-point-derived codebook. The [QLoRA paper](https://arxiv.org/abs/2305.14314) explains NormalFloat and double quantization; the [public Metal implementation](https://github.com/ModelCloud/GPTQModel/blob/6d710de9d71c73f0af4bfb7618805b55b7ebcc3f/gptqmodel/quantization/mlx_bitsandbytes.py) contains the actual codebooks and rounding rules used by that path.

For rowwise INT8, each output row $i$ has maximum $a_i$, signed codes approximately $q_{ij}=\operatorname{round}(127w_{ij}/a_i)$, and reconstruction $\widehat{w}_{ij}=q_{ij}a_i/127$. Zero rows use the implementation's zero handling. This is a different scale granularity and representation from FP4/NF4. In the standard Torch INT8 forward, activations are quantized too; the weight-only lifecycle describes how the checkpoint is produced, not every runtime's arithmetic.

### Configuration reference

The method-specific dataclass fields are copied below. The class also inherits general model/preprocessing options; this is not the complete generated constructor.

```python
@dataclass
class BitsAndBytesConfig(PreProcessorConfig):
    bits: int = field(default=4, metadata={"choices": [4, 8]})
    method: METHOD = field(default=METHOD.BITSANDBYTES)
    format: Optional[str] = field(default=None)
    group_size: int = field(default=-1)
    desc_act: Optional[bool] = field(default=False)
    sym: bool = field(default=True)
    block_size: int = field(default=64)
    compress_statistics: bool = field(default=True)
```

| Parameter | Default | Normalization and validation |
|---|---|---|
| `bits` | `4` | Only 4 or 8 |
| `method` | `METHOD.BITSANDBYTES` | Any different method is rejected |
| `format` | `None` | Four bits defaults to `fp4`; eight bits defaults to `int8` |
| `block_size` | `64` | `None` becomes 64; coerced with `int()` and checked against the supported set |
| `compress_statistics` | `True` | Direct construction and dynamic rules require an actual bool; factory/checkpoint compatibility paths still coerce with `bool()` |
| `group_size` | `-1` | Forced to `-1` after base initialization; not used as a BNB block size |
| `desc_act` | `False` | Forced to `False`; GPTQ activation ordering is not used |
| `sym` | `True` | Forced to `True`; this config convention does not make FP4/NF4 uniform integer quantization |
| `dynamic` | Inherited | Per-module overrides validated for BitsAndBytes constraints |

| API/helper | Behavior |
|---|---|
| `_normalize_bitsandbytes_format(value: Optional[str], *, bits: Optional[int] = None) -> str` | Strips/lowercases format, replaces hyphens with underscores, and validates the representation against the bit width |
| `_normalize_bitsandbytes_block_size(value: Optional[int]) -> int` | Default/coercion/set-membership validation |
| `allowed_quant_methods()` | `(METHOD.BITSANDBYTES,)` |
| `supported_export_formats()` | `(FORMAT.BITSANDBYTES,)` |
| `uses_weight_only_lifecycle()` | `True` |
| `quant_linear_init_kwargs()` | Passes `format`, `block_size`, `compress_statistics` to the linear implementation |
| `_update_output_payload(...)` | Serializes normalized format, block size, and compression into checkpoint configuration |

Configuration serialization must preserve the concrete format, not just the `bitsandbytes` family name. A four-bit checkpoint cannot be interpreted as NF4 by changing only a filename or loader option.

#### Normalization examples

```python
from gptqmodel.quantization import BitsAndBytesConfig

default_four_bit = BitsAndBytesConfig()
assert default_four_bit.format == "fp4"
assert default_four_bit.block_size == 64
assert default_four_bit.compress_statistics is True

nf4 = BitsAndBytesConfig(
    bits=4,
    format=" NF4 ",
    block_size=64,
    compress_statistics=True,
)
assert nf4.format == "nf4"

int8 = BitsAndBytesConfig(bits=8)
assert int8.format == "int8"
```

Four-bit `format="int8"`, eight-bit `format="nf4"`/`"fp4"`, unsupported widths, unsupported block sizes, and unknown format strings raise `ValueError`. An empty format or the family token requests the width's default. Direct construction checks bool-annotated fields; `BitsAndBytesConfig(compress_statistics="False")` raises `TypeError` rather than enabling the option. Dynamic rules also reject string/integer boolean stand-ins, including through `bnb_compress_statistics`. The `QuantizeConfig(method="bitsandbytes", ...)` factory, checkpoint loader, and legacy property setters still bool-coerce top-level `compress_statistics`, where nonempty strings are true. Always use actual booleans. See [config validation](QuantizeConfig-Reference#factory-dispatch-and-compatibility).

#### Legacy aliases

| Legacy key/property | Canonical field | Normalization |
|---|---|---|
| `bnb_quant_type` | `format` | Width-aware format normalizer |
| `bnb_block_size` | `block_size` | Block-size normalizer |
| `bnb_compress_statistics` | `compress_statistics` | Legacy top-level coercion; dynamic rules require a real bool |

When loading checkpoint JSON, each canonical field takes precedence over its legacy alias in either key order. For example, a checkpoint with both `block_size=64` and `bnb_block_size=128` loads with `block_size=64`.

The config retains compatibility properties with these names and normalizes old serialized kwargs. Prefer canonical fields in new code. They do not imply support for every similarly named Transformers BNB option; in particular, do not substitute `quant_type=...` as an undocumented `BitsAndBytesConfig` constructor argument. The low-level packers call that concept `quant_type`; the public config calls it `format`.

#### Dynamic layer overrides

```python
config = BitsAndBytesConfig(
    bits=4,
    format="nf4",
    dynamic={
        r".*\.mlp\..*": {
            "bits": 8,
            "format": "int8",
        },
        r".*\.self_attn\..*": {
            "bits": 4,
            "format": "fp4",
            "block_size": 128,
            "compress_statistics": False,
        },
    },
)
```

Negative rules are ordered before positive rules. A dynamic entry may use the legacy format/block/compression aliases, which normalize to canonical keys and are removed from the rule; new entries should use canonical names. Each layer's effective width and format must agree. A bits-only override selects the new width's default subtype if the inherited subtype is incompatible; specify both when an explicit subtype is required.

Dynamic validation differs from top-level coercion: boolean overrides are checked before method normalization, including the legacy compression alias. A layer's `group_size` must be `-1` or `None`, `desc_act=True` is rejected, and explicit `sym` must be the actual boolean `True`. Bits must resolve to 4 or 8. Invalid overrides fail during config normalization rather than becoming arbitrary GPTQ-style parameters.

See [QuantizeConfig Reference](QuantizeConfig-Reference), [Quantization Lifecycle](Quantization-Lifecycle), and [Looper Processors](Looper-Processors) for inherited controls.

### Torch implementation internals

`BitsAndBytesLinear` extends `WeightOnlyQuantLinear`. The source packing signature is:

```python
def pack_original(
    self,
    linear: nn.Module,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    g_idx: torch.Tensor = None,
    smooth=None,
):
    ...
```

GPTQ `scales`, `zeros`, and `g_idx` are ignored. The packer obtains a two-dimensional weight matrix (including Conv/Transformers `Conv1D` layout handling), copies it to CPU, applies an optional smoother, and emits the selected BNB state.

| Path | Main calls and behavior |
|---|---|
| Four-bit packing | `bnb.functional.quantize_4bit(..., blocksize=..., compress_statistics=..., quant_type=..., quant_storage=torch.uint8)` |
| Four-bit inference | Eligible RDNA4 calls use fused Triton; other calls use `bnb.matmul_4bit(...)` with reconstructed `QuantState`. Input is cast to compute dtype and output restored to input dtype. |
| Eight-bit packing | Torch path converts source to FP32 and uses `_int8_vectorwise_quant_fp32`, retaining FP32 row maxima rather than overflowing BF16/FP32 through FP16. The separate large-weight MLX bridge retains its FP16 staging. Nonempty outlier-column routing is rejected. |
| Eight-bit inference | FP16 uses BNB's vectorwise quantizer; BF16/FP32 use `_int8_vectorwise_quant_fp32` without an FP16 intermediate. After `int8_linear_matmul`, **bias-free FP16** uses BNB's fused `int8_mm_dequant` epilogue below 2³¹ output elements. Other calls rescale and add any bias in FP32 before casting once to the input dtype. At 2³¹ output elements or more, this FP32 epilogue runs in row chunks for every dtype and bias case, avoiding the native size error that can terminate the process. |
| `dequantize_weight()` | BNB four-bit reconstruction or FP32 rowwise INT8 reconstruction for explicit consumers |

The explicit reconstruction method has the signature `def dequantize_weight(self) -> torch.Tensor:`. It returns contiguous `(out_features, in_features)` weights in the ordinary `nn.Linear.weight` orientation, unlike the transposed result of `GGUFTorchLinear.dequantize_weight(...)`. It accepts no `device` or `dtype` override. Four-bit reconstruction uses the saved BNB state; the INT8 helper reconstructs in FP32 on the weight device.

The fused four-bit Triton GEMM uses 64-bit activation and output row offsets. Long prefills no longer wrap those addresses once a flattened operand exceeds the signed 32-bit element range. Kernel eligibility and the checkpoint layout are unchanged.

The default INT8 inference route therefore quantizes activations too. A weight-only **checkpoint/lifecycle** does not imply that every inference backend uses floating-point activations throughout. Compare its arithmetic separately from a floating-activation dequantized-weight oracle.

Zero-row activations, including `(0, K)` and `(B, 0, K)`, return an empty `(..., out_features)` tensor before importing or launching native BitsAndBytes operations. This avoids the native INT8 zero-row error that can terminate the interpreter; it covers both 4-bit and 8-bit modules.

For CUDA-namespace INT8 execution with more than 16 flattened rows, shapes with `K % 4 == 0` and either `K % 16 != 0` or `N % 4 != 0` use temporary 512-feature weight tiles and FP32 Torch accumulation instead of the cuBLASLt IMMA path that rejects those shapes. Bias is added in FP32 before the final input-dtype cast. Aligned shapes and decode-sized batches retain native execution; `K % 4 != 0` remains handled by BitsAndBytes' own fallback. The tiled route uses floating activations and retains no dense weight cache, so its arithmetic differs from native INT8 activation quantization.

On the native INT8 path, FP16 activations with at least 2³¹ flattened elements are quantized in row chunks to stay within BitsAndBytes' signed 32-bit indexing limit. Each row gets the same INT8 codes and scale as an unchunked quantization. See the [INT8 implementation](https://github.com/ModelCloud/GPTQModel/blob/6d710de9d71c73f0af4bfb7618805b55b7ebcc3f/gptqmodel/nn_modules/qlinear/bitsandbytes.py).

The Torch INT8 path stores optional bias in FP32 during packing and load, and preserves it when the model moves to FP16 or BF16. When a native integer dot product uses the FP32 epilogue, it combines the activation and weight absolute maxima using mantissas and binary exponents. This avoids intermediate overflow when the scales differ greatly and the combined result is representable. It adds any bias in FP32 before casting to the input dtype. The same scaling applies when rows are chunked. On multi-GPU runs, the `torch.ldexp` step runs on the operand's GPU and restores the caller's current device afterward. [INT8 bias and epilogue](https://github.com/ModelCloud/GPTQModel/blob/6d710de9d71c73f0af4bfb7618805b55b7ebcc3f/gptqmodel/nn_modules/qlinear/bitsandbytes.py)

The FP32 row quantizer used for BF16 and FP32 operands normalizes each nonzero row by its absolute maximum before multiplying by 127. Torch weight decode divides the signed codes by 127 before applying `weight_scb`. These operation orders preserve representable subnormal values that would be lost if the row maximum were divided by 127 first. Zero rows still produce zero codes. [FP32 row quantization and decode](https://github.com/ModelCloud/GPTQModel/blob/6d710de9d71c73f0af4bfb7618805b55b7ebcc3f/gptqmodel/nn_modules/qlinear/bitsandbytes.py)

`BitsAndBytesLinear` declares `SUPPORTS_COMPILE_LEVEL=CUDAGRAPH`, `SUPPORTS_GRAPH_CAPTURE=True`, and `SUPPORTS_COMPILE=True`. When all selected kernels permit it, GPT-QModel lets Transformers compile static-cache generation according to the caller's generation settings. The native MLX BitsAndBytes path has a separate policy. See [kernel capabilities](Kernel-Backends-Reference#compile-and-cuda-graph-capabilities).

#### RDNA4 fused four-bit inference

For eligible compressed four-bit scale state on CUDA or ROCm, Triton expands the nested codes, block scales, and offset in one launch. The result is the FP32 scale vector used by the packed path. [Compressed scales](https://github.com/ModelCloud/GPTQModel/blob/6d710de9d71c73f0af4bfb7618805b55b7ebcc3f/gptqmodel/nn_modules/qlinear/bitsandbytes_triton.py)

`BitsAndBytesLinear` lazily imports `bitsandbytes_triton.py`. For NF4/FP4 on a registered RDNA4 device (`gfx120*`/`gfx125*`), **at least 16 flattened input rows** and FP16/BF16 compute enable the fused Triton GEMM by default. The kernel decodes packed codes inside each matmul tile and retains no dense weight matrix; compressed statistics are reconstructed as FP32 scale metadata. Smaller row counts, FP32 compute, CPU execution, active input-gradient requirements, an unavailable Triton import, and unregistered families keep the existing BitsAndBytes path. INT8 inference is unchanged.

The fused Triton GEMM and its dequantizer use the **global flattened weight index** to choose high/low nibbles. With odd input width, alternate rows start in the low nibble and continue in the following byte; those rows are no longer decoded as if every row began at a high nibble. The even-width fast path and NF4/FP4 checkpoint layout are unchanged.

Both helpers normalize non-contiguous packed bytes, reconstructed scales, and codebooks before dense-offset decoding. GEMM also normalizes activation rows and bias, so transposes, padded-row slices, and other strided views are interpreted by logical tensor values rather than storage gaps. A required contiguous copy is temporary; the saved format and fused-route eligibility are unchanged.

On NVIDIA Ada (RTX 4090 / SM 8.9), vendor CUDA kernels remain the default. `KernelConfig.bitsandbytes_triton=True` (default false) enables forced A/B use on a registered family, including Ada; it does **not** bypass the 16-row or compute-dtype gates. Setting this field to `False` does not disable the ROCm default. This changes inference dispatch, not the saved format or quantization recipe. See the source-pinned [RDNA4 measurements](https://github.com/ModelCloud/GPTQModel/blob/6d710de9d71c73f0af4bfb7618805b55b7ebcc3f/docs/rocm-rdna4.md) for tested hardware/shapes rather than treating a reported speedup as universal.

#### Optional CPU paths

| Control | Default and effect |
|---|---|
| `KernelConfig.bitsandbytes_cpu_packed` | Default off; `True` enables CPU packed four-bit attempts |
| `KernelConfig.bitsandbytes_cpu_int8_dense` | Default on under conservative geometry/feature gates; a false value disables it, but enabling it does not bypass those gates |

These are boolean [KernelConfig fields](QuantizeConfig-Reference#kernel-policy), not environment variables. Pass actual `True`/`False` values through the quantization config or `GPTQModel.load(..., kernel=...)`; strings and integers are rejected.

The typed execution config exposes the same controls as `gptqmodel.backend.BitsAndBytesConfig(cpu_packed=False, cpu_int8_dense=True, triton=False)`; pass it as `backend=`. This is distinct from `gptqmodel.quantization.BitsAndBytesConfig`, which selects the quantization recipe.

The four-bit optimization requires BF16 compute, CPU weights, compatible BitsAndBytes helpers, AVX512-BF16, output width divisible by 32, even input width divisible by the BNB block size, inference/no active input-or-bias gradient requirements, and row limits derived from matrix/thread geometry. Initial packed output is compared with canonical BNB output using relative L2 error `norm(packed - canonical) / norm(canonical)` at most `2e-3`; a zero reference norm requires exact equality, and nonfinite values fail. A packing/execution failure or accuracy failure restores canonical layout and disables that optimization for the module. This accuracy gate is not a global guarantee for every BNB computation or dtype.

At this source snapshot, `_cpu_packed_max_rows(...)` limits use the PyTorch intra-op thread count. Rows mean `x.numel() // in_features`, including flattened leading batch/sequence dimensions.

| Weight/thread condition, evaluated in order | Maximum rows |
|---|---:|
| At most one thread | 32 |
| At most `512 * 512` weight elements and at least four threads | 512 |
| At most `512 * 512` weight elements and two or three threads | 64 |
| Larger weights with more than one thread | 48 |

Exceeding these limits restores canonical BNB execution; setting the environment flag does not override them.

The CPU INT8 dense route is gated to 512×512 weights, 64–256 activation rows, BF16 compute, AVX512-BF16, and no active input gradient requirement. It reconstructs **temporary 512-feature tiles**, casts activation tiles to FP32, and accumulates the tiled Torch matmuls outside ambient autocast under `cpu_bf16x3_matmul`. It does not retain a dense weight cache between calls. Its arithmetic uses floating activations rather than the standard INT8-activation BNB path, so performance and numerical comparisons must identify which route ran.

### MLX quantization and inference

#### Metal quantization

The low-level quantizers in `quantization/mlx_bitsandbytes.py` are:

```python
def quantize_4bit_weight_mlx(weight, *, quant_type="nf4", block_size=64, compress_statistics=False):
    ...

def quantize_int8_weight_mlx(weight):
    ...
```

The low-level Metal four-bit helper defaults to **NF4 and uncompressed statistics**, while public `BitsAndBytesConfig()` defaults to **FP4 and compressed statistics**. Higher-level packing passes the selected config format explicitly.

Unlike the public format normalizer, this low-level helper requires the exact lowercase strings `"nf4"` or `"fp4"`; it does not normalize case or whitespace.

| Quantizer | Validation/output |
|---|---|
| Four-bit | Nonempty finite rank-two FP16/BF16/FP32 matrix; NF4/FP4 and supported block size; returns `(packed, absmax_or_state)` with uint8 packed codes |
| Four-bit compressed statistics | Quantized block maxima with nested absolute maxima, offset, and a dynamic codebook |
| Four-bit uncompressed statistics | Float32 absolute maximum per block |
| INT8 | Nonempty finite rank-two supported floating matrix; returns `(codes, absmax)` with signed row codes and float32 row maxima |

The Metal implementation includes BitsAndBytes-derived NF4/FP4 codebooks and explicit rounding/tie/subnormal handling. It is not replaced by a uniform four-bit integer quantizer.

On Apple Silicon, `BitsAndBytesLinear.pack_original(...)` can use these Metal helpers for large weights: at least `4 * 1024 * 1024` elements for four-bit, and `8 * 1024 * 1024` for INT8. Smaller weights use BNB packing. The four-bit Torch bridge requests uncompressed Metal maxima, then constructs the BNB codebook/shape/dtype metadata and, if configured, compresses the scale statistics with BNB `quantize_blockwise(..., blocksize=256)`. This is distinct from requesting the low-level Metal helper's own nested-statistics path directly. Results are installed into canonical Torch/BitsAndBytes checkpoint buffers; Metal packing does not change the checkpoint family.

#### Packed MLX runtime

`BitsAndBytesMlxQuantLinear` in `qlinear/mlx.py` holds compatible BNB checkpoint tensors for transfer. It advertises MPS/Darwin, bits 4/8, FP16 loading, no training/adapters, and no automatic padding. `native_payload(...)` extracts native codes, scales, optional codebook, shape, block size, and bias. Runtime execution is provided by `MlxBitsAndBytesLinear` in `qlinear/mlx_bitsandbytes.py`.

| Runtime path | Behavior |
|---|---|
| Four-bit | Metal reads packed nibbles, looks up FP4/NF4 values, multiplies by block scales, rounds reconstructed values through FP16, and accumulates with float arithmetic |
| INT8 affine transfer | For widths divisible by 128, 64, or 32, `repack_int8_affine(...)` shifts signed codes by 128 and repeats row scales/biases for exact affine mapping; executes through `mx.quantized_matmul` |
| INT8 custom Metal fallback | Reads signed row codes and scales directly; reconstructs through FP16 and accumulates with float arithmetic |
| Output contract | Preserves input activation dtype; empty inputs return empty/zero-shaped output of that dtype; incorrect final width raises `ValueError` |

The four-bit Metal kernel has distinct FP16/BF16/FP32 output specializations and row/thread geometry choices. Small-output operations can write the activation dtype directly; other paths use an FP32 intermediate and cast the result. The checkpoint holder's FP16 dtype declaration and the runtime's activation dtype behavior are different contracts; neither justifies silently treating BF16 as FP16 output.

The MLX INT8 routes multiply floating activations by the transferred quantized weights; they do not run BNB's INT8 activation quantizer. The custom Metal route also rounds reconstructed weights through FP16, while the affine route uses MLX quantized matmul. Exact code/scale transfer and preserving the activation output dtype do not imply identical arithmetic to either the Torch BNB A8W8 path or a full-FP32 weight-only oracle.

MLX packed inference is not a dense dequantized-weight cache. Quantized codes, codebooks, scale vectors, and packed affine layouts may persist; reconstructed weights are consumed inside the operation.

### Pitfalls and troubleshooting

| Symptom/mistake | Check |
|---|---|
| NF4 expected, FP4 produced | Four-bit public default is FP4; set `format="nf4"` explicitly |
| Invalid format/width | NF4/FP4 require four bits; INT8 requires eight bits |
| `group_size` used to tune BNB blocks | Use `block_size`; top-level grouping/ordering/symmetry options are coerced to the BNB conventions |
| Loaded bytes but incorrect results | Preserve format codebook and all quantization-state tensors; do not reinterpret FP4 as NF4 |
| Arbitrary HF BNB checkpoint fails | Compare config and tensor names with the verified GPT-QModel schema; method metadata alone is insufficient |
| Packed CPU path not selected | Enable with a truthy value; verify BF16 compute, AVX512-BF16, helpers, row/thread gates, and prior accuracy failures |
| Different INT8 output after CPU-path change | Standard BNB quantizes activations; tiled dense fallback does not use the same arithmetic |
| MLX import/selection failure | Verify Apple Silicon/Metal and both checkpoint and MLX dependencies; a Torch MPS tensor is not the MLX runtime |
| String boolean rejected or behaves unexpectedly | Use actual booleans: direct construction rejects strings, while factory/load/property normalization of `compress_statistics` treats a nonempty string as true |
| Adapter/training request rejected | Both BNB and its MLX holder advertise neither training nor adapter support |

Benchmark with the same checkpoint, activation dtype, row count, shape, thread count, and selected runtime path. Quantizer parity, weight reconstruction error, activation-quantized inference error, and visible output rounding are separate measurements.

**Next:** evaluate the saved checkpoint on held-out tasks with [Evaluation](Evaluation). When moving it to another runtime, compare the [checkpoint schema](#hfhub-checkpoint-loading-and-compatibility-boundaries), activation dtype, and selected execution path.

## Source files

Paths below are relative to the repository and link to the documented revision.

| Source | Responsibility |
|---|---|
| [gptqmodel/quantization/config.py](https://github.com/ModelCloud/GPTQModel/blob/6d710de9d71c73f0af4bfb7618805b55b7ebcc3f/gptqmodel/quantization/config.py) | Enums, format/block normalizers, config, aliases, dynamic rules |
| [gptqmodel/utils/backend.py](https://github.com/ModelCloud/GPTQModel/blob/6d710de9d71c73f0af4bfb7618805b55b7ebcc3f/gptqmodel/utils/backend.py) | Backend enum values |
| [gptqmodel/nn_modules/qlinear/bitsandbytes.py](https://github.com/ModelCloud/GPTQModel/blob/6d710de9d71c73f0af4bfb7618805b55b7ebcc3f/gptqmodel/nn_modules/qlinear/bitsandbytes.py) | Torch buffers, packing, state loading, CPU/CUDA/HIP inference |
| [gptqmodel/nn_modules/qlinear/bitsandbytes_triton.py](https://github.com/ModelCloud/GPTQModel/blob/6d710de9d71c73f0af4bfb7618805b55b7ebcc3f/gptqmodel/nn_modules/qlinear/bitsandbytes_triton.py) | Fused NF4/FP4 matmul, scale reconstruction, row/dtype/family gates |
| [gptqmodel/nn_modules/qlinear/mlx_bitsandbytes.py](https://github.com/ModelCloud/GPTQModel/blob/6d710de9d71c73f0af4bfb7618805b55b7ebcc3f/gptqmodel/nn_modules/qlinear/mlx_bitsandbytes.py) | Packed Metal inference and INT8 affine repacking |
| [gptqmodel/quantization/mlx_bitsandbytes.py](https://github.com/ModelCloud/GPTQModel/blob/6d710de9d71c73f0af4bfb7618805b55b7ebcc3f/gptqmodel/quantization/mlx_bitsandbytes.py) | Metal NF4/FP4/INT8 quantizers and nested statistics |
| [gptqmodel/nn_modules/qlinear/mlx.py](https://github.com/ModelCloud/GPTQModel/blob/6d710de9d71c73f0af4bfb7618805b55b7ebcc3f/gptqmodel/nn_modules/qlinear/mlx.py) | MLX checkpoint holder and native payload extraction |
| [gptqmodel/utils/mlx.py](https://github.com/ModelCloud/GPTQModel/blob/6d710de9d71c73f0af4bfb7618805b55b7ebcc3f/gptqmodel/utils/mlx.py) | Model conversion/selection for MLX |
| [gptqmodel/models/auto.py](https://github.com/ModelCloud/GPTQModel/blob/6d710de9d71c73f0af4bfb7618805b55b7ebcc3f/gptqmodel/models/auto.py) | Quantization metadata recognition and public dispatch |
| [gptqmodel/models/loader.py](https://github.com/ModelCloud/GPTQModel/blob/6d710de9d71c73f0af4bfb7618805b55b7ebcc3f/gptqmodel/models/loader.py) | Checkpoint loading and allowed backends |
| [gptqmodel/models/base.py](https://github.com/ModelCloud/GPTQModel/blob/6d710de9d71c73f0af4bfb7618805b55b7ebcc3f/gptqmodel/models/base.py) | Quantization/save lifecycle entry points |
| [gptqmodel/utils/model_dequant.py](https://github.com/ModelCloud/GPTQModel/blob/6d710de9d71c73f0af4bfb7618805b55b7ebcc3f/gptqmodel/utils/model_dequant.py) | Packed-state detection and dense safetensors conversion |
| [gptqmodel/utils/env.py](https://github.com/ModelCloud/GPTQModel/blob/6d710de9d71c73f0af4bfb7618805b55b7ebcc3f/gptqmodel/utils/env.py) | Runtime flag parsing |
| [gptqmodel/nn_modules/qlinear/torch.py](https://github.com/ModelCloud/GPTQModel/blob/6d710de9d71c73f0af4bfb7618805b55b7ebcc3f/gptqmodel/nn_modules/qlinear/torch.py) | Generic HF export's TorchLinear-only dequantization restriction |
| [pyproject.toml](https://github.com/ModelCloud/GPTQModel/blob/6d710de9d71c73f0af4bfb7618805b55b7ebcc3f/pyproject.toml) | Dependency extras and version floors |

## See also

- [Packing Formats and Compatibility](Packing-Formats-and-Compatibility)
- [HuggingFace Integration](HuggingFace-Integration)
- [Loading and Inference](Loading-and-Inference)
- [Inference Backends](Inference-Backends)
- [Kernel Backends Reference](Kernel-Backends-Reference)
- [MLX Apple Silicon](MLX-Apple-Silicon)
- [QuantizeConfig Reference](QuantizeConfig-Reference)
- [Quantization Lifecycle](Quantization-Lifecycle)
- [GGUF](GGUF)
- [Troubleshooting and FAQ](Troubleshooting-and-FAQ)
